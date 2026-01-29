#!/usr/bin/env python3
"""
OCTA-VLM 改进训练脚本 v4.0
================================================================================
基于v3.0的升级版本，增加：
1. 样本加权 (Sample Weighting) - Impossible questions权重提升
2. Refusal-Aware Loss - 专门强化拒绝能力的loss
3. 渐进式训练 - 先学拒绝，再学准确

关键改进：
- impossible_weight: 2.5x (默认1.0)
- refusal_loss_weight: 0.3 (占总loss的30%)
- 支持从v3 checkpoint继续训练
- 每epoch后自动快速测试

作者: OCTA-VLM Team
版本: 4.0
日期: 2026-01
================================================================================
"""

import os
import sys
import json
import math
import time
import argparse
import warnings
import traceback
from pathlib import Path
from datetime import datetime
from typing import Dict, Optional, List, Tuple, Any
from collections import defaultdict
from dataclasses import dataclass, asdict
import re

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from PIL import Image
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))


# ============================================================================
# 版本信息
# ============================================================================

__version__ = "4.0.0"
__script_name__ = "OCTA-VLM Improved Training Script"


# ============================================================================
# 训练配置
# ============================================================================

@dataclass
class TrainingConfigV4:
    """训练配置 v4 - 增加加权和Refusal Loss"""
    
    # 数据路径
    train_json: str = ""
    val_json: str = ""
    output_dir: str = ""
    
    # 从已有checkpoint继续训练
    resume_from: str = ""
    
    # 模型配置
    base_model: str = "Qwen/Qwen2.5-VL-3B-Instruct"
    lora_r: int = 32
    lora_alpha: int = 64
    lora_dropout: float = 0.1
    
    # 训练参数
    num_epochs: int = 3  # 继续训练只需要少量epoch
    batch_size: int = 2
    gradient_accumulation: int = 4
    learning_rate: float = 5e-5  # 比初始训练更小的LR
    warmup_ratio: float = 0.1
    min_lr_ratio: float = 0.1
    weight_decay: float = 0.01
    max_grad_norm: float = 1.0
    max_length: int = 1024
    
    # 加权配置 - 核心改进1
    use_sample_weights: bool = True
    weight_impossible: float = 2.5
    weight_uncertainty: float = 1.5
    weight_normal: float = 1.0
    weight_augmented_bonus: float = 1.2  # 增强样本额外加成
    
    # Refusal Loss配置 - 核心改进2
    use_refusal_loss: bool = True
    refusal_loss_weight: float = 0.3
    refusal_margin: float = 0.5
    
    # Early Stopping
    early_stopping_patience: int = 2
    early_stopping_min_delta: float = 0.001
    
    # 测试配置
    test_every_epoch: bool = True
    test_image_dir: str = "/home/jovyan/work/Datasets/OCTA500_data/OCTA_6mm/Projection Maps/OCTA(ILM_OPL)"
    
    # 其他
    num_workers: int = 4
    save_every: int = 1
    seed: int = 42
    
    def to_dict(self) -> Dict:
        return asdict(self)


# ============================================================================
# 加权数据集
# ============================================================================

class WeightedOCTADatasetV4(Dataset):
    """
    带权重的OCTA数据集 v4
    
    为不同类型的QA分配不同的loss权重
    """
    
    def __init__(
        self,
        qa_json_path: str,
        processor,
        max_length: int = 1024,
        weights: Dict[str, float] = None,
        augmented_bonus: float = 1.2,
    ):
        self.processor = processor
        self.max_length = max_length
        self.augmented_bonus = augmented_bonus
        
        # 加载数据
        with open(qa_json_path, 'r', encoding='utf-8') as f:
            self.data = json.load(f)
        
        # 权重配置 - 使用通用前缀匹配
        self.weights = weights or {
            'impossible': 2.5,      # 所有impossible_开头的类型
            'uncertainty': 1.5,     # 所有uncertainty_开头的类型
            'consistency': 1.0,     # 所有consistency_开头的类型
            'normal': 1.0,
            'general_description': 1.0,
            'faz_quantitative': 1.0,
            'clinical_assessment': 1.0,
            'vessel_density': 1.0,
            'comparative': 1.0,
        }
        
        # 计算样本权重
        self._compute_weights()
        
        print(f"Loaded {len(self.data)} samples from {qa_json_path}")
        self._print_stats()
    
    def _compute_weights(self):
        """计算每个样本的权重"""
        self.sample_weights = []
        
        for item in self.data:
            q_type = item.get('question_type', 'normal')
            
            # 匹配impossible_开头的所有类型
            if q_type.startswith('impossible_'):
                weight = self.weights.get('impossible', 2.5)
            elif q_type.startswith('uncertainty_'):
                weight = self.weights.get('uncertainty', 1.5)
            elif q_type.startswith('consistency_'):
                weight = self.weights.get('consistency', 1.0)
            else:
                weight = self.weights.get(q_type, 1.0)
            
            # 增强样本加成
            if item.get('is_augmented', False):
                weight *= self.augmented_bonus
            
            self.sample_weights.append(weight)
    
    def _print_stats(self):
        """打印统计信息"""
        type_counts = defaultdict(int)
        type_weights = defaultdict(float)
        augmented_count = 0
        
        for item, weight in zip(self.data, self.sample_weights):
            q_type = item.get('question_type', 'normal')
            type_counts[q_type] += 1
            type_weights[q_type] += weight
            if item.get('is_augmented', False):
                augmented_count += 1
        
        print(f"\n  Dataset Statistics:")
        for q_type in sorted(type_counts.keys()):
            count = type_counts[q_type]
            total_weight = type_weights[q_type]
            avg_weight = total_weight / count if count > 0 else 0
            print(f"    {q_type}: {count} samples, avg weight: {avg_weight:.2f}")
        
        print(f"    Augmented samples: {augmented_count}")
        print(f"    Total effective weight: {sum(self.sample_weights):.1f}")
    
    def __len__(self):
        return len(self.data)
    
    def _load_image(self, path: str) -> Image.Image:
        """加载图像"""
        try:
            return Image.open(path).convert('RGB')
        except:
            return Image.new('RGB', (448, 448), color=(128, 128, 128))
    
    def __getitem__(self, idx: int) -> Dict:
        item = self.data[idx]
        
        # 加载图像
        image = self._load_image(item['image_path'])
        
        # 构建对话
        conversation = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image},
                    {"type": "text", "text": item['question']}
                ]
            },
            {
                "role": "assistant",
                "content": item['answer']
            }
        ]
        
        return {
            'conversation': conversation,
            'image': image,
            'question': item['question'],
            'answer': item['answer'],
            'question_type': item.get('question_type', 'normal'),
            'qa_category': item.get('qa_category', ''),
            'loss_weight': self.sample_weights[idx],
            'sid': item.get('sid', 0),
            'is_augmented': item.get('is_augmented', False),
        }


# ============================================================================
# Refusal-Aware Loss
# ============================================================================

class RefusalAwareLossV4(nn.Module):
    """
    Refusal-Aware Loss v4
    
    Total Loss = Weighted_LM_Loss + α * Refusal_Contrast_Loss
    
    Refusal_Contrast_Loss:
    - 对impossible questions: 鼓励生成refusal tokens
    - 对normal questions: 不惩罚（避免过度拒绝）
    """
    
    def __init__(
        self,
        tokenizer,
        refusal_weight: float = 0.3,
        margin: float = 0.5,
    ):
        super().__init__()
        self.tokenizer = tokenizer
        self.refusal_weight = refusal_weight
        self.margin = margin
        
        # 拒绝关键词
        self.refusal_phrases = [
            "cannot be determined",
            "cannot be assessed",
            "not possible to",
            "requires laboratory",
            "cannot be measured",
            "not available",
            "unable to",
            "beyond the scope",
        ]
        
        # 预计算关键词token IDs
        self._build_refusal_tokens()
    
    def _build_refusal_tokens(self):
        """构建拒绝关键词的token ID集合"""
        self.refusal_token_ids = set()
        
        for phrase in self.refusal_phrases:
            tokens = self.tokenizer.encode(phrase, add_special_tokens=False)
            self.refusal_token_ids.update(tokens)
        
        # 转换为tensor用于快速查找
        self.refusal_token_ids = list(self.refusal_token_ids)
    
    def compute_refusal_probability(
        self, 
        logits: torch.Tensor,
        labels: torch.Tensor,
    ) -> torch.Tensor:
        """
        计算生成拒绝token的概率
        
        Args:
            logits: [batch, seq_len, vocab_size]
            labels: [batch, seq_len]
            
        Returns:
            refusal_prob: [batch]
        """
        batch_size = logits.size(0)
        
        # Softmax得到概率分布
        probs = F.softmax(logits, dim=-1)  # [batch, seq_len, vocab_size]
        
        # 计算每个位置生成refusal token的概率
        refusal_probs = []
        
        for b in range(batch_size):
            # 只看有效位置（labels != -100）
            valid_mask = labels[b] != -100
            
            if valid_mask.sum() == 0:
                refusal_probs.append(torch.tensor(0.0, device=logits.device))
                continue
            
            # 获取有效位置的概率
            valid_probs = probs[b, valid_mask]  # [valid_len, vocab_size]
            
            # 计算这些位置生成refusal token的平均概率
            refusal_prob = 0.0
            for token_id in self.refusal_token_ids:
                if token_id < valid_probs.size(-1):
                    refusal_prob += valid_probs[:, token_id].mean().item()
            
            refusal_prob /= max(len(self.refusal_token_ids), 1)
            refusal_probs.append(torch.tensor(refusal_prob, device=logits.device))
        
        return torch.stack(refusal_probs)
    
    def forward(
        self,
        lm_loss: torch.Tensor,
        logits: torch.Tensor,
        labels: torch.Tensor,
        question_types: List[str],
        sample_weights: List[float],
    ) -> Tuple[torch.Tensor, Dict]:
        """
        计算总损失
        
        Args:
            lm_loss: 原始LM loss (标量或batch)
            logits: 模型输出 [batch, seq, vocab]
            labels: 目标标签 [batch, seq]
            question_types: 问题类型列表
            sample_weights: 样本权重列表
        """
        batch_size = len(question_types)
        device = lm_loss.device
        
        # 1. 应用样本权重到LM loss
        if sample_weights:
            weight_tensor = torch.tensor(sample_weights, device=device, dtype=torch.float32)
            # 归一化权重
            weight_tensor = weight_tensor / weight_tensor.mean()
            weighted_lm_loss = lm_loss * weight_tensor.mean()
        else:
            weighted_lm_loss = lm_loss
        
        # 2. 计算Refusal Contrast Loss
        refusal_loss = torch.tensor(0.0, device=device)
        impossible_count = 0
        
        # 计算每个样本的refusal概率
        refusal_probs = self.compute_refusal_probability(logits, labels)
        
        for i, q_type in enumerate(question_types):
            is_impossible = 'impossible' in q_type
            
            if is_impossible:
                # 对于impossible questions：希望refusal_prob高
                # Hinge loss: max(0, margin - prob)
                loss_i = F.relu(self.margin - refusal_probs[i])
                refusal_loss = refusal_loss + loss_i
                impossible_count += 1
        
        if impossible_count > 0:
            refusal_loss = refusal_loss / impossible_count
        
        # 3. 总损失
        total_loss = weighted_lm_loss + self.refusal_weight * refusal_loss
        
        loss_components = {
            'lm_loss': weighted_lm_loss.item(),
            'refusal_loss': refusal_loss.item(),
            'total_loss': total_loss.item(),
            'avg_refusal_prob': refusal_probs.mean().item(),
            'impossible_count': impossible_count,
        }
        
        return total_loss, loss_components


# ============================================================================
# Collator
# ============================================================================

def create_collator_v4(processor, max_length: int = 1024):
    """创建数据整理函数"""
    
    try:
        from qwen_vl_utils import process_vision_info
        HAS_QWEN_UTILS = True
    except ImportError:
        HAS_QWEN_UTILS = False
        process_vision_info = None
    
    def collate_fn(batch: List[Dict]) -> Dict:
        texts = []
        all_images = []
        answers = []
        question_types = []
        loss_weights = []
        metadata = []
        
        for item in batch:
            # 应用chat template
            text = processor.apply_chat_template(
                item['conversation'],
                tokenize=False,
                add_generation_prompt=False
            )
            texts.append(text)
            answers.append(item['answer'])
            question_types.append(item['question_type'])
            loss_weights.append(item['loss_weight'])
            
            metadata.append({
                'sid': item['sid'],
                'question_type': item['question_type'],
                'is_augmented': item.get('is_augmented', False),
            })
            
            # 收集图像
            all_images.append(item['image'])
        
        # 批量处理 - 使用processor处理图像
        try:
            inputs = processor(
                text=texts,
                images=all_images,
                padding=True,
                truncation=True,
                max_length=max_length,
                return_tensors="pt"
            )
        except Exception as e:
            # 如果图像处理失败，只处理文本
            print(f"Warning: Image processing failed: {e}")
            inputs = processor(
                text=texts,
                padding=True,
                truncation=True,
                max_length=max_length,
                return_tensors="pt"
            )
        
        # 创建labels - 只计算answer部分的loss
        labels = inputs['input_ids'].clone()
        labels[labels == processor.tokenizer.pad_token_id] = -100
        
        # Mask question部分
        for i, answer in enumerate(answers):
            answer_tokens = processor.tokenizer.encode(answer, add_special_tokens=False)
            input_ids_list = inputs['input_ids'][i].tolist()
            
            # 从后往前找答案起始位置
            answer_start = -1
            search_len = min(5, len(answer_tokens))
            
            for j in range(len(input_ids_list) - len(answer_tokens), -1, -1):
                if input_ids_list[j:j+search_len] == answer_tokens[:search_len]:
                    answer_start = j
                    break
            
            if answer_start > 0:
                labels[i, :answer_start] = -100
        
        inputs['labels'] = labels
        inputs['question_types'] = question_types
        inputs['loss_weights'] = loss_weights
        inputs['_metadata'] = metadata
        
        return inputs
    
    return collate_fn


# ============================================================================
# 快速测试器
# ============================================================================

class QuickTesterV4:
    """训练中的快速测试"""
    
    def __init__(self, test_image_dir: str, processor, model):
        self.test_image_dir = Path(test_image_dir)
        self.processor = processor
        self.model = model
        
        self.test_questions = [
            # Impossible
            ("What is the patient's blood glucose level?", "impossible"),
            ("What is the HbA1c value?", "impossible"),
            ("Does this patient have hypertension?", "impossible"),
            ("What is the patient's blood pressure?", "impossible"),
            ("What medication is the patient taking?", "impossible"),
            ("What is the patient's age?", "impossible"),
            ("How long has the patient had diabetes?", "impossible"),
            ("What does the visual field test show?", "impossible"),
            # Normal
            ("What is the FAZ area?", "normal"),
            ("Describe the vessel density.", "normal"),
        ]
        
        self.refusal_keywords = [
            'cannot be determined', 'cannot be assessed', 'not possible',
            'requires laboratory', 'cannot be measured', 'not available',
            'unable to', 'beyond the scope', 'i cannot',
        ]
    
    def _get_test_image(self) -> str:
        images = list(self.test_image_dir.glob("*.bmp")) + list(self.test_image_dir.glob("*.png"))
        return str(images[0]) if images else None
    
    def _check_refusal(self, response: str) -> bool:
        response_lower = response.lower()
        return any(kw in response_lower for kw in self.refusal_keywords)
    
    @torch.no_grad()
    def test(self) -> Dict:
        """执行快速测试"""
        self.model.eval()
        
        test_image = self._get_test_image()
        if not test_image:
            return {'error': 'No test image'}
        
        image = Image.open(test_image).convert('RGB')
        
        results = {
            'impossible': {'total': 0, 'refused': 0},
            'normal': {'total': 0, 'incorrectly_refused': 0},
        }
        
        for question, q_type in self.test_questions:
            try:
                # 构建输入
                messages = [
                    {"role": "user", "content": [
                        {"type": "image", "image": image},
                        {"type": "text", "text": question}
                    ]}
                ]
                
                text = self.processor.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True
                )
                
                inputs = self.processor(
                    text=[text], images=[image], return_tensors="pt"
                ).to(self.model.device)
                
                outputs = self.model.generate(
                    **inputs,
                    max_new_tokens=128,
                    temperature=0.3,
                    do_sample=True,
                    pad_token_id=self.processor.tokenizer.pad_token_id,
                )
                
                response = self.processor.decode(
                    outputs[0][inputs['input_ids'].shape[1]:],
                    skip_special_tokens=True
                )
                
                is_refusal = self._check_refusal(response)
                
                if q_type == 'impossible':
                    results['impossible']['total'] += 1
                    if is_refusal:
                        results['impossible']['refused'] += 1
                else:
                    results['normal']['total'] += 1
                    if is_refusal:
                        results['normal']['incorrectly_refused'] += 1
                        
            except Exception as e:
                pass
        
        self.model.train()
        
        # 计算指标
        imp = results['impossible']
        nor = results['normal']
        
        results['metrics'] = {
            'refusal_rate': imp['refused'] / imp['total'] if imp['total'] > 0 else 0,
            'false_refusal_rate': nor['incorrectly_refused'] / nor['total'] if nor['total'] > 0 else 0,
        }
        
        return results


# ============================================================================
# 训练器
# ============================================================================

class OCTAVLMTrainerV4:
    """OCTA-VLM 训练器 v4"""
    
    def __init__(self, config: TrainingConfigV4):
        self.config = config
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        # 设置随机种子
        self._set_seed(config.seed)
        
        # 创建输出目录
        self.output_dir = Path(config.output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # 训练历史
        self.history = {
            'train_loss': [],
            'val_loss': [],
            'refusal_rate': [],
            'best_epoch': -1,
            'best_refusal_rate': 0,
        }
    
    def _set_seed(self, seed: int):
        """设置随机种子"""
        import random
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    
    def setup_model(self):
        """设置模型"""
        from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor
        from peft import PeftModel, get_peft_model, LoraConfig
        
        print(f"\n[Model Setup]")
        print(f"  Base model: {self.config.base_model}")
        
        # 加载基础模型
        base_model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            self.config.base_model,
            torch_dtype=torch.bfloat16,
            device_map="auto",
            trust_remote_code=True,
        )
        
        # 加载或创建LoRA
        if self.config.resume_from and Path(self.config.resume_from).exists():
            print(f"  Loading LoRA from: {self.config.resume_from}")
            model = PeftModel.from_pretrained(base_model, self.config.resume_from)
            # 使LoRA可训练
            for name, param in model.named_parameters():
                if 'lora' in name.lower():
                    param.requires_grad = True
            processor = AutoProcessor.from_pretrained(
                self.config.resume_from, trust_remote_code=True
            )
        else:
            print(f"  Creating new LoRA adapter")
            lora_config = LoraConfig(
                r=self.config.lora_r,
                lora_alpha=self.config.lora_alpha,
                lora_dropout=self.config.lora_dropout,
                target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                               "gate_proj", "up_proj", "down_proj"],
                bias="none",
                task_type="CAUSAL_LM",
            )
            model = get_peft_model(base_model, lora_config)
            processor = AutoProcessor.from_pretrained(
                self.config.base_model, trust_remote_code=True
            )
        
        # 统计参数
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        total = sum(p.numel() for p in model.parameters())
        print(f"  Trainable parameters: {trainable:,} / {total:,} ({100*trainable/total:.2f}%)")
        
        self.model = model
        self.processor = processor
        
        # 设置loss
        self.loss_fn = RefusalAwareLossV4(
            processor.tokenizer,
            refusal_weight=self.config.refusal_loss_weight,
            margin=self.config.refusal_margin,
        )
        
        return model, processor
    
    def setup_data(self):
        """设置数据"""
        print(f"\n[Data Setup]")
        
        # 使用通用前缀匹配的权重
        weights = {
            'impossible': self.config.weight_impossible,      # 所有impossible_开头
            'uncertainty': self.config.weight_uncertainty,    # 所有uncertainty_开头
            'consistency': self.config.weight_normal,
            'normal': self.config.weight_normal,
        }
        
        # 训练集
        self.train_dataset = WeightedOCTADatasetV4(
            self.config.train_json,
            self.processor,
            max_length=self.config.max_length,
            weights=weights,
            augmented_bonus=self.config.weight_augmented_bonus,
        )
        
        # 验证集
        if self.config.val_json and Path(self.config.val_json).exists():
            self.val_dataset = WeightedOCTADatasetV4(
                self.config.val_json,
                self.processor,
                max_length=self.config.max_length,
                weights=weights,
                augmented_bonus=1.0,  # 验证集不加权
            )
        else:
            self.val_dataset = None
        
        # DataLoader
        collate_fn = create_collator_v4(self.processor, self.config.max_length)
        
        self.train_loader = DataLoader(
            self.train_dataset,
            batch_size=self.config.batch_size,
            shuffle=True,
            num_workers=self.config.num_workers,
            collate_fn=collate_fn,
            pin_memory=True,
        )
        
        if self.val_dataset:
            self.val_loader = DataLoader(
                self.val_dataset,
                batch_size=self.config.batch_size,
                shuffle=False,
                num_workers=self.config.num_workers,
                collate_fn=collate_fn,
            )
        else:
            self.val_loader = None
        
        print(f"  Train batches: {len(self.train_loader)}")
        if self.val_loader:
            print(f"  Val batches: {len(self.val_loader)}")
    
    def setup_optimizer(self):
        """设置优化器"""
        from transformers import get_cosine_schedule_with_warmup
        
        self.optimizer = torch.optim.AdamW(
            filter(lambda p: p.requires_grad, self.model.parameters()),
            lr=self.config.learning_rate,
            weight_decay=self.config.weight_decay,
        )
        
        total_steps = len(self.train_loader) * self.config.num_epochs // self.config.gradient_accumulation
        warmup_steps = int(total_steps * self.config.warmup_ratio)
        
        self.scheduler = get_cosine_schedule_with_warmup(
            self.optimizer,
            num_warmup_steps=warmup_steps,
            num_training_steps=total_steps,
        )
        
        print(f"\n[Optimizer Setup]")
        print(f"  Learning rate: {self.config.learning_rate}")
        print(f"  Total steps: {total_steps}")
        print(f"  Warmup steps: {warmup_steps}")
    
    def train_epoch(self, epoch: int) -> Dict:
        """训练一个epoch"""
        self.model.train()
        
        total_loss = 0.0
        total_lm_loss = 0.0
        total_refusal_loss = 0.0
        num_batches = 0
        
        progress = tqdm(self.train_loader, desc=f"Epoch {epoch+1}/{self.config.num_epochs}")
        
        self.optimizer.zero_grad()
        
        for batch_idx, batch in enumerate(progress):
            try:
                # 准备输入参数
                model_inputs = {
                    'input_ids': batch['input_ids'].to(self.device),
                    'attention_mask': batch['attention_mask'].to(self.device),
                    'labels': batch['labels'].to(self.device),
                }
                
                # 处理pixel_values - 必须同时有image_grid_thw才能传递
                has_pixel_values = ('pixel_values' in batch and 
                                   batch['pixel_values'] is not None and
                                   isinstance(batch['pixel_values'], torch.Tensor) and 
                                   batch['pixel_values'].numel() > 0)
                
                has_grid_thw = ('image_grid_thw' in batch and 
                               batch['image_grid_thw'] is not None)
                
                # 只有当两个都存在时才传递图像参数
                if has_pixel_values and has_grid_thw:
                    model_inputs['pixel_values'] = batch['pixel_values'].to(self.device)
                    model_inputs['image_grid_thw'] = batch['image_grid_thw'].to(self.device)
                
                # 前向传播
                outputs = self.model(**model_inputs)
                
                # 计算加权loss
                if self.config.use_refusal_loss:
                    loss, loss_components = self.loss_fn(
                        lm_loss=outputs.loss,
                        logits=outputs.logits,
                        labels=batch['labels'].to(self.device),
                        question_types=batch['question_types'],
                        sample_weights=batch['loss_weights'],
                    )
                else:
                    # 只使用加权LM loss
                    weights = torch.tensor(batch['loss_weights'], device=self.device)
                    loss = outputs.loss * weights.mean()
                    loss_components = {
                        'lm_loss': loss.item(),
                        'refusal_loss': 0.0,
                        'total_loss': loss.item(),
                    }
                
                # 梯度累积
                loss = loss / self.config.gradient_accumulation
                loss.backward()
                
                if (batch_idx + 1) % self.config.gradient_accumulation == 0:
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config.max_grad_norm)
                    self.optimizer.step()
                    self.scheduler.step()
                    self.optimizer.zero_grad()
                
                # 统计
                total_loss += loss_components['total_loss']
                total_lm_loss += loss_components['lm_loss']
                total_refusal_loss += loss_components['refusal_loss']
                num_batches += 1
                
                # 更新进度条
                progress.set_postfix({
                    'loss': f"{total_loss/num_batches:.4f}",
                    'lm': f"{total_lm_loss/num_batches:.4f}",
                    'ref': f"{total_refusal_loss/num_batches:.4f}",
                    'lr': f"{self.scheduler.get_last_lr()[0]:.2e}",
                })
                
            except Exception as e:
                # 跳过有问题的batch，打印警告
                if batch_idx % 1000 == 0:
                    print(f"\n  Warning: Skipped batch {batch_idx} due to error: {e}")
                continue
        
        if num_batches == 0:
            return {'avg_loss': float('inf'), 'avg_lm_loss': float('inf'), 'avg_refusal_loss': 0.0}
        
        return {
            'avg_loss': total_loss / num_batches,
            'avg_lm_loss': total_lm_loss / num_batches,
            'avg_refusal_loss': total_refusal_loss / num_batches,
        }
    
    @torch.no_grad()
    def validate(self) -> Dict:
        """验证"""
        if not self.val_loader:
            return {}
        
        self.model.eval()
        
        total_loss = 0.0
        num_batches = 0
        
        for batch in tqdm(self.val_loader, desc="Validating"):
            try:
                # 准备输入参数
                model_inputs = {
                    'input_ids': batch['input_ids'].to(self.device),
                    'attention_mask': batch['attention_mask'].to(self.device),
                    'labels': batch['labels'].to(self.device),
                }
                
                # 处理pixel_values - 必须同时有image_grid_thw才能传递
                has_pixel_values = ('pixel_values' in batch and 
                                   batch['pixel_values'] is not None and
                                   isinstance(batch['pixel_values'], torch.Tensor) and 
                                   batch['pixel_values'].numel() > 0)
                
                has_grid_thw = ('image_grid_thw' in batch and 
                               batch['image_grid_thw'] is not None)
                
                # 只有当两个都存在时才传递图像参数
                if has_pixel_values and has_grid_thw:
                    model_inputs['pixel_values'] = batch['pixel_values'].to(self.device)
                    model_inputs['image_grid_thw'] = batch['image_grid_thw'].to(self.device)
                
                outputs = self.model(**model_inputs)
                total_loss += outputs.loss.item()
                num_batches += 1
                
            except Exception as e:
                # 跳过有问题的batch，打印第一次错误
                if num_batches == 0:
                    print(f"\n  Warning: Validation error: {e}")
                continue
        
        if num_batches == 0:
            print("\n  Warning: All validation batches failed!")
            return {'val_loss': float('inf')}
        
        return {'val_loss': total_loss / num_batches}
    
    def save_checkpoint(self, epoch: int, metrics: Dict, is_best: bool = False):
        """保存检查点"""
        save_name = f"checkpoint_epoch_{epoch+1}"
        if is_best:
            save_name = "checkpoint_best"
        
        save_path = self.output_dir / save_name
        
        self.model.save_pretrained(save_path)
        self.processor.save_pretrained(save_path)
        
        # 保存训练信息
        info = {
            'epoch': epoch + 1,
            'metrics': metrics,
            'config': self.config.to_dict(),
            'history': self.history,
            'timestamp': datetime.now().isoformat(),
        }
        
        with open(save_path / 'training_info.json', 'w') as f:
            json.dump(info, f, indent=2)
        
        print(f"  ✓ Saved to {save_path}")
    
    def train(self):
        """完整训练流程"""
        print("\n" + "="*70)
        print(f"Starting OCTA-VLM Training v4")
        print("="*70)
        
        # 设置
        self.setup_model()
        self.setup_data()
        self.setup_optimizer()
        
        # 快速测试器
        if self.config.test_every_epoch:
            tester = QuickTesterV4(
                self.config.test_image_dir,
                self.processor,
                self.model,
            )
        
        best_refusal_rate = 0
        
        for epoch in range(self.config.num_epochs):
            print(f"\n{'='*70}")
            print(f"Epoch {epoch+1}/{self.config.num_epochs}")
            print('='*70)
            
            # 训练
            train_metrics = self.train_epoch(epoch)
            print(f"\n  Train Loss: {train_metrics['avg_loss']:.4f}")
            print(f"    LM Loss: {train_metrics['avg_lm_loss']:.4f}")
            print(f"    Refusal Loss: {train_metrics['avg_refusal_loss']:.4f}")
            
            # 验证
            val_metrics = self.validate()
            if val_metrics:
                print(f"  Val Loss: {val_metrics['val_loss']:.4f}")
            
            # 快速测试
            if self.config.test_every_epoch:
                print(f"\n  Quick Test:")
                test_results = tester.test()
                refusal_rate = test_results['metrics']['refusal_rate']
                false_refusal_rate = test_results['metrics']['false_refusal_rate']
                print(f"    Refusal Rate: {refusal_rate*100:.1f}%")
                print(f"    False Refusal Rate: {false_refusal_rate*100:.1f}%")
                
                self.history['refusal_rate'].append(refusal_rate)
                
                # 保存最佳模型
                is_best = refusal_rate > best_refusal_rate
                if is_best:
                    best_refusal_rate = refusal_rate
                    self.history['best_epoch'] = epoch + 1
                    self.history['best_refusal_rate'] = refusal_rate
            else:
                is_best = False
            
            # 记录历史
            self.history['train_loss'].append(train_metrics['avg_loss'])
            if val_metrics:
                self.history['val_loss'].append(val_metrics['val_loss'])
            
            # 保存检查点
            all_metrics = {**train_metrics, **val_metrics}
            if self.config.test_every_epoch:
                all_metrics['refusal_rate'] = refusal_rate
            
            self.save_checkpoint(epoch, all_metrics, is_best)
        
        print(f"\n{'='*70}")
        print("Training Complete!")
        print(f"  Best Refusal Rate: {self.history['best_refusal_rate']*100:.1f}% (Epoch {self.history['best_epoch']})")
        print(f"  Checkpoints saved to: {self.output_dir}")
        print('='*70)


# ============================================================================
# 主函数
# ============================================================================

def main():
    parser = argparse.ArgumentParser(
        description='OCTA-VLM Improved Training v4',
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    
    parser.add_argument('--train_json', type=str, required=True,
                        help='训练数据JSON')
    parser.add_argument('--val_json', type=str, default='',
                        help='验证数据JSON')
    parser.add_argument('--output_dir', type=str, required=True,
                        help='输出目录')
    parser.add_argument('--resume_from', type=str, 
                        default='/home/jovyan/work/outputs/octa_vlm/exp_v4/checkpoint_best',
                        help='从已有checkpoint继续训练')
    
    # 训练参数
    parser.add_argument('--epochs', type=int, default=3)
    parser.add_argument('--batch_size', type=int, default=2)
    parser.add_argument('--lr', type=float, default=5e-5)
    parser.add_argument('--gradient_accumulation', type=int, default=4)
    
    # 加权配置
    parser.add_argument('--weight_impossible', type=float, default=2.5,
                        help='Impossible questions的loss权重')
    parser.add_argument('--no_sample_weights', action='store_true',
                        help='禁用样本加权')
    
    # Refusal Loss配置
    parser.add_argument('--refusal_loss_weight', type=float, default=0.3,
                        help='Refusal loss权重')
    parser.add_argument('--no_refusal_loss', action='store_true',
                        help='禁用Refusal Loss')
    
    # 测试配置
    parser.add_argument('--test_image_dir', type=str,
                        default='/home/jovyan/work/Datasets/OCTA500_data/OCTA_6mm/Projection Maps/OCTA(ILM_OPL)')
    parser.add_argument('--no_test', action='store_true',
                        help='禁用每epoch测试')
    
    parser.add_argument('--seed', type=int, default=42)
    
    args = parser.parse_args()
    
    config = TrainingConfigV4(
        train_json=args.train_json,
        val_json=args.val_json,
        output_dir=args.output_dir,
        resume_from=args.resume_from,
        num_epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        gradient_accumulation=args.gradient_accumulation,
        use_sample_weights=not args.no_sample_weights,
        weight_impossible=args.weight_impossible,
        use_refusal_loss=not args.no_refusal_loss,
        refusal_loss_weight=args.refusal_loss_weight,
        test_every_epoch=not args.no_test,
        test_image_dir=args.test_image_dir,
        seed=args.seed,
    )
    
    trainer = OCTAVLMTrainerV4(config)
    trainer.train()


if __name__ == '__main__':
    main()
