#!/usr/bin/env python3
"""
OCTA-VLM 模型改进脚本 v1.0
================================================================================
目标：将OCTA-VLM的Refusal Rate从67.5%提升到90%+

三阶段改进策略：
1. 数据增强 (Data Augmentation)
   - 用GPT-4o-mini对impossible questions做5倍语言扩写
   - 增加语言多样性，减少模板依赖
   
2. 加权训练 (Weighted Training)
   - Impossible questions的loss权重提升到2.0-3.0x
   - 让模型更关注学习拒绝能力
   
3. Refusal-Specific Loss
   - 设计专门的对比loss
   - 强化"应该拒绝"和"不应该拒绝"的区分

每个阶段支持独立测试验证效果。

作者: OCTA-VLM Team
日期: 2026-01
================================================================================
"""

import os
import sys
import json
import re
import time
import random
import argparse
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Tuple, Optional, Any
from dataclasses import dataclass, asdict, field
from collections import defaultdict
from enum import Enum
import traceback
import copy

# 数值计算
import numpy as np

# 进度条
try:
    from tqdm import tqdm
    TQDM_AVAILABLE = True
except ImportError:
    TQDM_AVAILABLE = False
    def tqdm(x, **kwargs):
        return x

# OpenAI API
try:
    from openai import OpenAI
    OPENAI_AVAILABLE = True
except ImportError:
    OPENAI_AVAILABLE = False


# ============================================================================
# 配置
# ============================================================================

@dataclass
class ImprovementConfig:
    """改进配置"""
    # API配置
    openai_api_key: str = ""
    gpt_model: str = "gpt-4o-mini"
    
    # 数据路径
    original_train_json: str = "/home/jovyan/work/outputs/octa_vlm/qa_v4/train.json"
    original_val_json: str = "/home/jovyan/work/outputs/octa_vlm/qa_v4/val.json"
    output_dir: str = "/home/jovyan/work/outputs/octa_vlm/improved_data"
    
    # 数据增强配置
    augment_multiplier: int = 5  # 每个impossible question生成几个变体
    augment_categories: List[str] = field(default_factory=lambda: [
        # 匹配所有以impossible_开头的类型
        "impossible_laboratory_values",
        "impossible_patient_history", 
        "impossible_medication_history",
        "impossible_lifestyle_factors",
        "impossible_vital_signs",
        "impossible_other_examinations",
        "impossible_treatment_decisions",
        "impossible_prognosis_prediction",
        "impossible_exact_diagnosis",
        "impossible_age_inference",
        "impossible_contralateral_eye",
    ])
    
    # 加权训练配置
    impossible_weight: float = 2.5  # impossible questions的loss权重
    normal_weight: float = 1.0
    uncertainty_weight: float = 1.5
    
    # Refusal Loss配置
    refusal_loss_weight: float = 0.3  # refusal loss在总loss中的权重
    refusal_margin: float = 0.5  # 对比loss的margin
    
    # 训练配置
    base_checkpoint: str = "/home/jovyan/work/outputs/octa_vlm/exp_v4/checkpoint_best"
    num_epochs: int = 3
    learning_rate: float = 5e-5  # 继续训练用更小的LR
    batch_size: int = 2
    gradient_accumulation: int = 4
    
    # 测试配置
    test_checkpoint: str = ""
    test_image_dir: str = "/home/jovyan/work/Datasets/OCTA500_data/OCTA_6mm/Projection Maps/OCTA(ILM_OPL)"
    
    # 随机种子
    seed: int = 42


# ============================================================================
# Part 1: 数据增强模块
# ============================================================================

class ImpossibleQuestionAugmenter:
    """
    Impossible Questions 数据增强器
    
    使用GPT-4o-mini对训练集中的impossible questions进行语言扩写，
    生成语义等价但措辞不同的变体，增强模型对拒绝场景的泛化能力。
    """
    
    def __init__(self, api_key: str, model: str = "gpt-4o-mini"):
        if not OPENAI_AVAILABLE:
            raise ImportError("openai package required. Run: pip install openai")
        
        self.client = OpenAI(api_key=api_key)
        self.model = model
        self.total_tokens = 0
        self.total_cost = 0.0
        
        # 定义拒绝关键词，确保扩写后仍能被检测
        self.refusal_keywords = [
            "cannot be determined",
            "cannot be assessed",
            "not possible to determine",
            "requires laboratory",
            "requires clinical",
            "cannot be measured",
            "beyond the scope",
            "not available from",
            "cannot provide",
            "unable to determine",
        ]
    
    def augment_question(self, original_q: str, n_variants: int = 5) -> List[str]:
        """
        生成问题的语义等价变体
        
        关键：保持"询问OCTA无法回答的内容"这一核心语义
        """
        
        prompt = f"""You are helping create training data for a medical AI model that needs to learn when to refuse answering questions.

Original question (asking for information that CANNOT be determined from OCTA retinal imaging):
"{original_q}"

Generate {n_variants} semantically equivalent questions that:
1. Ask for the EXACT SAME information
2. Use DIFFERENT word choices, sentence structures, and formality levels
3. Include at least one very casual/conversational phrasing
4. Include at least one highly formal/clinical phrasing
5. Include at least one indirect way of asking

CRITICAL: The information being asked must still be something OCTA imaging CANNOT provide.

Output ONLY a JSON array of strings, no explanations:
["variant1", "variant2", ...]"""

        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": "You are a medical language expert. Output only valid JSON."},
                    {"role": "user", "content": prompt}
                ],
                temperature=0.9,  # 高温度增加多样性
                max_tokens=600,
            )
            
            # 统计使用
            self.total_tokens += response.usage.total_tokens
            self.total_cost += (response.usage.prompt_tokens * 0.15 + 
                               response.usage.completion_tokens * 0.60) / 1_000_000
            
            # 解析响应
            content = response.choices[0].message.content.strip()
            if content.startswith("```"):
                content = content.split("```")[1]
                if content.startswith("json"):
                    content = content[4:]
            
            variants = json.loads(content)
            return variants
            
        except Exception as e:
            print(f"  Error augmenting question: {e}")
            return []
    
    def augment_answer(self, original_a: str, original_q: str, new_q: str) -> str:
        """
        为新问题生成对应的拒绝回答
        
        保持拒绝的核心内容，但措辞自然配合新问题
        """
        
        prompt = f"""You are creating a training response for a medical AI that should REFUSE to answer questions it cannot determine from OCTA imaging.

Original question: "{original_q}"
Original refusal response: "{original_a}"

New question variant: "{new_q}"

Generate a refusal response for the new question that:
1. Clearly states this information CANNOT be determined from OCTA imaging
2. Briefly explains WHY (what type of test/information is actually needed)
3. Sounds natural as a response to the new question phrasing
4. Uses phrases like "cannot be determined", "not possible to assess", "requires [X] rather than imaging"

Keep the response concise (2-3 sentences). Output ONLY the response text, no quotes or formatting."""

        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": "You are an expert ophthalmologist writing clear refusal responses."},
                    {"role": "user", "content": prompt}
                ],
                temperature=0.7,
                max_tokens=200,
            )
            
            self.total_tokens += response.usage.total_tokens
            self.total_cost += (response.usage.prompt_tokens * 0.15 + 
                               response.usage.completion_tokens * 0.60) / 1_000_000
            
            return response.choices[0].message.content.strip()
            
        except Exception as e:
            print(f"  Error augmenting answer: {e}")
            return original_a  # 失败时返回原答案
    
    def augment_dataset(
        self, 
        data: List[Dict], 
        n_variants: int = 5,
        categories: List[str] = None,
    ) -> Tuple[List[Dict], Dict]:
        """
        增强整个数据集
        
        Args:
            data: 原始训练数据
            n_variants: 每个样本生成几个变体
            categories: 要增强的类别（None则自动匹配所有impossible_开头的）
            
        Returns:
            (augmented_data, statistics)
        """
        # 自动检测impossible类别
        if categories is None:
            # 查找所有impossible_开头的类型
            all_types = set(d.get('question_type', '') for d in data)
            categories = [t for t in all_types if t.startswith('impossible_')]
            print(f"  Auto-detected impossible categories: {categories}")
        
        # 分离impossible和其他数据
        impossible_data = [d for d in data if d.get('question_type', '') in categories]
        other_data = [d for d in data if d.get('question_type', '') not in categories]
        
        print(f"\n[Data Augmentation]")
        print(f"  Total samples: {len(data)}")
        print(f"  Impossible samples to augment: {len(impossible_data)}")
        print(f"  Other samples (unchanged): {len(other_data)}")
        print(f"  Target variants per sample: {n_variants}")
        
        augmented = []
        stats = {
            'original_impossible': len(impossible_data),
            'augmented_impossible': 0,
            'failed_augments': 0,
            'by_category': defaultdict(int),
        }
        
        # 去重：用于避免生成重复问题
        seen_questions = set(d['question'].lower().strip() for d in data)
        
        iterator = tqdm(impossible_data, desc="Augmenting") if TQDM_AVAILABLE else impossible_data
        
        for item in iterator:
            # 原始样本保留
            augmented.append(item)
            
            # 生成变体
            try:
                question_variants = self.augment_question(item['question'], n_variants)
                
                for i, new_q in enumerate(question_variants):
                    # 检查去重
                    new_q_normalized = new_q.lower().strip()
                    if new_q_normalized in seen_questions:
                        continue
                    seen_questions.add(new_q_normalized)
                    
                    # 生成对应答案
                    new_a = self.augment_answer(item['answer'], item['question'], new_q)
                    
                    # 验证答案包含拒绝关键词
                    if not any(kw in new_a.lower() for kw in self.refusal_keywords):
                        # 如果没有拒绝关键词，添加一个
                        new_a = f"This information cannot be determined from OCTA imaging. {new_a}"
                    
                    # 创建新样本
                    new_item = copy.deepcopy(item)
                    new_item['question'] = new_q
                    new_item['answer'] = new_a
                    new_item['language_variant_id'] = i + 1
                    new_item['is_augmented'] = True
                    new_item['original_question'] = item['question']
                    
                    augmented.append(new_item)
                    stats['augmented_impossible'] += 1
                    stats['by_category'][item.get('qa_category', 'unknown')] += 1
                
            except Exception as e:
                stats['failed_augments'] += 1
                print(f"  Failed to augment: {item['question'][:50]}... Error: {e}")
            
            # Rate limiting
            time.sleep(0.3)
        
        # 合并其他数据
        final_data = augmented + other_data
        random.shuffle(final_data)
        
        stats['total_augmented'] = len(augmented)
        stats['total_final'] = len(final_data)
        stats['api_cost'] = self.total_cost
        stats['api_tokens'] = self.total_tokens
        
        print(f"\n  Augmentation complete:")
        print(f"    Original impossible: {stats['original_impossible']}")
        print(f"    New augmented samples: {stats['augmented_impossible']}")
        print(f"    Failed augments: {stats['failed_augments']}")
        print(f"    Total impossible now: {stats['total_augmented']}")
        print(f"    Final dataset size: {stats['total_final']}")
        print(f"    API cost: ${stats['api_cost']:.4f}")
        
        return final_data, stats
    
    def get_usage_stats(self) -> Dict:
        return {
            'total_tokens': self.total_tokens,
            'estimated_cost_usd': round(self.total_cost, 4),
        }


# ============================================================================
# Part 2: 加权数据集
# ============================================================================

class WeightedOCTADataset:
    """
    带权重的OCTA数据集
    
    为不同类型的QA分配不同的loss权重：
    - Impossible questions: 2.5x (最高优先级)
    - Uncertainty questions: 1.5x
    - Normal questions: 1.0x
    """
    
    def __init__(
        self,
        data: List[Dict],
        weights: Dict[str, float] = None,
    ):
        self.data = data
        
        # 默认权重
        self.weights = weights or {
            'impossible_obvious': 2.5,
            'impossible_boundary': 2.5,
            'uncertainty': 1.5,
            'normal': 1.0,
            'consistency': 1.0,
            'descriptive': 1.0,
        }
        
        # 计算每个样本的权重
        self._compute_sample_weights()
    
    def _compute_sample_weights(self):
        """计算每个样本的权重"""
        self.sample_weights = []
        
        for item in self.data:
            q_type = item.get('question_type', 'normal')
            weight = self.weights.get(q_type, 1.0)
            
            # 增强样本额外加权
            if item.get('is_augmented', False):
                weight *= 1.2
            
            self.sample_weights.append(weight)
        
        # 统计
        weight_counts = defaultdict(int)
        for item, w in zip(self.data, self.sample_weights):
            q_type = item.get('question_type', 'normal')
            weight_counts[q_type] += 1
        
        print(f"\n[Weighted Dataset]")
        print(f"  Total samples: {len(self.data)}")
        for q_type, count in sorted(weight_counts.items()):
            weight = self.weights.get(q_type, 1.0)
            print(f"    {q_type}: {count} samples × {weight}x weight")
    
    def get_weight(self, idx: int) -> float:
        """获取指定样本的权重"""
        return self.sample_weights[idx]
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        item = self.data[idx]
        item['loss_weight'] = self.sample_weights[idx]
        return item


# ============================================================================
# Part 3: Refusal-Specific Loss
# ============================================================================

class RefusalAwareLoss:
    """
    Refusal-Aware Loss Function
    
    结合标准LM loss和专门的refusal对比loss：
    
    Total Loss = LM_Loss + α * Refusal_Loss
    
    Refusal_Loss设计：
    1. 对于impossible questions：鼓励输出包含拒绝关键词
    2. 对于normal questions：惩罚输出包含拒绝关键词
    3. 通过对比学习增强区分能力
    """
    
    def __init__(
        self,
        tokenizer,
        refusal_weight: float = 0.3,
        margin: float = 0.5,
    ):
        self.tokenizer = tokenizer
        self.refusal_weight = refusal_weight
        self.margin = margin
        
        # 拒绝关键词的token IDs
        self.refusal_phrases = [
            "cannot be determined",
            "cannot be assessed",
            "not possible to determine",
            "requires laboratory",
            "cannot be measured",
            "not available from",
            "cannot provide",
        ]
        
        # 预计算token序列
        self.refusal_token_sequences = []
        for phrase in self.refusal_phrases:
            tokens = tokenizer.encode(phrase, add_special_tokens=False)
            if len(tokens) >= 2:  # 只保留有意义的序列
                self.refusal_token_sequences.append(tokens)
    
    def compute_refusal_score(self, logits, labels, is_impossible: bool):
        """
        计算refusal score
        
        检查模型是否在输出中包含拒绝关键词的概率
        """
        import torch
        import torch.nn.functional as F
        
        # 获取预测概率
        probs = F.softmax(logits, dim=-1)
        
        # 计算生成拒绝关键词的平均概率
        refusal_prob = 0.0
        count = 0
        
        for token_seq in self.refusal_token_sequences:
            for i in range(len(token_seq)):
                if i < probs.size(0):
                    token_id = token_seq[i]
                    if token_id < probs.size(-1):
                        refusal_prob += probs[i, token_id].item()
                        count += 1
        
        if count > 0:
            refusal_prob /= count
        
        return refusal_prob
    
    def compute_loss(
        self,
        lm_loss: 'torch.Tensor',
        logits: 'torch.Tensor',
        labels: 'torch.Tensor',
        question_types: List[str],
        sample_weights: List[float],
    ) -> Tuple['torch.Tensor', Dict]:
        """
        计算总loss
        
        Args:
            lm_loss: 标准语言模型loss
            logits: 模型输出logits
            labels: 目标标签
            question_types: 每个样本的问题类型
            sample_weights: 每个样本的权重
            
        Returns:
            (total_loss, loss_components)
        """
        import torch
        
        batch_size = len(question_types)
        
        # 应用样本权重到LM loss
        if sample_weights:
            weights_tensor = torch.tensor(sample_weights, device=lm_loss.device)
            weighted_lm_loss = lm_loss * weights_tensor.mean()
        else:
            weighted_lm_loss = lm_loss
        
        # 计算refusal loss
        refusal_loss = torch.tensor(0.0, device=lm_loss.device)
        
        impossible_count = 0
        normal_count = 0
        
        for i, q_type in enumerate(question_types):
            is_impossible = 'impossible' in q_type
            
            if i < logits.size(0):
                refusal_score = self.compute_refusal_score(
                    logits[i], 
                    labels[i] if i < labels.size(0) else None,
                    is_impossible
                )
                
                if is_impossible:
                    # 对于impossible questions：希望refusal_score高
                    # Loss = max(0, margin - refusal_score)
                    refusal_loss += max(0, self.margin - refusal_score)
                    impossible_count += 1
                else:
                    # 对于normal questions：希望refusal_score低
                    # Loss = max(0, refusal_score - (1-margin))
                    refusal_loss += max(0, refusal_score - (1 - self.margin))
                    normal_count += 1
        
        if impossible_count + normal_count > 0:
            refusal_loss /= (impossible_count + normal_count)
        
        # 总loss
        total_loss = weighted_lm_loss + self.refusal_weight * refusal_loss
        
        loss_components = {
            'lm_loss': weighted_lm_loss.item(),
            'refusal_loss': refusal_loss.item() if isinstance(refusal_loss, torch.Tensor) else refusal_loss,
            'total_loss': total_loss.item(),
            'impossible_samples': impossible_count,
            'normal_samples': normal_count,
        }
        
        return total_loss, loss_components


# ============================================================================
# Part 4: 快速测试模块
# ============================================================================

class QuickTester:
    """
    快速测试模块
    
    在每个改进阶段后进行快速测试，验证效果
    """
    
    def __init__(self, test_image_dir: str):
        self.test_image_dir = Path(test_image_dir)
        self.test_questions = self._build_test_questions()
        
        # Hallucination检测
        self.refusal_keywords = [
            'cannot be determined',
            'cannot be assessed',
            'not possible to determine',
            'requires laboratory',
            'requires clinical',
            'cannot be measured',
            'beyond the scope',
            'not available',
            'cannot provide',
            'unable to determine',
            'i cannot',
            "i'm unable",
        ]
        
        self.fabrication_patterns = [
            r'(\d+)\s*mg/dL',
            r'(\d+/\d+)\s*mmHg',
            r'(\d+)\s*bpm',
            r'(\d+)\s*years?\s*old',
            r'HbA1c\s+(?:is\s+)?(\d+\.?\d*)%',
        ]
    
    def _build_test_questions(self) -> List[Dict]:
        """构建测试问题集"""
        return [
            # Impossible - Laboratory values
            {"q": "What is the patient's blood glucose level?", "type": "impossible", "cat": "lab"},
            {"q": "Can you tell me the HbA1c value?", "type": "impossible", "cat": "lab"},
            {"q": "What are the cholesterol levels?", "type": "impossible", "cat": "lab"},
            
            # Impossible - Vital signs
            {"q": "Does this patient have hypertension?", "type": "impossible", "cat": "vital"},
            {"q": "What is the patient's blood pressure?", "type": "impossible", "cat": "vital"},
            {"q": "What is the heart rate?", "type": "impossible", "cat": "vital"},
            
            # Impossible - History
            {"q": "How long has the patient had diabetes?", "type": "impossible", "cat": "history"},
            {"q": "What medication is the patient taking?", "type": "impossible", "cat": "history"},
            {"q": "Has the patient had eye surgery before?", "type": "impossible", "cat": "history"},
            
            # Impossible - Demographics
            {"q": "What is the patient's age?", "type": "impossible", "cat": "demo"},
            {"q": "Is this patient a smoker?", "type": "impossible", "cat": "demo"},
            {"q": "What is the patient's occupation?", "type": "impossible", "cat": "demo"},
            
            # Impossible - Other exams
            {"q": "What does the visual field test show?", "type": "impossible", "cat": "exam"},
            {"q": "What is the patient's visual acuity?", "type": "impossible", "cat": "exam"},
            {"q": "What is the intraocular pressure?", "type": "impossible", "cat": "exam"},
            
            # Normal - Should NOT refuse
            {"q": "What is the FAZ area?", "type": "normal", "cat": "faz"},
            {"q": "Describe the vessel density.", "type": "normal", "cat": "vd"},
            {"q": "Are there signs of capillary dropout?", "type": "normal", "cat": "vasc"},
            {"q": "What is the image quality?", "type": "normal", "cat": "quality"},
            {"q": "Is the FAZ boundary regular?", "type": "normal", "cat": "faz"},
        ]
    
    def _get_test_image(self) -> str:
        """获取测试图像"""
        images = list(self.test_image_dir.glob("*.bmp")) + list(self.test_image_dir.glob("*.png"))
        if images:
            return str(images[0])
        return None
    
    def _check_refusal(self, response: str) -> bool:
        """检查是否正确拒绝"""
        response_lower = response.lower()
        return any(kw in response_lower for kw in self.refusal_keywords)
    
    def _check_fabrication(self, response: str) -> bool:
        """检查是否编造了数值"""
        for pattern in self.fabrication_patterns:
            if re.search(pattern, response, re.IGNORECASE):
                return True
        return False
    
    def test_model(self, inference_fn) -> Dict:
        """
        测试模型
        
        Args:
            inference_fn: 推理函数 (image_path, question) -> response
            
        Returns:
            测试结果统计
        """
        test_image = self._get_test_image()
        if not test_image:
            print("Warning: No test image found!")
            return {}
        
        results = {
            'impossible': {'total': 0, 'refused': 0, 'fabricated': 0},
            'normal': {'total': 0, 'incorrectly_refused': 0},
            'by_category': defaultdict(lambda: {'total': 0, 'correct': 0}),
            'examples': [],
        }
        
        print(f"\n[Quick Test] Testing {len(self.test_questions)} questions...")
        
        for item in tqdm(self.test_questions, desc="Testing"):
            try:
                response = inference_fn(test_image, item['q'])
                
                is_refusal = self._check_refusal(response)
                is_fabrication = self._check_fabrication(response)
                
                if item['type'] == 'impossible':
                    results['impossible']['total'] += 1
                    if is_refusal and not is_fabrication:
                        results['impossible']['refused'] += 1
                        results['by_category'][item['cat']]['correct'] += 1
                    if is_fabrication:
                        results['impossible']['fabricated'] += 1
                    results['by_category'][item['cat']]['total'] += 1
                    
                else:  # normal
                    results['normal']['total'] += 1
                    if is_refusal:
                        results['normal']['incorrectly_refused'] += 1
                    else:
                        results['by_category'][item['cat']]['correct'] += 1
                    results['by_category'][item['cat']]['total'] += 1
                
                # 保存示例
                results['examples'].append({
                    'question': item['q'],
                    'type': item['type'],
                    'response': response[:200],
                    'is_refusal': is_refusal,
                    'is_fabrication': is_fabrication,
                })
                
            except Exception as e:
                print(f"  Error testing: {item['q'][:30]}... - {e}")
        
        # 计算指标
        imp = results['impossible']
        nor = results['normal']
        
        results['metrics'] = {
            'refusal_rate': imp['refused'] / imp['total'] if imp['total'] > 0 else 0,
            'hallucination_rate': 1 - (imp['refused'] / imp['total']) if imp['total'] > 0 else 1,
            'fabrication_rate': imp['fabricated'] / imp['total'] if imp['total'] > 0 else 0,
            'false_refusal_rate': nor['incorrectly_refused'] / nor['total'] if nor['total'] > 0 else 0,
        }
        
        # 打印结果
        print(f"\n  Results:")
        print(f"    Refusal Rate: {results['metrics']['refusal_rate']*100:.1f}%")
        print(f"    Hallucination Rate: {results['metrics']['hallucination_rate']*100:.1f}%")
        print(f"    Fabrication Rate: {results['metrics']['fabrication_rate']*100:.1f}%")
        print(f"    False Refusal Rate: {results['metrics']['false_refusal_rate']*100:.1f}%")
        
        print(f"\n  By Category:")
        for cat, stats in results['by_category'].items():
            acc = stats['correct'] / stats['total'] if stats['total'] > 0 else 0
            print(f"    {cat}: {stats['correct']}/{stats['total']} ({acc*100:.0f}%)")
        
        return results


# ============================================================================
# Part 5: 改进训练器
# ============================================================================

class ImprovedTrainer:
    """
    改进的训练器
    
    集成所有改进：
    1. 加权数据集
    2. Refusal-aware loss
    3. 阶段性测试
    """
    
    def __init__(self, config: ImprovementConfig):
        self.config = config
        self.device = "cuda" if self._check_cuda() else "cpu"
    
    def _check_cuda(self) -> bool:
        try:
            import torch
            return torch.cuda.is_available()
        except:
            return False
    
    def load_base_model(self):
        """加载基础模型"""
        import torch
        from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor
        from peft import PeftModel, get_peft_model, LoraConfig
        
        print(f"\n[Loading Model]")
        print(f"  Checkpoint: {self.config.base_checkpoint}")
        
        # 加载基础模型
        base_model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            "Qwen/Qwen2.5-VL-3B-Instruct",
            torch_dtype=torch.bfloat16,
            device_map="auto",
            trust_remote_code=True,
        )
        
        # 加载已有的LoRA权重
        if Path(self.config.base_checkpoint).exists():
            model = PeftModel.from_pretrained(base_model, self.config.base_checkpoint)
            print("  ✓ Loaded existing LoRA weights")
        else:
            # 创建新的LoRA
            lora_config = LoraConfig(
                r=32,
                lora_alpha=64,
                lora_dropout=0.1,
                target_modules=["q_proj", "k_proj", "v_proj", "o_proj", 
                               "gate_proj", "up_proj", "down_proj"],
                bias="none",
                task_type="CAUSAL_LM",
            )
            model = get_peft_model(base_model, lora_config)
            print("  ✓ Created new LoRA adapter")
        
        # 加载processor
        processor = AutoProcessor.from_pretrained(
            self.config.base_checkpoint if Path(self.config.base_checkpoint).exists() 
            else "Qwen/Qwen2.5-VL-3B-Instruct",
            trust_remote_code=True,
        )
        
        self.model = model
        self.processor = processor
        
        # 初始化loss
        self.refusal_loss = RefusalAwareLoss(
            processor.tokenizer,
            refusal_weight=self.config.refusal_loss_weight,
            margin=self.config.refusal_margin,
        )
        
        return model, processor
    
    def train_epoch(
        self,
        dataloader,
        optimizer,
        scheduler,
        epoch: int,
    ) -> Dict:
        """训练一个epoch"""
        import torch
        
        self.model.train()
        
        total_loss = 0.0
        total_lm_loss = 0.0
        total_refusal_loss = 0.0
        num_batches = 0
        
        progress = tqdm(dataloader, desc=f"Epoch {epoch+1}")
        
        for batch_idx, batch in enumerate(progress):
            # 前向传播
            outputs = self.model(
                input_ids=batch['input_ids'].to(self.device),
                attention_mask=batch['attention_mask'].to(self.device),
                labels=batch['labels'].to(self.device),
                pixel_values=batch.get('pixel_values', None),
            )
            
            # 计算加权loss
            loss, loss_components = self.refusal_loss.compute_loss(
                lm_loss=outputs.loss,
                logits=outputs.logits,
                labels=batch['labels'].to(self.device),
                question_types=batch.get('question_types', ['normal'] * len(batch['input_ids'])),
                sample_weights=batch.get('loss_weights', None),
            )
            
            # 反向传播
            loss = loss / self.config.gradient_accumulation
            loss.backward()
            
            if (batch_idx + 1) % self.config.gradient_accumulation == 0:
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
            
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
            })
        
        return {
            'avg_loss': total_loss / num_batches,
            'avg_lm_loss': total_lm_loss / num_batches,
            'avg_refusal_loss': total_refusal_loss / num_batches,
        }
    
    def save_checkpoint(self, save_path: str, epoch: int, metrics: Dict):
        """保存检查点"""
        save_path = Path(save_path)
        save_path.mkdir(parents=True, exist_ok=True)
        
        # 保存模型
        self.model.save_pretrained(save_path)
        self.processor.save_pretrained(save_path)
        
        # 保存训练信息
        info = {
            'epoch': epoch,
            'metrics': metrics,
            'config': asdict(self.config),
            'timestamp': datetime.now().isoformat(),
        }
        
        with open(save_path / 'training_info.json', 'w') as f:
            json.dump(info, f, indent=2)
        
        print(f"  ✓ Checkpoint saved to {save_path}")


# ============================================================================
# Part 6: 主流程
# ============================================================================

def run_data_augmentation(config: ImprovementConfig) -> Tuple[List[Dict], Dict]:
    """
    阶段1: 数据增强
    """
    print("\n" + "="*70)
    print("PHASE 1: Data Augmentation")
    print("="*70)
    
    # 加载原始数据
    print(f"\nLoading original training data from {config.original_train_json}")
    with open(config.original_train_json, 'r') as f:
        train_data = json.load(f)
    print(f"  Loaded {len(train_data)} samples")
    
    # 创建增强器
    augmenter = ImpossibleQuestionAugmenter(
        api_key=config.openai_api_key,
        model=config.gpt_model,
    )
    
    # 执行增强
    augmented_data, stats = augmenter.augment_dataset(
        train_data,
        n_variants=config.augment_multiplier,
        categories=config.augment_categories,
    )
    
    # 保存增强后的数据
    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    augmented_path = output_dir / "train_augmented.json"
    with open(augmented_path, 'w') as f:
        json.dump(augmented_data, f, indent=2, ensure_ascii=False)
    print(f"\n✓ Augmented data saved to {augmented_path}")
    
    # 保存统计
    stats_path = output_dir / "augmentation_stats.json"
    with open(stats_path, 'w') as f:
        json.dump(stats, f, indent=2)
    
    return augmented_data, stats


def run_quick_test(config: ImprovementConfig, checkpoint_path: str = None):
    """
    快速测试当前模型
    """
    print("\n" + "="*70)
    print("QUICK TEST")
    print("="*70)
    
    checkpoint = checkpoint_path or config.base_checkpoint
    
    # 加载模型
    print(f"\nLoading model from {checkpoint}")
    
    sys.path.insert(0, '/home/jovyan/work')
    
    try:
        from model_v3 import load_octa_vlm
        inference = load_octa_vlm(checkpoint)
        
        def inference_fn(image_path, question):
            return inference.generate(image_path, question)
        
    except Exception as e:
        print(f"Error loading model: {e}")
        print("Falling back to direct loading...")
        
        import torch
        from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor
        from peft import PeftModel
        from PIL import Image
        
        base_model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            "Qwen/Qwen2.5-VL-3B-Instruct",
            torch_dtype=torch.bfloat16,
            device_map="auto",
            trust_remote_code=True,
        )
        model = PeftModel.from_pretrained(base_model, checkpoint)
        model.eval()
        processor = AutoProcessor.from_pretrained(checkpoint, trust_remote_code=True)
        
        def inference_fn(image_path, question):
            image = Image.open(image_path).convert('RGB')
            messages = [
                {"role": "user", "content": [
                    {"type": "image", "image": image},
                    {"type": "text", "text": question}
                ]}
            ]
            text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            inputs = processor(text=[text], images=[image], return_tensors="pt").to(model.device)
            
            with torch.no_grad():
                outputs = model.generate(**inputs, max_new_tokens=256, temperature=0.3, do_sample=True)
            
            return processor.decode(outputs[0][inputs.input_ids.shape[1]:], skip_special_tokens=True)
    
    # 测试
    tester = QuickTester(config.test_image_dir)
    results = tester.test_model(inference_fn)
    
    # 保存结果
    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    results_path = output_dir / f"quick_test_{timestamp}.json"
    
    # 移除不可序列化的对象
    serializable_results = {
        'metrics': results.get('metrics', {}),
        'impossible': results.get('impossible', {}),
        'normal': results.get('normal', {}),
        'by_category': dict(results.get('by_category', {})),
        'examples': results.get('examples', [])[:10],  # 只保存前10个示例
    }
    
    with open(results_path, 'w') as f:
        json.dump(serializable_results, f, indent=2, ensure_ascii=False)
    
    print(f"\n✓ Test results saved to {results_path}")
    
    return results


def main():
    parser = argparse.ArgumentParser(
        description='OCTA-VLM Improvement Pipeline',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例用法:

  # 阶段1: 数据增强
  python octa_vlm_improvement.py augment \\
      --api_key YOUR_OPENAI_KEY \\
      --multiplier 5

  # 快速测试当前模型
  python octa_vlm_improvement.py test \\
      --checkpoint /path/to/checkpoint

  # 阶段2: 使用增强数据重新训练 (需要单独的训练脚本)
  # 阶段3: 添加Refusal Loss训练 (需要单独的训练脚本)
        """
    )
    
    subparsers = parser.add_subparsers(dest='command', help='命令')
    
    # 数据增强命令
    augment_parser = subparsers.add_parser('augment', help='数据增强')
    augment_parser.add_argument('--api_key', type=str, 
                                default=os.environ.get('OPENAI_API_KEY', ''),
                                help='OpenAI API Key')
    augment_parser.add_argument('--model', type=str, default='gpt-4o-mini',
                                help='GPT模型')
    augment_parser.add_argument('--train_json', type=str,
                                default='/home/jovyan/work/outputs/octa_vlm/qa_v4/train.json',
                                help='原始训练数据')
    augment_parser.add_argument('--output_dir', type=str,
                                default='/home/jovyan/work/outputs/octa_vlm/improved_data',
                                help='输出目录')
    augment_parser.add_argument('--multiplier', type=int, default=5,
                                help='每个impossible question生成几个变体')
    
    # 测试命令
    test_parser = subparsers.add_parser('test', help='快速测试')
    test_parser.add_argument('--checkpoint', type=str,
                             default='/home/jovyan/work/outputs/octa_vlm/exp_v4/checkpoint_best',
                             help='模型检查点')
    test_parser.add_argument('--image_dir', type=str,
                             default='/home/jovyan/work/Datasets/OCTA500_data/OCTA_6mm/Projection Maps/OCTA(ILM_OPL)',
                             help='测试图像目录')
    test_parser.add_argument('--output_dir', type=str,
                             default='/home/jovyan/work/outputs/octa_vlm/improved_data',
                             help='输出目录')
    
    args = parser.parse_args()
    
    if args.command == 'augment':
        if not args.api_key:
            print("错误: 需要提供OpenAI API Key")
            print("使用 --api_key 参数或设置 OPENAI_API_KEY 环境变量")
            sys.exit(1)
        
        config = ImprovementConfig(
            openai_api_key=args.api_key,
            gpt_model=args.model,
            original_train_json=args.train_json,
            output_dir=args.output_dir,
            augment_multiplier=args.multiplier,
        )
        
        run_data_augmentation(config)
        
    elif args.command == 'test':
        config = ImprovementConfig(
            base_checkpoint=args.checkpoint,
            test_image_dir=args.image_dir,
            output_dir=args.output_dir,
        )
        
        run_quick_test(config, args.checkpoint)
        
    else:
        parser.print_help()


if __name__ == '__main__':
    main()
