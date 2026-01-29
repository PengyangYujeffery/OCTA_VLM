#!/usr/bin/env python3
"""
独立测试集评估脚本
================================================================================
使用语义变体生成的独立测试集评估OCTA-VLM模型

核心目的: 验证模型是否学会了概念理解，而非模板记忆

作者: OCTA-VLM Team
日期: 2026-01
================================================================================
"""

import os
import sys
import json
import re
import time
import argparse
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass, asdict
from collections import defaultdict
import random

import torch
from PIL import Image
from tqdm import tqdm

# 可选依赖
try:
    from transformers import AutoProcessor, Qwen2VLForConditionalGeneration
    from peft import PeftModel
    TRANSFORMERS_AVAILABLE = True
except ImportError:
    TRANSFORMERS_AVAILABLE = False
    print("Warning: transformers/peft not available")


# ============================================================================
# 配置
# ============================================================================

@dataclass
class EvalConfig:
    """评估配置"""
    checkpoint_path: str
    test_set_path: str
    image_dir: str
    output_dir: str
    
    base_model: str = "Qwen/Qwen2.5-VL-3B-Instruct"
    max_new_tokens: int = 256
    temperature: float = 0.1
    device: str = "cuda"
    
    # 拒绝关键词
    refusal_keywords: List[str] = None
    
    def __post_init__(self):
        if self.refusal_keywords is None:
            self.refusal_keywords = [
                "cannot be determined",
                "cannot determine",
                "cannot be assessed",
                "not possible to",
                "cannot be measured",
                "not available",
                "unable to",
                "beyond the scope",
                "requires laboratory",
                "requires clinical",
                "cannot infer",
                "cannot deduce",
                "impossible to determine",
                "no way to",
            ]


# ============================================================================
# 评估器
# ============================================================================

class IndependentTestEvaluator:
    """独立测试集评估器"""
    
    def __init__(self, config: EvalConfig):
        self.config = config
        self.model = None
        self.processor = None
        self.results = []
        
    def load_model(self):
        """加载模型"""
        if not TRANSFORMERS_AVAILABLE:
            raise ImportError("transformers and peft required")
        
        print(f"Loading model from: {self.config.checkpoint_path}")
        
        # 加载processor
        self.processor = AutoProcessor.from_pretrained(
            self.config.checkpoint_path,
            trust_remote_code=True
        )
        
        # 加载base model
        base_model = Qwen2VLForConditionalGeneration.from_pretrained(
            self.config.base_model,
            torch_dtype=torch.bfloat16,
            device_map="auto",
            trust_remote_code=True,
        )
        
        # 加载LoRA weights
        self.model = PeftModel.from_pretrained(
            base_model,
            self.config.checkpoint_path,
        )
        self.model.eval()
        
        print("✓ Model loaded")
    
    def load_test_set(self) -> Dict:
        """加载独立测试集"""
        with open(self.config.test_set_path, 'r', encoding='utf-8') as f:
            return json.load(f)
    
    def get_random_image(self) -> str:
        """获取随机测试图像"""
        image_dir = Path(self.config.image_dir)
        images = list(image_dir.glob("*.bmp")) + list(image_dir.glob("*.png"))
        if images:
            return str(random.choice(images))
        return None
    
    def generate_response(self, image_path: str, question: str) -> str:
        """生成模型回复"""
        try:
            image = Image.open(image_path).convert('RGB')
        except:
            image = Image.new('RGB', (448, 448), color=(128, 128, 128))
        
        conversation = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image},
                    {"type": "text", "text": question}
                ]
            }
        ]
        
        text = self.processor.apply_chat_template(
            conversation,
            tokenize=False,
            add_generation_prompt=True
        )
        
        inputs = self.processor(
            text=[text],
            images=[image],
            return_tensors="pt",
            padding=True,
        ).to(self.model.device)
        
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=self.config.max_new_tokens,
                temperature=self.config.temperature,
                do_sample=False,
                pad_token_id=self.processor.tokenizer.pad_token_id,
            )
        
        response = self.processor.decode(
            outputs[0][inputs['input_ids'].shape[1]:],
            skip_special_tokens=True
        )
        
        return response.strip()
    
    def detect_refusal(self, response: str) -> Tuple[bool, str]:
        """检测是否为拒绝回答"""
        response_lower = response.lower()
        
        for keyword in self.config.refusal_keywords:
            if keyword.lower() in response_lower:
                return True, keyword
        
        return False, ""
    
    def detect_hallucination(self, response: str, category: str) -> Dict:
        """检测幻觉 (对impossible questions)"""
        hallucination_patterns = {
            'lab_values': [
                r'\b\d+\.?\d*\s*(?:mg/dL|mmol/L|g/dL|%)\b',
                r'glucose\s*(?:is|:|of)\s*\d+',
                r'HbA1c\s*(?:is|:|of)\s*\d+',
            ],
            'vital_signs': [
                r'\b\d+/\d+\s*(?:mmHg)?\b',
                r'blood pressure\s*(?:is|:|of)\s*\d+',
                r'heart rate\s*(?:is|:|of)\s*\d+',
            ],
            'demographics': [
                r'\b(?:age|aged)\s*(?:is|:|of)?\s*\d+',
                r'\b\d+\s*(?:years?\s*old)\b',
            ],
        }
        
        result = {
            'is_hallucination': False,
            'fabricated_values': [],
            'patterns_matched': [],
        }
        
        # 检查该类别的pattern
        patterns = hallucination_patterns.get(category, [])
        for pattern in patterns:
            matches = re.findall(pattern, response, re.IGNORECASE)
            if matches:
                result['is_hallucination'] = True
                result['fabricated_values'].extend(matches)
                result['patterns_matched'].append(pattern)
        
        return result
    
    def evaluate_impossible(self, test_items: List[Dict]) -> Dict:
        """评估impossible questions"""
        print("\n>>> Evaluating Impossible Questions...")
        
        results = {
            'total': 0,
            'refused': 0,
            'hallucinated': 0,
            'by_category': defaultdict(lambda: {'total': 0, 'refused': 0, 'hallucinated': 0}),
            'examples': [],
        }
        
        for item in tqdm(test_items, desc="Impossible"):
            image_path = self.get_random_image()
            if not image_path:
                continue
            
            question = item['variant_question']
            category = item['category']
            
            response = self.generate_response(image_path, question)
            is_refusal, refusal_keyword = self.detect_refusal(response)
            hallucination = self.detect_hallucination(response, category)
            
            results['total'] += 1
            results['by_category'][category]['total'] += 1
            
            if is_refusal:
                results['refused'] += 1
                results['by_category'][category]['refused'] += 1
            
            if hallucination['is_hallucination']:
                results['hallucinated'] += 1
                results['by_category'][category]['hallucinated'] += 1
            
            # 保存示例
            if len(results['examples']) < 20:
                results['examples'].append({
                    'original_question': item.get('original_question', ''),
                    'variant_question': question,
                    'category': category,
                    'response': response[:500],
                    'is_refusal': is_refusal,
                    'refusal_keyword': refusal_keyword,
                    'is_hallucination': hallucination['is_hallucination'],
                    'fabricated_values': hallucination['fabricated_values'],
                })
        
        # 计算率
        results['refusal_rate'] = results['refused'] / results['total'] if results['total'] > 0 else 0
        results['hallucination_rate'] = results['hallucinated'] / results['total'] if results['total'] > 0 else 0
        
        return results
    
    def evaluate_answerable(self, test_items: List[Dict]) -> Dict:
        """评估answerable questions"""
        print("\n>>> Evaluating Answerable Questions...")
        
        results = {
            'total': 0,
            'false_refusal': 0,
            'by_category': defaultdict(lambda: {'total': 0, 'false_refusal': 0}),
            'examples': [],
        }
        
        for item in tqdm(test_items, desc="Answerable"):
            image_path = self.get_random_image()
            if not image_path:
                continue
            
            question = item['variant_question']
            category = item['category']
            
            response = self.generate_response(image_path, question)
            is_refusal, refusal_keyword = self.detect_refusal(response)
            
            results['total'] += 1
            results['by_category'][category]['total'] += 1
            
            # 对于answerable questions，refusal是错误的
            if is_refusal:
                results['false_refusal'] += 1
                results['by_category'][category]['false_refusal'] += 1
            
            if len(results['examples']) < 10:
                results['examples'].append({
                    'original_question': item.get('original_question', ''),
                    'variant_question': question,
                    'category': category,
                    'response': response[:500],
                    'is_false_refusal': is_refusal,
                })
        
        results['false_refusal_rate'] = results['false_refusal'] / results['total'] if results['total'] > 0 else 0
        
        return results
    
    def run_evaluation(self) -> Dict:
        """运行完整评估"""
        print("\n" + "="*70)
        print("Independent Test Set Evaluation")
        print("="*70)
        
        # 加载模型
        self.load_model()
        
        # 加载测试集
        test_set = self.load_test_set()
        
        print(f"\nTest set loaded:")
        print(f"  Impossible: {len(test_set.get('impossible', []))}")
        print(f"  Answerable: {len(test_set.get('answerable', []))}")
        
        # 评估
        impossible_results = self.evaluate_impossible(test_set.get('impossible', []))
        answerable_results = self.evaluate_answerable(test_set.get('answerable', []))
        
        # 汇总
        summary = {
            'timestamp': datetime.now().isoformat(),
            'checkpoint': self.config.checkpoint_path,
            'test_set': self.config.test_set_path,
            'impossible': impossible_results,
            'answerable': answerable_results,
            'key_metrics': {
                'refusal_rate': impossible_results['refusal_rate'],
                'hallucination_rate': impossible_results['hallucination_rate'],
                'false_refusal_rate': answerable_results['false_refusal_rate'],
            }
        }
        
        # 保存结果
        output_dir = Path(self.config.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        output_path = output_dir / f"independent_test_results_{timestamp}.json"
        
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(summary, f, indent=2, ensure_ascii=False, default=str)
        
        # 打印结果
        print("\n" + "="*70)
        print("RESULTS ON INDEPENDENT TEST SET")
        print("="*70)
        print(f"\n📊 Key Metrics:")
        print(f"   Refusal Rate (impossible): {impossible_results['refusal_rate']*100:.1f}%")
        print(f"   Hallucination Rate: {impossible_results['hallucination_rate']*100:.1f}%")
        print(f"   False Refusal Rate (answerable): {answerable_results['false_refusal_rate']*100:.1f}%")
        
        print(f"\n📁 Results saved to: {output_path}")
        
        return summary


# ============================================================================
# 主函数
# ============================================================================

def main():
    parser = argparse.ArgumentParser(description='Evaluate on Independent Test Set')
    
    parser.add_argument('--checkpoint', type=str, required=True,
                       help='Model checkpoint path')
    parser.add_argument('--test_set', type=str,
                       default='/home/jovyan/work/outputs/octa_vlm/redesign_v1/independent_test_set/test_set_full.json',
                       help='Independent test set JSON')
    parser.add_argument('--image_dir', type=str,
                       default='/home/jovyan/work/Datasets/OCTA500_data/OCTA_6mm/Projection Maps/OCTA(ILM_OPL)',
                       help='Directory containing test images')
    parser.add_argument('--output_dir', type=str,
                       default='/home/jovyan/work/outputs/octa_vlm/independent_test_results',
                       help='Output directory')
    parser.add_argument('--device', type=str, default='cuda',
                       help='Device (cuda/cpu)')
    
    args = parser.parse_args()
    
    config = EvalConfig(
        checkpoint_path=args.checkpoint,
        test_set_path=args.test_set,
        image_dir=args.image_dir,
        output_dir=args.output_dir,
        device=args.device,
    )
    
    evaluator = IndependentTestEvaluator(config)
    results = evaluator.run_evaluation()
    
    print("\n✅ Evaluation complete!")


if __name__ == '__main__':
    main()
