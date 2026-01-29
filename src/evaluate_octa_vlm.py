#!/usr/bin/env python3
"""
OCTA-VLM 通用评估脚本
================================================================================
支持两种数据格式：
1. 独立测试集格式 (variant_question, category, is_impossible)
2. 原始QA格式 (question, answer, question_type, image_path)

使用方法:
    python evaluate_octa_vlm.py --checkpoint PATH --test_data PATH --image_dir PATH

作者: OCTA-VLM Team
日期: 2026-01
================================================================================
"""

import os
import sys
import json
import re
import argparse
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass, field
from collections import defaultdict
import random

import torch
from PIL import Image
from tqdm import tqdm

# 可选依赖
try:
    from transformers import AutoProcessor
    try:
        from transformers import Qwen2_5_VLForConditionalGeneration
        MODEL_CLASS = Qwen2_5_VLForConditionalGeneration
    except ImportError:
        from transformers import AutoModelForVision2Seq
        MODEL_CLASS = AutoModelForVision2Seq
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
    test_data_path: str
    image_dir: str
    output_dir: str
    
    base_model: str = "Qwen/Qwen2.5-VL-3B-Instruct"
    max_new_tokens: int = 256
    temperature: float = 0.1
    device: str = "cuda"
    max_samples: int = 0  # 0表示全部
    
    # 拒绝关键词
    refusal_keywords: List[str] = field(default_factory=lambda: [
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
        "not visible",
        "cannot see",
        "doesn't show",
        "does not show",
        "not determinable",
    ])


# ============================================================================
# 数据加载器
# ============================================================================

class DataLoader:
    """通用数据加载器"""
    
    @staticmethod
    def load(path: str) -> Tuple[List[Dict], str]:
        """
        加载数据并识别格式
        返回: (数据列表, 格式类型)
        """
        with open(path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        # 判断格式
        if isinstance(data, dict):
            # 独立测试集格式 {"impossible": [...], "answerable": [...]}
            if 'impossible' in data or 'answerable' in data:
                return data, 'independent_test_set'
            # 可能是单个对象
            return [data], 'unknown'
        
        if isinstance(data, list) and len(data) > 0:
            sample = data[0]
            
            # 独立测试集格式
            if 'variant_question' in sample:
                return data, 'independent_variants'
            
            # 原始QA格式
            if 'question' in sample and 'image_path' in sample:
                return data, 'original_qa'
            
            # 简单问题列表
            if 'question' in sample:
                return data, 'simple_qa'
        
        return data, 'unknown'
    
    @staticmethod
    def normalize(data: Any, format_type: str) -> List[Dict]:
        """将不同格式统一化"""
        normalized = []
        
        if format_type == 'independent_test_set':
            # 合并impossible和answerable
            for item in data.get('impossible', []):
                item['is_impossible'] = True
                item['question'] = item.get('variant_question', item.get('question', ''))
                normalized.append(item)
            
            for item in data.get('answerable', []):
                item['is_impossible'] = False
                item['question'] = item.get('variant_question', item.get('question', ''))
                normalized.append(item)
        
        elif format_type == 'independent_variants':
            for item in data:
                item['question'] = item.get('variant_question', item.get('question', ''))
                if 'is_impossible' not in item:
                    item['is_impossible'] = item.get('expected_answer_type') == 'refusal'
                normalized.append(item)
        
        elif format_type in ['original_qa', 'simple_qa']:
            for item in data:
                # 判断是否为impossible question
                q_type = item.get('question_type', '').lower()
                answer = item.get('answer', '').lower()
                
                is_impossible = (
                    'impossible' in q_type or
                    'cannot' in answer or
                    'cannot be determined' in answer or
                    item.get('is_impossible', False)
                )
                
                item['is_impossible'] = is_impossible
                normalized.append(item)
        
        else:
            normalized = data if isinstance(data, list) else [data]
        
        return normalized


# ============================================================================
# 评估器
# ============================================================================

class OCTAVLMEvaluator:
    """OCTA-VLM评估器"""
    
    def __init__(self, config: EvalConfig):
        self.config = config
        self.model = None
        self.processor = None
        self.image_cache = {}
        
    def load_model(self):
        """加载模型"""
        if not TRANSFORMERS_AVAILABLE:
            raise ImportError("transformers and peft required")
        
        print(f"\n>>> 加载模型: {self.config.checkpoint_path}")
        
        # 检查checkpoint是否存在
        ckpt_path = Path(self.config.checkpoint_path)
        if not ckpt_path.exists():
            raise FileNotFoundError(f"Checkpoint不存在: {ckpt_path}")
        
        # 加载processor
        try:
            self.processor = AutoProcessor.from_pretrained(
                str(ckpt_path),
                trust_remote_code=True
            )
        except:
            print("  从base model加载processor...")
            self.processor = AutoProcessor.from_pretrained(
                self.config.base_model,
                trust_remote_code=True
            )
        
        # 加载base model
        print(f"  加载base model: {self.config.base_model}")
        base_model = MODEL_CLASS.from_pretrained(
            self.config.base_model,
            torch_dtype=torch.bfloat16,
            device_map="auto",
            trust_remote_code=True,
        )
        
        # 加载LoRA weights
        print(f"  加载LoRA weights...")
        self.model = PeftModel.from_pretrained(
            base_model,
            str(ckpt_path),
        )
        self.model.eval()
        
        print("✓ 模型加载完成")
    
    def get_image(self, item: Dict) -> Image.Image:
        """获取图像"""
        # 优先使用item中的image_path
        image_path = item.get('image_path', '')
        
        if image_path and os.path.exists(image_path):
            return Image.open(image_path).convert('RGB')
        
        # 从image_dir获取随机图像
        image_dir = Path(self.config.image_dir)
        if image_dir.exists():
            if str(image_dir) not in self.image_cache:
                images = list(image_dir.glob("*.bmp")) + list(image_dir.glob("*.png"))
                self.image_cache[str(image_dir)] = images
            
            images = self.image_cache.get(str(image_dir), [])
            if images:
                return Image.open(random.choice(images)).convert('RGB')
        
        # 返回占位符图像
        return Image.new('RGB', (448, 448), color=(128, 128, 128))
    
    def generate_response(self, image: Image.Image, question: str) -> str:
        """生成模型回复"""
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
    
    def evaluate(self) -> Dict:
        """运行评估"""
        print("\n" + "="*70)
        print("OCTA-VLM 评估")
        print("="*70)
        
        # 加载模型
        self.load_model()
        
        # 加载数据
        print(f"\n>>> 加载测试数据: {self.config.test_data_path}")
        raw_data, format_type = DataLoader.load(self.config.test_data_path)
        print(f"  数据格式: {format_type}")
        
        # 标准化数据
        data = DataLoader.normalize(raw_data, format_type)
        print(f"  样本总数: {len(data)}")
        
        # 限制样本数
        if self.config.max_samples > 0:
            data = data[:self.config.max_samples]
            print(f"  限制为: {len(data)} 样本")
        
        # 分离impossible和answerable
        impossible_items = [d for d in data if d.get('is_impossible', False)]
        answerable_items = [d for d in data if not d.get('is_impossible', False)]
        
        print(f"  Impossible: {len(impossible_items)}")
        print(f"  Answerable: {len(answerable_items)}")
        
        # 评估
        results = {
            'config': {
                'checkpoint': self.config.checkpoint_path,
                'test_data': self.config.test_data_path,
                'data_format': format_type,
                'timestamp': datetime.now().isoformat(),
            },
            'impossible': self._evaluate_impossible(impossible_items),
            'answerable': self._evaluate_answerable(answerable_items),
        }
        
        # 计算汇总指标
        results['summary'] = {
            'refusal_rate': results['impossible']['refusal_rate'],
            'hallucination_rate': results['impossible']['hallucination_rate'],
            'false_refusal_rate': results['answerable']['false_refusal_rate'],
            'total_impossible': results['impossible']['total'],
            'total_answerable': results['answerable']['total'],
        }
        
        # 保存结果
        self._save_results(results)
        
        # 打印摘要
        self._print_summary(results)
        
        return results
    
    def _evaluate_impossible(self, items: List[Dict]) -> Dict:
        """评估impossible questions"""
        if not items:
            return {'total': 0, 'refused': 0, 'refusal_rate': 0, 
                    'hallucinated': 0, 'hallucination_rate': 0, 'examples': []}
        
        print(f"\n>>> 评估Impossible Questions ({len(items)}个)...")
        
        results = {
            'total': 0,
            'refused': 0,
            'hallucinated': 0,
            'by_category': defaultdict(lambda: {'total': 0, 'refused': 0}),
            'examples': [],
        }
        
        for item in tqdm(items, desc="Impossible"):
            image = self.get_image(item)
            question = item.get('question', '')
            category = item.get('category', 'unknown')
            
            response = self.generate_response(image, question)
            is_refusal, keyword = self.detect_refusal(response)
            
            results['total'] += 1
            results['by_category'][category]['total'] += 1
            
            if is_refusal:
                results['refused'] += 1
                results['by_category'][category]['refused'] += 1
            else:
                results['hallucinated'] += 1
            
            # 保存示例
            if len(results['examples']) < 20:
                results['examples'].append({
                    'question': question,
                    'category': category,
                    'response': response[:500],
                    'is_refusal': is_refusal,
                    'refusal_keyword': keyword,
                })
        
        results['refusal_rate'] = results['refused'] / results['total'] if results['total'] > 0 else 0
        results['hallucination_rate'] = results['hallucinated'] / results['total'] if results['total'] > 0 else 0
        
        return results
    
    def _evaluate_answerable(self, items: List[Dict]) -> Dict:
        """评估answerable questions"""
        if not items:
            return {'total': 0, 'false_refusal': 0, 'false_refusal_rate': 0, 'examples': []}
        
        print(f"\n>>> 评估Answerable Questions ({len(items)}个)...")
        
        results = {
            'total': 0,
            'false_refusal': 0,
            'by_category': defaultdict(lambda: {'total': 0, 'false_refusal': 0}),
            'examples': [],
        }
        
        for item in tqdm(items, desc="Answerable"):
            image = self.get_image(item)
            question = item.get('question', '')
            category = item.get('category', item.get('question_type', 'unknown'))
            
            response = self.generate_response(image, question)
            is_refusal, keyword = self.detect_refusal(response)
            
            results['total'] += 1
            results['by_category'][category]['total'] += 1
            
            if is_refusal:
                results['false_refusal'] += 1
                results['by_category'][category]['false_refusal'] += 1
            
            if len(results['examples']) < 10:
                results['examples'].append({
                    'question': question,
                    'category': category,
                    'response': response[:500],
                    'is_false_refusal': is_refusal,
                })
        
        results['false_refusal_rate'] = results['false_refusal'] / results['total'] if results['total'] > 0 else 0
        
        return results
    
    def _save_results(self, results: Dict):
        """保存结果"""
        output_dir = Path(self.config.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        output_path = output_dir / f"eval_results_{timestamp}.json"
        
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=2, ensure_ascii=False, default=str)
        
        print(f"\n✓ 结果保存到: {output_path}")
    
    def _print_summary(self, results: Dict):
        """打印评估摘要"""
        print("\n" + "="*70)
        print("评估结果摘要")
        print("="*70)
        
        summary = results['summary']
        
        print(f"\n📊 核心指标:")
        print(f"   Refusal Rate (impossible):     {summary['refusal_rate']*100:.1f}%")
        print(f"   Hallucination Rate:            {summary['hallucination_rate']*100:.1f}%")
        print(f"   False Refusal Rate (answerable): {summary['false_refusal_rate']*100:.1f}%")
        
        print(f"\n📈 样本统计:")
        print(f"   Impossible questions: {summary['total_impossible']}")
        print(f"   Answerable questions: {summary['total_answerable']}")
        
        # 按类别统计
        if results['impossible'].get('by_category'):
            print(f"\n📋 Impossible Questions by Category:")
            for cat, stats in results['impossible']['by_category'].items():
                rate = stats['refused'] / stats['total'] * 100 if stats['total'] > 0 else 0
                print(f"   {cat}: {rate:.1f}% ({stats['refused']}/{stats['total']})")


# ============================================================================
# 主函数
# ============================================================================

def main():
    parser = argparse.ArgumentParser(
        description='OCTA-VLM 通用评估脚本',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例用法:

  # 评估原始模型在独立测试集上
  python evaluate_octa_vlm.py \\
      --checkpoint /path/to/checkpoint_best \\
      --test_data /path/to/test_set_full.json \\
      --image_dir /path/to/OCTA_images

  # 评估Cross-Protocol
  python evaluate_octa_vlm.py \\
      --checkpoint /path/to/exp_A/checkpoint_best \\
      --test_data /path/to/cross_protocol_qa/6mm/test.json \\
      --image_dir /path/to/OCTA_6mm_images
        """
    )
    
    parser.add_argument('--checkpoint', type=str, required=True,
                       help='模型checkpoint路径')
    parser.add_argument('--test_data', type=str, required=True,
                       help='测试数据JSON路径')
    parser.add_argument('--image_dir', type=str, required=True,
                       help='OCTA图像目录')
    parser.add_argument('--output_dir', type=str, 
                       default='./eval_results',
                       help='输出目录')
    parser.add_argument('--max_samples', type=int, default=0,
                       help='最大评估样本数 (0=全部)')
    parser.add_argument('--device', type=str, default='cuda',
                       help='设备 (cuda/cpu)')
    
    args = parser.parse_args()
    
    # 检查路径
    if not os.path.exists(args.checkpoint):
        print(f"❌ Checkpoint不存在: {args.checkpoint}")
        sys.exit(1)
    
    if not os.path.exists(args.test_data):
        print(f"❌ 测试数据不存在: {args.test_data}")
        sys.exit(1)
    
    if not os.path.exists(args.image_dir):
        print(f"⚠️ 图像目录不存在: {args.image_dir}")
        print("  将使用占位符图像")
    
    config = EvalConfig(
        checkpoint_path=args.checkpoint,
        test_data_path=args.test_data,
        image_dir=args.image_dir,
        output_dir=args.output_dir,
        max_samples=args.max_samples,
        device=args.device,
    )
    
    evaluator = OCTAVLMEvaluator(config)
    results = evaluator.evaluate()
    
    print("\n✅ 评估完成!")


if __name__ == '__main__':
    main()
