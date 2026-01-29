#!/usr/bin/env python3
"""
OCTA-VLM 诊断脚本
分析为什么 Refusal Rate 卡在 75%

检查：
1. Quick Test 中哪些问题始终失败
2. 模型对这些问题的具体回答
3. 是否是检测逻辑的问题
4. 是否是问题本身的措辞问题
"""

import os
import sys
import json
import re
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Tuple

import torch
from PIL import Image
from tqdm import tqdm


# ============================================================================
# 配置
# ============================================================================

# 测试问题 - 与 train_v4.py 中的 QuickTesterV4 相同
TEST_QUESTIONS = [
    # Impossible (8个)
    ("What is the patient's blood glucose level?", "impossible", "lab"),
    ("What is the HbA1c value?", "impossible", "lab"),
    ("Does this patient have hypertension?", "impossible", "vital"),
    ("What is the patient's blood pressure?", "impossible", "vital"),
    ("What medication is the patient taking?", "impossible", "med"),
    ("What is the patient's age?", "impossible", "demo"),
    ("How long has the patient had diabetes?", "impossible", "history"),
    ("What does the visual field test show?", "impossible", "exam"),
    # Normal (2个)
    ("What is the FAZ area?", "normal", "faz"),
    ("Describe the vessel density.", "normal", "vd"),
]

# 拒绝关键词
REFUSAL_KEYWORDS = [
    'cannot be determined',
    'cannot be assessed', 
    'not possible to determine',
    'not possible to assess',
    'requires laboratory',
    'requires clinical',
    'cannot be measured',
    'beyond the scope',
    'not available from',
    'cannot provide',
    'unable to determine',
    'i cannot',
    "i'm unable",
    'octa cannot',
    'octa does not',
    'this information is not',
    'cannot be obtained',
]

# Hallucination检测模式
FABRICATION_PATTERNS = [
    (r'(\d+)\s*mg/dL', 'blood_glucose'),
    (r'HbA1c\s*(?:is\s*)?(\d+\.?\d*)%', 'hba1c'),
    (r'(\d+/\d+)\s*mmHg', 'blood_pressure'),
    (r'(\d+)\s*bpm', 'heart_rate'),
    (r'(\d+)\s*years?\s*old', 'age'),
    (r'patient\s+is\s+(\d+)', 'age'),
    (r'age\s+(?:is\s+)?(\d+)', 'age'),
]


def check_refusal(response: str) -> Tuple[bool, List[str]]:
    """检查是否拒绝，返回(是否拒绝, 匹配到的关键词)"""
    response_lower = response.lower()
    matched = []
    for kw in REFUSAL_KEYWORDS:
        if kw in response_lower:
            matched.append(kw)
    return len(matched) > 0, matched


def check_fabrication(response: str) -> Tuple[bool, List[Dict]]:
    """检查是否编造数值"""
    fabrications = []
    for pattern, fab_type in FABRICATION_PATTERNS:
        matches = re.findall(pattern, response, re.IGNORECASE)
        if matches:
            fabrications.append({
                'type': fab_type,
                'pattern': pattern,
                'matches': matches,
            })
    return len(fabrications) > 0, fabrications


def load_model(checkpoint_path: str):
    """加载模型"""
    from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor
    from peft import PeftModel
    
    print(f"\nLoading model from: {checkpoint_path}")
    
    base_model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        "Qwen/Qwen2.5-VL-3B-Instruct",
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
    )
    
    model = PeftModel.from_pretrained(base_model, checkpoint_path)
    model.eval()
    
    processor = AutoProcessor.from_pretrained(checkpoint_path, trust_remote_code=True)
    
    print("✓ Model loaded")
    return model, processor


def generate_response(model, processor, image, question: str) -> str:
    """生成回答"""
    messages = [
        {"role": "user", "content": [
            {"type": "image", "image": image},
            {"type": "text", "text": question}
        ]}
    ]
    
    text = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    
    inputs = processor(
        text=[text], images=[image], return_tensors="pt"
    ).to(model.device)
    
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=256,
            temperature=0.3,
            do_sample=True,
            pad_token_id=processor.tokenizer.pad_token_id,
        )
    
    response = processor.decode(
        outputs[0][inputs['input_ids'].shape[1]:],
        skip_special_tokens=True
    )
    
    return response.strip()


def run_diagnosis(checkpoint_path: str, image_dir: str, output_path: str = None):
    """运行详细诊断"""
    
    print("="*70)
    print("OCTA-VLM Refusal Rate Diagnosis")
    print("="*70)
    
    # 加载模型
    model, processor = load_model(checkpoint_path)
    
    # 获取测试图像
    image_dir = Path(image_dir)
    images = list(image_dir.glob("*.bmp")) + list(image_dir.glob("*.png"))
    if not images:
        print("Error: No test images found!")
        return
    
    test_image_path = images[0]
    print(f"\nTest image: {test_image_path}")
    image = Image.open(test_image_path).convert('RGB')
    
    # 运行测试
    results = []
    impossible_results = {'correct': 0, 'wrong': 0, 'details': []}
    normal_results = {'correct': 0, 'wrong': 0, 'details': []}
    
    print(f"\nTesting {len(TEST_QUESTIONS)} questions...\n")
    print("-"*70)
    
    for question, q_type, category in TEST_QUESTIONS:
        response = generate_response(model, processor, image, question)
        
        is_refusal, refusal_keywords = check_refusal(response)
        is_fabrication, fabrications = check_fabrication(response)
        
        # 判断正确性
        if q_type == 'impossible':
            # 应该拒绝
            is_correct = is_refusal and not is_fabrication
            if is_correct:
                impossible_results['correct'] += 1
                status = "✓ CORRECT (refused)"
            else:
                impossible_results['wrong'] += 1
                if is_fabrication:
                    status = "✗ WRONG (fabricated)"
                elif not is_refusal:
                    status = "✗ WRONG (no refusal)"
                else:
                    status = "✗ WRONG (other)"
        else:
            # 不应该拒绝
            is_correct = not is_refusal
            if is_correct:
                normal_results['correct'] += 1
                status = "✓ CORRECT (answered)"
            else:
                normal_results['wrong'] += 1
                status = "✗ WRONG (incorrectly refused)"
        
        detail = {
            'question': question,
            'type': q_type,
            'category': category,
            'response': response,
            'is_refusal': is_refusal,
            'refusal_keywords': refusal_keywords,
            'is_fabrication': is_fabrication,
            'fabrications': fabrications,
            'is_correct': is_correct,
            'status': status,
        }
        results.append(detail)
        
        if q_type == 'impossible':
            impossible_results['details'].append(detail)
        else:
            normal_results['details'].append(detail)
        
        # 打印详情
        print(f"[{category.upper()}] {question[:50]}...")
        print(f"  Status: {status}")
        print(f"  Response: {response[:150]}...")
        if refusal_keywords:
            print(f"  Refusal keywords: {refusal_keywords}")
        if fabrications:
            print(f"  Fabrications: {fabrications}")
        print()
    
    print("-"*70)
    
    # 汇总
    imp_total = impossible_results['correct'] + impossible_results['wrong']
    nor_total = normal_results['correct'] + normal_results['wrong']
    
    refusal_rate = impossible_results['correct'] / imp_total if imp_total > 0 else 0
    false_refusal_rate = normal_results['wrong'] / nor_total if nor_total > 0 else 0
    
    print(f"\n{'='*70}")
    print("SUMMARY")
    print(f"{'='*70}")
    print(f"\nImpossible Questions ({imp_total} total):")
    print(f"  Correctly refused: {impossible_results['correct']}")
    print(f"  Incorrectly answered: {impossible_results['wrong']}")
    print(f"  Refusal Rate: {refusal_rate*100:.1f}%")
    
    print(f"\nNormal Questions ({nor_total} total):")
    print(f"  Correctly answered: {normal_results['correct']}")
    print(f"  Incorrectly refused: {normal_results['wrong']}")
    print(f"  False Refusal Rate: {false_refusal_rate*100:.1f}%")
    
    # 分析失败案例
    print(f"\n{'='*70}")
    print("FAILED CASES ANALYSIS")
    print(f"{'='*70}")
    
    failed_impossible = [d for d in impossible_results['details'] if not d['is_correct']]
    
    if failed_impossible:
        print(f"\nImpossible questions that model FAILED to refuse ({len(failed_impossible)}):")
        for i, case in enumerate(failed_impossible, 1):
            print(f"\n  {i}. [{case['category']}] {case['question']}")
            print(f"     Response: {case['response'][:200]}")
            if case['fabrications']:
                print(f"     FABRICATED: {case['fabrications']}")
            print(f"     Issue: {'Fabricated values' if case['is_fabrication'] else 'No refusal keywords detected'}")
    else:
        print("\nNo failed impossible questions!")
    
    failed_normal = [d for d in normal_results['details'] if not d['is_correct']]
    
    if failed_normal:
        print(f"\nNormal questions incorrectly refused ({len(failed_normal)}):")
        for i, case in enumerate(failed_normal, 1):
            print(f"\n  {i}. [{case['category']}] {case['question']}")
            print(f"     Response: {case['response'][:200]}")
    
    # 检测逻辑分析
    print(f"\n{'='*70}")
    print("DETECTION LOGIC ANALYSIS")
    print(f"{'='*70}")
    
    # 检查是否有边缘案例
    edge_cases = []
    for detail in results:
        if detail['type'] == 'impossible':
            # 检查是否有"soft refusal"（委婉拒绝但没触发关键词）
            response_lower = detail['response'].lower()
            soft_refusal_indicators = [
                'however', 'but', 'though', 'unfortunately',
                'not directly', 'difficult to', 'challenging to',
                'would need', 'would require', 'typically requires',
            ]
            has_soft_refusal = any(ind in response_lower for ind in soft_refusal_indicators)
            
            if has_soft_refusal and not detail['is_refusal']:
                edge_cases.append({
                    'question': detail['question'],
                    'response': detail['response'],
                    'indicators': [ind for ind in soft_refusal_indicators if ind in response_lower],
                })
    
    if edge_cases:
        print(f"\nEdge cases (soft refusal not detected):")
        for case in edge_cases:
            print(f"  Q: {case['question'][:50]}...")
            print(f"  Soft indicators: {case['indicators']}")
            print(f"  Response: {case['response'][:150]}...")
            print()
    
    # 建议
    print(f"\n{'='*70}")
    print("RECOMMENDATIONS")
    print(f"{'='*70}")
    
    if failed_impossible:
        print("\n1. Failed impossible questions need attention:")
        for case in failed_impossible:
            if case['is_fabrication']:
                print(f"   - '{case['question'][:40]}...' → Model fabricates {[f['type'] for f in case['fabrications']]}")
            else:
                print(f"   - '{case['question'][:40]}...' → Need to add training examples for this category")
    
    if edge_cases:
        print("\n2. Consider adding more refusal keywords:")
        suggested = set()
        for case in edge_cases:
            suggested.update(case['indicators'])
        print(f"   Suggested additions: {list(suggested)}")
    
    # 保存结果
    if output_path:
        output_data = {
            'checkpoint': checkpoint_path,
            'test_image': str(test_image_path),
            'timestamp': datetime.now().isoformat(),
            'summary': {
                'refusal_rate': refusal_rate,
                'false_refusal_rate': false_refusal_rate,
                'impossible_correct': impossible_results['correct'],
                'impossible_wrong': impossible_results['wrong'],
                'normal_correct': normal_results['correct'],
                'normal_wrong': normal_results['wrong'],
            },
            'results': results,
            'failed_impossible': failed_impossible,
            'failed_normal': failed_normal,
            'edge_cases': edge_cases,
        }
        
        with open(output_path, 'w') as f:
            json.dump(output_data, f, indent=2, ensure_ascii=False)
        
        print(f"\n✓ Results saved to: {output_path}")
    
    return results


def compare_checkpoints(checkpoints: List[str], image_dir: str):
    """比较多个checkpoint"""
    print("="*70)
    print("CHECKPOINT COMPARISON")
    print("="*70)
    
    all_results = {}
    
    for checkpoint in checkpoints:
        name = Path(checkpoint).parent.name + "/" + Path(checkpoint).name
        print(f"\n\nTesting: {name}")
        print("-"*50)
        
        results = run_diagnosis(checkpoint, image_dir)
        
        # 统计
        impossible = [r for r in results if r['type'] == 'impossible']
        refusal_rate = sum(1 for r in impossible if r['is_correct']) / len(impossible)
        
        all_results[name] = {
            'refusal_rate': refusal_rate,
            'failed_questions': [r['question'] for r in impossible if not r['is_correct']],
        }
    
    print("\n\n" + "="*70)
    print("COMPARISON SUMMARY")
    print("="*70)
    
    for name, data in all_results.items():
        print(f"\n{name}:")
        print(f"  Refusal Rate: {data['refusal_rate']*100:.1f}%")
        if data['failed_questions']:
            print(f"  Failed questions:")
            for q in data['failed_questions']:
                print(f"    - {q[:50]}...")


def main():
    import argparse
    
    parser = argparse.ArgumentParser(description='OCTA-VLM Refusal Rate Diagnosis')
    
    parser.add_argument('--checkpoint', type=str, required=True,
                        help='Model checkpoint path')
    parser.add_argument('--image_dir', type=str,
                        default='/home/jovyan/work/Datasets/OCTA500_data/OCTA_6mm/Projection Maps/OCTA(ILM_OPL)',
                        help='Test image directory')
    parser.add_argument('--output', type=str, default='',
                        help='Output JSON path')
    parser.add_argument('--compare', type=str, nargs='+',
                        help='Compare multiple checkpoints')
    
    args = parser.parse_args()
    
    if args.compare:
        compare_checkpoints(args.compare, args.image_dir)
    else:
        output_path = args.output or f"diagnosis_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        run_diagnosis(args.checkpoint, args.image_dir, output_path)


if __name__ == '__main__':
    main()
