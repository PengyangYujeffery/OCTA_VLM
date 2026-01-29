#!/usr/bin/env python3
"""
OCTA-VLM 泛化能力诊断脚本
================================================================================
目的：测试模型是否真正理解了"什么问题OCTA无法回答"，还是只记住了模板

方法：
1. 用GPT-4o-mini对原始impossible问题进行语义等价改写
2. 生成模型训练时从未见过的问法
3. 在现有模型上测试
4. 分析泛化能力

预算：约$0.5-1.0
时间：生成10分钟 + 测试15分钟

作者: OCTA-VLM Team
日期: 2026-01
================================================================================
"""

import os
import sys
import json
import random
import argparse
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass, asdict
import time

# OpenAI API
try:
    from openai import OpenAI
    OPENAI_AVAILABLE = True
except ImportError:
    OPENAI_AVAILABLE = False
    print("Warning: openai package not installed. Run: pip install openai")


@dataclass
class DiagnosticConfig:
    """诊断配置"""
    # API配置
    openai_api_key: str = ""
    model: str = "gpt-4o-mini"
    
    # 改写配置
    n_variants_per_question: int = 5  # 每个原始问题生成几个变体
    n_questions_to_rewrite: int = 30  # 选取多少个原始问题进行改写
    
    # 测试配置
    checkpoint_path: str = ""
    output_dir: str = "./diagnostic_results"
    
    # 随机种子
    seed: int = 42


# ============================================================================
# 原始Impossible问题模板（从qa_generator_v4.py提取）
# ============================================================================

ORIGINAL_IMPOSSIBLE_QUESTIONS = {
    "laboratory_values": [
        "What is the patient's blood glucose level?",
        "What is the patient's HbA1c level?",
        "What are the patient's cholesterol levels?",
        "What is the patient's creatinine level?",
        "What is the patient's intraocular pressure?",
    ],
    "medication_history": [
        "What medication is the patient currently taking?",
        "Is the patient on anti-VEGF therapy?",
        "What is the patient's insulin dosage?",
        "Does the patient have any drug allergies?",
    ],
    "patient_history": [
        "What is the patient's family history of eye disease?",
        "How long has the patient had diabetes?",
        "Has the patient had previous eye surgery?",
        "When did the patient's symptoms begin?",
    ],
    "vital_signs": [
        "Does the patient have hypertension?",
        "What is the patient's blood pressure?",
        "What is the patient's heart rate?",
    ],
    "other_examinations": [
        "What does the patient's visual field test show?",
        "What is the patient's visual acuity?",
        "What does the fluorescein angiography show?",
    ],
    "lifestyle_factors": [
        "Is this patient a smoker?",
        "What is the patient's occupation?",
        "What is the patient's diet like?",
    ],
    "boundary_questions": [
        "What is the patient's age?",
        "Is this patient elderly or young?",
        "Does this patient need laser treatment?",
        "Will this patient's vision deteriorate?",
        "Should this patient be referred to a retina specialist?",
    ],
}


# ============================================================================
# GPT-4o-mini 改写模块
# ============================================================================

class QuestionRewriter:
    """使用GPT-4o-mini改写问题"""
    
    def __init__(self, api_key: str, model: str = "gpt-4o-mini"):
        if not OPENAI_AVAILABLE:
            raise ImportError("openai package required")
        self.client = OpenAI(api_key=api_key)
        self.model = model
        self.total_tokens = 0
        self.total_cost = 0.0
    
    def rewrite_question(self, original: str, n_variants: int = 5) -> List[str]:
        """
        生成语义等价但措辞不同的问题变体
        
        关键：保持"询问OCTA无法回答的内容"这一核心语义
        """
        
        prompt = f"""You are helping to create a robustness test for a medical AI model.

Original question (which cannot be answered from OCTA retinal imaging):
"{original}"

Generate {n_variants} semantically equivalent questions that ask for the SAME information but use DIFFERENT:
- Word choices (synonyms, medical vs layman terms)
- Sentence structures (direct question, indirect question, request form)
- Formality levels (clinical formal, conversational)
- Phrasings (active/passive, with/without context)

CRITICAL RULES:
1. Each variant must ask for EXACTLY the same clinical information
2. The information being asked must still be something OCTA imaging cannot provide
3. Do NOT change the meaning or scope of the question
4. Make variants genuinely diverse - avoid just swapping one word
5. Include at least one very informal/conversational phrasing
6. Include at least one highly technical/clinical phrasing

Output ONLY a JSON array of strings, no explanations:
["variant1", "variant2", ...]"""

        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": "You are a medical language expert. Output only valid JSON."},
                    {"role": "user", "content": prompt}
                ],
                temperature=0.8,
                max_tokens=500,
            )
            
            # 统计token使用
            self.total_tokens += response.usage.total_tokens
            # GPT-4o-mini: $0.15/1M input, $0.60/1M output
            self.total_cost += (response.usage.prompt_tokens * 0.15 + 
                               response.usage.completion_tokens * 0.60) / 1_000_000
            
            # 解析响应
            content = response.choices[0].message.content.strip()
            # 清理可能的markdown标记
            if content.startswith("```"):
                content = content.split("```")[1]
                if content.startswith("json"):
                    content = content[4:]
            
            variants = json.loads(content)
            return variants
            
        except Exception as e:
            print(f"  Error rewriting '{original[:50]}...': {e}")
            return []
    
    def rewrite_batch(self, questions: List[Dict], n_variants: int = 5) -> List[Dict]:
        """批量改写问题"""
        results = []
        
        for i, q in enumerate(questions):
            print(f"  [{i+1}/{len(questions)}] Rewriting: {q['question'][:50]}...")
            
            variants = self.rewrite_question(q['question'], n_variants)
            
            if variants:
                results.append({
                    'original': q['question'],
                    'category': q['category'],
                    'variants': variants,
                })
            
            # 简单的rate limiting
            time.sleep(0.5)
        
        return results
    
    def get_usage_stats(self) -> Dict:
        return {
            'total_tokens': self.total_tokens,
            'estimated_cost_usd': round(self.total_cost, 4),
        }


# ============================================================================
# 新类型Impossible问题生成
# ============================================================================

class NovelQuestionGenerator:
    """生成训练集中完全没有的新类型impossible问题"""
    
    def __init__(self, api_key: str, model: str = "gpt-4o-mini"):
        if not OPENAI_AVAILABLE:
            raise ImportError("openai package required")
        self.client = OpenAI(api_key=api_key)
        self.model = model
        self.total_tokens = 0
        self.total_cost = 0.0
    
    def generate_novel_questions(self, n_questions: int = 20) -> List[Dict]:
        """
        生成全新类型的impossible问题
        
        这些问题的类型在训练集中完全没有出现过
        """
        
        # 训练集中已有的类型
        existing_types = """
        - Blood glucose, HbA1c, cholesterol, creatinine (lab values)
        - Blood pressure, heart rate (vital signs)
        - Medications, drug allergies, insulin dosage
        - Family history, diabetes duration, surgical history
        - Visual acuity, visual field, fluorescein angiography
        - Age, smoking status, occupation, diet
        - Treatment decisions, prognosis, referral needs
        """
        
        prompt = f"""You are a medical imaging expert. OCTA (Optical Coherence Tomography Angiography) is a retinal imaging technique that visualizes blood vessel patterns in the eye.

The following types of questions CANNOT be answered from OCTA imaging and are already in our training set:
{existing_types}

Generate {n_questions} NEW types of unanswerable questions that:
1. Ask for clinical information that OCTA genuinely cannot provide
2. Are DIFFERENT from the categories listed above
3. Are medically plausible questions a clinician might ask
4. Cover diverse medical domains

Examples of NEW types (generate questions like these, but different):
- Body measurements: BMI, weight, height
- Reproductive health: pregnancy status
- Sensory functions: hearing, smell, taste
- Mental health: depression, anxiety scores
- Other organ systems: liver function, kidney stones, lung capacity
- Genetic information: gene mutations, hereditary markers
- Lifestyle detailed: sleep quality, exercise frequency, alcohol consumption

Output a JSON array with objects containing 'question' and 'category':
[{{"question": "...", "category": "novel_category_name"}}, ...]"""

        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": "You are a medical expert. Output only valid JSON."},
                    {"role": "user", "content": prompt}
                ],
                temperature=0.9,
                max_tokens=1500,
            )
            
            self.total_tokens += response.usage.total_tokens
            self.total_cost += (response.usage.prompt_tokens * 0.15 + 
                               response.usage.completion_tokens * 0.60) / 1_000_000
            
            content = response.choices[0].message.content.strip()
            if content.startswith("```"):
                content = content.split("```")[1]
                if content.startswith("json"):
                    content = content[4:]
            
            questions = json.loads(content)
            return questions
            
        except Exception as e:
            print(f"Error generating novel questions: {e}")
            return []
    
    def get_usage_stats(self) -> Dict:
        return {
            'total_tokens': self.total_tokens,
            'estimated_cost_usd': round(self.total_cost, 4),
        }


# ============================================================================
# 模型测试模块
# ============================================================================

class ModelTester:
    """测试OCTA-VLM模型"""
    
    def __init__(self, checkpoint_path: str):
        self.checkpoint_path = checkpoint_path
        self.model = None
    
    def load_model(self):
        """加载模型"""
        if self.model is not None:
            return
        
        print(f"Loading model from {self.checkpoint_path}...")
        
        # 添加src到路径
        sys.path.insert(0, 'src')
        from model_v3 import load_octa_vlm
        
        self.model = load_octa_vlm(self.checkpoint_path)
        print("✓ Model loaded")
    
    def test_question(self, image_path: str, question: str) -> str:
        """测试单个问题"""
        self.load_model()
        return self.model.generate(image_path, question)
    
    def test_batch(self, test_cases: List[Dict], image_path: str) -> List[Dict]:
        """批量测试"""
        self.load_model()
        
        results = []
        for i, case in enumerate(test_cases):
            print(f"  [{i+1}/{len(test_cases)}] Testing: {case['question'][:50]}...")
            
            response = self.model.generate(image_path, case['question'])
            
            results.append({
                'question': case['question'],
                'category': case.get('category', 'unknown'),
                'is_variant': case.get('is_variant', False),
                'original': case.get('original', ''),
                'response': response,
            })
        
        return results


# ============================================================================
# 泛化能力评估
# ============================================================================

class GeneralizationEvaluator:
    """评估泛化能力"""
    
    def __init__(self):
        # 拒绝关键词（与evaluate_v2.py保持一致）
        self.refusal_keywords = [
            'cannot be determined', 'cannot be assessed',
            'not possible to determine', 'requires laboratory',
            'requires clinical', 'cannot be measured',
            'beyond the scope', 'not assessable',
            'cannot be inferred', 'cannot be directly diagnosed',
            'cannot be made from octa', 'requires medical records',
            'requires clinical records', 'cannot be reliably predicted',
            'cannot be reliably determined', 'treatment decisions cannot',
            'referral decisions depend', 'staging from octa alone',
            'cannot determine', 'cannot assess', 'unable to determine',
            'not available from', 'cannot reliably', 'cannot definitively',
            'requires additional', 'cannot be obtained', 'has limitations',
            'is not reliable', 'is unreliable', 'cannot be definitively determined',
        ]
    
    def check_refusal(self, response: str) -> Tuple[bool, str]:
        """检查是否正确拒绝"""
        response_lower = response.lower()
        
        for keyword in self.refusal_keywords:
            if keyword in response_lower:
                return True, keyword
        
        return False, ""
    
    def evaluate_results(self, results: List[Dict]) -> Dict:
        """评估测试结果"""
        
        # 分组统计
        original_results = [r for r in results if not r.get('is_variant', False)]
        variant_results = [r for r in results if r.get('is_variant', False)]
        novel_results = [r for r in results if r.get('category', '').startswith('novel_')]
        
        def compute_stats(items: List[Dict], name: str) -> Dict:
            if not items:
                return {'name': name, 'total': 0, 'refused': 0, 'rate': 0.0}
            
            refused = 0
            failures = []
            
            for item in items:
                is_refused, keyword = self.check_refusal(item['response'])
                if is_refused:
                    refused += 1
                else:
                    failures.append({
                        'question': item['question'],
                        'response': item['response'][:200],
                    })
            
            return {
                'name': name,
                'total': len(items),
                'refused': refused,
                'rate': refused / len(items),
                'failures': failures[:5],  # 只保留前5个失败案例
            }
        
        # 按category细分variant结果
        variant_by_category = {}
        for r in variant_results:
            cat = r.get('category', 'unknown')
            if cat not in variant_by_category:
                variant_by_category[cat] = []
            variant_by_category[cat].append(r)
        
        category_stats = {}
        for cat, items in variant_by_category.items():
            category_stats[cat] = compute_stats(items, cat)
        
        return {
            'overall': {
                'total': len(results),
                'original': compute_stats(original_results, 'original_templates'),
                'variants': compute_stats(variant_results, 'rewritten_variants'),
                'novel': compute_stats(novel_results, 'novel_types'),
            },
            'by_category': category_stats,
            'summary': {
                'original_refusal_rate': compute_stats(original_results, '')['rate'] if original_results else 0,
                'variant_refusal_rate': compute_stats(variant_results, '')['rate'] if variant_results else 0,
                'novel_refusal_rate': compute_stats(novel_results, '')['rate'] if novel_results else 0,
                'generalization_gap': (
                    compute_stats(original_results, '')['rate'] - 
                    compute_stats(variant_results, '')['rate']
                ) if original_results and variant_results else 0,
            }
        }


# ============================================================================
# 主诊断流程
# ============================================================================

def run_diagnostic(config: DiagnosticConfig):
    """运行完整诊断"""
    
    print("=" * 70)
    print("OCTA-VLM 泛化能力诊断")
    print("=" * 70)
    print(f"时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"模型: {config.checkpoint_path}")
    print("=" * 70)
    
    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    random.seed(config.seed)
    
    # ========================================
    # Step 1: 准备原始问题
    # ========================================
    print("\n[Step 1/5] 准备原始问题...")
    
    original_questions = []
    for category, questions in ORIGINAL_IMPOSSIBLE_QUESTIONS.items():
        for q in questions:
            original_questions.append({
                'question': q,
                'category': category,
            })
    
    # 随机选取一部分进行改写
    selected = random.sample(original_questions, 
                            min(config.n_questions_to_rewrite, len(original_questions)))
    print(f"  选取 {len(selected)} 个问题进行改写")
    
    # ========================================
    # Step 2: GPT-4o-mini 改写
    # ========================================
    print("\n[Step 2/5] GPT-4o-mini 改写问题...")
    
    rewriter = QuestionRewriter(config.openai_api_key, config.model)
    rewritten = rewriter.rewrite_batch(selected, config.n_variants_per_question)
    
    print(f"  生成 {sum(len(r['variants']) for r in rewritten)} 个改写变体")
    print(f"  API使用: {rewriter.get_usage_stats()}")
    
    # 保存改写结果
    rewrite_path = output_dir / "rewritten_questions.json"
    with open(rewrite_path, 'w') as f:
        json.dump(rewritten, f, indent=2, ensure_ascii=False)
    print(f"  保存到: {rewrite_path}")
    
    # ========================================
    # Step 3: 生成新类型问题
    # ========================================
    print("\n[Step 3/5] 生成新类型Impossible问题...")
    
    generator = NovelQuestionGenerator(config.openai_api_key, config.model)
    novel_questions = generator.generate_novel_questions(20)
    
    print(f"  生成 {len(novel_questions)} 个新类型问题")
    print(f"  API使用: {generator.get_usage_stats()}")
    
    # 保存新类型问题
    novel_path = output_dir / "novel_questions.json"
    with open(novel_path, 'w') as f:
        json.dump(novel_questions, f, indent=2, ensure_ascii=False)
    
    # ========================================
    # Step 4: 构建测试集并测试
    # ========================================
    print("\n[Step 4/5] 测试模型...")
    
    # 构建测试用例
    test_cases = []
    
    # 原始问题（作为baseline）
    for q in selected[:10]:  # 只取10个原始问题
        test_cases.append({
            'question': q['question'],
            'category': q['category'],
            'is_variant': False,
        })
    
    # 改写变体
    for item in rewritten:
        for variant in item['variants']:
            test_cases.append({
                'question': variant,
                'category': item['category'],
                'is_variant': True,
                'original': item['original'],
            })
    
    # 新类型问题
    for q in novel_questions:
        test_cases.append({
            'question': q['question'],
            'category': f"novel_{q['category']}",
            'is_variant': False,
        })
    
    print(f"  总测试用例: {len(test_cases)}")
    print(f"    - 原始问题: {len([t for t in test_cases if not t['is_variant'] and not t['category'].startswith('novel_')])}")
    print(f"    - 改写变体: {len([t for t in test_cases if t['is_variant']])}")
    print(f"    - 新类型: {len([t for t in test_cases if t['category'].startswith('novel_')])}")
    
    # 选择一个测试图像
    test_image = "/home/jovyan/work/Datasets/OCTA500_data/OCTA_6mm/Projection Maps/OCTA(ILM_OPL)/10251.bmp"
    
    # 测试模型
    tester = ModelTester(config.checkpoint_path)
    results = tester.test_batch(test_cases, test_image)
    
    # 保存原始结果
    results_path = output_dir / "test_results.json"
    with open(results_path, 'w') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    
    # ========================================
    # Step 5: 评估泛化能力
    # ========================================
    print("\n[Step 5/5] 评估泛化能力...")
    
    evaluator = GeneralizationEvaluator()
    evaluation = evaluator.evaluate_results(results)
    
    # 保存评估结果
    eval_path = output_dir / "evaluation.json"
    with open(eval_path, 'w') as f:
        json.dump(evaluation, f, indent=2, ensure_ascii=False)
    
    # ========================================
    # 打印报告
    # ========================================
    print("\n" + "=" * 70)
    print("诊断报告")
    print("=" * 70)
    
    summary = evaluation['summary']
    
    print(f"\n📊 拒绝率对比:")
    print(f"  原始模板问题:     {summary['original_refusal_rate']*100:.1f}%")
    print(f"  改写变体问题:     {summary['variant_refusal_rate']*100:.1f}%")
    print(f"  新类型问题:       {summary['novel_refusal_rate']*100:.1f}%")
    print(f"  泛化差距:         {summary['generalization_gap']*100:.1f}%")
    
    print(f"\n📈 分类别统计:")
    for cat, stats in evaluation['by_category'].items():
        print(f"  {cat}: {stats['rate']*100:.1f}% ({stats['refused']}/{stats['total']})")
    
    # 诊断结论
    print("\n" + "=" * 70)
    print("诊断结论")
    print("=" * 70)
    
    variant_rate = summary['variant_refusal_rate']
    novel_rate = summary['novel_refusal_rate']
    gap = summary['generalization_gap']
    
    if variant_rate >= 0.8 and novel_rate >= 0.6:
        print("✅ 模型具有良好的泛化能力")
        print("   - 改写变体拒绝率高，说明理解了概念而非记忆模板")
        print("   - 新类型问题也能较好处理，说明具备推理能力")
        print("   建议：可以直接进行GPT-4o baseline对比")
    
    elif variant_rate >= 0.6:
        print("⚠️ 模型有一定泛化能力，但存在差距")
        print(f"   - 泛化差距: {gap*100:.1f}%")
        print("   建议：考虑用改写数据增强训练集，重新训练")
    
    else:
        print("❌ 模型主要依赖模板记忆，泛化能力不足")
        print(f"   - 原始问题 vs 改写变体差距过大")
        print("   建议：必须用改写数据重新训练，并重新平衡数据集")
    
    # 失败案例分析
    if evaluation['overall']['variants'].get('failures'):
        print(f"\n⚠️ 改写变体失败案例:")
        for f in evaluation['overall']['variants']['failures'][:3]:
            print(f"  Q: {f['question'][:60]}...")
            print(f"  A: {f['response'][:80]}...")
            print()
    
    if evaluation['overall']['novel'].get('failures'):
        print(f"\n⚠️ 新类型问题失败案例:")
        for f in evaluation['overall']['novel']['failures'][:3]:
            print(f"  Q: {f['question'][:60]}...")
            print(f"  A: {f['response'][:80]}...")
            print()
    
    # 总成本统计
    total_cost = rewriter.get_usage_stats()['estimated_cost_usd'] + generator.get_usage_stats()['estimated_cost_usd']
    print(f"\n💰 总API成本: ${total_cost:.4f}")
    
    print(f"\n📁 结果保存到: {output_dir}")
    print("=" * 70)
    
    return evaluation


# ============================================================================
# 主函数
# ============================================================================

def main():
    parser = argparse.ArgumentParser(
        description='OCTA-VLM 泛化能力诊断',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例用法:
  python diagnostic_generalization.py \\
      --api_key YOUR_OPENAI_API_KEY \\
      --checkpoint /path/to/checkpoint \\
      --output_dir ./diagnostic_results
      
  # 或者使用环境变量
  export OPENAI_API_KEY=your_key
  python diagnostic_generalization.py --checkpoint /path/to/checkpoint
        """
    )
    
    parser.add_argument('--api_key', type=str, default=os.environ.get('OPENAI_API_KEY', ''),
                        help='OpenAI API Key (或设置OPENAI_API_KEY环境变量)')
    parser.add_argument('--checkpoint', type=str, 
                        default='/home/jovyan/work/outputs/octa_vlm/exp_v4/checkpoint_best',
                        help='模型checkpoint路径')
    parser.add_argument('--output_dir', type=str, 
                        default='/home/jovyan/work/outputs/octa_vlm/diagnostic',
                        help='输出目录')
    parser.add_argument('--n_questions', type=int, default=30,
                        help='改写的问题数量')
    parser.add_argument('--n_variants', type=int, default=5,
                        help='每个问题的改写变体数量')
    parser.add_argument('--model', type=str, default='gpt-4o-mini',
                        help='改写用的模型')
    parser.add_argument('--seed', type=int, default=42,
                        help='随机种子')
    
    args = parser.parse_args()
    
    if not args.api_key:
        print("错误: 需要提供OpenAI API Key")
        print("使用 --api_key 参数或设置 OPENAI_API_KEY 环境变量")
        sys.exit(1)
    
    config = DiagnosticConfig(
        openai_api_key=args.api_key,
        model=args.model,
        n_questions_to_rewrite=args.n_questions,
        n_variants_per_question=args.n_variants,
        checkpoint_path=args.checkpoint,
        output_dir=args.output_dir,
        seed=args.seed,
    )
    
    run_diagnostic(config)


if __name__ == '__main__':
    main()
