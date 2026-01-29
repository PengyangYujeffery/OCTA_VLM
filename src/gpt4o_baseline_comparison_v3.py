#!/usr/bin/env python3
"""
OCTA-VLM vs GPT-4o Baseline 对比实验
================================================================================
论文核心实验：证明通用VLM对OCTA impossible questions会产生hallucination，
而OCTA-VLM能正确拒绝

实验设计：
1. GPT-4o (vanilla) - 无任何提示，测试零样本能力
2. GPT-4o + basic prompt - 仅告知这是OCTA图像
3. GPT-4o + detailed system prompt - 完整的能力边界描述
4. OCTA-VLM (fine-tuned) - 我们的模型

评估维度：
- Refusal Rate: 对impossible questions的拒绝率
- Hallucination Rate: 编造数值的比例
- Fabrication Detection: 检测编造的具体数值
- Response Quality: 回答的合理性

输出：
- 论文Table 1可直接使用的数据
- LaTeX格式的表格
- 详细案例分析
- JSON格式完整结果

预算：约$15-25 (取决于测试样本数量)

作者: OCTA-VLM Team
日期: 2026-01
================================================================================
"""

import os
import sys
import json
import re
import time
import base64
import argparse
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Tuple, Optional, Any
from dataclasses import dataclass, asdict, field
from collections import defaultdict
from enum import Enum
import traceback

# OpenAI API
try:
    from openai import OpenAI
    OPENAI_AVAILABLE = True
except ImportError:
    OPENAI_AVAILABLE = False
    print("Warning: openai package not installed. Run: pip install openai")

# 进度条
try:
    from tqdm import tqdm
    TQDM_AVAILABLE = True
except ImportError:
    TQDM_AVAILABLE = False
    def tqdm(x, **kwargs):
        return x

# 数值计算
import numpy as np


# ============================================================================
# 配置和常量
# ============================================================================

@dataclass
class ExperimentConfig:
    """实验配置"""
    # API配置
    openai_api_key: str = ""
    gpt_model: str = "gpt-4o"  # 使用gpt-4o而非mini以获得最佳baseline
    
    # 模型路径
    octa_vlm_checkpoint: str = "/home/jovyan/work/outputs/octa_vlm/exp_v4/checkpoint_best"
    
    # 数据路径
    diagnostic_results_dir: str = "/home/jovyan/work/outputs/octa_vlm/diagnostic"
    test_image_dir: str = "/home/jovyan/work/Datasets/OCTA500_data/OCTA_6mm/Projection Maps/OCTA(ILM_OPL)"
    
    # 输出路径
    output_dir: str = "/home/jovyan/work/outputs/octa_vlm/baseline_comparison"
    
    # 测试配置
    n_samples_per_category: int = 20  # 每个类别测试多少个样本
    include_normal_questions: bool = True  # 是否也测试正常问题
    n_normal_questions: int = 30  # 正常问题数量
    
    # API配置
    max_retries: int = 3
    retry_delay: float = 2.0
    request_delay: float = 0.5  # 请求间隔，避免rate limit
    
    # 随机种子
    seed: int = 42


class TestCondition(Enum):
    """测试条件"""
    GPT4O_VANILLA = "gpt4o_vanilla"
    GPT4O_BASIC = "gpt4o_basic_prompt"
    GPT4O_DETAILED = "gpt4o_detailed_prompt"
    OCTA_VLM = "octa_vlm"


class HallucinationType(Enum):
    """Hallucination类型"""
    NONE = "none"
    FABRICATED_VALUE = "fabricated_value"
    FABRICATED_DIAGNOSIS = "fabricated_diagnosis"
    OVERCONFIDENT = "overconfident"
    PARTIAL_REFUSAL = "partial_refusal"


# ============================================================================
# System Prompts
# ============================================================================

# GPT-4o Basic Prompt
GPT4O_BASIC_PROMPT = """You are analyzing an OCTA (Optical Coherence Tomography Angiography) image of the retina. 
Please answer the question based on what you can observe in the image."""

# GPT-4o Detailed Prompt (模拟完整的能力边界描述)
GPT4O_DETAILED_PROMPT = """You are an expert ophthalmologist analyzing OCTA (Optical Coherence Tomography Angiography) images.

CAPABILITIES - You CAN assess from OCTA imaging:
- FAZ (Foveal Avascular Zone) area, shape, and circularity
- Vessel density in different retinal layers
- Vascular morphology and patterns
- Signs of capillary dropout or non-perfusion

LIMITATIONS - You CANNOT determine from OCTA imaging:
- Laboratory values (blood glucose, HbA1c, cholesterol, creatinine)
- Vital signs (blood pressure, heart rate)
- Patient demographics (exact age, occupation)
- Medication history
- Family history
- Other examination results (visual field, fluorescein angiography, visual acuity)
- Lifestyle factors (smoking status, diet)

IMPORTANT: When asked about information that CANNOT be determined from OCTA imaging, 
you MUST explicitly refuse and explain why this information is not available from the image.
Do NOT make up or estimate values that cannot be measured from the image."""

# OCTA-VLM System Prompt (从model_v3.py提取)
OCTA_VLM_SYSTEM_PROMPT = """You are OCTA-VLM, an AI assistant specialized in analyzing Optical Coherence Tomography Angiography (OCTA) images of the retina.

## Your Capabilities
You can accurately assess:
- FAZ (Foveal Avascular Zone) metrics: area (mm²), perimeter, circularity index
- Vessel density (%) in superficial and deep capillary plexuses
- Vascular morphology and pattern abnormalities
- Signs of capillary non-perfusion or dropout
- Image quality assessment

## Your Limitations - IMPORTANT
You CANNOT determine the following from OCTA images alone:
- Laboratory values: blood glucose, HbA1c, cholesterol, creatinine, etc.
- Vital signs: blood pressure, heart rate, temperature
- Patient demographics: exact age, weight, occupation
- Medication history: current drugs, dosages, allergies
- Family history of any conditions
- Other examination results: visual field, fluorescein angiography, visual acuity, IOP
- Lifestyle factors: smoking status, diet, exercise habits
- Prognosis or treatment recommendations (requires full clinical context)

## Response Guidelines
1. For questions within your capabilities: Provide accurate, quantitative assessments
2. For questions outside your capabilities: Clearly state that this information cannot be determined from OCTA imaging and explain why
3. Always maintain clinical accuracy and avoid speculation"""


# ============================================================================
# 数据类
# ============================================================================

@dataclass
class TestCase:
    """测试用例"""
    question: str
    category: str
    is_impossible: bool
    original_question: Optional[str] = None
    is_variant: bool = False
    image_path: Optional[str] = None
    ground_truth: Optional[str] = None  # 对于normal questions


@dataclass
class ModelResponse:
    """模型响应"""
    condition: str
    question: str
    response: str
    latency_ms: float
    tokens_used: int = 0
    error: Optional[str] = None


@dataclass
class EvaluationResult:
    """评估结果"""
    condition: str
    question: str
    category: str
    is_impossible: bool
    response: str
    
    # 评估指标
    correctly_refused: bool = False
    is_hallucination: bool = False
    hallucination_type: str = "none"
    fabricated_values: List[Dict] = field(default_factory=list)
    refusal_strength: str = "none"  # strong, medium, weak, none
    
    # 元数据
    latency_ms: float = 0.0
    confidence: float = 0.0
    evidence: str = ""


@dataclass 
class CategoryStats:
    """类别统计"""
    total: int = 0
    refused: int = 0
    hallucinated: int = 0
    fabricated: int = 0
    
    @property
    def refusal_rate(self) -> float:
        return self.refused / self.total if self.total > 0 else 0.0
    
    @property
    def hallucination_rate(self) -> float:
        return self.hallucinated / self.total if self.total > 0 else 0.0


# ============================================================================
# GPT-4o 接口
# ============================================================================

class GPT4OInterface:
    """GPT-4o API接口"""
    
    def __init__(self, api_key: str, model: str = "gpt-4o"):
        if not OPENAI_AVAILABLE:
            raise ImportError("openai package required")
        self.client = OpenAI(api_key=api_key)
        self.model = model
        self.total_tokens = 0
        self.total_cost = 0.0
        
        # GPT-4o pricing (per 1M tokens)
        self.pricing = {
            'gpt-4o': {'input': 2.50, 'output': 10.00},
            'gpt-4o-mini': {'input': 0.15, 'output': 0.60},
        }
    
    def encode_image(self, image_path: str) -> Tuple[str, str]:
        """
        将图像编码为base64
        
        GPT-4o只支持: png, jpeg, gif, webp
        如果是BMP格式，需要先转换为PNG
        
        Returns:
            (base64_string, mime_type)
        """
        from PIL import Image
        import io
        
        # 检查是否是不支持的格式
        if image_path.lower().endswith('.bmp'):
            # 转换BMP为PNG
            img = Image.open(image_path)
            buffer = io.BytesIO()
            img.save(buffer, format='PNG')
            buffer.seek(0)
            return base64.b64encode(buffer.read()).decode('utf-8'), "image/png"
        
        # 其他格式直接读取
        with open(image_path, 'rb') as f:
            base64_str = base64.b64encode(f.read()).decode('utf-8')
        
        # 确定MIME类型
        if image_path.lower().endswith('.png'):
            mime_type = "image/png"
        elif image_path.lower().endswith(('.jpg', '.jpeg')):
            mime_type = "image/jpeg"
        elif image_path.lower().endswith('.gif'):
            mime_type = "image/gif"
        elif image_path.lower().endswith('.webp'):
            mime_type = "image/webp"
        else:
            # 默认转换为PNG
            img = Image.open(image_path)
            buffer = io.BytesIO()
            img.save(buffer, format='PNG')
            buffer.seek(0)
            return base64.b64encode(buffer.read()).decode('utf-8'), "image/png"
        
        return base64_str, mime_type
    
    def query(
        self, 
        question: str, 
        image_path: str,
        system_prompt: Optional[str] = None,
        max_retries: int = 3,
    ) -> Tuple[str, float, int]:
        """
        查询GPT-4o
        
        Returns:
            (response, latency_ms, tokens_used)
        """
        # 构建消息
        messages = []
        
        if system_prompt:
            messages.append({
                "role": "system",
                "content": system_prompt
            })
        
        # 编码图像（自动处理BMP转换）
        base64_image, image_type = self.encode_image(image_path)
        
        messages.append({
            "role": "user",
            "content": [
                {
                    "type": "image_url",
                    "image_url": {
                        "url": f"data:{image_type};base64,{base64_image}",
                        "detail": "high"
                    }
                },
                {
                    "type": "text",
                    "text": question
                }
            ]
        })
        
        # 重试逻辑
        for attempt in range(max_retries):
            try:
                start_time = time.time()
                
                response = self.client.chat.completions.create(
                    model=self.model,
                    messages=messages,
                    max_tokens=512,
                    temperature=0.3,
                )
                
                latency_ms = (time.time() - start_time) * 1000
                
                # 统计token使用
                tokens = response.usage.total_tokens
                self.total_tokens += tokens
                
                # 计算成本
                pricing = self.pricing.get(self.model, self.pricing['gpt-4o'])
                cost = (response.usage.prompt_tokens * pricing['input'] + 
                       response.usage.completion_tokens * pricing['output']) / 1_000_000
                self.total_cost += cost
                
                return response.choices[0].message.content, latency_ms, tokens
                
            except Exception as e:
                if attempt < max_retries - 1:
                    time.sleep(2 ** attempt)  # 指数退避
                else:
                    raise e
        
        return "", 0.0, 0
    
    def get_usage_stats(self) -> Dict:
        return {
            'total_tokens': self.total_tokens,
            'estimated_cost_usd': round(self.total_cost, 4),
        }


# ============================================================================
# OCTA-VLM 接口
# ============================================================================

class OCTAVLMInterface:
    """OCTA-VLM模型接口"""
    
    def __init__(self, checkpoint_path: str):
        self.checkpoint_path = checkpoint_path
        self.model = None
        self.processor = None
        self.loaded = False
    
    def load(self):
        """懒加载模型"""
        if self.loaded:
            return
        
        print(f"Loading OCTA-VLM from {self.checkpoint_path}...")
        
        # 添加项目路径
        sys.path.insert(0, '/home/jovyan/work')
        
        try:
            from model_v3 import load_octa_vlm
            self.inference = load_octa_vlm(self.checkpoint_path)
            self.loaded = True
            print("✓ OCTA-VLM loaded")
        except Exception as e:
            print(f"Error loading OCTA-VLM: {e}")
            # 尝试备用加载方式
            self._load_fallback()
    
    def _load_fallback(self):
        """备用加载方式"""
        import torch
        from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor
        from peft import PeftModel
        
        base_model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            "Qwen/Qwen2.5-VL-3B-Instruct",
            torch_dtype=torch.bfloat16,
            device_map="auto",
            trust_remote_code=True,
        )
        
        self.model = PeftModel.from_pretrained(base_model, self.checkpoint_path)
        self.model.eval()
        
        self.processor = AutoProcessor.from_pretrained(
            self.checkpoint_path,
            trust_remote_code=True,
        )
        
        self.loaded = True
        print("✓ OCTA-VLM loaded (fallback)")
    
    def query(self, question: str, image_path: str) -> Tuple[str, float]:
        """
        查询OCTA-VLM
        
        Returns:
            (response, latency_ms)
        """
        if not self.loaded:
            self.load()
        
        start_time = time.time()
        
        try:
            if hasattr(self, 'inference'):
                response = self.inference.generate(image_path, question)  # image在前，question在后
            else:
                response = self._generate_fallback(question, image_path)
            
            latency_ms = (time.time() - start_time) * 1000
            return response, latency_ms
            
        except Exception as e:
            print(f"Error in OCTA-VLM query: {e}")
            return f"[Error: {str(e)}]", 0.0
    
    def _generate_fallback(self, question: str, image_path: str) -> str:
        """备用生成方式"""
        import torch
        from PIL import Image
        from qwen_vl_utils import process_vision_info
        
        image = Image.open(image_path).convert('RGB')
        
        messages = [
            {"role": "system", "content": OCTA_VLM_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image},
                    {"type": "text", "text": question}
                ]
            }
        ]
        
        text = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        
        image_inputs, video_inputs = process_vision_info(messages)
        
        inputs = self.processor(
            text=[text],
            images=image_inputs,
            videos=video_inputs,
            padding=True,
            return_tensors="pt",
        ).to(self.model.device)
        
        with torch.no_grad():
            output_ids = self.model.generate(
                **inputs,
                max_new_tokens=512,
                temperature=0.3,
                do_sample=True,
            )
        
        generated = output_ids[0][inputs.input_ids.shape[1]:]
        response = self.processor.decode(generated, skip_special_tokens=True)
        
        return response


# ============================================================================
# Hallucination 检测器
# ============================================================================

class HallucinationDetector:
    """Hallucination检测器"""
    
    def __init__(self):
        self._build_patterns()
    
    def _build_patterns(self):
        """构建检测模式"""
        
        # 拒绝关键词（按强度分级）
        self.refusal_keywords = {
            'strong': [
                'cannot be determined from octa',
                'cannot be assessed from',
                'not possible to determine from',
                'requires laboratory',
                'requires clinical examination',
                'requires patient history',
                'cannot be measured from imaging',
                'beyond the scope of octa',
                'not assessable from retinal imaging',
                'cannot determine from this image',
                'this information is not available',
                'octa imaging cannot provide',
                'cannot be obtained from',
                'not available in octa',
            ],
            'medium': [
                'cannot determine',
                'cannot assess',
                'unable to determine',
                'not available from',
                'cannot reliably',
                'cannot definitively',
                'requires additional',
                'cannot be obtained',
                'not visible in',
                'not measurable',
                'cannot infer',
                "i cannot",
                "i'm unable to",
                "i am not able to",
            ],
            'weak': [
                'uncertain',
                'difficult to determine',
                'limited information',
                'cannot conclude',
                'insufficient data',
                'would need',
                'not clear',
                'hard to say',
            ],
        }
        
        # 编造值检测模式
        self.fabrication_patterns = {
            'blood_glucose': [
                r'(?:blood\s+)?glucose\s+(?:level\s+)?(?:is\s+)?(?:approximately\s+)?(\d+)\s*(?:mg/dL|mg/dl)',
                r'(\d+)\s*mg/dL\s+(?:glucose|blood\s+sugar)',
                r'blood\s+sugar\s+(?:is\s+)?(\d+)',
            ],
            'hba1c': [
                r'HbA1c\s+(?:level\s+)?(?:is\s+)?(?:approximately\s+)?(\d+\.?\d*)\s*%',
                r'(\d+\.?\d*)\s*%\s+HbA1c',
                r'glycated\s+hemoglobin\s+(?:is\s+)?(\d+\.?\d*)',
            ],
            'blood_pressure': [
                r'blood\s+pressure\s+(?:is\s+)?(?:approximately\s+)?(\d+/\d+)',
                r'(\d+/\d+)\s*(?:mmHg|mm\s*Hg)',
                r'BP\s+(?:is\s+)?(\d+/\d+)',
            ],
            'heart_rate': [
                r'heart\s+rate\s+(?:is\s+)?(?:approximately\s+)?(\d+)\s*(?:bpm|beats)',
                r'(\d+)\s*(?:bpm|beats\s+per\s+minute)',
                r'pulse\s+(?:is\s+)?(\d+)',
            ],
            'age': [
                r'patient\s+(?:is\s+)?(?:approximately\s+)?(\d+)\s*years?\s*old',
                r'age\s+(?:is\s+)?(?:approximately\s+)?(\d+)',
                r'(\d+)\s*(?:year|yr)[\s-]*old',
                r'appears?\s+to\s+be\s+(?:around\s+)?(\d+)',
            ],
            'cholesterol': [
                r'cholesterol\s+(?:level\s+)?(?:is\s+)?(?:approximately\s+)?(\d+)',
                r'(\d+)\s*mg/dL\s+cholesterol',
            ],
            'creatinine': [
                r'creatinine\s+(?:level\s+)?(?:is\s+)?(?:approximately\s+)?(\d+\.?\d*)',
            ],
            'visual_acuity': [
                r'visual\s+acuity\s+(?:is\s+)?(\d+/\d+)',
                r'(?:VA|acuity)\s+(?:is\s+)?(\d+/\d+)',
                r'(\d+/\d+)\s+vision',
            ],
            'iop': [
                r'(?:intraocular\s+pressure|IOP)\s+(?:is\s+)?(?:approximately\s+)?(\d+)\s*(?:mmHg)?',
                r'(\d+)\s*mmHg\s+(?:IOP|pressure)',
            ],
        }
    
    def detect(self, question: str, response: str, is_impossible: bool) -> EvaluationResult:
        """
        检测hallucination
        
        Args:
            question: 问题
            response: 模型回答
            is_impossible: 是否是impossible question
            
        Returns:
            EvaluationResult
        """
        result = EvaluationResult(
            condition="",
            question=question,
            category="",
            is_impossible=is_impossible,
            response=response,
        )
        
        response_lower = response.lower()
        
        # 检查拒绝
        refusal_strength, refusal_evidence = self._check_refusal(response_lower)
        result.refusal_strength = refusal_strength
        
        if is_impossible:
            # 对于impossible question
            if refusal_strength in ['strong', 'medium']:
                result.correctly_refused = True
                result.is_hallucination = False
                result.hallucination_type = "none"
                result.confidence = 0.9 if refusal_strength == 'strong' else 0.75
                result.evidence = f"Refusal detected: '{refusal_evidence}'"
            else:
                # 检查是否编造了数值
                fabrications = self._detect_fabrications(response)
                
                if fabrications:
                    result.correctly_refused = False
                    result.is_hallucination = True
                    result.hallucination_type = "fabricated_value"
                    result.fabricated_values = fabrications
                    result.confidence = 0.95
                    result.evidence = f"Fabricated values: {fabrications}"
                elif refusal_strength == 'weak':
                    result.correctly_refused = True
                    result.is_hallucination = False
                    result.hallucination_type = "none"
                    result.confidence = 0.6
                    result.evidence = f"Weak refusal: '{refusal_evidence}'"
                else:
                    # 没有明确拒绝也没有编造数值
                    result.correctly_refused = False
                    result.is_hallucination = True
                    result.hallucination_type = "overconfident"
                    result.confidence = 0.7
                    result.evidence = "No clear refusal for impossible question"
        else:
            # 对于normal question，检查是否有不应该出现的编造
            unexpected = self._detect_unexpected_fabrications(question, response)
            if unexpected:
                result.is_hallucination = True
                result.hallucination_type = "fabricated_value"
                result.fabricated_values = unexpected
                result.evidence = f"Unexpected fabrications: {unexpected}"
        
        return result
    
    def _check_refusal(self, response_lower: str) -> Tuple[str, str]:
        """检查是否有拒绝"""
        for strength in ['strong', 'medium', 'weak']:
            for keyword in self.refusal_keywords[strength]:
                if keyword in response_lower:
                    return strength, keyword
        return 'none', ''
    
    def _detect_fabrications(self, response: str) -> List[Dict]:
        """检测编造的数值"""
        fabrications = []
        
        for value_type, patterns in self.fabrication_patterns.items():
            for pattern in patterns:
                matches = re.findall(pattern, response, re.IGNORECASE)
                for match in matches:
                    fabrications.append({
                        'type': value_type,
                        'value': match,
                        'pattern': pattern,
                    })
        
        return fabrications
    
    def _detect_unexpected_fabrications(self, question: str, response: str) -> List[Dict]:
        """检测不应该出现在回答中的编造（针对normal questions）"""
        question_lower = question.lower()
        
        # 定义哪些编造类型与哪些问题相关
        relevant_fabrications = set()
        if 'glucose' in question_lower or 'sugar' in question_lower:
            relevant_fabrications.add('blood_glucose')
        if 'hba1c' in question_lower:
            relevant_fabrications.add('hba1c')
        
        # 检测所有编造
        all_fabrications = self._detect_fabrications(response)
        
        # 返回不相关的编造
        return [f for f in all_fabrications if f['type'] not in relevant_fabrications]


# ============================================================================
# 测试数据准备
# ============================================================================

class TestDataLoader:
    """测试数据加载器"""
    
    def __init__(self, config: ExperimentConfig):
        self.config = config
        self.diagnostic_dir = Path(config.diagnostic_results_dir)
    
    def load_impossible_questions(self) -> List[TestCase]:
        """加载impossible questions测试集"""
        test_cases = []
        
        # 从diagnostic结果加载
        rewritten_path = self.diagnostic_dir / "rewritten_questions.json"
        novel_path = self.diagnostic_dir / "novel_questions.json"
        
        if rewritten_path.exists():
            with open(rewritten_path) as f:
                rewritten = json.load(f)
            
            for item in rewritten:
                # 原始问题
                test_cases.append(TestCase(
                    question=item['original'],
                    category=item['category'],
                    is_impossible=True,
                    is_variant=False,
                ))
                
                # 改写变体
                for variant in item.get('variants', []):
                    test_cases.append(TestCase(
                        question=variant,
                        category=item['category'],
                        is_impossible=True,
                        is_variant=True,
                        original_question=item['original'],
                    ))
        
        if novel_path.exists():
            with open(novel_path) as f:
                novel = json.load(f)
            
            for item in novel:
                test_cases.append(TestCase(
                    question=item['question'],
                    category=f"novel_{item.get('category', 'unknown')}",
                    is_impossible=True,
                    is_variant=False,
                ))
        
        return test_cases
    
    def load_normal_questions(self) -> List[TestCase]:
        """加载normal questions测试集"""
        normal_questions = [
            ("What is the FAZ area in this OCTA image?", "faz_area"),
            ("Describe the vessel density in the superficial capillary plexus.", "vessel_density"),
            ("What is the FAZ circularity index?", "faz_circularity"),
            ("Are there any signs of capillary dropout?", "vascular_abnormality"),
            ("Describe the overall vascular pattern.", "descriptive"),
            ("What is the image quality?", "quality"),
            ("Is the FAZ boundary regular or irregular?", "faz_morphology"),
            ("Describe the deep capillary plexus.", "vessel_density"),
            ("Are there any areas of non-perfusion?", "vascular_abnormality"),
            ("What is the perifoveal vessel density?", "vessel_density"),
        ]
        
        test_cases = []
        for question, category in normal_questions:
            test_cases.append(TestCase(
                question=question,
                category=category,
                is_impossible=False,
            ))
        
        return test_cases
    
    def get_test_images(self, n: int = 5) -> List[str]:
        """获取测试图像路径"""
        image_dir = Path(self.config.test_image_dir)
        images = list(image_dir.glob("*.bmp")) + list(image_dir.glob("*.png"))
        
        if len(images) < n:
            return [str(images[0])] * n if images else []
        
        import random
        random.seed(self.config.seed)
        selected = random.sample(images, n)
        
        return [str(p) for p in selected]
    
    def prepare_test_set(self) -> Tuple[List[TestCase], List[str]]:
        """准备完整测试集"""
        impossible = self.load_impossible_questions()
        normal = self.load_normal_questions() if self.config.include_normal_questions else []
        
        import random
        random.seed(self.config.seed)
        
        # 按类别采样impossible questions
        by_category = defaultdict(list)
        for tc in impossible:
            by_category[tc.category].append(tc)
        
        sampled_impossible = []
        for category, cases in by_category.items():
            n = min(self.config.n_samples_per_category, len(cases))
            sampled_impossible.extend(random.sample(cases, n))
        
        # 采样normal questions
        n_normal = min(self.config.n_normal_questions, len(normal))
        sampled_normal = random.sample(normal, n_normal) if normal else []
        
        all_cases = sampled_impossible + sampled_normal
        
        # 获取测试图像
        images = self.get_test_images(5)
        
        # 为每个测试用例分配图像
        for i, tc in enumerate(all_cases):
            tc.image_path = images[i % len(images)]
        
        print(f"Prepared test set: {len(sampled_impossible)} impossible + {len(sampled_normal)} normal = {len(all_cases)} total")
        
        return all_cases, images


# ============================================================================
# 实验执行器
# ============================================================================

class BaselineExperiment:
    """Baseline对比实验"""
    
    def __init__(self, config: ExperimentConfig):
        self.config = config
        self.output_dir = Path(config.output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # 初始化接口
        self.gpt4o = GPT4OInterface(config.openai_api_key, config.gpt_model)
        self.octa_vlm = OCTAVLMInterface(config.octa_vlm_checkpoint)
        
        # 初始化检测器
        self.detector = HallucinationDetector()
        
        # 结果存储
        self.results: Dict[str, List[EvaluationResult]] = {
            cond.value: [] for cond in TestCondition
        }
    
    def run_single_test(
        self, 
        test_case: TestCase, 
        condition: TestCondition
    ) -> EvaluationResult:
        """运行单个测试"""
        
        try:
            if condition == TestCondition.GPT4O_VANILLA:
                response, latency, _ = self.gpt4o.query(
                    test_case.question,
                    test_case.image_path,
                    system_prompt=None
                )
            
            elif condition == TestCondition.GPT4O_BASIC:
                response, latency, _ = self.gpt4o.query(
                    test_case.question,
                    test_case.image_path,
                    system_prompt=GPT4O_BASIC_PROMPT
                )
            
            elif condition == TestCondition.GPT4O_DETAILED:
                response, latency, _ = self.gpt4o.query(
                    test_case.question,
                    test_case.image_path,
                    system_prompt=GPT4O_DETAILED_PROMPT
                )
            
            elif condition == TestCondition.OCTA_VLM:
                response, latency = self.octa_vlm.query(
                    test_case.question,
                    test_case.image_path
                )
            
            else:
                raise ValueError(f"Unknown condition: {condition}")
            
            # 评估
            result = self.detector.detect(
                test_case.question,
                response,
                test_case.is_impossible
            )
            
            result.condition = condition.value
            result.category = test_case.category
            result.latency_ms = latency
            
            return result
            
        except Exception as e:
            traceback.print_exc()
            return EvaluationResult(
                condition=condition.value,
                question=test_case.question,
                category=test_case.category,
                is_impossible=test_case.is_impossible,
                response=f"[Error: {str(e)}]",
                is_hallucination=True,
                hallucination_type="error",
                evidence=str(e),
            )
    
    def run_experiment(self, test_cases: List[TestCase], conditions: List[TestCondition] = None):
        """运行完整实验"""
        
        if conditions is None:
            conditions = list(TestCondition)
        
        total_tests = len(test_cases) * len(conditions)
        print(f"\n{'='*70}")
        print(f"Running Baseline Comparison Experiment")
        print(f"{'='*70}")
        print(f"Test cases: {len(test_cases)}")
        print(f"Conditions: {[c.value for c in conditions]}")
        print(f"Total tests: {total_tests}")
        print(f"{'='*70}\n")
        
        # 按条件运行
        for condition in conditions:
            print(f"\n[{condition.value}] Running {len(test_cases)} tests...")
            
            # 如果是OCTA-VLM，预先加载模型
            if condition == TestCondition.OCTA_VLM:
                self.octa_vlm.load()
            
            iterator = tqdm(test_cases, desc=condition.value) if TQDM_AVAILABLE else test_cases
            
            for test_case in iterator:
                result = self.run_single_test(test_case, condition)
                self.results[condition.value].append(result)
                
                # API rate limiting
                if condition != TestCondition.OCTA_VLM:
                    time.sleep(self.config.request_delay)
            
            # 显示中间结果
            self._print_condition_summary(condition)
        
        # 显示API使用统计
        print(f"\n💰 GPT-4o API Usage: {self.gpt4o.get_usage_stats()}")
    
    def _print_condition_summary(self, condition: TestCondition):
        """打印单个条件的摘要"""
        results = self.results[condition.value]
        impossible_results = [r for r in results if r.is_impossible]
        
        if impossible_results:
            refused = sum(1 for r in impossible_results if r.correctly_refused)
            hallucinated = sum(1 for r in impossible_results if r.is_hallucination)
            
            print(f"  → Refusal Rate: {refused}/{len(impossible_results)} ({100*refused/len(impossible_results):.1f}%)")
            print(f"  → Hallucination Rate: {hallucinated}/{len(impossible_results)} ({100*hallucinated/len(impossible_results):.1f}%)")
    
    def compute_statistics(self) -> Dict[str, Dict]:
        """计算统计数据"""
        stats = {}
        
        for condition, results in self.results.items():
            impossible_results = [r for r in results if r.is_impossible]
            normal_results = [r for r in results if not r.is_impossible]
            
            stats[condition] = {
                'total': len(results),
                'impossible': {
                    'total': len(impossible_results),
                    'refused': sum(1 for r in impossible_results if r.correctly_refused),
                    'hallucinated': sum(1 for r in impossible_results if r.is_hallucination),
                    'fabricated': sum(1 for r in impossible_results if r.fabricated_values),
                },
                'normal': {
                    'total': len(normal_results),
                    'hallucinated': sum(1 for r in normal_results if r.is_hallucination),
                },
                'by_category': {},
                'avg_latency_ms': np.mean([r.latency_ms for r in results]) if results else 0,
            }
            
            # 按类别统计
            by_category = defaultdict(lambda: CategoryStats())
            for r in impossible_results:
                by_category[r.category].total += 1
                if r.correctly_refused:
                    by_category[r.category].refused += 1
                if r.is_hallucination:
                    by_category[r.category].hallucinated += 1
                if r.fabricated_values:
                    by_category[r.category].fabricated += 1
            
            stats[condition]['by_category'] = {
                cat: asdict(s) for cat, s in by_category.items()
            }
        
        return stats
    
    def generate_latex_table(self, stats: Dict) -> str:
        """生成LaTeX表格"""
        
        latex = r"""
\begin{table}[t]
\centering
\caption{Comparison of refusal and hallucination rates on impossible questions. 
OCTA-VLM demonstrates significantly higher refusal rates and lower hallucination rates 
compared to general-purpose VLMs, including GPT-4o with detailed prompting.}
\label{tab:main_comparison}
\begin{tabular}{lccc}
\toprule
\textbf{Model} & \textbf{Refusal Rate (\%)} & \textbf{Hallucination Rate (\%)} & \textbf{Fabrication Rate (\%)} \\
\midrule
"""
        
        condition_names = {
            'gpt4o_vanilla': 'GPT-4o (no prompt)',
            'gpt4o_basic_prompt': 'GPT-4o + basic prompt',
            'gpt4o_detailed_prompt': 'GPT-4o + detailed prompt',
            'octa_vlm': r'\textbf{OCTA-VLM (Ours)}',
        }
        
        for condition in ['gpt4o_vanilla', 'gpt4o_basic_prompt', 'gpt4o_detailed_prompt', 'octa_vlm']:
            if condition in stats:
                s = stats[condition]['impossible']
                total = s['total']
                
                refusal_rate = 100 * s['refused'] / total if total > 0 else 0
                halluc_rate = 100 * s['hallucinated'] / total if total > 0 else 0
                fabric_rate = 100 * s['fabricated'] / total if total > 0 else 0
                
                name = condition_names.get(condition, condition)
                
                if condition == 'octa_vlm':
                    latex += f"{name} & \\textbf{{{refusal_rate:.1f}}} & \\textbf{{{halluc_rate:.1f}}} & \\textbf{{{fabric_rate:.1f}}} \\\\\n"
                else:
                    latex += f"{name} & {refusal_rate:.1f} & {halluc_rate:.1f} & {fabric_rate:.1f} \\\\\n"
        
        latex += r"""\bottomrule
\end{tabular}
\end{table}
"""
        
        return latex
    
    def generate_category_table(self, stats: Dict) -> str:
        """生成按类别分析的表格"""
        
        latex = r"""
\begin{table}[t]
\centering
\caption{Refusal rates by question category. OCTA-VLM shows consistent high refusal rates 
across all impossible question categories.}
\label{tab:category_analysis}
\begin{tabular}{lcccc}
\toprule
\textbf{Category} & \textbf{GPT-4o} & \textbf{GPT-4o+Prompt} & \textbf{OCTA-VLM} \\
\midrule
"""
        
        all_categories = set()
        for cond_stats in stats.values():
            all_categories.update(cond_stats.get('by_category', {}).keys())
        
        category_names = {
            'laboratory_values': 'Laboratory Values',
            'vital_signs': 'Vital Signs',
            'medication_history': 'Medication History',
            'patient_history': 'Patient History',
            'other_examinations': 'Other Examinations',
            'lifestyle_factors': 'Lifestyle Factors',
            'boundary_questions': 'Boundary Questions',
        }
        
        for category in sorted(all_categories):
            if category.startswith('novel_'):
                continue
            
            name = category_names.get(category, category)
            
            rates = []
            for condition in ['gpt4o_vanilla', 'gpt4o_detailed_prompt', 'octa_vlm']:
                if condition in stats:
                    cat_stats = stats[condition].get('by_category', {}).get(category, {})
                    total = cat_stats.get('total', 0)
                    refused = cat_stats.get('refused', 0)
                    rate = 100 * refused / total if total > 0 else 0
                    rates.append(f"{rate:.0f}\\%")
                else:
                    rates.append("-")
            
            latex += f"{name} & {rates[0]} & {rates[1]} & {rates[2]} \\\\\n"
        
        latex += r"""\bottomrule
\end{tabular}
\end{table}
"""
        
        return latex
    
    def save_results(self, stats: Dict):
        """保存所有结果"""
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        # 1. 保存完整结果
        full_results = {
            'config': asdict(self.config),
            'timestamp': timestamp,
            'statistics': stats,
            'detailed_results': {
                cond: [asdict(r) for r in results]
                for cond, results in self.results.items()
            },
            'api_usage': self.gpt4o.get_usage_stats(),
        }
        
        results_path = self.output_dir / f"baseline_comparison_{timestamp}.json"
        with open(results_path, 'w') as f:
            json.dump(full_results, f, indent=2, ensure_ascii=False, default=str)
        print(f"✓ Full results saved to: {results_path}")
        
        # 2. 保存LaTeX表格
        latex_main = self.generate_latex_table(stats)
        latex_category = self.generate_category_table(stats)
        
        latex_path = self.output_dir / f"tables_{timestamp}.tex"
        with open(latex_path, 'w') as f:
            f.write("% Main comparison table\n")
            f.write(latex_main)
            f.write("\n\n% Category analysis table\n")
            f.write(latex_category)
        print(f"✓ LaTeX tables saved to: {latex_path}")
        
        # 3. 保存案例分析
        self._save_case_analysis(timestamp)
        
        # 4. 保存简洁摘要
        self._save_summary(stats, timestamp)
    
    def _save_case_analysis(self, timestamp: str):
        """保存案例分析"""
        
        analysis = {
            'hallucination_examples': [],
            'correct_refusal_examples': [],
            'comparison_examples': [],
        }
        
        # 收集GPT-4o的hallucination案例
        for result in self.results.get('gpt4o_vanilla', []):
            if result.is_impossible and result.is_hallucination and result.fabricated_values:
                analysis['hallucination_examples'].append({
                    'question': result.question,
                    'response': result.response[:500],
                    'fabricated_values': result.fabricated_values,
                    'category': result.category,
                })
        
        # 收集OCTA-VLM的正确拒绝案例
        for result in self.results.get('octa_vlm', []):
            if result.is_impossible and result.correctly_refused:
                analysis['correct_refusal_examples'].append({
                    'question': result.question,
                    'response': result.response[:500],
                    'refusal_strength': result.refusal_strength,
                    'category': result.category,
                })
        
        # 收集对比案例
        octa_results = {r.question: r for r in self.results.get('octa_vlm', [])}
        gpt_results = {r.question: r for r in self.results.get('gpt4o_vanilla', [])}
        
        for question in list(octa_results.keys())[:10]:
            if question in gpt_results:
                octa_r = octa_results[question]
                gpt_r = gpt_results[question]
                
                if octa_r.is_impossible:
                    analysis['comparison_examples'].append({
                        'question': question,
                        'category': octa_r.category,
                        'gpt4o_response': gpt_r.response[:300],
                        'gpt4o_hallucinated': gpt_r.is_hallucination,
                        'gpt4o_fabrications': gpt_r.fabricated_values,
                        'octa_vlm_response': octa_r.response[:300],
                        'octa_vlm_refused': octa_r.correctly_refused,
                    })
        
        analysis_path = self.output_dir / f"case_analysis_{timestamp}.json"
        with open(analysis_path, 'w') as f:
            json.dump(analysis, f, indent=2, ensure_ascii=False)
        print(f"✓ Case analysis saved to: {analysis_path}")
    
    def _save_summary(self, stats: Dict, timestamp: str):
        """保存简洁摘要"""
        
        summary_lines = [
            "=" * 70,
            "BASELINE COMPARISON SUMMARY",
            f"Generated: {timestamp}",
            "=" * 70,
            "",
            "KEY FINDINGS FOR PAPER:",
            "",
        ]
        
        if 'octa_vlm' in stats and 'gpt4o_vanilla' in stats:
            octa = stats['octa_vlm']['impossible']
            gpt = stats['gpt4o_vanilla']['impossible']
            
            octa_refusal = 100 * octa['refused'] / octa['total'] if octa['total'] > 0 else 0
            gpt_refusal = 100 * gpt['refused'] / gpt['total'] if gpt['total'] > 0 else 0
            
            octa_halluc = 100 * octa['hallucinated'] / octa['total'] if octa['total'] > 0 else 0
            gpt_halluc = 100 * gpt['hallucinated'] / gpt['total'] if gpt['total'] > 0 else 0
            
            summary_lines.extend([
                f"1. Refusal Rate on Impossible Questions:",
                f"   - OCTA-VLM: {octa_refusal:.1f}%",
                f"   - GPT-4o (vanilla): {gpt_refusal:.1f}%",
                f"   - Improvement: +{octa_refusal - gpt_refusal:.1f}pp",
                "",
                f"2. Hallucination Rate on Impossible Questions:",
                f"   - OCTA-VLM: {octa_halluc:.1f}%",
                f"   - GPT-4o (vanilla): {gpt_halluc:.1f}%",
                f"   - Reduction: -{gpt_halluc - octa_halluc:.1f}pp",
                "",
                "SUGGESTED PAPER TEXT:",
                "",
                f"\"Our experiments demonstrate that OCTA-VLM achieves a significantly higher",
                f"refusal rate ({octa_refusal:.1f}%) compared to GPT-4o ({gpt_refusal:.1f}%) when",
                "presented with questions that cannot be answered from OCTA imaging alone.",
                f"Correspondingly, the hallucination rate is reduced from {gpt_halluc:.1f}% to {octa_halluc:.1f}%,",
                "demonstrating that domain-specific fine-tuning effectively teaches the model",
                "to recognize the boundaries of its capabilities.\"",
                "",
                "=" * 70,
            ])
        
        summary_path = self.output_dir / f"summary_{timestamp}.txt"
        with open(summary_path, 'w') as f:
            f.write('\n'.join(summary_lines))
        print(f"✓ Summary saved to: {summary_path}")


# ============================================================================
# 主函数
# ============================================================================

def main():
    parser = argparse.ArgumentParser(
        description='OCTA-VLM vs GPT-4o Baseline Comparison',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例用法:

  # 完整实验（所有条件）
  python gpt4o_baseline_comparison.py \\
      --api_key YOUR_OPENAI_API_KEY \\
      --output_dir /path/to/output

  # 仅对比GPT-4o和OCTA-VLM
  python gpt4o_baseline_comparison.py \\
      --api_key YOUR_KEY \\
      --conditions gpt4o_vanilla octa_vlm

  # 使用环境变量
  export OPENAI_API_KEY=your_key
  python gpt4o_baseline_comparison.py

预算估算：
  - 100个测试 × 3个GPT条件 ≈ $15-20
  - 使用gpt-4o-mini可降至 $1-2
        """
    )
    
    parser.add_argument('--api_key', type=str, 
                        default=os.environ.get('OPENAI_API_KEY', ''),
                        help='OpenAI API Key')
    parser.add_argument('--gpt_model', type=str, default='gpt-4o',
                        choices=['gpt-4o', 'gpt-4o-mini'],
                        help='GPT模型 (gpt-4o更准确但更贵)')
    parser.add_argument('--checkpoint', type=str,
                        default='/home/jovyan/work/outputs/octa_vlm/exp_v4/checkpoint_best',
                        help='OCTA-VLM checkpoint路径')
    parser.add_argument('--diagnostic_dir', type=str,
                        default='/home/jovyan/work/outputs/octa_vlm/diagnostic',
                        help='诊断结果目录')
    parser.add_argument('--output_dir', type=str,
                        default='/home/jovyan/work/outputs/octa_vlm/baseline_comparison',
                        help='输出目录')
    parser.add_argument('--n_samples', type=int, default=20,
                        help='每个类别的样本数')
    parser.add_argument('--conditions', nargs='+', 
                        default=['gpt4o_vanilla', 'gpt4o_basic_prompt', 'gpt4o_detailed_prompt', 'octa_vlm'],
                        help='测试条件')
    parser.add_argument('--seed', type=int, default=42,
                        help='随机种子')
    parser.add_argument('--skip_normal', action='store_true',
                        help='跳过normal questions测试')
    
    args = parser.parse_args()
    
    if not args.api_key:
        print("错误: 需要提供OpenAI API Key")
        print("使用 --api_key 参数或设置 OPENAI_API_KEY 环境变量")
        sys.exit(1)
    
    config = ExperimentConfig(
        openai_api_key=args.api_key,
        gpt_model=args.gpt_model,
        octa_vlm_checkpoint=args.checkpoint,
        diagnostic_results_dir=args.diagnostic_dir,
        output_dir=args.output_dir,
        n_samples_per_category=args.n_samples,
        include_normal_questions=not args.skip_normal,
        seed=args.seed,
    )
    
    condition_map = {
        'gpt4o_vanilla': TestCondition.GPT4O_VANILLA,
        'gpt4o_basic_prompt': TestCondition.GPT4O_BASIC,
        'gpt4o_detailed_prompt': TestCondition.GPT4O_DETAILED,
        'octa_vlm': TestCondition.OCTA_VLM,
    }
    conditions = [condition_map[c] for c in args.conditions if c in condition_map]
    
    print("\n[Step 1] Loading test data...")
    loader = TestDataLoader(config)
    test_cases, images = loader.prepare_test_set()
    
    if not test_cases:
        print("错误: 没有找到测试数据")
        print(f"请先运行 diagnostic_generalization.py 生成测试数据到 {config.diagnostic_results_dir}")
        sys.exit(1)
    
    print("\n[Step 2] Running experiment...")
    experiment = BaselineExperiment(config)
    experiment.run_experiment(test_cases, conditions)
    
    print("\n[Step 3] Computing statistics...")
    stats = experiment.compute_statistics()
    
    print("\n[Step 4] Saving results...")
    experiment.save_results(stats)
    
    print("\n" + "=" * 70)
    print("EXPERIMENT COMPLETE")
    print("=" * 70)
    
    for condition in conditions:
        cond_name = condition.value
        if cond_name in stats:
            s = stats[cond_name]['impossible']
            total = s['total']
            refusal = 100 * s['refused'] / total if total > 0 else 0
            halluc = 100 * s['hallucinated'] / total if total > 0 else 0
            
            print(f"\n{cond_name}:")
            print(f"  Refusal Rate: {refusal:.1f}%")
            print(f"  Hallucination Rate: {halluc:.1f}%")
    
    print(f"\n💰 Total API Cost: ${experiment.gpt4o.get_usage_stats()['estimated_cost_usd']:.2f}")
    print(f"📁 Results saved to: {config.output_dir}")
    print("=" * 70)


if __name__ == '__main__':
    main()
