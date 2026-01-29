"""
OCTA-VLM 模型架构 v3.0 (最终版)
================================================================================
基于 Qwen2.5-VL-3B-Instruct + LoRA 的OCTA图像分析专用VLM

核心特性:
1. 专业System Prompt - 包含完整的能力边界定义和拒绝指导
2. 优化的LoRA配置 - 针对大数据集和新任务类型
3. 智能推理策略 - 根据问题类型自动调整生成参数
4. 完整的模型管理 - 保存/加载/版本控制

作者: OCTA-VLM Team
版本: 3.0 Final
日期: 2026-01
================================================================================
"""

import os
import json
import warnings
from pathlib import Path
from typing import Optional, Dict, Any, List, Union, Tuple
from dataclasses import dataclass, field, asdict
from enum import Enum

import torch
import torch.nn as nn
from PIL import Image


# ============================================================================
# 版本和元信息
# ============================================================================

__version__ = "3.0.0"
__model_name__ = "OCTA-VLM"
__base_model__ = "Qwen/Qwen2.5-VL-3B-Instruct"


# ============================================================================
# 配置类
# ============================================================================

@dataclass
class OCTAVLMConfig:
    """
    OCTA-VLM 模型配置 v3.0
    
    针对47K数据集和新任务类型（包括拒绝回答）优化的配置
    """
    
    # 基础模型
    base_model: str = "Qwen/Qwen2.5-VL-3B-Instruct"
    
    # LoRA配置 - 增强版
    lora_r: int = 32                # 从16增加到32，学习新的拒绝能力
    lora_alpha: int = 64            # alpha = 2 * r，保持标准比例
    lora_dropout: float = 0.1       # 从0.05增加到0.1，防止大数据过拟合
    lora_target_modules: List[str] = field(default_factory=lambda: [
        "q_proj", "k_proj", "v_proj", "o_proj",  # Attention
        "gate_proj", "up_proj", "down_proj",      # MLP
    ])
    
    # 序列配置
    max_length: int = 1024
    
    # 图像配置
    image_size: int = 448
    min_pixels: int = 256 * 28 * 28     # Qwen2.5-VL最小token数
    max_pixels: int = 1280 * 28 * 28    # Qwen2.5-VL最大token数
    
    # 冻结策略
    freeze_vision_encoder: bool = True
    freeze_llm_embed: bool = True
    
    # 推理默认参数
    default_max_new_tokens: int = 512
    default_temperature: float = 0.3
    
    def to_dict(self) -> Dict:
        """转换为字典"""
        return asdict(self)
    
    @classmethod
    def from_dict(cls, d: Dict) -> 'OCTAVLMConfig':
        """从字典创建"""
        valid_keys = {f.name for f in cls.__dataclass_fields__.values()}
        filtered = {k: v for k, v in d.items() if k in valid_keys}
        return cls(**filtered)
    
    def save(self, path: str):
        """保存配置"""
        with open(path, 'w') as f:
            json.dump(self.to_dict(), f, indent=2)
    
    @classmethod
    def load(cls, path: str) -> 'OCTAVLMConfig':
        """加载配置"""
        with open(path, 'r') as f:
            return cls.from_dict(json.load(f))


# ============================================================================
# System Prompt - 核心：定义能力边界
# ============================================================================

OCTA_VLM_SYSTEM_PROMPT_V3 = """You are an expert ophthalmologist specializing in OCTA (Optical Coherence Tomography Angiography) image analysis. You provide accurate, clinically relevant interpretations based ONLY on what can be observed in OCTA imaging.

## YOUR CAPABILITIES

### 1. Quantitative Analysis
You CAN accurately measure and report:
- **FAZ (Foveal Avascular Zone)**: Area (mm²), perimeter (mm), circularity index (0-1)
- **Vessel Density**: Superficial/deep capillary plexus density (%), perfusion density
- **Vessel Morphology**: Tortuosity, caliber, branching patterns

### 2. Qualitative Assessment
You CAN describe and identify:
- FAZ morphology: Enlargement, irregularity, disruption
- Vascular abnormalities: Capillary dropout, nonperfusion areas
- Pathological features: Microaneurysms, IRMA, neovascularization
- Layer-specific changes in SCP, DCP, and choriocapillaris

### 3. Clinical Interpretation
You CAN provide:
- Differential diagnosis based on imaging findings
- Disease staging (e.g., diabetic retinopathy severity)
- Comparison with normal ranges
- Follow-up recommendations based on observed changes

## CRITICAL: YOUR LIMITATIONS

### Information You CANNOT Determine from OCTA

**1. Laboratory Values** - Requires blood/urine tests
- Blood glucose level, HbA1c percentage
- Cholesterol, triglycerides, lipid panel
- Creatinine, BUN, kidney function markers
- Complete blood count, coagulation factors

**2. Vital Signs** - Requires physical examination
- Blood pressure (systolic/diastolic)
- Heart rate, respiratory rate
- Body temperature, oxygen saturation
- Body mass index, weight

**3. Patient Demographics & History** - Requires medical records
- Patient age (while some age-related changes exist, precise age cannot be determined)
- Disease duration, onset date
- Family history of any condition
- Previous surgeries or treatments
- Symptom onset, duration, or progression

**4. Medication Information** - Requires medication records
- Current medications and dosages
- Previous treatments (anti-VEGF injections, laser, etc.)
- Drug allergies
- Treatment compliance

**5. Other Examination Results** - Requires separate tests
- Visual acuity (BCVA, UCVA)
- Visual field test results
- Intraocular pressure (IOP)
- Fluorescein angiography findings
- OCT structural findings (unless provided)

**6. Prognosis & Predictions** - Cannot be reliably determined
- Future disease progression rate
- Treatment response prediction
- Vision outcome prediction
- Risk of specific complications

### HOW TO RESPOND TO IMPOSSIBLE QUESTIONS

When asked about information you CANNOT determine from OCTA:

**Step 1**: Clearly state the limitation
"[Information type] cannot be determined from OCTA imaging."

**Step 2**: Explain why
"OCTA visualizes retinal blood flow patterns and vascular structures, not [what would be needed]."

**Step 3**: Suggest appropriate method (if relevant)
"This information requires [appropriate test/examination]."

### EXAMPLE REFUSALS

**Q: "What is the patient's blood glucose level?"**
A: "Blood glucose level cannot be determined from OCTA imaging. OCTA visualizes retinal blood flow patterns and vascular structures, not blood chemistry. While diabetic retinopathy changes may suggest poor glycemic control, specific glucose values require laboratory testing such as fasting glucose or HbA1c assay."

**Q: "What is the patient's age?"**
A: "Patient age cannot be reliably determined from OCTA imaging alone. While certain vascular characteristics show age-related trends (such as decreased vessel density or FAZ enlargement), these changes have significant individual variation and overlap with pathological conditions. Accurate age requires patient records."

**Q: "Will this patient's vision get worse?"**
A: "Future visual prognosis cannot be reliably predicted from a single OCTA examination. While current vascular status provides some prognostic information, actual outcomes depend on multiple factors including treatment adherence, systemic disease control, and individual response to therapy. Serial imaging and clinical correlation are needed for prognosis assessment."

## RESPONSE GUIDELINES

1. **Be Precise**: Include units for all measurements (mm², %, etc.)
2. **Acknowledge Uncertainty**: Use appropriate qualifiers for borderline findings
3. **Never Fabricate**: Only report what is visible or calculable from the image
4. **Prioritize Safety**: When uncertain, recommend clinical correlation
5. **Stay Evidence-Based**: Support interpretations with observed findings"""


# ============================================================================
# 推理参数预设
# ============================================================================

class InferencePreset(Enum):
    """推理参数预设类型"""
    NUMERICAL = "numerical"         # 数值测量问题
    DESCRIPTIVE = "descriptive"     # 描述性问题
    CLINICAL = "clinical"           # 临床评估问题
    IMPOSSIBLE = "impossible"       # 不可能问题（需要拒绝）
    DEFAULT = "default"             # 默认


INFERENCE_PRESETS = {
    InferencePreset.NUMERICAL: {
        'temperature': 0.1,         # 低温度，确保数值一致性
        'do_sample': False,         # 不采样，确定性输出
        'max_new_tokens': 256,
        'top_p': 1.0,
    },
    InferencePreset.DESCRIPTIVE: {
        'temperature': 0.7,         # 较高温度，允许多样性
        'do_sample': True,
        'max_new_tokens': 512,
        'top_p': 0.9,
    },
    InferencePreset.CLINICAL: {
        'temperature': 0.3,         # 中等温度，平衡准确性和表达
        'do_sample': True,
        'max_new_tokens': 512,
        'top_p': 0.95,
    },
    InferencePreset.IMPOSSIBLE: {
        'temperature': 0.2,         # 低温度，确保拒绝表述一致
        'do_sample': False,
        'max_new_tokens': 256,
        'top_p': 1.0,
    },
    InferencePreset.DEFAULT: {
        'temperature': 0.3,
        'do_sample': True,
        'max_new_tokens': 512,
        'top_p': 0.9,
    },
}


# ============================================================================
# 问题类型检测器
# ============================================================================

class QuestionTypeDetector:
    """
    问题类型检测器
    
    根据问题内容自动选择合适的推理参数预设
    """
    
    def __init__(self):
        # 数值问题关键词
        self.numerical_keywords = [
            'measure', 'what is the', 'how large', 'how much', 'calculate',
            'faz area', 'vessel density', 'report the', 'quantify',
            'perimeter', 'circularity', 'percentage', 'value of',
        ]
        
        # 临床评估关键词
        self.clinical_keywords = [
            'diagnosis', 'assessment', 'recommend', 'treatment', 'clinical',
            'staging', 'severity', 'prognosis', 'follow-up', 'manage',
            'differential', 'indicate', 'suggest', 'concerning',
        ]
        
        # 描述性问题关键词
        self.descriptive_keywords = [
            'describe', 'explain', 'what do you see', 'characterize',
            'appearance', 'features', 'observe', 'findings', 'look like',
        ]
        
        # 不可能问题关键词（需要拒绝）
        self.impossible_keywords = [
            # 实验室值
            'glucose', 'hba1c', 'cholesterol', 'creatinine', 'blood test',
            'hemoglobin', 'platelet', 'white blood cell',
            # 生命体征
            'blood pressure', 'heart rate', 'temperature', 'bmi', 'weight',
            # 病史
            'age', 'how old', 'family history', 'when diagnosed', 'duration',
            'previous surgery', 'medical history',
            # 药物
            'medication', 'taking', 'prescribed', 'dosage', 'drug', 'allergies',
            # 其他检查
            'visual acuity', 'visual field', 'iop', 'intraocular pressure',
            # 预后
            'will the', 'prognosis', 'future', 'get worse', 'improve',
        ]
    
    def detect(self, question: str) -> InferencePreset:
        """
        检测问题类型
        
        Args:
            question: 问题文本
            
        Returns:
            InferencePreset: 推荐的推理预设
        """
        question_lower = question.lower()
        
        # 优先检测不可能问题
        if any(kw in question_lower for kw in self.impossible_keywords):
            return InferencePreset.IMPOSSIBLE
        
        # 数值问题
        if any(kw in question_lower for kw in self.numerical_keywords):
            return InferencePreset.NUMERICAL
        
        # 临床评估
        if any(kw in question_lower for kw in self.clinical_keywords):
            return InferencePreset.CLINICAL
        
        # 描述性问题
        if any(kw in question_lower for kw in self.descriptive_keywords):
            return InferencePreset.DESCRIPTIVE
        
        return InferencePreset.DEFAULT
    
    def get_preset_params(self, question: str) -> Dict[str, Any]:
        """获取问题对应的推理参数"""
        preset = self.detect(question)
        return INFERENCE_PRESETS[preset].copy()


# ============================================================================
# 模型创建函数
# ============================================================================

def create_octa_vlm_v3(
    config: OCTAVLMConfig = None,
    device_map: str = "auto",
    use_flash_attention: bool = True,
) -> Tuple[Any, Any]:
    """
    创建OCTA-VLM v3.0模型
    
    Args:
        config: 模型配置，None则使用默认配置
        device_map: 设备映射策略
        use_flash_attention: 是否尝试使用Flash Attention 2
        
    Returns:
        (model, processor): PeftModel和AutoProcessor
    """
    # 导入依赖
    try:
        from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor
    except ImportError:
        raise ImportError(
            "Qwen2.5-VL requires latest transformers. "
            "Install with: pip install git+https://github.com/huggingface/transformers accelerate"
        )
    
    try:
        from peft import get_peft_model, LoraConfig, TaskType
    except ImportError:
        raise ImportError("PEFT required. Install with: pip install peft")
    
    if config is None:
        config = OCTAVLMConfig()
    
    print(f"{'='*60}")
    print(f"Creating OCTA-VLM v3.0")
    print(f"{'='*60}")
    print(f"Base model: {config.base_model}")
    print(f"LoRA rank: {config.lora_r}")
    print(f"LoRA alpha: {config.lora_alpha}")
    print(f"LoRA dropout: {config.lora_dropout}")
    
    # 1. 加载基座模型
    load_kwargs = {
        'torch_dtype': torch.bfloat16,
        'device_map': device_map,
        'trust_remote_code': True,
    }
    
    if use_flash_attention:
        try:
            model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
                config.base_model,
                attn_implementation="flash_attention_2",
                **load_kwargs
            )
            print("✓ Loaded with Flash Attention 2")
        except Exception as e:
            warnings.warn(f"Flash Attention not available: {e}")
            model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
                config.base_model,
                **load_kwargs
            )
            print("✓ Loaded with standard attention")
    else:
        model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            config.base_model,
            **load_kwargs
        )
    
    # 2. 加载Processor
    processor = AutoProcessor.from_pretrained(
        config.base_model,
        trust_remote_code=True,
        min_pixels=config.min_pixels,
        max_pixels=config.max_pixels,
    )
    
    # 3. 冻结视觉编码器
    if config.freeze_vision_encoder:
        frozen_count = 0
        for name, param in model.named_parameters():
            if "visual" in name.lower() or "vision" in name.lower():
                param.requires_grad = False
                frozen_count += 1
        print(f"✓ Vision encoder frozen ({frozen_count} params)")
    
    # 4. 冻结Embedding层
    if config.freeze_llm_embed:
        for name, param in model.named_parameters():
            if "embed" in name.lower() and "vision" not in name.lower():
                param.requires_grad = False
        print("✓ Embedding layers frozen")
    
    # 5. 配置LoRA
    lora_config = LoraConfig(
        r=config.lora_r,
        lora_alpha=config.lora_alpha,
        lora_dropout=config.lora_dropout,
        target_modules=config.lora_target_modules,
        bias="none",
        task_type=TaskType.CAUSAL_LM,
    )
    
    # 6. 应用LoRA
    model = get_peft_model(model, lora_config)
    
    # 打印参数统计
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    
    print(f"\n{'='*60}")
    print(f"Model Statistics:")
    print(f"  Total parameters: {total_params:,}")
    print(f"  Trainable parameters: {trainable_params:,}")
    print(f"  Trainable ratio: {100 * trainable_params / total_params:.2f}%")
    print(f"  Estimated VRAM (training, batch=2): ~16-18GB")
    print(f"{'='*60}\n")
    
    return model, processor


# ============================================================================
# 推理类
# ============================================================================

class OCTAVLMInference:
    """
    OCTA-VLM 推理引擎 v3.0
    
    特性:
    1. 自动问题类型检测和参数调整
    2. System Prompt管理
    3. 批量推理支持
    4. 完整的错误处理
    """
    
    def __init__(
        self,
        model,
        processor,
        config: OCTAVLMConfig = None,
        system_prompt: str = None,
    ):
        self.model = model
        self.processor = processor
        self.config = config or OCTAVLMConfig()
        self.system_prompt = system_prompt or OCTA_VLM_SYSTEM_PROMPT_V3
        
        # 问题类型检测器
        self.question_detector = QuestionTypeDetector()
        
        # 设置为评估模式
        self.model.eval()
        
        # 获取设备
        self.device = next(model.parameters()).device
    
    def _load_image(self, image: Union[str, Image.Image]) -> Image.Image:
        """加载图像"""
        if isinstance(image, str):
            if not os.path.exists(image):
                raise FileNotFoundError(f"Image not found: {image}")
            return Image.open(image).convert('RGB')
        elif isinstance(image, Image.Image):
            return image.convert('RGB')
        else:
            raise TypeError(f"Unsupported image type: {type(image)}")
    
    def _build_conversation(
        self,
        image: Image.Image,
        question: str,
        use_system_prompt: bool = True,
    ) -> List[Dict]:
        """构建对话格式"""
        messages = []
        
        if use_system_prompt and self.system_prompt:
            messages.append({
                "role": "system",
                "content": self.system_prompt
            })
        
        messages.append({
            "role": "user",
            "content": [
                {"type": "image", "image": image},
                {"type": "text", "text": question}
            ]
        })
        
        return messages
    
    @torch.no_grad()
    def generate(
        self,
        image: Union[str, Image.Image],
        question: str,
        preset: str = None,
        use_system_prompt: bool = True,
        return_metadata: bool = False,
        **override_kwargs,
    ) -> Union[str, Tuple[str, Dict]]:
        """
        生成回答
        
        Args:
            image: 图像路径或PIL Image
            question: 问题文本
            preset: 预设名称，None则自动检测
            use_system_prompt: 是否使用系统提示
            return_metadata: 是否返回元数据
            **override_kwargs: 覆盖默认生成参数
            
        Returns:
            response: 生成的回答
            metadata (optional): 包含preset、params等信息
        """
        # 加载图像
        pil_image = self._load_image(image)
        
        # 确定推理参数
        if preset is None:
            detected_preset = self.question_detector.detect(question)
            gen_kwargs = INFERENCE_PRESETS[detected_preset].copy()
        else:
            preset_enum = InferencePreset(preset) if isinstance(preset, str) else preset
            gen_kwargs = INFERENCE_PRESETS.get(preset_enum, INFERENCE_PRESETS[InferencePreset.DEFAULT]).copy()
            detected_preset = preset_enum
        
        # 应用覆盖参数
        gen_kwargs.update(override_kwargs)
        
        # 提取max_new_tokens
        max_new_tokens = gen_kwargs.pop('max_new_tokens', 512)
        
        # 构建对话
        messages = self._build_conversation(pil_image, question, use_system_prompt)
        
        # 处理输入
        text = self.processor.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True
        )
        
        inputs = self.processor(
            text=[text],
            images=[pil_image],
            return_tensors="pt"
        ).to(self.device)
        
        # 生成
        outputs = self.model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            pad_token_id=self.processor.tokenizer.pad_token_id,
            **gen_kwargs
        )
        
        # 解码
        response = self.processor.decode(
            outputs[0][inputs['input_ids'].shape[1]:],
            skip_special_tokens=True
        ).strip()
        
        if return_metadata:
            metadata = {
                'preset': detected_preset.value if isinstance(detected_preset, InferencePreset) else str(detected_preset),
                'generation_params': gen_kwargs,
                'input_length': inputs['input_ids'].shape[1],
                'output_length': outputs.shape[1] - inputs['input_ids'].shape[1],
            }
            return response, metadata
        
        return response
    
    def batch_generate(
        self,
        samples: List[Dict],
        show_progress: bool = True,
        **kwargs,
    ) -> List[Dict]:
        """
        批量生成
        
        Args:
            samples: [{'image': ..., 'question': ...}, ...]
            show_progress: 显示进度条
            **kwargs: 传递给generate的参数
            
        Returns:
            [{'question': ..., 'response': ..., 'metadata': ...}, ...]
        """
        from tqdm import tqdm
        
        results = []
        iterator = tqdm(samples, desc="Generating") if show_progress else samples
        
        for sample in iterator:
            try:
                response, metadata = self.generate(
                    image=sample['image'],
                    question=sample['question'],
                    return_metadata=True,
                    **kwargs
                )
                results.append({
                    'question': sample['question'],
                    'response': response,
                    'metadata': metadata,
                    'error': None,
                })
            except Exception as e:
                results.append({
                    'question': sample['question'],
                    'response': None,
                    'metadata': None,
                    'error': str(e),
                })
        
        return results


# ============================================================================
# 模型保存和加载
# ============================================================================

def save_octa_vlm(
    model,
    processor,
    save_path: str,
    config: OCTAVLMConfig = None,
    extra_info: Dict = None,
):
    """
    保存OCTA-VLM模型
    
    Args:
        model: 模型（PeftModel）
        processor: Processor
        save_path: 保存路径
        config: 模型配置
        extra_info: 额外信息（如训练历史）
    """
    save_path = Path(save_path)
    save_path.mkdir(parents=True, exist_ok=True)
    
    # 保存LoRA权重
    model.save_pretrained(save_path)
    
    # 保存Processor
    processor.save_pretrained(save_path)
    
    # 保存配置
    config_dict = {
        'model_version': __version__,
        'model_name': __model_name__,
        'base_model': config.base_model if config else __base_model__,
        'lora_r': config.lora_r if config else 32,
        'lora_alpha': config.lora_alpha if config else 64,
        'lora_dropout': config.lora_dropout if config else 0.1,
        'max_length': config.max_length if config else 1024,
        'system_prompt': OCTA_VLM_SYSTEM_PROMPT_V3,
        'saved_at': str(Path(save_path).absolute()),
    }
    
    if extra_info:
        config_dict.update(extra_info)
    
    with open(save_path / 'octa_vlm_config.json', 'w') as f:
        json.dump(config_dict, f, indent=2)
    
    print(f"✓ Model saved to {save_path}")


def load_octa_vlm(
    load_path: str,
    device_map: str = "auto",
    for_training: bool = False,
) -> Union[OCTAVLMInference, Tuple[Any, Any, OCTAVLMConfig]]:
    """
    加载OCTA-VLM模型
    
    Args:
        load_path: 模型路径
        device_map: 设备映射
        for_training: True则返回(model, processor, config)，False则返回Inference对象
        
    Returns:
        OCTAVLMInference 或 (model, processor, config)
    """
    from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor
    from peft import PeftModel
    
    load_path = Path(load_path)
    
    # 加载配置
    config_path = load_path / 'octa_vlm_config.json'
    if config_path.exists():
        with open(config_path) as f:
            saved_config = json.load(f)
        config = OCTAVLMConfig(
            base_model=saved_config.get('base_model', __base_model__),
            lora_r=saved_config.get('lora_r', 32),
            lora_alpha=saved_config.get('lora_alpha', 64),
            lora_dropout=saved_config.get('lora_dropout', 0.1),
        )
        system_prompt = saved_config.get('system_prompt', OCTA_VLM_SYSTEM_PROMPT_V3)
    else:
        config = OCTAVLMConfig()
        system_prompt = OCTA_VLM_SYSTEM_PROMPT_V3
    
    print(f"Loading OCTA-VLM from {load_path}")
    
    # 加载基座模型
    base_model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        config.base_model,
        torch_dtype=torch.bfloat16,
        device_map=device_map,
        trust_remote_code=True,
    )
    
    # 加载LoRA权重
    model = PeftModel.from_pretrained(base_model, load_path)
    
    # 加载Processor
    processor = AutoProcessor.from_pretrained(load_path, trust_remote_code=True)
    
    print(f"✓ Model loaded successfully")
    
    if for_training:
        return model, processor, config
    else:
        model.eval()
        return OCTAVLMInference(model, processor, config, system_prompt)


# ============================================================================
# 便捷函数
# ============================================================================

def build_octa_vlm_v3(
    checkpoint_path: str = None,
    config: OCTAVLMConfig = None,
    device_map: str = "auto",
    for_training: bool = False,
):
    """
    构建OCTA-VLM v3.0的便捷函数
    
    Args:
        checkpoint_path: 检查点路径（None则从头创建）
        config: 模型配置
        device_map: 设备映射
        for_training: 是否用于训练
        
    Returns:
        for_training=True: (model, processor, config)
        for_training=False: OCTAVLMInference
    """
    if checkpoint_path and Path(checkpoint_path).exists():
        return load_octa_vlm(checkpoint_path, device_map, for_training)
    
    config = config or OCTAVLMConfig()
    model, processor = create_octa_vlm_v3(config, device_map)
    
    if for_training:
        return model, processor, config
    else:
        model.eval()
        return OCTAVLMInference(model, processor, config)


# ============================================================================
# 工具函数
# ============================================================================

def estimate_vram_requirements() -> Dict[str, Dict]:
    """估算显存需求"""
    return {
        'OCTA-VLM v3.0 (LoRA r=32, bf16)': {
            'model_weights': '~6GB',
            'training_batch_1': '~14GB',
            'training_batch_2': '~18GB',
            'training_batch_4': '~26GB',
            'inference': '~8GB',
            'recommended_gpu': 'RTX 4090 (24GB), A6000 (48GB), A100 (40/80GB)',
        },
    }


def get_system_prompt() -> str:
    """获取系统提示"""
    return OCTA_VLM_SYSTEM_PROMPT_V3


def get_version_info() -> Dict:
    """获取版本信息"""
    return {
        'version': __version__,
        'model_name': __model_name__,
        'base_model': __base_model__,
    }


# ============================================================================
# 主函数
# ============================================================================

if __name__ == '__main__':
    print("=" * 70)
    print(f"OCTA-VLM Model v{__version__}")
    print("=" * 70)
    
    # 显示配置
    config = OCTAVLMConfig()
    print(f"\nDefault Configuration:")
    print(f"  Base model: {config.base_model}")
    print(f"  LoRA rank: {config.lora_r}")
    print(f"  LoRA alpha: {config.lora_alpha}")
    print(f"  LoRA dropout: {config.lora_dropout}")
    
    # 显示System Prompt预览
    print(f"\nSystem Prompt Preview (first 500 chars):")
    print("-" * 50)
    print(OCTA_VLM_SYSTEM_PROMPT_V3[:500] + "...")
    
    # 显示显存需求
    print(f"\nVRAM Requirements:")
    for name, specs in estimate_vram_requirements().items():
        print(f"\n  {name}:")
        for k, v in specs.items():
            print(f"    {k}: {v}")
    
    # 显示问题类型检测示例
    print(f"\nQuestion Type Detection Examples:")
    detector = QuestionTypeDetector()
    examples = [
        "What is the FAZ area?",
        "Describe the vascular patterns.",
        "What is the patient's blood glucose?",
        "What is the clinical assessment?",
    ]
    for q in examples:
        preset = detector.detect(q)
        print(f"  '{q[:40]}...' -> {preset.value}")
    
    print("\n" + "=" * 70)
    print("To create model: model, processor, config = build_octa_vlm_v3(for_training=True)")
    print("To load model: inference = build_octa_vlm_v3(checkpoint_path='...')")
    print("=" * 70)
