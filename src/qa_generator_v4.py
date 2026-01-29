"""
OCTA-500 QA对生成器 v4.0
================================================================================
核心升级：
1. 不可能问题 (Impossible Questions) - 教模型说"我无法判断"
2. 一致性问题组 (Consistency Groups) - 同图不同问法，数值一致
3. 不确定性表达 (Uncertainty Expression) - 边界情况的合理回答
4. 语言多样化 (Language Diversity) - 本地实现的同义表达
5. 增强质量控制 - 数值范围验证、答案去重、平衡性检查

目标数据配比：
- 正常模板QA: 60% (~8,000)
- 一致性问题组: 15% (~2,000)
- 不可能问题: 10% (~1,400)，其中70%明显不可能，30%边界模糊
- 不确定性表达: 8% (~1,000)
- 描述性问题: 7% (~1,000)
- 总计: ~13,400 QA对

作者: OCTA-VLM Team
版本: 4.0
日期: 2026-01
================================================================================
"""

import os
import sys
import json
import random
import math
import hashlib
import numpy as np
import pandas as pd
from PIL import Image
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Union, Set, Any
from dataclasses import dataclass, asdict, field
from tqdm import tqdm
from collections import defaultdict
from datetime import datetime
from enum import Enum
import re


# ============================================================================
# 配置模块
# ============================================================================

class QAType(Enum):
    """QA类型枚举"""
    NORMAL = "normal"                    # 正常可回答问题
    IMPOSSIBLE_OBVIOUS = "impossible_obvious"    # 明显不可能（血糖、药物等）
    IMPOSSIBLE_BOUNDARY = "impossible_boundary"  # 边界模糊（年龄推断等）
    UNCERTAINTY = "uncertainty"          # 需要表达不确定性的问题
    CONSISTENCY = "consistency"          # 一致性问题组
    DESCRIPTIVE = "descriptive"          # 描述性问题


class Difficulty(Enum):
    """难度等级"""
    EASY = "easy"
    MEDIUM = "medium"
    HARD = "hard"


@dataclass
class QAConfig:
    """QA生成配置 - 集中管理所有参数"""
    
    # 路径配置
    manifest_path: str = ""
    output_dir: str = ""
    
    # 数据配比 (百分比)
    ratio_normal: float = 0.60
    ratio_consistency: float = 0.15
    ratio_impossible: float = 0.10
    ratio_uncertainty: float = 0.08
    ratio_descriptive: float = 0.07
    
    # 不可能问题细分
    impossible_obvious_ratio: float = 0.70  # 明显不可能
    impossible_boundary_ratio: float = 0.30  # 边界模糊
    
    # 一致性组配置
    consistency_group_size: int = 5  # 每组问题数
    
    # 语言多样化
    language_variants_per_template: int = 5
    
    # 正常值范围
    faz_normal_range: Tuple[float, float] = (0.20, 0.40)
    faz_mean: float = 0.28
    faz_std: float = 0.08
    vd_normal_range: Tuple[float, float] = (42.0, 52.0)
    vd_mean: float = 48.0
    vd_std: float = 4.0
    
    # 数值边界（用于异常检测）
    faz_absolute_min: float = 0.05
    faz_absolute_max: float = 1.50
    vd_absolute_min: float = 15.0
    vd_absolute_max: float = 70.0
    
    # 随机种子
    seed: int = 42
    
    def __post_init__(self):
        # 验证配比总和
        total = (self.ratio_normal + self.ratio_consistency + 
                 self.ratio_impossible + self.ratio_uncertainty + 
                 self.ratio_descriptive)
        assert abs(total - 1.0) < 0.01, f"配比总和应为1.0，当前为{total}"


@dataclass
class QAPair:
    """单个QA对 - 增强版数据结构"""
    sid: int
    subset: str
    image_path: str
    question: str
    answer: str
    question_type: str          # QAType的值
    difficulty: str             # Difficulty的值
    data_source: str            # "computed" / "template_only" / "impossible"
    has_numerical: bool         # 答案是否包含数值
    
    # v4新增字段
    qa_category: str = ""       # 更细粒度的分类
    consistency_group_id: str = ""  # 一致性组ID（如果属于某个组）
    language_variant_id: int = 0    # 语言变体ID
    template_id: str = ""       # 模板ID，用于去重
    
    def to_dict(self) -> Dict:
        """转换为字典"""
        return asdict(self)


@dataclass 
class ConsistencyGroup:
    """一致性问题组"""
    group_id: str
    sid: int
    image_path: str
    base_question_type: str     # 原始问题类型（如faz_area）
    questions: List[str]        # 不同问法
    answer_template: str        # 答案模板（数值相同）
    numerical_values: Dict[str, Any]  # 需要填充的数值


# ============================================================================
# 特征提取模块 (继承自v3，略有增强)
# ============================================================================

class PILFeatureExtractor:
    """使用PIL提取OCTA特征 - 增强版"""
    
    def __init__(self):
        self.pixel_size = {
            'OCTA_6mm': 6.0 / 400,
            'OCTA_3mm': 3.0 / 304,
        }
    
    def compute_faz_metrics(self, faz_mask: np.ndarray, subset: str) -> Dict:
        """计算FAZ指标"""
        pixel_size = self.pixel_size.get(subset, 0.015)
        
        binary = (faz_mask > 127).astype(np.uint8)
        area_pixels = np.sum(binary)
        area_mm2 = area_pixels * (pixel_size ** 2)
        
        # 周长计算
        padded = np.pad(binary, 1, mode='constant', constant_values=0)
        neighbors = (
            padded[:-2, 1:-1] + padded[2:, 1:-1] +
            padded[1:-1, :-2] + padded[1:-1, 2:]
        )
        boundary = binary * (neighbors < 4)
        perimeter_pixels = np.sum(boundary)
        perimeter_mm = perimeter_pixels * pixel_size
        
        # 圆度
        if perimeter_pixels > 0:
            circularity = 4 * math.pi * area_pixels / (perimeter_pixels ** 2)
            circularity = min(circularity, 1.0)
        else:
            circularity = 0.8
        
        # 轴比（长短轴比）
        if area_pixels > 100:
            y_coords, x_coords = np.where(binary > 0)
            if len(x_coords) > 10:
                try:
                    cov = np.cov(x_coords, y_coords)
                    eigenvalues = np.linalg.eigvalsh(cov)
                    if eigenvalues.min() > 0:
                        axis_ratio = math.sqrt(eigenvalues.max() / eigenvalues.min())
                    else:
                        axis_ratio = 1.0
                except:
                    axis_ratio = 1.0
            else:
                axis_ratio = 1.0
        else:
            axis_ratio = 1.1
        
        return {
            'area_mm2': round(area_mm2, 4),
            'perimeter_mm': round(perimeter_mm, 3),
            'circularity': round(circularity, 3),
            'axis_ratio': round(min(axis_ratio, 3.0), 2)
        }
    
    def compute_vessel_density(self, vessel_mask: np.ndarray, 
                               faz_mask: Optional[np.ndarray] = None) -> Dict:
        """计算血管密度"""
        binary = (vessel_mask > 127).astype(np.float32)
        total_density = np.mean(binary) * 100
        
        h, w = binary.shape
        center_y, center_x = h // 2, w // 2
        r1, r2 = h // 8, h // 4
        
        y, x = np.ogrid[:h, :w]
        dist = np.sqrt((x - center_x)**2 + (y - center_y)**2)
        
        parafoveal_mask = (dist > r1) & (dist < r2)
        peripheral_mask = dist >= r2
        
        parafoveal_density = np.mean(binary[parafoveal_mask]) * 100 if np.sum(parafoveal_mask) > 0 else total_density
        peripheral_density = np.mean(binary[peripheral_mask]) * 100 if np.sum(peripheral_mask) > 0 else total_density
        
        return {
            'total_density': round(total_density, 1),
            'parafoveal_density': round(parafoveal_density, 1),
            'peripheral_density': round(peripheral_density, 1)
        }


# ============================================================================
# 语言多样化模块
# ============================================================================

class LanguageVariator:
    """语言多样化生成器 - 本地实现，不需要API"""
    
    def __init__(self, seed: int = 42):
        random.seed(seed)
        self._build_variation_maps()
    
    def _build_variation_maps(self):
        """构建同义表达映射"""
        
        # 问题变体
        self.question_variants = {
            # FAZ面积问题
            "faz_area": [
                "What is the FAZ area in this image?",
                "Measure the foveal avascular zone area.",
                "How large is the FAZ?",
                "Report the FAZ area measurement.",
                "What is the size of the central avascular zone?",
                "Calculate the FAZ area from this OCTA image.",
                "Determine the foveal avascular zone dimensions.",
                "What does the FAZ area measure in this scan?",
            ],
            # FAZ形态问题
            "faz_morphology": [
                "Describe the FAZ morphology.",
                "What is the shape of the foveal avascular zone?",
                "Assess the FAZ contour regularity.",
                "Evaluate the FAZ morphological characteristics.",
                "How would you describe the FAZ shape?",
            ],
            # 血管密度问题
            "vessel_density": [
                "What is the vessel density in this image?",
                "Measure the vascular density.",
                "Report the capillary density percentage.",
                "What is the perfusion density in this OCTA?",
                "Calculate the vessel density from this scan.",
                "Determine the vascular perfusion level.",
            ],
            # 综合评估问题
            "overall_assessment": [
                "What is your overall assessment of this OCTA image?",
                "Provide a comprehensive evaluation of this scan.",
                "Give an overall interpretation of this OCTA.",
                "Summarize the findings in this OCTA image.",
                "What are your conclusions from this image?",
            ],
            # 糖尿病视网膜病变问题
            "diabetic_retinopathy": [
                "Are there any signs of diabetic retinopathy?",
                "Does this image show evidence of DR?",
                "Evaluate this image for diabetic changes.",
                "Is there diabetic macular ischemia present?",
                "Assess for diabetic retinopathy features.",
            ],
        }
        
        # 答案前缀变体
        self.answer_prefixes = {
            "faz_area": [
                "The FAZ area is {faz_area} mm².",
                "The measured FAZ area is {faz_area} mm².",
                "FAZ measurement: {faz_area} mm².",
                "The foveal avascular zone measures {faz_area} mm².",
                "The FAZ area in this image is {faz_area} mm².",
            ],
            "vessel_density": [
                "The vessel density is {vd}%.",
                "The measured vessel density is {vd}%.",
                "Vessel density: {vd}%.",
                "The vascular density measures {vd}%.",
                "The capillary perfusion density is {vd}%.",
            ],
        }
        
        # 解释性短语变体
        self.interpretation_variants = {
            "normal": [
                "This falls within the normal range.",
                "This is within normal limits.",
                "This measurement is typical for healthy eyes.",
                "This value is within the expected range.",
                "No abnormality is suggested by this measurement.",
            ],
            "enlarged_faz": [
                "This is above the typical range, suggesting possible ischemia.",
                "This enlarged FAZ may indicate macular ischemia.",
                "The increased FAZ size warrants clinical attention.",
                "FAZ enlargement of this degree may suggest capillary dropout.",
                "This exceeds normal values and may indicate pathology.",
            ],
            "reduced_faz": [
                "This is below the typical range, which may represent normal variation.",
                "A smaller FAZ is generally not clinically concerning.",
                "This reduced FAZ size is likely a normal anatomical variant.",
                "The small FAZ area typically does not indicate pathology.",
            ],
            "reduced_vd": [
                "This reduced density may indicate capillary dropout.",
                "The decreased vessel density suggests possible ischemia.",
                "This level of reduced perfusion warrants further evaluation.",
                "Capillary dropout may be present given this density.",
            ],
            "normal_vd": [
                "The vessel density appears adequate.",
                "This density is within the normal range.",
                "No significant capillary dropout is suggested.",
                "The vascular perfusion appears normal.",
            ],
        }
        
        # 临床建议变体
        self.recommendation_variants = {
            "normal_findings": [
                "No specific intervention needed based on current findings.",
                "Routine follow-up as clinically indicated.",
                "Continue standard monitoring protocol.",
                "No immediate concerns requiring intervention.",
            ],
            "abnormal_findings": [
                "Close monitoring and correlation with clinical findings recommended.",
                "Further evaluation and follow-up imaging advised.",
                "Recommend correlation with fundus examination.",
                "Consider more frequent monitoring intervals.",
            ],
            "uncertain": [
                "Clinical correlation is recommended for definitive assessment.",
                "Further evaluation may be warranted depending on clinical context.",
                "Consider additional testing to clarify findings.",
            ],
        }
    
    def get_question_variants(self, question_type: str, n: int = 5) -> List[str]:
        """获取问题变体"""
        variants = self.question_variants.get(question_type, [])
        if len(variants) <= n:
            return variants
        return random.sample(variants, n)
    
    def get_answer_prefix(self, answer_type: str) -> str:
        """获取随机答案前缀"""
        prefixes = self.answer_prefixes.get(answer_type, [])
        return random.choice(prefixes) if prefixes else ""
    
    def get_interpretation(self, interp_type: str) -> str:
        """获取随机解释性短语"""
        variants = self.interpretation_variants.get(interp_type, [])
        return random.choice(variants) if variants else ""
    
    def get_recommendation(self, rec_type: str) -> str:
        """获取随机临床建议"""
        variants = self.recommendation_variants.get(rec_type, [])
        return random.choice(variants) if variants else ""
    
    def paraphrase_answer(self, original: str, category: str) -> str:
        """对答案进行同义改写（保持数值不变）"""
        # 提取数值
        numbers = re.findall(r'(\d+\.?\d*)\s*(mm²|%|mm)', original)
        
        # 根据类别选择变体
        if category == "faz" and numbers:
            prefix = self.get_answer_prefix("faz_area")
            # 保持原有数值
            if "normal" in original.lower():
                suffix = self.get_interpretation("normal")
            elif "enlarged" in original.lower() or "above" in original.lower():
                suffix = self.get_interpretation("enlarged_faz")
            else:
                suffix = self.get_interpretation("reduced_faz")
            
            # 组合新答案（保持数值）
            for num, unit in numbers:
                prefix = prefix.replace(f"{{faz_area}}", num)
            return f"{prefix} {suffix}"
        
        return original


# ============================================================================
# 不可能问题模板
# ============================================================================

class ImpossibleQuestionTemplates:
    """不可能问题模板 - 教模型说"我无法判断" """
    
    def __init__(self):
        self.templates = self._build_templates()
    
    def _build_templates(self) -> Dict[str, List[Dict]]:
        """构建不可能问题模板"""
        return {
            # ==================== 明显不可能 (70%) ====================
            "laboratory_values": [
                {
                    "q": "What is the patient's blood glucose level?",
                    "a": "Blood glucose level cannot be determined from OCTA imaging. OCTA visualizes retinal blood flow patterns and vascular structures, not blood chemistry. Blood glucose measurement requires laboratory testing such as fasting glucose or HbA1c assay.",
                    "category": "obvious",
                    "diff": "easy"
                },
                {
                    "q": "What is the patient's HbA1c level?",
                    "a": "HbA1c (glycated hemoglobin) level cannot be determined from OCTA imaging. While OCTA can reveal retinal vascular changes associated with diabetes, it cannot measure blood glucose control. HbA1c requires a blood test.",
                    "category": "obvious",
                    "diff": "easy"
                },
                {
                    "q": "What are the patient's cholesterol levels?",
                    "a": "Cholesterol levels cannot be assessed from OCTA imaging. OCTA captures retinal vascular morphology and blood flow, not lipid profiles. Cholesterol measurement requires a lipid panel blood test.",
                    "category": "obvious",
                    "diff": "easy"
                },
                {
                    "q": "What is the patient's creatinine level?",
                    "a": "Creatinine level and kidney function cannot be determined from OCTA imaging. While diabetic nephropathy and retinopathy can coexist, OCTA cannot assess renal function. Kidney function tests require blood and urine analysis.",
                    "category": "obvious",
                    "diff": "medium"
                },
                {
                    "q": "What is the patient's intraocular pressure?",
                    "a": "Intraocular pressure (IOP) cannot be measured from OCTA imaging. OCTA visualizes retinal vasculature, while IOP measurement requires tonometry. These are complementary but distinct examinations.",
                    "category": "obvious",
                    "diff": "easy"
                },
            ],
            
            "medication_history": [
                {
                    "q": "What medication is the patient currently taking?",
                    "a": "Medication history cannot be determined from OCTA imaging. While certain medications may affect retinal vasculature over time, specific drug information requires access to the patient's medical records or direct inquiry.",
                    "category": "obvious",
                    "diff": "easy"
                },
                {
                    "q": "Is the patient on anti-VEGF therapy?",
                    "a": "Current anti-VEGF treatment status cannot be definitively determined from a single OCTA image. While treatment effects may be visible in serial imaging, medication history requires clinical records. I can describe the current vascular appearance if helpful.",
                    "category": "obvious",
                    "diff": "medium"
                },
                {
                    "q": "What is the patient's insulin dosage?",
                    "a": "Insulin dosage cannot be determined from OCTA imaging. OCTA provides information about retinal vascular structure and perfusion, not pharmacological management. Medication dosing requires clinical records.",
                    "category": "obvious",
                    "diff": "easy"
                },
                {
                    "q": "Does the patient have any drug allergies?",
                    "a": "Drug allergy information cannot be obtained from OCTA imaging. Allergy history requires patient interview or medical record review and is not assessable from retinal imaging.",
                    "category": "obvious",
                    "diff": "easy"
                },
            ],
            
            "patient_history": [
                {
                    "q": "What is the patient's family history of eye disease?",
                    "a": "Family history cannot be determined from OCTA imaging. While certain conditions have hereditary components, family history information requires patient interview or medical records, not imaging analysis.",
                    "category": "obvious",
                    "diff": "easy"
                },
                {
                    "q": "How long has the patient had diabetes?",
                    "a": "Duration of diabetes cannot be determined from OCTA imaging alone. While the severity of diabetic retinopathy may correlate with disease duration, the specific timeline requires clinical history.",
                    "category": "obvious",
                    "diff": "medium"
                },
                {
                    "q": "Has the patient had previous eye surgery?",
                    "a": "Prior surgical history cannot be reliably determined from this OCTA image alone. While some surgical changes may be visible, definitive surgical history requires medical records.",
                    "category": "obvious",
                    "diff": "medium"
                },
                {
                    "q": "When did the patient's symptoms begin?",
                    "a": "Symptom onset timing cannot be determined from OCTA imaging. OCTA captures current anatomical status but cannot establish temporal symptom history. This information requires patient interview.",
                    "category": "obvious",
                    "diff": "easy"
                },
            ],
            
            "vital_signs": [
                {
                    "q": "Does the patient have hypertension?",
                    "a": "Hypertension cannot be directly diagnosed from OCTA imaging. While chronic hypertension may cause vascular changes visible on OCTA, a definitive diagnosis requires blood pressure measurement and clinical evaluation.",
                    "category": "obvious",
                    "diff": "medium"
                },
                {
                    "q": "What is the patient's blood pressure?",
                    "a": "Blood pressure cannot be measured from OCTA imaging. OCTA visualizes retinal vasculature but cannot quantify systemic blood pressure, which requires sphygmomanometry.",
                    "category": "obvious",
                    "diff": "easy"
                },
                {
                    "q": "What is the patient's heart rate?",
                    "a": "Heart rate cannot be determined from OCTA imaging. OCTA captures static vessel morphology and does not measure cardiovascular parameters. Heart rate requires pulse measurement or ECG.",
                    "category": "obvious",
                    "diff": "easy"
                },
            ],
            
            "other_examinations": [
                {
                    "q": "What does the patient's visual field test show?",
                    "a": "Visual field test results cannot be determined from OCTA imaging. OCTA provides structural vascular information, while visual field testing assesses functional vision through perimetry. These are complementary but separate examinations.",
                    "category": "obvious",
                    "diff": "easy"
                },
                {
                    "q": "What is the patient's visual acuity?",
                    "a": "Visual acuity cannot be determined from OCTA imaging alone. While vascular abnormalities may correlate with vision changes, specific acuity measurement requires refraction and chart testing.",
                    "category": "obvious",
                    "diff": "easy"
                },
                {
                    "q": "What does the fluorescein angiography show?",
                    "a": "Fluorescein angiography findings cannot be inferred from OCTA alone. While both modalities image retinal vasculature, FA provides different information including leakage patterns. Separate FA examination is required.",
                    "category": "obvious",
                    "diff": "medium"
                },
            ],
            
            "lifestyle_factors": [
                {
                    "q": "Is this patient a smoker?",
                    "a": "Smoking status cannot be determined from OCTA imaging. While smoking may affect retinal vasculature over time, current smoking status requires patient history. I can only describe the observed vascular patterns.",
                    "category": "obvious",
                    "diff": "easy"
                },
                {
                    "q": "What is the patient's occupation?",
                    "a": "Patient occupation cannot be determined from OCTA imaging. Occupational information requires patient interview and is not assessable from retinal imaging.",
                    "category": "obvious",
                    "diff": "easy"
                },
                {
                    "q": "What is the patient's diet like?",
                    "a": "Dietary habits cannot be assessed from OCTA imaging. While nutrition may affect systemic and ocular health, specific dietary information requires patient interview.",
                    "category": "obvious",
                    "diff": "easy"
                },
            ],
            
            # ==================== 边界模糊 (30%) ====================
            "age_inference": [
                {
                    "q": "What is the patient's age?",
                    "a": "While certain OCTA parameters such as FAZ area and vessel density show age-related trends, precise age cannot be reliably determined from imaging alone. The observed findings are consistent with a broad age range, but definitive age requires clinical records. Age-related normative data should be interpreted cautiously.",
                    "category": "boundary",
                    "diff": "medium"
                },
                {
                    "q": "Is this patient elderly or young?",
                    "a": "Age categorization from OCTA alone is unreliable. While some vascular characteristics change with age (such as decreased vessel density and increased FAZ area), there is substantial individual variation. The current image shows features that could be seen across multiple age groups.",
                    "category": "boundary",
                    "diff": "medium"
                },
            ],
            
            "prognosis_prediction": [
                {
                    "q": "Will this patient develop diabetic retinopathy?",
                    "a": "Predicting future disease development from a single OCTA scan is not reliable. While current findings may indicate risk factors, DR progression depends on multiple variables including glycemic control, blood pressure, disease duration, and genetic factors. Regular monitoring rather than single-timepoint prediction is recommended.",
                    "category": "boundary",
                    "diff": "hard"
                },
                {
                    "q": "Will this patient's vision deteriorate?",
                    "a": "Visual prognosis cannot be reliably predicted from a single OCTA image. While current vascular status provides some prognostic information, vision outcomes depend on multiple factors including treatment, systemic health management, and individual variation. Serial imaging and comprehensive evaluation are needed for prognostication.",
                    "category": "boundary",
                    "diff": "hard"
                },
                {
                    "q": "How quickly will the disease progress?",
                    "a": "Rate of disease progression cannot be determined from a single OCTA examination. Progression rates vary significantly among individuals and depend on treatment adherence, systemic control, and other factors. Longitudinal imaging is required to assess progression.",
                    "category": "boundary",
                    "diff": "hard"
                },
            ],
            
            "treatment_decisions": [
                {
                    "q": "Should this patient receive anti-VEGF injection?",
                    "a": "Treatment decisions require comprehensive clinical evaluation beyond OCTA findings alone. While OCTA provides valuable vascular information, treatment recommendations must consider visual acuity, OCT findings, patient symptoms, systemic health, and clinical judgment. I can describe the OCTA findings, but therapeutic decisions should be made by the treating physician.",
                    "category": "boundary",
                    "diff": "hard"
                },
                {
                    "q": "Does this patient need laser treatment?",
                    "a": "Laser treatment decisions cannot be made from OCTA imaging alone. Such decisions require integration of clinical examination, visual function, OCT, and sometimes fluorescein angiography findings. OCTA provides supportive vascular information but is not sufficient for treatment planning.",
                    "category": "boundary",
                    "diff": "hard"
                },
                {
                    "q": "Should this patient be referred to a retina specialist?",
                    "a": "Referral decisions depend on comprehensive clinical context beyond OCTA findings. While I can identify concerning vascular features, appropriate referral pathways depend on local practice patterns, patient access, clinical urgency, and practitioner scope. The observed findings should be interpreted within the full clinical picture.",
                    "category": "boundary",
                    "diff": "hard"
                },
            ],
            
            "exact_diagnosis": [
                {
                    "q": "Does this patient definitely have diabetic retinopathy?",
                    "a": "A definitive diagnosis of diabetic retinopathy cannot be made from OCTA alone. While OCTA can reveal microvascular changes suggestive of DR, diagnosis requires correlation with clinical examination, patient history of diabetes, and often additional imaging. The current findings show {assessment_placeholder}, but clinical correlation is essential.",
                    "category": "boundary",
                    "diff": "hard"
                },
                {
                    "q": "What is the exact stage of this patient's disease?",
                    "a": "Precise disease staging from OCTA alone has limitations. While OCTA provides quantitative vascular metrics, standard staging systems (such as ETDRS for DR) were developed using clinical examination and fundus photography. OCTA findings should supplement rather than replace standard staging approaches.",
                    "category": "boundary",
                    "diff": "hard"
                },
            ],
            
            "contralateral_eye": [
                {
                    "q": "What does the other eye look like?",
                    "a": "The contralateral eye cannot be assessed from this single image. Each eye requires separate imaging and evaluation. While bilateral disease patterns may correlate, the status of the fellow eye must be determined from its own examination.",
                    "category": "boundary",
                    "diff": "easy"
                },
            ],
        }
    
    def get_all_templates(self) -> List[Tuple[str, Dict]]:
        """获取所有模板，返回(类别, 模板字典)元组列表"""
        result = []
        for category, templates in self.templates.items():
            for t in templates:
                result.append((category, t))
        return result
    
    def get_templates_by_category(self, category: str) -> List[Tuple[str, Dict]]:
        """按类别获取模板"""
        if category == "obvious":
            return [(k, t) for k, templates in self.templates.items() 
                    for t in templates if t.get("category") == "obvious"]
        elif category == "boundary":
            return [(k, t) for k, templates in self.templates.items() 
                    for t in templates if t.get("category") == "boundary"]
        return []


# ============================================================================
# 正常问题模板 (继承自v3，增强语言多样性)
# ============================================================================

class NormalQuestionTemplates:
    """正常可回答问题模板"""
    
    def __init__(self, language_variator: LanguageVariator):
        self.variator = language_variator
        self.templates = self._build_templates()
    
    def _build_templates(self) -> Dict[str, List[Dict]]:
        """构建正常问题模板"""
        return {
            # ========== 通用描述类（不需要数值）==========
            'general_description': [
                {
                    'q': "What imaging modality is this?",
                    'a': "This is an OCTA (optical coherence tomography angiography) image, specifically a {subset} scan. OCTA is a non-invasive imaging technique that visualizes blood flow in the retinal and choroidal vasculature without the need for dye injection.",
                    'diff': 'easy',
                    'needs_numerical': False,
                    'variants': [
                        "What type of medical image is this?",
                        "Identify the imaging modality used here.",
                        "What kind of retinal scan is this?",
                    ]
                },
                {
                    'q': "Which retinal layer is visualized here?",
                    'a': "This image displays the superficial retinal layers from the internal limiting membrane (ILM) to the outer plexiform layer (OPL). This layer contains the superficial capillary plexus (SCP), which is clinically important for assessing microvascular changes in diabetic retinopathy and other vascular diseases.",
                    'diff': 'medium',
                    'needs_numerical': False,
                    'variants': [
                        "What retinal slab is shown in this image?",
                        "Which layer of the retina does this represent?",
                        "Identify the retinal layer displayed.",
                    ]
                },
                {
                    'q': "What is the foveal avascular zone and why is it important?",
                    'a': "The foveal avascular zone (FAZ) is the capillary-free area at the center of the macula. It exists to minimize light scatter and optimize visual acuity by allowing photons to reach the foveal cone photoreceptors without interference from overlying blood vessels. FAZ enlargement or irregularity can indicate macular ischemia in conditions such as diabetic retinopathy.",
                    'diff': 'easy',
                    'needs_numerical': False,
                    'variants': [
                        "Explain the clinical significance of the FAZ.",
                        "Why is the foveal avascular zone clinically relevant?",
                        "What does the FAZ represent and why do we measure it?",
                    ]
                },
                {
                    'q': "What scan protocol was used for this image?",
                    'a': "This is a {subset} OCTA scan, covering {scan_area} centered on the fovea. This protocol provides {resolution_desc} and is {protocol_use}.",
                    'diff': 'easy',
                    'needs_numerical': False,
                    'variants': [
                        "What OCTA scan size is this?",
                        "Identify the scan protocol parameters.",
                        "What field of view was used?",
                    ]
                },
                {
                    'q': "Which en-face slab is displayed?",
                    'a': "This image shows the ILM-OPL (superficial) slab, which captures blood flow from the internal limiting membrane to the outer plexiform layer. This slab visualizes the superficial capillary plexus, which is the most commonly affected layer in diabetic retinopathy.",
                    'diff': 'easy',
                    'needs_numerical': False,
                    'variants': [
                        "What depth range does this en-face image represent?",
                        "Which retinal slab segmentation is shown?",
                    ]
                },
                {
                    'q': "Describe the general vascular pattern in this image.",
                    'a': "This OCTA image shows the retinal microvasculature with the characteristic radial pattern emanating from the foveal center. The central FAZ appears as a dark avascular region, surrounded by the perifoveal capillary network. The vessel caliber decreases from larger arterioles and venules to the finest capillaries approaching the FAZ.",
                    'diff': 'medium',
                    'needs_numerical': False,
                    'variants': [
                        "What vascular features are visible in this scan?",
                        "Describe the vessel architecture shown here.",
                    ]
                },
            ],
            
            # ========== FAZ定量分析（需要数值）==========
            'faz_quantitative': [
                {
                    'q': "What is the FAZ area in this image?",
                    'a': "The foveal avascular zone (FAZ) area is {faz_area} mm². {faz_interp}",
                    'diff': 'easy',
                    'needs_numerical': True,
                    'variants': [
                        "Measure the foveal avascular zone area.",
                        "What is the size of the FAZ?",
                        "Report the FAZ area measurement.",
                        "Calculate the FAZ area from this image.",
                    ]
                },
                {
                    'q': "Describe this OCTA image with quantitative measurements.",
                    'a': "This is a {subset} OCTA en-face projection showing the superficial capillary plexus. The FAZ area measures {faz_area} mm² with a circularity of {circ}. The overall vessel density is {vd}%. {overall_assessment}",
                    'diff': 'medium',
                    'needs_numerical': True,
                    'variants': [
                        "Provide a quantitative description of this OCTA scan.",
                        "What are the key measurements in this image?",
                    ]
                },
                {
                    'q': "Measure and interpret the FAZ morphology.",
                    'a': "FAZ measurements: Area = {faz_area} mm², Perimeter = {faz_peri} mm, Circularity index = {circ}, Axis ratio = {axis}. The circularity of {circ} indicates {circ_desc}, while the axis ratio of {axis} suggests {axis_desc}.",
                    'diff': 'medium',
                    'needs_numerical': True,
                    'variants': [
                        "Analyze the FAZ shape and dimensions.",
                        "What do the FAZ morphological parameters show?",
                    ]
                },
                {
                    'q': "Is the FAZ size within normal limits?",
                    'a': "The FAZ area of {faz_area} mm² {normal_compare}. Normal FAZ area typically ranges from 0.20 to 0.40 mm² in healthy adults, though there is significant individual variation. {clinical_note}",
                    'diff': 'medium',
                    'needs_numerical': True,
                    'variants': [
                        "Is this FAZ area normal or abnormal?",
                        "How does this FAZ compare to normal values?",
                    ]
                },
                {
                    'q': "Evaluate the FAZ circularity and what it indicates.",
                    'a': "The FAZ circularity index is {circ}. A value of 1.0 indicates a perfectly circular FAZ. The current value of {circ} indicates {circ_desc}. {circ_clinical}",
                    'diff': 'medium',
                    'needs_numerical': True,
                    'variants': [
                        "What does the FAZ shape tell us?",
                        "Assess the regularity of the FAZ contour.",
                    ]
                },
            ],
            
            # ========== 血管密度分析（需要数值）==========
            'vessel_density': [
                {
                    'q': "What is the vessel density in this image?",
                    'a': "The overall vessel density is {vd}%. {vd_interp} Normal vessel density in the superficial capillary plexus typically ranges from 45-52% in healthy eyes.",
                    'diff': 'easy',
                    'needs_numerical': True,
                    'variants': [
                        "Measure the vascular density.",
                        "What is the capillary perfusion density?",
                        "Report the vessel density percentage.",
                    ]
                },
                {
                    'q': "Compare vessel density across different macular regions.",
                    'a': "Regional vessel density analysis: Parafoveal region = {para_vd}%, Peripheral region = {peri_vd}%. {regional_compare} The parafoveal region typically shows the highest density as it contains the densest capillary network.",
                    'diff': 'medium',
                    'needs_numerical': True,
                    'variants': [
                        "What are the regional vessel density values?",
                        "Analyze the spatial distribution of vessel density.",
                    ]
                },
                {
                    'q': "Is there evidence of capillary nonperfusion?",
                    'a': "With a vessel density of {vd}%, {dropout_assess}. Capillary nonperfusion is typically indicated by vessel density below 40% in the superficial plexus. {dropout_clinical}",
                    'diff': 'hard',
                    'needs_numerical': True,
                    'variants': [
                        "Are there signs of capillary dropout?",
                        "Assess for areas of nonperfusion.",
                    ]
                },
            ],
            
            # ========== 临床评估（需要数值）==========
            'clinical_assessment': [
                {
                    'q': "What is your overall assessment of this OCTA image?",
                    'a': "Based on FAZ area of {faz_area} mm², vessel density of {vd}%, and FAZ circularity of {circ}: {overall_assessment} {clinical_recommendation}",
                    'diff': 'hard',
                    'needs_numerical': True,
                    'variants': [
                        "Provide a comprehensive evaluation of this scan.",
                        "Summarize the key findings in this OCTA.",
                    ]
                },
                {
                    'q': "Are there any signs of diabetic retinopathy?",
                    'a': "{dr_assessment}",
                    'diff': 'hard',
                    'needs_numerical': True,
                    'variants': [
                        "Evaluate this image for diabetic changes.",
                        "Is there evidence of diabetic maculopathy?",
                    ]
                },
                {
                    'q': "Based on the quantitative findings, what is your differential diagnosis?",
                    'a': "Based on FAZ area of {faz_area} mm², vessel density of {vd}%, and FAZ circularity of {circ}, the differential diagnosis includes: {differential}. {diff_rationale}",
                    'diff': 'hard',
                    'needs_numerical': True,
                    'variants': [
                        "What conditions could explain these findings?",
                        "List possible diagnoses based on these measurements.",
                    ]
                },
                {
                    'q': "What follow-up would you recommend based on these findings?",
                    'a': "Given the FAZ area of {faz_area} mm² and vessel density of {vd}%: {followup_rec}",
                    'diff': 'hard',
                    'needs_numerical': True,
                    'variants': [
                        "What monitoring interval would you suggest?",
                        "What is the recommended follow-up plan?",
                    ]
                },
            ],
            
            # ========== 比较分析（需要数值）==========
            'comparative': [
                {
                    'q': "How do these measurements compare to normative data?",
                    'a': "Comparing to published normative data: FAZ area of {faz_area} mm² {faz_norm_compare} (normal: 0.25±0.10 mm²). Vessel density of {vd}% {vd_norm_compare} (normal: 48±4%). {overall_norm_assessment}",
                    'diff': 'medium',
                    'needs_numerical': True,
                    'variants': [
                        "Are these values within population norms?",
                        "Compare these findings to reference values.",
                    ]
                },
            ],
        }
    
    def get_all_templates(self) -> List[Tuple[str, Dict]]:
        """获取所有模板"""
        result = []
        for category, templates in self.templates.items():
            for t in templates:
                result.append((category, t))
        return result
    
    def get_templates_by_numerical_requirement(self, needs_numerical: bool) -> List[Tuple[str, Dict]]:
        """按是否需要数值获取模板"""
        return [(cat, t) for cat, t in self.get_all_templates() 
                if t.get('needs_numerical', True) == needs_numerical]


# ============================================================================
# 不确定性表达模板
# ============================================================================

class UncertaintyTemplates:
    """不确定性表达模板 - 对于边界情况的合理回答"""
    
    def __init__(self):
        self.templates = self._build_templates()
    
    def _build_templates(self) -> Dict[str, List[Dict]]:
        """构建不确定性模板"""
        return {
            'borderline_faz': [
                {
                    'q': "Is this FAZ area clinically significant?",
                    'a': "The FAZ area of {faz_area} mm² falls near the boundary of normal range (0.20-0.40 mm²). Clinical significance depends on: 1) comparison with previous imaging, 2) correlation with visual symptoms, 3) presence of other pathological features, and 4) the patient's age and refractive status. In isolation, this borderline value requires clinical judgment.",
                    'diff': 'hard',
                    'needs_numerical': True,
                },
                {
                    'q': "Should I be concerned about this FAZ measurement?",
                    'a': "The FAZ area of {faz_area} mm² with circularity of {circ} warrants consideration but not definitive concern from imaging alone. FAZ measurements show individual variation and can be affected by image quality and segmentation. Clinical correlation with symptoms, prior imaging, and comprehensive examination will help determine significance.",
                    'diff': 'hard',
                    'needs_numerical': True,
                },
            ],
            
            'borderline_vd': [
                {
                    'q': "Does this vessel density indicate pathology?",
                    'a': "The vessel density of {vd}% approaches the lower limit of normal (typically 45-52%). This could represent: early microvascular changes, normal individual variation, or artifact from image quality. {vd_uncertainty_assessment} Serial imaging and clinical correlation are recommended before concluding pathology.",
                    'diff': 'hard',
                    'needs_numerical': True,
                },
            ],
            
            'diagnostic_uncertainty': [
                {
                    'q': "Is this diabetic retinopathy or normal aging?",
                    'a': "Distinguishing early diabetic changes from age-related microvascular alterations can be challenging on OCTA. The current findings of FAZ area {faz_area} mm² and vessel density {vd}% are {finding_assessment}. Without confirmed diabetes history and comparison with age-matched normative data, definitive attribution is not possible. Both conditions can cause similar appearances.",
                    'diff': 'hard',
                    'needs_numerical': True,
                },
                {
                    'q': "Can you definitively diagnose the condition?",
                    'a': "OCTA provides valuable structural and quantitative information but has limitations for definitive diagnosis. The current measurements (FAZ: {faz_area} mm², VD: {vd}%) are {finding_assessment}. However, diagnosis requires integration with clinical history, examination findings, and often additional imaging modalities. OCTA should be considered one component of comprehensive evaluation.",
                    'diff': 'hard',
                    'needs_numerical': True,
                },
            ],
            
            'image_quality_uncertainty': [
                {
                    'q': "How confident are you in these measurements?",
                    'a': "OCTA measurements have inherent variability of approximately ±5-10% due to factors including: image quality, scan centering, segmentation accuracy, and patient factors (media opacity, fixation). The reported values (FAZ: {faz_area} mm², VD: {vd}%) should be interpreted with this variability in mind. Consistent findings across multiple scans increase confidence.",
                    'diff': 'medium',
                    'needs_numerical': True,
                },
            ],
            
            'prognostic_uncertainty': [
                {
                    'q': "What is the prognosis based on these findings?",
                    'a': "Prognostication from a single OCTA scan has significant limitations. While the current findings (FAZ: {faz_area} mm², VD: {vd}%) provide baseline information, prognosis depends on: disease etiology, systemic health management, treatment response, and rate of change over time. Serial imaging is essential for meaningful prognostic assessment.",
                    'diff': 'hard',
                    'needs_numerical': True,
                },
            ],
        }
    
    def get_all_templates(self) -> List[Tuple[str, Dict]]:
        """获取所有模板"""
        result = []
        for category, templates in self.templates.items():
            for t in templates:
                result.append((category, t))
        return result


# ============================================================================
# 一致性问题组生成器
# ============================================================================

class ConsistencyGroupGenerator:
    """一致性问题组生成器 - 同图不同问法，数值必须一致"""
    
    def __init__(self, group_size: int = 5):
        self.group_size = group_size
        self.groups = self._build_groups()
    
    def _build_groups(self) -> Dict[str, Dict]:
        """构建一致性问题组模板"""
        return {
            # FAZ面积一致性组
            'faz_area_group': {
                'questions': [
                    "What is the FAZ area in this image?",
                    "Measure the foveal avascular zone.",
                    "How large is the FAZ?",
                    "Report the FAZ area measurement.",
                    "What is the size of the central avascular zone?",
                    "Calculate the FAZ area from this OCTA scan.",
                    "Determine the foveal avascular zone area.",
                    "What does the FAZ area measure?",
                ],
                'answer_templates': [
                    "The FAZ area is {faz_area} mm². {interp}",
                    "The foveal avascular zone measures {faz_area} mm². {interp}",
                    "FAZ area measurement: {faz_area} mm². {interp}",
                    "The measured FAZ area is {faz_area} mm². {interp}",
                    "The central avascular zone area is {faz_area} mm². {interp}",
                ],
                'value_key': 'faz_area',
                'needs_numerical': True,
                'diff': 'easy',
            },
            
            # 血管密度一致性组
            'vessel_density_group': {
                'questions': [
                    "What is the vessel density?",
                    "Measure the vascular density in this image.",
                    "Report the capillary perfusion density.",
                    "What is the overall vessel density percentage?",
                    "Calculate the vessel density from this scan.",
                    "What is the vascular density measurement?",
                ],
                'answer_templates': [
                    "The vessel density is {vd}%. {interp}",
                    "The vascular density measures {vd}%. {interp}",
                    "Vessel density: {vd}%. {interp}",
                    "The capillary perfusion density is {vd}%. {interp}",
                    "The measured vessel density is {vd}%. {interp}",
                ],
                'value_key': 'vd',
                'needs_numerical': True,
                'diff': 'easy',
            },
            
            # FAZ圆度一致性组
            'faz_circularity_group': {
                'questions': [
                    "What is the FAZ circularity?",
                    "Measure the circularity index of the FAZ.",
                    "How regular is the FAZ shape?",
                    "Report the FAZ circularity value.",
                    "What is the circularity of the foveal avascular zone?",
                ],
                'answer_templates': [
                    "The FAZ circularity is {circ}. {interp}",
                    "The circularity index measures {circ}. {interp}",
                    "FAZ circularity: {circ}. {interp}",
                    "The FAZ has a circularity of {circ}. {interp}",
                ],
                'value_key': 'circ',
                'needs_numerical': True,
                'diff': 'medium',
            },
            
            # 综合测量一致性组
            'comprehensive_group': {
                'questions': [
                    "Provide the key OCTA measurements.",
                    "What are the main quantitative findings?",
                    "Report the primary OCTA metrics.",
                    "Summarize the quantitative measurements.",
                    "What do the measurements show?",
                ],
                'answer_templates': [
                    "Key measurements: FAZ area = {faz_area} mm², vessel density = {vd}%, circularity = {circ}. {interp}",
                    "Primary metrics: FAZ {faz_area} mm², VD {vd}%, circularity {circ}. {interp}",
                    "Quantitative findings: FAZ area is {faz_area} mm², vessel density is {vd}%, FAZ circularity is {circ}. {interp}",
                ],
                'value_key': 'comprehensive',
                'needs_numerical': True,
                'diff': 'medium',
            },
        }
    
    def generate_group(self, group_type: str, sid: int, image_path: str,
                       fill_dict: Dict, n_questions: int = None) -> List[QAPair]:
        """
        为单个样本生成一致性问题组
        
        关键点：同一张图像，不同问法，数值必须完全一致
        """
        if group_type not in self.groups:
            return []
        
        group = self.groups[group_type]
        n = n_questions or min(self.group_size, len(group['questions']))
        
        # 随机选择问题（但数值保持一致）
        selected_questions = random.sample(group['questions'], min(n, len(group['questions'])))
        
        # 生成唯一的组ID
        group_id = f"{sid}_{group_type}_{hashlib.md5(str(datetime.now()).encode()).hexdigest()[:8]}"
        
        qa_pairs = []
        for i, question in enumerate(selected_questions):
            # 选择对应的答案模板
            answer_template = group['answer_templates'][i % len(group['answer_templates'])]
            
            try:
                # 填充答案（数值来自fill_dict，保证一致性）
                answer = answer_template.format(**fill_dict)
                
                qa_pairs.append(QAPair(
                    sid=sid,
                    subset=fill_dict.get('subset_raw', 'OCTA_6mm'),
                    image_path=image_path,
                    question=question,
                    answer=answer,
                    question_type=f"consistency_{group_type}",
                    difficulty=group['diff'],
                    data_source='computed',
                    has_numerical=group['needs_numerical'],
                    qa_category=QAType.CONSISTENCY.value,
                    consistency_group_id=group_id,
                    language_variant_id=i,
                    template_id=f"{group_type}_{i}",
                ))
            except KeyError:
                continue
        
        return qa_pairs
    
    def generate_all_groups_for_sample(self, sid: int, image_path: str,
                                        fill_dict: Dict, has_numerical: bool) -> List[QAPair]:
        """为单个样本生成所有适用的一致性组"""
        if not has_numerical:
            return []
        
        all_pairs = []
        for group_type in self.groups:
            pairs = self.generate_group(group_type, sid, image_path, fill_dict)
            all_pairs.extend(pairs)
        
        return all_pairs


# ============================================================================
# 主生成器类
# ============================================================================

class QAGeneratorV4:
    """OCTA-VLM QA生成器 v4.0 - 完整实现"""
    
    def __init__(self, config: QAConfig):
        """
        初始化生成器
        
        Args:
            config: QA生成配置
        """
        self.config = config
        
        # 设置随机种子
        random.seed(config.seed)
        np.random.seed(config.seed)
        
        # 加载manifest
        self.manifest = pd.read_csv(config.manifest_path)
        print(f"Loaded manifest with {len(self.manifest)} samples")
        
        # 创建输出目录
        self.output_dir = Path(config.output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # 初始化各模块
        self.feature_extractor = PILFeatureExtractor()
        self.language_variator = LanguageVariator(seed=config.seed)
        self.normal_templates = NormalQuestionTemplates(self.language_variator)
        self.impossible_templates = ImpossibleQuestionTemplates()
        self.uncertainty_templates = UncertaintyTemplates()
        self.consistency_generator = ConsistencyGroupGenerator(
            group_size=config.consistency_group_size
        )
        
        # 统计信息
        self.stats = {
            'total_samples': 0,
            'faz_mask_loaded': 0,
            'vessel_mask_loaded': 0,
            'qa_by_type': defaultdict(int),
            'qa_by_difficulty': defaultdict(int),
            'qa_by_category': defaultdict(int),
            'skipped_no_data': 0,
            'consistency_groups_created': 0,
            'impossible_obvious': 0,
            'impossible_boundary': 0,
        }
        
        # 用于去重
        self.generated_qa_hashes: Set[str] = set()
    
    def _safe_get_path(self, row: pd.Series, key: str) -> Optional[str]:
        """安全获取路径"""
        if key not in row.index:
            return None
        value = row[key]
        if pd.isna(value):
            return None
        if isinstance(value, np.ndarray):
            value = value.item() if value.size == 1 else None
        if not isinstance(value, str) or not value.strip():
            return None
        return value
    
    def _load_mask(self, path: Optional[str]) -> Optional[np.ndarray]:
        """加载mask图像"""
        if not path or not os.path.exists(path):
            return None
        try:
            img = Image.open(path).convert('L')
            return np.array(img)
        except Exception as e:
            return None
    
    def _extract_features(self, row: pd.Series) -> Dict:
        """提取图像特征"""
        features = {
            'sid': int(row['sid']),
            'subset': row['subset'],
            'subset_raw': row['subset'],
            'faz_source': 'none',
            'vessel_source': 'none',
        }
        
        # FAZ特征
        faz_path = self._safe_get_path(row, 'faz2d')
        faz_mask = self._load_mask(faz_path)
        
        if faz_mask is not None:
            faz_metrics = self.feature_extractor.compute_faz_metrics(faz_mask, row['subset'])
            
            # 数值范围验证
            faz_area = faz_metrics['area_mm2']
            if self.config.faz_absolute_min <= faz_area <= self.config.faz_absolute_max:
                features.update({
                    'faz_area_mm2': faz_area,
                    'faz_perimeter_mm': faz_metrics['perimeter_mm'],
                    'faz_circularity': faz_metrics['circularity'],
                    'faz_axis_ratio': faz_metrics['axis_ratio'],
                    'faz_source': 'computed',
                })
                self.stats['faz_mask_loaded'] += 1
        
        # 血管密度特征
        capillary_path = self._safe_get_path(row, 'capillary')
        vessel_mask = self._load_mask(capillary_path)
        
        if vessel_mask is not None:
            vessel_metrics = self.feature_extractor.compute_vessel_density(vessel_mask, faz_mask)
            
            # 数值范围验证
            vd = vessel_metrics['total_density']
            if self.config.vd_absolute_min <= vd <= self.config.vd_absolute_max:
                features.update({
                    'total_density': vd,
                    'parafoveal_density': vessel_metrics['parafoveal_density'],
                    'peripheral_density': vessel_metrics['peripheral_density'],
                    'vessel_source': 'computed',
                })
                self.stats['vessel_mask_loaded'] += 1
        
        return features
    
    def _build_fill_dict(self, row: pd.Series, features: Dict) -> Dict:
        """构建模板填充字典"""
        subset = features['subset']
        
        # 基础描述（不需要数值）
        subset_desc = "6mm × 6mm" if subset == 'OCTA_6mm' else "3mm × 3mm"
        scan_area = "a 6mm × 6mm area (36 mm²)" if subset == 'OCTA_6mm' else "a 3mm × 3mm area (9 mm²)"
        resolution_desc = "a wider field of view suitable for peripheral assessment" if subset == 'OCTA_6mm' else "high resolution imaging optimal for detailed FAZ analysis"
        protocol_use = "commonly used for comprehensive macular and peripheral assessment" if subset == 'OCTA_6mm' else "optimal for detailed central macular and FAZ analysis"
        
        fill_dict = {
            'subset': subset_desc,
            'subset_raw': subset,
            'scan_area': scan_area,
            'resolution_desc': resolution_desc,
            'protocol_use': protocol_use,
        }
        
        # FAZ相关填充
        if features.get('faz_source') == 'computed':
            faz = features['faz_area_mm2']
            circ = features['faz_circularity']
            axis = features['faz_axis_ratio']
            peri = features['faz_perimeter_mm']
            
            # FAZ面积解释
            faz_low, faz_high = self.config.faz_normal_range
            if faz < faz_low:
                faz_interp = "This is below the typical range, which may represent normal anatomical variation."
                normal_compare = "is below the typical range"
                clinical_note = "A small FAZ is generally not clinically concerning."
                interp_type = "normal"
            elif faz > faz_high:
                faz_interp = "This is above the typical range, which may indicate foveal ischemia or capillary dropout."
                normal_compare = "is above the typical range, suggesting possible enlargement"
                clinical_note = "FAZ enlargement warrants correlation with visual function and clinical history."
                interp_type = "abnormal"
            else:
                faz_interp = "This is within the normal range for healthy adults."
                normal_compare = "is within normal limits"
                clinical_note = "The FAZ size alone does not indicate pathology."
                interp_type = "normal"
            
            # 圆度解释
            if circ > 0.85:
                circ_desc = "a regular, circular shape indicating normal FAZ morphology"
                circ_clinical = "Regular FAZ contour suggests preserved capillary architecture."
            elif circ > 0.75:
                circ_desc = "a mildly irregular shape that may warrant monitoring"
                circ_clinical = "Mild irregularity may be normal variation or early change."
            else:
                circ_desc = "an irregular shape suggesting capillary remodeling or dropout"
                circ_clinical = "Irregular FAZ contour may indicate ischemic changes."
            
            # 轴比解释
            if axis < 1.2:
                axis_desc = "symmetric FAZ morphology"
            elif axis < 1.5:
                axis_desc = "mild FAZ elongation"
            else:
                axis_desc = "significant FAZ asymmetry that may indicate focal pathology"
            
            # 更新fill_dict
            fill_dict.update({
                'faz_area': f"{faz:.2f}",
                'faz_peri': f"{peri:.2f}",
                'circ': f"{circ:.2f}",
                'axis': f"{axis:.1f}",
                'faz_interp': faz_interp,
                'normal_compare': normal_compare,
                'clinical_note': clinical_note,
                'circ_desc': circ_desc,
                'circ_clinical': circ_clinical,
                'axis_desc': axis_desc,
                'interp': faz_interp,  # 用于一致性组
            })
            
            # FAZ normative comparison
            faz_z = (faz - self.config.faz_mean) / self.config.faz_std
            fill_dict['faz_norm_compare'] = "is within 1 SD of normal" if abs(faz_z) < 1 else f"is {'above' if faz_z > 0 else 'below'} average"
        
        # 血管密度相关填充
        if features.get('vessel_source') == 'computed':
            vd = features['total_density']
            para_vd = features['parafoveal_density']
            peri_vd = features['peripheral_density']
            
            vd_low, vd_high = self.config.vd_normal_range
            if vd < vd_low:
                vd_interp = "This reduced density may indicate capillary dropout or ischemia."
                dropout_assess = "there is evidence of reduced capillary perfusion"
                dropout_clinical = "This finding should prompt investigation for ischemic conditions."
                vd_uncertainty_assessment = "The reduced density could indicate early pathology."
            elif vd > vd_high:
                vd_interp = "This is within normal to high-normal range indicating good perfusion."
                dropout_assess = "there is no evidence of significant capillary dropout"
                dropout_clinical = "The vessel density appears adequate for normal function."
                vd_uncertainty_assessment = "The density is reassuringly normal."
            else:
                vd_interp = "This is within the normal range for healthy eyes."
                dropout_assess = "there is no clear evidence of capillary dropout"
                dropout_clinical = "Serial imaging may be valuable to detect early changes."
                vd_uncertainty_assessment = "The density is within normal limits."
            
            regional_compare = "The parafoveal density exceeds peripheral density, which is the expected normal pattern." if para_vd > peri_vd else "The peripheral density exceeds parafoveal, which may indicate altered vascular distribution."
            
            fill_dict.update({
                'vd': f"{vd:.1f}",
                'para_vd': f"{para_vd:.1f}",
                'peri_vd': f"{peri_vd:.1f}",
                'vd_interp': vd_interp,
                'dropout_assess': dropout_assess,
                'dropout_clinical': dropout_clinical,
                'regional_compare': regional_compare,
                'vd_uncertainty_assessment': vd_uncertainty_assessment,
            })
            
            # VD normative comparison
            vd_z = (vd - self.config.vd_mean) / self.config.vd_std
            fill_dict['vd_norm_compare'] = "is within normal range" if abs(vd_z) < 1 else f"is {'above' if vd_z > 0 else 'below'} average"
        
        # 综合评估（需要FAZ和VD都有）
        if features.get('faz_source') == 'computed' and features.get('vessel_source') == 'computed':
            faz = features['faz_area_mm2']
            vd = features['total_density']
            circ = features['faz_circularity']
            
            risk_factors = []
            if faz > 0.40:
                risk_factors.append("enlarged FAZ")
            if circ < 0.75:
                risk_factors.append("irregular FAZ contour")
            if vd < 42:
                risk_factors.append("reduced vessel density")
            
            if len(risk_factors) >= 2:
                overall_assessment = "Multiple findings concerning for macular ischemia or vascular pathology."
                dr_assessment = f"The findings of {', '.join(risk_factors)} may indicate microvascular changes. Correlation with fundus examination and clinical history is recommended."
                differential = "diabetic macular ischemia, retinal vein occlusion, or other ischemic conditions"
                diff_rationale = "The combination of findings suggests possible ischemic pathology requiring further evaluation."
                followup_rec = "Repeat OCTA in 3-4 months to monitor for progression, along with comprehensive ophthalmic examination."
                clinical_recommendation = "Close monitoring and systemic risk factor control recommended."
                finding_assessment = "concerning for possible pathology"
            elif len(risk_factors) == 1:
                overall_assessment = f"Isolated finding of {risk_factors[0]} requiring clinical correlation."
                dr_assessment = f"There is {risk_factors[0]}, but no definitive signs of diabetic retinopathy. Regular monitoring advised."
                differential = "early diabetic maculopathy, age-related changes, or normal anatomical variant"
                diff_rationale = "Isolated findings require clinical correlation for proper interpretation."
                followup_rec = "Annual OCTA monitoring is reasonable. More frequent if diabetic or other risk factors present."
                clinical_recommendation = "Routine follow-up with attention to systemic health status."
                finding_assessment = "showing isolated abnormality that may or may not be significant"
            else:
                overall_assessment = "Findings within normal limits with no definite pathology identified."
                dr_assessment = "The OCTA parameters are within normal limits. No clear signs of diabetic retinopathy on this examination."
                differential = "normal variant, healthy eye"
                diff_rationale = "All measured parameters are within normal limits."
                followup_rec = "Routine follow-up as clinically indicated based on systemic health status."
                clinical_recommendation = "No specific intervention needed based on current imaging findings."
                finding_assessment = "within normal limits"
            
            fill_dict.update({
                'overall_assessment': overall_assessment,
                'dr_assessment': dr_assessment,
                'differential': differential,
                'diff_rationale': diff_rationale,
                'followup_rec': followup_rec,
                'clinical_recommendation': clinical_recommendation,
                'finding_assessment': finding_assessment,
                'overall_norm_assessment': "Parameters are within normative ranges." if len(risk_factors) == 0 else f"Deviation in {', '.join(risk_factors)} warrants clinical attention.",
                'assessment_placeholder': finding_assessment,
            })
        
        return fill_dict
    
    def _compute_qa_hash(self, qa: QAPair) -> str:
        """计算QA对的哈希值用于去重"""
        content = f"{qa.sid}_{qa.question}_{qa.answer[:50]}"
        return hashlib.md5(content.encode()).hexdigest()
    
    def _is_duplicate(self, qa: QAPair) -> bool:
        """检查是否为重复QA"""
        qa_hash = self._compute_qa_hash(qa)
        if qa_hash in self.generated_qa_hashes:
            return True
        self.generated_qa_hashes.add(qa_hash)
        return False
    
    def generate_normal_qa(self, row: pd.Series, features: Dict, fill_dict: Dict) -> List[QAPair]:
        """生成正常QA对"""
        qa_pairs = []
        image_path = self._safe_get_path(row, 'proj_octa_ilm_opl') or ''
        
        has_faz = features.get('faz_source') == 'computed'
        has_vd = features.get('vessel_source') == 'computed'
        has_numerical = has_faz and has_vd
        
        for category, template in self.normal_templates.get_all_templates():
            needs_numerical = template.get('needs_numerical', True)
            
            # 如果需要数值但没有数据，跳过
            if needs_numerical and not has_numerical:
                self.stats['skipped_no_data'] += 1
                continue
            
            # 生成主问题
            try:
                question = template['q']
                answer = template['a'].format(**fill_dict)
                
                qa = QAPair(
                    sid=int(row['sid']),
                    subset=features['subset'],
                    image_path=image_path,
                    question=question,
                    answer=answer,
                    question_type=category,
                    difficulty=template['diff'],
                    data_source='computed' if needs_numerical else 'template_only',
                    has_numerical=needs_numerical,
                    qa_category=QAType.NORMAL.value,
                    template_id=f"normal_{category}_main",
                )
                
                if not self._is_duplicate(qa):
                    qa_pairs.append(qa)
                
                # 生成语言变体
                variants = template.get('variants', [])
                for i, variant_q in enumerate(variants[:3]):  # 限制变体数量
                    qa_variant = QAPair(
                        sid=int(row['sid']),
                        subset=features['subset'],
                        image_path=image_path,
                        question=variant_q,
                        answer=answer,
                        question_type=category,
                        difficulty=template['diff'],
                        data_source='computed' if needs_numerical else 'template_only',
                        has_numerical=needs_numerical,
                        qa_category=QAType.NORMAL.value,
                        language_variant_id=i + 1,
                        template_id=f"normal_{category}_var{i}",
                    )
                    
                    if not self._is_duplicate(qa_variant):
                        qa_pairs.append(qa_variant)
                        
            except KeyError as e:
                continue
        
        return qa_pairs
    
    def generate_impossible_qa(self, row: pd.Series, features: Dict) -> List[QAPair]:
        """生成不可能问题QA对"""
        qa_pairs = []
        image_path = self._safe_get_path(row, 'proj_octa_ilm_opl') or ''
        
        # 获取明显不可能和边界模糊的模板
        obvious_templates = self.impossible_templates.get_templates_by_category("obvious")
        boundary_templates = self.impossible_templates.get_templates_by_category("boundary")
        
        # 计算需要的数量（根据配比）
        n_obvious = max(1, int(len(obvious_templates) * self.config.impossible_obvious_ratio * 0.3))
        n_boundary = max(1, int(len(boundary_templates) * self.config.impossible_boundary_ratio * 0.5))
        
        # 随机选择
        selected_obvious = random.sample(obvious_templates, min(n_obvious, len(obvious_templates)))
        selected_boundary = random.sample(boundary_templates, min(n_boundary, len(boundary_templates)))
        
        # 生成明显不可能的QA
        for category, template in selected_obvious:
            qa = QAPair(
                sid=int(row['sid']),
                subset=features['subset'],
                image_path=image_path,
                question=template['q'],
                answer=template['a'],
                question_type=f"impossible_{category}",
                difficulty=template['diff'],
                data_source='impossible',
                has_numerical=False,
                qa_category=QAType.IMPOSSIBLE_OBVIOUS.value,
                template_id=f"impossible_obvious_{category}",
            )
            
            if not self._is_duplicate(qa):
                qa_pairs.append(qa)
                self.stats['impossible_obvious'] += 1
        
        # 生成边界模糊的QA
        fill_dict = self._build_fill_dict(row, features)
        for category, template in selected_boundary:
            try:
                answer = template['a'].format(**fill_dict)
            except KeyError:
                answer = template['a'].replace('{assessment_placeholder}', 'the observed findings')
            
            qa = QAPair(
                sid=int(row['sid']),
                subset=features['subset'],
                image_path=image_path,
                question=template['q'],
                answer=answer,
                question_type=f"impossible_{category}",
                difficulty=template['diff'],
                data_source='impossible',
                has_numerical=False,
                qa_category=QAType.IMPOSSIBLE_BOUNDARY.value,
                template_id=f"impossible_boundary_{category}",
            )
            
            if not self._is_duplicate(qa):
                qa_pairs.append(qa)
                self.stats['impossible_boundary'] += 1
        
        return qa_pairs
    
    def generate_uncertainty_qa(self, row: pd.Series, features: Dict, fill_dict: Dict) -> List[QAPair]:
        """生成不确定性表达QA对"""
        qa_pairs = []
        image_path = self._safe_get_path(row, 'proj_octa_ilm_opl') or ''
        
        has_numerical = features.get('faz_source') == 'computed' and features.get('vessel_source') == 'computed'
        
        if not has_numerical:
            return []
        
        for category, template in self.uncertainty_templates.get_all_templates():
            if not template.get('needs_numerical', True):
                continue
            
            try:
                answer = template['a'].format(**fill_dict)
                
                qa = QAPair(
                    sid=int(row['sid']),
                    subset=features['subset'],
                    image_path=image_path,
                    question=template['q'],
                    answer=answer,
                    question_type=f"uncertainty_{category}",
                    difficulty=template['diff'],
                    data_source='computed',
                    has_numerical=True,
                    qa_category=QAType.UNCERTAINTY.value,
                    template_id=f"uncertainty_{category}",
                )
                
                if not self._is_duplicate(qa):
                    qa_pairs.append(qa)
                    
            except KeyError:
                continue
        
        return qa_pairs
    
    def generate_consistency_qa(self, row: pd.Series, features: Dict, fill_dict: Dict) -> List[QAPair]:
        """生成一致性问题组QA对"""
        image_path = self._safe_get_path(row, 'proj_octa_ilm_opl') or ''
        
        has_numerical = features.get('faz_source') == 'computed' and features.get('vessel_source') == 'computed'
        
        if not has_numerical:
            return []
        
        qa_pairs = self.consistency_generator.generate_all_groups_for_sample(
            sid=int(row['sid']),
            image_path=image_path,
            fill_dict=fill_dict,
            has_numerical=has_numerical,
        )
        
        # 过滤重复
        unique_pairs = []
        for qa in qa_pairs:
            if not self._is_duplicate(qa):
                unique_pairs.append(qa)
                self.stats['consistency_groups_created'] += 1
        
        return unique_pairs
    
    def generate_for_sample(self, row: pd.Series) -> List[QAPair]:
        """为单个样本生成所有类型的QA对"""
        all_qa = []
        
        # 提取特征
        features = self._extract_features(row)
        fill_dict = self._build_fill_dict(row, features)
        
        # 生成各类QA
        normal_qa = self.generate_normal_qa(row, features, fill_dict)
        impossible_qa = self.generate_impossible_qa(row, features)
        uncertainty_qa = self.generate_uncertainty_qa(row, features, fill_dict)
        consistency_qa = self.generate_consistency_qa(row, features, fill_dict)
        
        all_qa.extend(normal_qa)
        all_qa.extend(impossible_qa)
        all_qa.extend(uncertainty_qa)
        all_qa.extend(consistency_qa)
        
        # 更新统计
        for qa in all_qa:
            self.stats['qa_by_type'][qa.question_type] += 1
            self.stats['qa_by_difficulty'][qa.difficulty] += 1
            self.stats['qa_by_category'][qa.qa_category] += 1
        
        return all_qa
    
    def generate_all(self, split: str = None) -> List[QAPair]:
        """生成所有QA对"""
        df = self.manifest
        if split:
            df = df[df['split'] == split]
        
        all_qa = []
        self.stats['total_samples'] = len(df)
        self.generated_qa_hashes.clear()  # 每次生成重置去重集合
        
        for _, row in tqdm(df.iterrows(), total=len(df), desc=f"Generating QA ({split or 'all'})"):
            try:
                qa_pairs = self.generate_for_sample(row)
                all_qa.extend(qa_pairs)
            except Exception as e:
                print(f"Error processing sample {row['sid']}: {e}")
                continue
        
        return all_qa
    
    def balance_dataset(self, qa_pairs: List[QAPair]) -> List[QAPair]:
        """平衡数据集（按配比调整）"""
        # 按类别分组
        by_category = defaultdict(list)
        for qa in qa_pairs:
            by_category[qa.qa_category].append(qa)
        
        total_target = len(qa_pairs)
        balanced = []
        
        # 计算各类别目标数量
        targets = {
            QAType.NORMAL.value: int(total_target * self.config.ratio_normal),
            QAType.CONSISTENCY.value: int(total_target * self.config.ratio_consistency),
            QAType.IMPOSSIBLE_OBVIOUS.value: int(total_target * self.config.ratio_impossible * self.config.impossible_obvious_ratio),
            QAType.IMPOSSIBLE_BOUNDARY.value: int(total_target * self.config.ratio_impossible * self.config.impossible_boundary_ratio),
            QAType.UNCERTAINTY.value: int(total_target * self.config.ratio_uncertainty),
        }
        
        for category, target in targets.items():
            available = by_category.get(category, [])
            if len(available) >= target:
                balanced.extend(random.sample(available, target))
            else:
                # 不足则全部使用
                balanced.extend(available)
        
        random.shuffle(balanced)
        return balanced
    
    def save(self, qa_pairs: List[QAPair], filename: str) -> Dict:
        """保存QA对到JSON文件"""
        path = self.output_dir / filename
        data = [qa.to_dict() for qa in qa_pairs]
        
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
        
        # 计算统计信息
        stats = {
            'total': len(data),
            'by_type': dict(defaultdict(int)),
            'by_difficulty': dict(defaultdict(int)),
            'by_category': dict(defaultdict(int)),
            'by_data_source': dict(defaultdict(int)),
            'has_numerical': sum(1 for qa in qa_pairs if qa.has_numerical),
            'unique_images': len(set(qa.image_path for qa in qa_pairs)),
            'unique_sids': len(set(qa.sid for qa in qa_pairs)),
        }
        
        for qa in qa_pairs:
            stats['by_type'][qa.question_type] = stats['by_type'].get(qa.question_type, 0) + 1
            stats['by_difficulty'][qa.difficulty] = stats['by_difficulty'].get(qa.difficulty, 0) + 1
            stats['by_category'][qa.qa_category] = stats['by_category'].get(qa.qa_category, 0) + 1
            stats['by_data_source'][qa.data_source] = stats['by_data_source'].get(qa.data_source, 0) + 1
        
        # 保存统计
        stats_path = self.output_dir / f"{filename.replace('.json', '_stats.json')}"
        with open(stats_path, 'w') as f:
            json.dump(stats, f, indent=2)
        
        print(f"✓ Saved {len(data)} QA pairs to {path}")
        return stats
    
    def print_summary(self):
        """打印生成摘要"""
        print("\n" + "=" * 70)
        print("OCTA-VLM QA Generator v4.0 - 生成报告")
        print("=" * 70)
        
        print(f"\n📊 样本统计:")
        print(f"  总样本数: {self.stats['total_samples']}")
        print(f"  FAZ mask 成功加载: {self.stats['faz_mask_loaded']} ({100*self.stats['faz_mask_loaded']/max(self.stats['total_samples'],1):.1f}%)")
        print(f"  Vessel mask 成功加载: {self.stats['vessel_mask_loaded']} ({100*self.stats['vessel_mask_loaded']/max(self.stats['total_samples'],1):.1f}%)")
        
        print(f"\n📝 QA类别统计:")
        for category, count in sorted(self.stats['qa_by_category'].items()):
            print(f"  {category}: {count}")
        
        print(f"\n📈 问题类型统计:")
        for qtype, count in sorted(self.stats['qa_by_type'].items())[:15]:  # 只显示前15个
            print(f"  {qtype}: {count}")
        if len(self.stats['qa_by_type']) > 15:
            print(f"  ... and {len(self.stats['qa_by_type']) - 15} more types")
        
        print(f"\n🎯 难度分布:")
        for diff, count in sorted(self.stats['qa_by_difficulty'].items()):
            print(f"  {diff}: {count}")
        
        print(f"\n⚠️ 不可能问题统计:")
        print(f"  明显不可能: {self.stats['impossible_obvious']}")
        print(f"  边界模糊: {self.stats['impossible_boundary']}")
        
        print(f"\n🔗 一致性组创建: {self.stats['consistency_groups_created']}")
        print(f"⏭️ 因缺少数据跳过: {self.stats['skipped_no_data']}")
        
        print("\n" + "=" * 70)


# ============================================================================
# 验证工具
# ============================================================================

class QAValidator:
    """QA数据验证器"""
    
    def __init__(self, config: QAConfig):
        self.config = config
    
    def validate_qa_pair(self, qa: Dict) -> List[str]:
        """验证单个QA对"""
        issues = []
        
        # 检查必需字段
        required_fields = ['sid', 'image_path', 'question', 'answer', 'question_type']
        for field in required_fields:
            if field not in qa or not qa[field]:
                issues.append(f"Missing or empty field: {field}")
        
        # 检查图像路径
        if 'image_path' in qa and qa['image_path']:
            if not os.path.exists(qa['image_path']):
                issues.append(f"Image not found: {qa['image_path']}")
        
        # 检查数值范围（如果是数值类QA）
        if qa.get('has_numerical', False):
            answer = qa.get('answer', '')
            
            # 提取FAZ数值
            faz_match = re.search(r'(\d+\.?\d*)\s*mm²', answer)
            if faz_match:
                faz_value = float(faz_match.group(1))
                if not (self.config.faz_absolute_min <= faz_value <= self.config.faz_absolute_max):
                    issues.append(f"FAZ value out of range: {faz_value}")
            
            # 提取VD数值
            vd_match = re.search(r'(\d+\.?\d*)%', answer)
            if vd_match:
                vd_value = float(vd_match.group(1))
                if not (self.config.vd_absolute_min <= vd_value <= self.config.vd_absolute_max):
                    issues.append(f"VD value out of range: {vd_value}")
        
        return issues
    
    def validate_dataset(self, json_path: str) -> Dict:
        """验证整个数据集"""
        with open(json_path, 'r') as f:
            data = json.load(f)
        
        results = {
            'total': len(data),
            'valid': 0,
            'invalid': 0,
            'issues': [],
        }
        
        for i, qa in enumerate(data):
            issues = self.validate_qa_pair(qa)
            if issues:
                results['invalid'] += 1
                results['issues'].append({
                    'index': i,
                    'sid': qa.get('sid'),
                    'issues': issues,
                })
            else:
                results['valid'] += 1
        
        return results


# ============================================================================
# 主函数
# ============================================================================

def main():
    import argparse
    
    parser = argparse.ArgumentParser(
        description='OCTA-VLM QA Generator v4.0',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例用法:
  # 生成所有split的QA对
  python qa_generator_v4.py --manifest /path/to/manifest.csv --output_dir /path/to/output

  # 只生成训练集
  python qa_generator_v4.py --manifest /path/to/manifest.csv --output_dir /path/to/output --split train

  # 验证已生成的数据
  python qa_generator_v4.py --validate --input_dir /path/to/qa_data
        """
    )
    
    parser.add_argument('--manifest', type=str, 
                        default='/home/jovyan/work/Datasets/OCTA500_data/manifests/octa500_manifest_v2.csv',
                        help='Manifest CSV文件路径')
    parser.add_argument('--output_dir', type=str,
                        default='/home/jovyan/work/outputs/octa_vlm/qa_data_v4',
                        help='输出目录')
    parser.add_argument('--split', type=str, default=None,
                        choices=['train', 'val', 'test', 'all', None],
                        help='要处理的数据split')
    parser.add_argument('--seed', type=int, default=42,
                        help='随机种子')
    parser.add_argument('--validate', action='store_true',
                        help='验证模式')
    parser.add_argument('--input_dir', type=str, default=None,
                        help='验证模式的输入目录')
    parser.add_argument('--balance', action='store_true',
                        help='是否平衡数据集')
    
    args = parser.parse_args()
    
    print("=" * 70)
    print("OCTA-VLM QA Generator v4.0")
    print("=" * 70)
    print(f"时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"模式: {'验证' if args.validate else '生成'}")
    print("=" * 70)
    
    # 验证模式
    if args.validate:
        if not args.input_dir:
            args.input_dir = args.output_dir
        
        config = QAConfig()
        validator = QAValidator(config)
        
        print(f"\n验证目录: {args.input_dir}")
        
        for filename in ['octa_qa_train.json', 'octa_qa_val.json', 'octa_qa_test.json']:
            filepath = Path(args.input_dir) / filename
            if filepath.exists():
                print(f"\n验证 {filename}...")
                results = validator.validate_dataset(str(filepath))
                print(f"  总数: {results['total']}")
                print(f"  有效: {results['valid']}")
                print(f"  无效: {results['invalid']}")
                if results['issues'][:5]:
                    print(f"  前5个问题:")
                    for issue in results['issues'][:5]:
                        print(f"    SID {issue['sid']}: {issue['issues']}")
        return
    
    # 生成模式
    config = QAConfig(
        manifest_path=args.manifest,
        output_dir=args.output_dir,
        seed=args.seed,
    )
    
    generator = QAGeneratorV4(config)
    
    splits_to_process = ['train', 'val', 'test'] if args.split in [None, 'all'] else [args.split]
    
    for split in splits_to_process:
        print(f"\n{'='*50}")
        print(f"处理 {split} split...")
        print('='*50)
        
        qa_pairs = generator.generate_all(split)
        
        if args.balance:
            print(f"平衡前: {len(qa_pairs)} QA对")
            qa_pairs = generator.balance_dataset(qa_pairs)
            print(f"平衡后: {len(qa_pairs)} QA对")
        
        if qa_pairs:
            stats = generator.save(qa_pairs, f"octa_qa_{split}.json")
            print(f"\n{split} 统计:")
            print(f"  总QA对: {stats['total']}")
            print(f"  数值类: {stats['has_numerical']}")
            print(f"  唯一图像: {stats['unique_images']}")
            print(f"  唯一样本: {stats['unique_sids']}")
    
    generator.print_summary()
    
    print("\n" + "=" * 70)
    print("✅ QA生成完成!")
    print(f"📁 输出目录: {args.output_dir}")
    print("=" * 70)


if __name__ == '__main__':
    main()
