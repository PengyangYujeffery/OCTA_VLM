"""
OCTA-VLM: Vision-Language Model for OCTA Image Analysis
"""

__version__ = "0.1.0"
__author__ = "OCTA-VLM Team"

from .qa_generator import QAGenerator, QAPair
from .dataset import OCTAVLMDataset, SimpleOCTADataset
from .model import OCTAVLMConfig, OCTAVLMWrapper, build_model
