"""
OCTA-VLM 数据集类
支持Qwen2-VL格式的数据加载
"""

import os
import json
import random
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass

import torch
from torch.utils.data import Dataset, DataLoader
from PIL import Image
import numpy as np


@dataclass
class OCTAVLMSample:
    """单个VLM样本"""
    image_path: str
    question: str
    answer: str
    sid: int
    question_type: str
    difficulty: str


class OCTAVLMDataset(Dataset):
    """OCTA视觉语言模型数据集"""
    
    def __init__(
        self,
        qa_json_path: str,
        processor=None,
        max_length: int = 512,
        image_size: int = 384,
        augment: bool = False,
        filter_types: Optional[List[str]] = None,
        filter_difficulty: Optional[List[str]] = None,
    ):
        """
        Args:
            qa_json_path: QA JSON文件路径
            processor: Qwen2-VL processor
            max_length: 最大token长度
            image_size: 图像大小
            augment: 是否数据增强
            filter_types: 只保留这些问题类型
            filter_difficulty: 只保留这些难度
        """
        self.processor = processor
        self.max_length = max_length
        self.image_size = image_size
        self.augment = augment
        
        # 加载QA数据
        with open(qa_json_path, 'r', encoding='utf-8') as f:
            self.data = json.load(f)
        
        # 过滤
        if filter_types:
            self.data = [d for d in self.data if d['question_type'] in filter_types]
        if filter_difficulty:
            self.data = [d for d in self.data if d['difficulty'] in filter_difficulty]
        
        print(f"Loaded {len(self.data)} QA pairs from {qa_json_path}")
    
    def __len__(self) -> int:
        return len(self.data)
    
    def _load_image(self, path: str) -> Image.Image:
        """加载并预处理图像"""
        try:
            img = Image.open(path).convert('RGB')
        except:
            # 如果文件不存在，创建占位图像
            img = Image.new('RGB', (self.image_size, self.image_size), color=(128, 128, 128))
        
        # 调整大小
        img = img.resize((self.image_size, self.image_size), Image.BILINEAR)
        
        # 数据增强
        if self.augment:
            img = self._augment_image(img)
        
        return img
    
    def _augment_image(self, img: Image.Image) -> Image.Image:
        """简单的数据增强"""
        # 随机水平翻转
        if random.random() > 0.5:
            img = img.transpose(Image.FLIP_LEFT_RIGHT)
        
        # 随机旋转 (小角度)
        if random.random() > 0.5:
            angle = random.uniform(-10, 10)
            img = img.rotate(angle, fillcolor=(128, 128, 128))
        
        return img
    
    def _format_conversation(self, question: str, answer: str) -> List[Dict]:
        """格式化为对话格式"""
        return [
            {
                "role": "user",
                "content": [
                    {"type": "image"},
                    {"type": "text", "text": question}
                ]
            },
            {
                "role": "assistant", 
                "content": [
                    {"type": "text", "text": answer}
                ]
            }
        ]
    
    def __getitem__(self, idx: int) -> Dict:
        item = self.data[idx]
        
        # 加载图像
        image = self._load_image(item['image_path'])
        
        # 格式化对话
        conversation = self._format_conversation(item['question'], item['answer'])
        
        # 如果有processor，进行编码
        if self.processor is not None:
            # Qwen2-VL格式
            text = self.processor.apply_chat_template(
                conversation,
                tokenize=False,
                add_generation_prompt=False
            )
            
            inputs = self.processor(
                text=[text],
                images=[image],
                padding=True,
                truncation=True,
                max_length=self.max_length,
                return_tensors="pt"
            )
            
            # 移除batch维度
            return {
                'input_ids': inputs['input_ids'].squeeze(0),
                'attention_mask': inputs['attention_mask'].squeeze(0),
                'pixel_values': inputs['pixel_values'].squeeze(0) if 'pixel_values' in inputs else None,
                'labels': inputs['input_ids'].squeeze(0).clone(),
                'question_type': item['question_type'],
                'difficulty': item['difficulty'],
                'sid': item['sid'],
            }
        else:
            # 无processor时返回原始数据
            return {
                'image': image,
                'question': item['question'],
                'answer': item['answer'],
                'question_type': item['question_type'],
                'difficulty': item['difficulty'],
                'sid': item['sid'],
            }


class OCTAVLMCollator:
    """数据整理器 - 处理batch"""
    
    def __init__(self, processor, max_length: int = 512):
        self.processor = processor
        self.max_length = max_length
    
    def __call__(self, batch: List[Dict]) -> Dict:
        # 分离不同类型的数据
        input_ids = [b['input_ids'] for b in batch if b['input_ids'] is not None]
        attention_mask = [b['attention_mask'] for b in batch if b['attention_mask'] is not None]
        labels = [b['labels'] for b in batch if b['labels'] is not None]
        
        # Padding
        max_len = max(ids.size(0) for ids in input_ids)
        
        padded_input_ids = []
        padded_attention_mask = []
        padded_labels = []
        
        for ids, mask, lab in zip(input_ids, attention_mask, labels):
            pad_len = max_len - ids.size(0)
            if pad_len > 0:
                padded_input_ids.append(torch.cat([ids, torch.zeros(pad_len, dtype=ids.dtype)]))
                padded_attention_mask.append(torch.cat([mask, torch.zeros(pad_len, dtype=mask.dtype)]))
                padded_labels.append(torch.cat([lab, torch.full((pad_len,), -100, dtype=lab.dtype)]))
            else:
                padded_input_ids.append(ids)
                padded_attention_mask.append(mask)
                padded_labels.append(lab)
        
        result = {
            'input_ids': torch.stack(padded_input_ids),
            'attention_mask': torch.stack(padded_attention_mask),
            'labels': torch.stack(padded_labels),
        }
        
        # 处理pixel_values
        pixel_values = [b['pixel_values'] for b in batch if b.get('pixel_values') is not None]
        if pixel_values:
            result['pixel_values'] = torch.stack(pixel_values)
        
        return result


def create_dataloaders(
    train_json: str,
    val_json: str,
    processor,
    batch_size: int = 4,
    num_workers: int = 4,
    max_length: int = 512,
    image_size: int = 384,
) -> Tuple[DataLoader, DataLoader]:
    """创建训练和验证数据加载器"""
    
    train_dataset = OCTAVLMDataset(
        train_json,
        processor=processor,
        max_length=max_length,
        image_size=image_size,
        augment=True,
    )
    
    val_dataset = OCTAVLMDataset(
        val_json,
        processor=processor,
        max_length=max_length,
        image_size=image_size,
        augment=False,
    )
    
    collator = OCTAVLMCollator(processor, max_length)
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        collate_fn=collator,
        pin_memory=True,
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=collator,
        pin_memory=True,
    )
    
    return train_loader, val_loader


# ============ 简化版本 (不依赖processor) ============

class SimpleOCTADataset(Dataset):
    """简化版数据集 - 用于测试或不需要processor的场景"""
    
    def __init__(self, qa_json_path: str, image_size: int = 384):
        with open(qa_json_path, 'r', encoding='utf-8') as f:
            self.data = json.load(f)
        self.image_size = image_size
        print(f"Loaded {len(self.data)} samples")
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        item = self.data[idx]
        
        # 尝试加载图像
        try:
            img = Image.open(item['image_path']).convert('RGB')
            img = img.resize((self.image_size, self.image_size))
            img_array = np.array(img) / 255.0
        except:
            img_array = np.ones((self.image_size, self.image_size, 3)) * 0.5
        
        return {
            'image': torch.from_numpy(img_array).permute(2, 0, 1).float(),
            'question': item['question'],
            'answer': item['answer'],
            'sid': item['sid'],
            'question_type': item['question_type'],
        }


if __name__ == '__main__':
    # 测试
    import sys
    if len(sys.argv) > 1:
        dataset = SimpleOCTADataset(sys.argv[1])
        print(f"Dataset size: {len(dataset)}")
        sample = dataset[0]
        print(f"Sample keys: {sample.keys()}")
        print(f"Question: {sample['question']}")
        print(f"Answer: {sample['answer'][:100]}...")
