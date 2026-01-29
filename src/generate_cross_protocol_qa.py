#!/usr/bin/env python3
"""
Cross-Protocol QA数据生成脚本
================================================================================
为Cross-Protocol实验生成专门的QA数据:
1. 6mm-only: 只使用6mm数据训练
2. 3mm-only: 只使用3mm数据训练
3. 筛选现有QA数据按subset分组

作者: OCTA-VLM Team
日期: 2026-01
================================================================================
"""

import os
import json
import argparse
from pathlib import Path
from collections import defaultdict
import pandas as pd


def load_qa_data(json_path: str) -> list:
    """加载QA数据"""
    with open(json_path, 'r', encoding='utf-8') as f:
        return json.load(f)


def get_subset_from_image_path(image_path: str) -> str:
    """从图像路径推断subset (6mm或3mm)"""
    if 'OCTA_6mm' in image_path or '6mm' in image_path:
        return 'OCTA_6mm'
    elif 'OCTA_3mm' in image_path or '3mm' in image_path:
        return 'OCTA_3mm'
    else:
        return 'unknown'


def filter_qa_by_subset(qa_data: list, target_subset: str) -> list:
    """按subset筛选QA数据"""
    filtered = []
    for item in qa_data:
        subset = get_subset_from_image_path(item.get('image_path', ''))
        if subset == target_subset:
            filtered.append(item)
    return filtered


def generate_cross_protocol_qa(
    original_qa_dir: str,
    manifest_path: str,
    output_dir: str,
):
    """生成Cross-Protocol QA数据"""
    
    print("="*70)
    print("Cross-Protocol QA Data Generation")
    print("="*70)
    
    # 加载manifest获取subset信息
    manifest = pd.read_csv(manifest_path)
    print(f"\nManifest loaded: {len(manifest)} samples")
    print(f"Subset distribution: {manifest['subset'].value_counts().to_dict()}")
    
    # 加载原始QA数据
    train_qa = load_qa_data(os.path.join(original_qa_dir, 'octa_qa_train.json'))
    val_qa = load_qa_data(os.path.join(original_qa_dir, 'octa_qa_val.json'))
    test_qa = load_qa_data(os.path.join(original_qa_dir, 'octa_qa_test.json'))
    
    print(f"\nOriginal QA data:")
    print(f"  Train: {len(train_qa)}")
    print(f"  Val: {len(val_qa)}")
    print(f"  Test: {len(test_qa)}")
    
    # 创建输出目录
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # 为每个subset生成数据
    for subset in ['OCTA_6mm', 'OCTA_3mm']:
        subset_dir = output_path / subset.lower().replace('octa_', '')
        subset_dir.mkdir(exist_ok=True)
        
        # 筛选训练数据
        train_filtered = filter_qa_by_subset(train_qa, subset)
        val_filtered = filter_qa_by_subset(val_qa, subset)
        test_filtered = filter_qa_by_subset(test_qa, subset)
        
        print(f"\n{subset}:")
        print(f"  Train: {len(train_filtered)}")
        print(f"  Val: {len(val_filtered)}")
        print(f"  Test: {len(test_filtered)}")
        
        # 保存
        with open(subset_dir / 'train.json', 'w', encoding='utf-8') as f:
            json.dump(train_filtered, f, indent=2, ensure_ascii=False)
        
        with open(subset_dir / 'val.json', 'w', encoding='utf-8') as f:
            json.dump(val_filtered, f, indent=2, ensure_ascii=False)
        
        with open(subset_dir / 'test.json', 'w', encoding='utf-8') as f:
            json.dump(test_filtered, f, indent=2, ensure_ascii=False)
        
        print(f"  ✓ Saved to {subset_dir}")
    
    # 生成cross-test数据 (用另一个subset的全部数据作为测试)
    print("\n生成Cross-Protocol测试数据...")
    
    # 6mm训练 → 3mm测试
    all_3mm = filter_qa_by_subset(train_qa + val_qa + test_qa, 'OCTA_3mm')
    with open(output_path / '6mm' / 'test_cross_3mm.json', 'w', encoding='utf-8') as f:
        json.dump(all_3mm, f, indent=2, ensure_ascii=False)
    print(f"  6mm→3mm test: {len(all_3mm)} samples")
    
    # 3mm训练 → 6mm测试
    all_6mm = filter_qa_by_subset(train_qa + val_qa + test_qa, 'OCTA_6mm')
    with open(output_path / '3mm' / 'test_cross_6mm.json', 'w', encoding='utf-8') as f:
        json.dump(all_6mm, f, indent=2, ensure_ascii=False)
    print(f"  3mm→6mm test: {len(all_6mm)} samples")
    
    # 生成配置文件
    config = {
        'experiments': [
            {
                'name': 'Exp-A: 6mm→6mm',
                'train': str(output_path / '6mm' / 'train.json'),
                'val': str(output_path / '6mm' / 'val.json'),
                'test': str(output_path / '6mm' / 'test.json'),
                'description': 'Baseline: Same protocol'
            },
            {
                'name': 'Exp-B: 6mm→3mm',
                'train': str(output_path / '6mm' / 'train.json'),
                'val': str(output_path / '6mm' / 'val.json'),
                'test': str(output_path / '6mm' / 'test_cross_3mm.json'),
                'description': 'Cross-protocol generalization'
            },
            {
                'name': 'Exp-C: 3mm→3mm',
                'train': str(output_path / '3mm' / 'train.json'),
                'val': str(output_path / '3mm' / 'val.json'),
                'test': str(output_path / '3mm' / 'test.json'),
                'description': 'Baseline: Same protocol'
            },
            {
                'name': 'Exp-D: 3mm→6mm',
                'train': str(output_path / '3mm' / 'train.json'),
                'val': str(output_path / '3mm' / 'val.json'),
                'test': str(output_path / '3mm' / 'test_cross_6mm.json'),
                'description': 'Cross-protocol generalization'
            },
        ]
    }
    
    with open(output_path / 'experiment_config.json', 'w') as f:
        json.dump(config, f, indent=2)
    
    print(f"\n✓ Configuration saved to {output_path / 'experiment_config.json'}")
    print("\n" + "="*70)
    print("Cross-Protocol QA数据生成完成!")
    print("="*70)
    
    return config


def main():
    parser = argparse.ArgumentParser(description='Generate Cross-Protocol QA Data')
    
    parser.add_argument('--original_qa_dir', type=str,
                       default='/home/jovyan/work/outputs/octa_vlm/qa_data_v4',
                       help='Original QA data directory')
    parser.add_argument('--manifest', type=str,
                       default='/home/jovyan/work/Datasets/OCTA500_data/manifests/octa500_manifest_v2.csv',
                       help='Manifest CSV path')
    parser.add_argument('--output_dir', type=str,
                       default='/home/jovyan/work/outputs/octa_vlm/cross_protocol_qa',
                       help='Output directory')
    
    args = parser.parse_args()
    
    generate_cross_protocol_qa(
        args.original_qa_dir,
        args.manifest,
        args.output_dir,
    )


if __name__ == '__main__':
    main()
