#!/usr/bin/env python3
"""
将 data/split 中的数据集转换为 PoSE 训练所需的格式

原始格式:
    {"input_ids": [...], "labels": int, "source": [...]}

目标格式 (PoSE原始版本需要text字段):
    {"text": "...", "input_ids": [...], "labels": [...]}
"""

import json
import os
from pathlib import Path
from tqdm import tqdm
import transformers

def count_lines(filepath):
    """快速统计文件行数"""
    with open(filepath, 'r') as f:
        return sum(1 for _ in f)

def convert_file(input_path: str, output_path: str, tokenizer):
    """转换单个JSONL文件"""
    print(f"Processing: {input_path} -> {output_path}")
    
    # 统计总行数用于进度条
    total_lines = count_lines(input_path)
    
    with open(input_path, 'r', encoding='utf-8') as f_in, \
         open(output_path, 'w', encoding='utf-8') as f_out:
        
        for line in tqdm(f_in, total=total_lines, desc=os.path.basename(input_path)):
            data = json.loads(line.strip())
            
            # 提取input_ids
            input_ids = data['input_ids']
            
            # 将input_ids解码为text
            text = tokenizer.decode(input_ids, skip_special_tokens=True)
            
            # 创建PoSE格式
            pose_data = {
                'text': text,
                'input_ids': input_ids,
                'labels': input_ids  # PoSE训练中labels与input_ids相同
            }
            
            f_out.write(json.dumps(pose_data, ensure_ascii=False) + '\n')
    
    print(f"Done: {output_path}")

def main():
    # 加载tokenizer用于解码input_ids
    print("Loading tokenizer...")
    tokenizer = transformers.AutoTokenizer.from_pretrained(
        "Llama-2-7b-hf",
        use_fast=True,
        trust_remote_code=True
    )
    print("Tokenizer loaded.")
    
    # 输入输出目录
    input_dir = Path('data/split')
    output_dir = Path('data/pose_format')
    
    # 创建输出目录
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # 要处理的文件列表
    files = [
        'slim_4k_train.jsonl',
        'slim_4k_test.jsonl', 
        'slim_4k_valid.jsonl'
    ]
    
    for filename in files:
        input_path = input_dir / filename
        output_path = output_dir / filename
        
        if input_path.exists():
            convert_file(str(input_path), str(output_path), tokenizer)
        else:
            print(f"Warning: {input_path} not found, skipping...")
    
    print("\n转换完成! 输出文件位于: data/pose_format/")
    print("\n文件列表:")
    for f in output_dir.glob('*.jsonl'):
        print(f"  - {f}")

if __name__ == '__main__':
    main()
