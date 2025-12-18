#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import glob

def update_annotation_paths():
    """
    将annotation目录下的DFEW_set_*_test.txt文件中的路径从/autodl-tmp替换为/mnt/disk2/jiwenyu/ABVnet/ABVnet-main
    并将修改后的文件保存到new_annotation目录
    """
    # 定义路径替换
    old_path = "/mnt/disk2/jiwenyu/ABVnet/ABVnet-main/Data"
    new_path = "/mnt/disk2/jiwenyu/ABVnet/ABVnet-main"
    
    # 获取annotation目录和新目录
    annotation_dir = "/mnt/disk2/jiwenyu/ABVnet/ABVnet-main/annotation"
    new_annotation_dir = "/mnt/disk2/jiwenyu/ABVnet/ABVnet-main/annotation"
    
    # 创建new_annotation目录（如果不存在）
    os.makedirs(new_annotation_dir, exist_ok=True)
    print(f"创建/确认new_annotation目录: {new_annotation_dir}")
    
    # 查找所有需要处理的文件
    patterns = [
        "DFEW_set_*_test.txt",
        "DFEW_set_*_train.txt", 
        # "MAFW_set_*_test_faces.txt",
        # "MAFW_set_*_train_faces.txt"
    ]
    
    files = []
    for pattern in patterns:
        full_pattern = os.path.join(annotation_dir, pattern)
        files.extend(glob.glob(full_pattern))
    
    print(f"找到 {len(files)} 个文件需要处理:")
    for file_path in files:
        print(f"  - {os.path.basename(file_path)}")
    
    # 处理每个文件
    for file_path in files:
        filename = os.path.basename(file_path)
        print(f"\n正在处理: {filename}")
        
        try:
            # 读取原文件内容
            with open(file_path, 'r', encoding='utf-8') as f:
                lines = f.readlines()
            
            # 替换路径
            updated_lines = []
            changes_count = 0
            
            for line in lines:
                if old_path in line:
                    updated_line = line.replace(old_path, new_path)
                    updated_lines.append(updated_line)
                    changes_count += 1
                else:
                    updated_lines.append(line)
            
            # 写到new_annotation目录
            new_file_path = os.path.join(new_annotation_dir, filename)
            with open(new_file_path, 'w', encoding='utf-8') as f:
                f.writelines(updated_lines)
            
            print(f"  ✓ 完成! 替换了 {changes_count} 行，保存到: {new_file_path}")
            
        except Exception as e:
            print(f"  ✗ 处理失败: {str(e)}")
    
    print(f"\n路径替换完成!")
    print(f"从: {old_path}")
    print(f"到: {new_path}")

if __name__ == "__main__":
    update_annotation_paths()
