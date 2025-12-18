#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import subprocess
from tqdm import tqdm
import glob

def extract_audio_from_videos():
    """
    从clip_original目录中的视频文件提取音频到raw_wav目录
    """
    # 设置路径
    video_dir = '/mnt/disk2/jiwenyu/ABVnet/ABVnet-main/DFEW/clip_original'
    audio_dir = '/mnt/disk2/jiwenyu/ABVnet/ABVnet-main/DFEW/raw_wav'
    
    # 确保音频目录存在
    os.makedirs(audio_dir, exist_ok=True)
    
    # 获取所有mp4视频文件
    video_files = glob.glob(os.path.join(video_dir, '*.mp4'))
    
    if not video_files:
        print(f"在 {video_dir} 中没有找到mp4文件")
        return
    
    print(f"找到 {len(video_files)} 个视频文件需要处理")
    
    # 处理每个视频文件
    for video_path in tqdm(video_files, desc="提取音频"):
        video_filename = os.path.basename(video_path)
        audio_filename = video_filename.replace('.mp4', '.wav')
        audio_path = os.path.join(audio_dir, audio_filename)
        
        # 如果音频文件已存在，跳过
        if os.path.exists(audio_path):
            continue
        
        try:
            # 使用ffmpeg提取音频
            # 注意：模型会使用原始采样率进行fbank计算，所以这里保持原始采样率
            cmd = [
                'ffmpeg',
                '-i', video_path,
                '-vn',  # 不处理视频流
                '-acodec', 'pcm_s16le',  # 音频编码：16位PCM
                '-ar', '16000',  # 采样率：16kHz（符合AudioMAE要求）
                '-ac', '1',  # 单声道
                '-y',  # 覆盖输出文件
                audio_path
            ]
            
            # 执行命令，忽略输出
            subprocess.run(cmd, capture_output=True, check=True)
            
        except subprocess.CalledProcessError as e:
            print(f"处理 {video_filename} 时出错: {e}")
        except Exception as e:
            print(f"处理 {video_filename} 时出现未知错误: {e}")
    
    print("音频提取完成！")
    
    # 统计结果
    extracted_count = len(glob.glob(os.path.join(audio_dir, '*.wav')))
    print(f"成功提取 {extracted_count} 个音频文件")

if __name__ == "__main__":
    extract_audio_from_videos()