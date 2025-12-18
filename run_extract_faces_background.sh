#!/bin/bash

# 后台运行MAFW人脸提取脚本
# 即使终端关闭也能继续运行

echo "开始后台运行MAFW人脸提取任务..."
echo "日志文件: /mnt/disk2/jiwenyu/ABVnet/ABVnet-main/extract_faces_mafw.log"
echo "进程ID将保存到: /mnt/disk2/jiwenyu/ABVnet/ABVnet-main/extract_faces_pid.txt"

# 激活conda环境
source /mnt/disk2/jiwenyu/miniconda3/etc/profile.d/conda.sh
conda activate ABVnet

# 后台运行Python脚本
nohup python /mnt/disk2/jiwenyu/ABVnet/ABVnet-main/data_utils/extract_faces_mfaw.py > /mnt/disk2/jiwenyu/ABVnet/ABVnet-main/extract_faces_mafw.log 2>&1 &

# 保存进程ID
echo $! > /mnt/disk2/jiwenyu/ABVnet/ABVnet-main/extract_faces_pid.txt

echo "任务已启动！"
echo "进程ID: $!"
echo "查看日志: tail -f /mnt/disk2/jiwenyu/ABVnet/ABVnet-main/extract_faces_mafw.log"
echo "停止任务: kill $(cat /mnt/disk2/jiwenyu/ABVnet/ABVnet-main/extract_faces_pid.txt)"
