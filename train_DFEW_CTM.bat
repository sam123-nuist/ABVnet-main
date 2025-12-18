@echo off
REM 训练脚本 - 带跨模态交互的CTM模块
REM 日志保存到 log_ctm 文件夹
REM 后台运行训练

set CUDA_VISIBLE_DEVICES=0
echo Starting training in background...
echo Model logs will be saved to: ./log_ctm/
echo Training logs will be saved to: dfewtrain_ctm.log
echo.

REM 使用 start /b 在后台运行，不显示新窗口
start /b python main.py --dataset DFEW --workers 8 --epochs 25 --batch-size 4 --lr 4e-5 --weight-decay 0.6e-2 --print-freq 10 --milestones 25 --temporal-layers 1 --img-size 224 --exper-name FINAL_224 --detail "CTM_crossmodal" --model-log-dir "./log_ctm" > dfewtrain_ctm.log 2>&1

echo Training process started in background.
echo You can check the progress by viewing: dfewtrain_ctm.log
echo To check if process is running, use: tasklist ^| findstr python
pause

