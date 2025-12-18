import os
import cv2
from facenet_pytorch import MTCNN, InceptionResnetV1
import torch
from tqdm import tqdm
import logging
import time
from datetime import datetime

# 设置日志
log_file = '/mnt/disk2/jiwenyu/ABVnet/ABVnet-main/extract_faces_mafw.log'
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(log_file, encoding='utf-8'),
        logging.StreamHandler()  # 同时输出到终端
    ]
)
logger = logging.getLogger(__name__)

device = torch.device('cuda')
mtcnn = MTCNN(image_size=(1280, 720), device=device)
root_dir = '/mnt/disk2/jiwenyu/ABVnet/ABVnet-main/MAFW/raw'
write_dir = '/mnt/disk2/jiwenyu/ABVnet/ABVnet-main/MAFW/clips_faces'

def process_video(filename, output_folder, i, total_files):
    """处理单个视频文件"""
    try:
        cap = cv2.VideoCapture(os.path.join(root_dir, filename))
        if not cap.isOpened():
            logger.error(f"无法打开视频文件: {filename}")
            return 0, False
        
        # 获取视频属性
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        
        logger.info(f"处理视频: {filename} (分辨率: {width}x{height}, FPS: {fps}, 总帧数: {total_frames})")
        
        frame_count = 0
        while True:
            ret, im = cap.read()
            if not ret:
                break
            
            # 转换BGR到RGB
            temp = im[:, :, -1]
            im_rgb = im.copy()
            im_rgb[:, :, -1] = im_rgb[:, :, 0]
            im_rgb[:, :, 0] = temp
            im_rgb = torch.tensor(im_rgb)
            im_rgb = im_rgb.to(device)
            
            # 人脸检测
            bbox = mtcnn.detect(im_rgb)
            if bbox[0] is not None:
                # 计算合并边界框
                xs = [x[0] for x in bbox[0]]
                ys = [x[1] for x in bbox[0]]
                x2s = [x[2] for x in bbox[0]]
                y2s = [x[3] for x in bbox[0]]
                bbox = [min(xs), min(ys), max(x2s), max(y2s)]
                
                bbox = [round(x) for x in bbox]
                x1, y1, x2, y2 = bbox
                y1 = max(0, y1)
                x1 = max(0, x1)
                w = y2 - y1
                h = x2 - x1
                
                # 调整边界框为正方形
                if w > h:
                    diff = w - h
                    x2 += diff // 2
                    x1 -= diff // 2
                elif h > w:
                    diff = h - w
                    y2 += diff // 2
                    y1 -= diff // 2
                
                im = im[max(0, y1):y2, max(0, x1):x2, :]
                cv2.imwrite(os.path.join(output_folder, str(frame_count) + '.jpg'), im)
                frame_count += 1
            else:
                # 如果没有检测到人脸，保存中心区域
                ss = min(im.shape[0] // 2, im.shape[1] // 2)
                im = im[im.shape[0] // 2 - ss // 2:im.shape[0] // 2 + ss // 2,
                     im.shape[1] // 2 - ss // 2:im.shape[1] // 2 + ss // 2, :]
                cv2.imwrite(os.path.join(output_folder, str(frame_count) + '.jpg'), im)
                frame_count += 1
        
        cap.release()
        logger.info(f"处理完成: {filename} -> {frame_count} 帧 ({i+1}/{total_files})")
        return frame_count, True
        
    except Exception as e:
        logger.error(f"处理视频 {filename} 时出错: {str(e)}")
        if 'cap' in locals():
            cap.release()
        return 0, False

def main():
    """主函数"""
    start_time = time.time()
    logger.info("=== 开始MAFW人脸提取任务 ===")
    logger.info(f"输入目录: {root_dir}")
    logger.info(f"输出目录: {write_dir}")
    logger.info(f"日志文件: {log_file}")
    
    # 确保输出目录存在
    os.makedirs(write_dir, exist_ok=True)
    
    # 获取所有视频文件列表
    all_files = [f for f in os.listdir(root_dir) if f.endswith('.mp4')]
    total_files = len(all_files)
    processed_count = 0
    skipped_count = 0
    error_count = 0
    
    logger.info(f"总共找到 {total_files} 个视频文件需要处理")
    
    for i, filename in enumerate(all_files):
        video_name = filename.split('.')[0]
        output_folder = os.path.join(write_dir, video_name)
        
        # 检查是否已经处理过这个视频
        if os.path.exists(output_folder) and len(os.listdir(output_folder)) > 0:
            skipped_count += 1
            logger.info(f"跳过已处理的视频: {filename} ({i+1}/{total_files})")
            continue
        
        # 创建输出文件夹（如果不存在）
        if not os.path.exists(output_folder):
            os.makedirs(output_folder)
        
        # 处理视频
        frame_count, success = process_video(filename, output_folder, i, total_files)
        
        if success:
            processed_count += 1
        else:
            error_count += 1
        
        # 每处理10个文件输出一次进度
        if (i + 1) % 10 == 0:
            elapsed_time = time.time() - start_time
            logger.info(f"进度: {i+1}/{total_files} ({(i+1)/total_files*100:.1f}%) - 已处理: {processed_count}, 跳过: {skipped_count}, 错误: {error_count}, 耗时: {elapsed_time:.1f}s")
    
    # 打印最终统计信息
    total_time = time.time() - start_time
    logger.info(f"\n=== 处理完成 ===")
    logger.info(f"总文件数: {total_files}")
    logger.info(f"新处理文件: {processed_count}")
    logger.info(f"跳过文件: {skipped_count}")
    logger.info(f"错误文件: {error_count}")
    logger.info(f"完成率: {((processed_count + skipped_count) / total_files * 100):.1f}%")
    logger.info(f"总耗时: {total_time:.1f}秒")
    logger.info(f"平均每个文件: {total_time/total_files:.1f}秒")

if __name__ == "__main__":
    main()