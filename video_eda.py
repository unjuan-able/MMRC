import os
import glob
import cv2
import numpy as np

def analyze_video_dataset(video_dir):
    categories = ['normal', 'abnormal']
    frame_counts = []
    durations = []
    fps_list = []
    
    print("[*] 开始扫描视频数据集...")
    
    for cat in categories:
        # 假设你的视频格式是 mp4，如果是 avi 请自行修改后缀
        vid_paths = glob.glob(os.path.join(video_dir, cat, "*.mp4"))
        
        for vid_path in vid_paths:
            # cv2.VideoCapture 只读取文件头，速度极快
            cap = cv2.VideoCapture(vid_path)
            if not cap.isOpened():
                print(f"[-] 警告: 无法打开视频 {vid_path}")
                continue
                
            # 获取帧率和总帧数
            fps = cap.get(cv2.CAP_PROP_FPS)
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            
            # 容错：防止坏文件导致除零错误
            if fps > 0 and total_frames > 0:
                duration = total_frames / fps
                frame_counts.append(total_frames)
                durations.append(duration)
                fps_list.append(fps)
                
            cap.release()
            
    if not frame_counts:
        print("[-] 错误: 没有找到有效的视频文件！请检查路径。")
        return
        
    # 打印统计结果
    print("\n" + "="*45)
    print("📊 视频数据集统计报告")
    print("="*45)
    print(f"视频总数:\t{len(frame_counts)} 个")
    print(f"平均 FPS:\t{np.mean(fps_list):.2f}")
    print("-" * 45)
    print("⏱️ 时长统计 (秒):")
    print(f"  - 最短:\t{np.min(durations):.2f} s")
    print(f"  - 最长:\t{np.max(durations):.2f} s")
    print(f"  - 平均:\t{np.mean(durations):.2f} s")
    print(f"  - 中位数:\t{np.median(durations):.2f} s")
    print(f"  - 90%短于:\t{np.percentile(durations, 90):.2f} s")
    print("-" * 45)
    print("🎞️ 帧数统计:")
    print(f"  - 最少:\t{np.min(frame_counts)} 帧")
    print(f"  - 最多:\t{np.max(frame_counts)} 帧")
    print(f"  - 平均:\t{int(np.mean(frame_counts))} 帧")
    print(f"  - 中位数:\t{int(np.median(frame_counts))} 帧")
    print("="*45)

if __name__ == "__main__":
    # 请替换为你真实的视频数据存放根目录
    video_root = './dataset/video_data'
    analyze_video_dataset(video_root)