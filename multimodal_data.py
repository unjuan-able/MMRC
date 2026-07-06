#siglip_encoer4video and CNN_encoder4sensor
import os
import glob
import torch
import torch.nn as nn
import torch.nn.functional as F
import pandas as pd
import numpy as np
import torchvision.io as io
from torch.utils.data import Dataset, DataLoader
from transformers import SiglipVisionModel, AutoProcessor

# ----------------------------------------------------
# 0. 环境与设备准备
# ----------------------------------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"[*] 当前使用的计算设备: {device}")

# ----------------------------------------------------
# 1. 定义序列特征 Encoders
# ----------------------------------------------------
class SiglipVideoEncoder(nn.Module):
    def __init__(self, model_name="google/siglip-base-patch16-224", freeze=True):
        super(SiglipVideoEncoder, self).__init__()
        self.siglip = SiglipVisionModel.from_pretrained(model_name)
        self.out_dim = self.siglip.config.hidden_size 
        
        if freeze:
            for param in self.siglip.parameters():
                param.requires_grad = False
                
    def forward(self, video_tensor):
        # video_tensor shape: [B, T_v, C, H, W]
        B, T_v, C, H, W = video_tensor.shape
        images = video_tensor.view(B * T_v, C, H, W)
        
        outputs = self.siglip(pixel_values=images)
        features = outputs.pooler_output # [B * T_v, 768]
        
        sequence_features = features.view(B, T_v, self.out_dim)
        return sequence_features

class SensorSequenceEncoder(nn.Module):
    def __init__(self, in_channels=6, embed_dim=128):
        super(SensorSequenceEncoder, self).__init__()
        # 经过 3 层 stride=2，时间长度缩小为 1/8
        self.net = nn.Sequential(
            nn.Conv1d(in_channels, 32, kernel_size=5, stride=2, padding=2),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.Conv1d(32, 64, kernel_size=5, stride=2, padding=2),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Conv1d(64, embed_dim, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm1d(embed_dim),
            nn.ReLU()
        )

    def forward(self, sensor_data):
        # sensor_data shape: [B, C, T_s_fixed]
        features = self.net(sensor_data) # [B, embed_dim, T_s_fixed/8]
        features = features.transpose(1, 2) # -> [B, T_s_fixed/8, embed_dim]
        return features

# ----------------------------------------------------
# 2. 定义多模态 Dataset (负责加载、预处理、对齐)
# ----------------------------------------------------
class MultimodalFeatureDataset(Dataset):
    def __init__(self, src_tab_dir, src_vid_dir, processor, num_frames=5, max_sensor_len=300):
        self.processor = processor
        self.num_frames = num_frames
        self.max_sensor_len = max_sensor_len # 设定最大序列长度
        self.samples = []
        
        # ... (文件扫描逻辑保持不变，原样保留) ...
        categories = ['normal', 'abnormal']
        for cat in categories:
            csv_files = glob.glob(os.path.join(src_tab_dir, cat, "*.csv"))
            for csv_path in csv_files:
                user_id = os.path.basename(csv_path).replace('.csv', '')
                vid_path = os.path.join(src_vid_dir, cat, f"action_{user_id}.mp4")
                if os.path.exists(vid_path):
                    self.samples.append((user_id, cat, csv_path, vid_path))
                else:
                    print(f"[-] 警告: 找不到视频文件 {vid_path}，已跳过。")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        user_id, cat, csv_path, vid_path = self.samples[idx]
        
        # ==========================================
        # A. 传感器数据：Z-Score归一化 -> 截断/填充 -> 生成 Mask
        # ==========================================
        df = pd.read_csv(csv_path)
        sensor_array = df.iloc[:, 2:].values.astype(np.float32)
        
        mean = np.mean(sensor_array, axis=0)
        std = np.std(sensor_array, axis=0)
        sensor_array = (sensor_array - mean) / (std + 1e-8)
        
        # 转置为 [C, T_raw]
        sensor_tensor = torch.from_numpy(sensor_array).T 
        C, T_raw = sensor_tensor.shape
        
        # 初始化全为 False (0) 的 Mask
        attention_mask = torch.zeros(self.max_sensor_len, dtype=torch.bool)
        
        if T_raw >= self.max_sensor_len:
            # 策略1: 超过最大长度，直接截断
            sensor_tensor = sensor_tensor[:, :self.max_sensor_len]
            attention_mask[:] = True
        else:
            # 策略2: 不足最大长度，末尾补 0 (Padding)
            pad_len = self.max_sensor_len - T_raw
            # F.pad 的 padding 格式为 (pad_left, pad_right)，作用于最后一个维度
            sensor_tensor = F.pad(sensor_tensor, (0, pad_len), mode='constant', value=0.0)
            attention_mask[:T_raw] = True # 只有真实数据部分为 True
        
        # ==========================================
        # B. 视频数据处理 (保持原样)
        # ==========================================
        try:
            video, _, _ = io.read_video(vid_path, pts_unit='sec', output_format='TCHW')
            total_frames = video.shape[0]
            if total_frames > 0:
                indices = torch.linspace(0, total_frames - 1, self.num_frames).long()
                sampled_video = video[indices]
                frames = list(sampled_video.permute(0, 2, 3, 1).numpy())
            else:
                frames = [np.zeros((224, 224, 3), dtype=np.uint8) for _ in range(self.num_frames)]
        except Exception as e:
            frames = [np.zeros((224, 224, 3), dtype=np.uint8) for _ in range(self.num_frames)]
            
        processed_video = self.processor(images=frames, return_tensors="pt")
        video_tensor = processed_video.pixel_values 
        
        # 注意这里新增了 attention_mask 的返回
        return user_id, cat, sensor_tensor, attention_mask, video_tensor

# ----------------------------------------------------
# 3. 离线批量提取逻辑
# ----------------------------------------------------
def batch_extract_and_save(dataloader, video_enc, sensor_enc, output_root):
    for cat in ['normal', 'abnormal']:
        os.makedirs(os.path.join(output_root, 'tabular_features', cat), exist_ok=True)
        os.makedirs(os.path.join(output_root, 'video_features', cat), exist_ok=True)
        
    print(f"[*] 开始特征提取任务，总批次数: {len(dataloader)}")
    
    with torch.no_grad():
        # 注意拆包时加入了 attention_masks
        for batch_idx, (user_ids, cats, sensor_tensors, attention_masks, video_tensors) in enumerate(dataloader):
            sensor_tensors = sensor_tensors.to(device)
            video_tensors = video_tensors.to(device)
            attention_masks = attention_masks.to(device)
            
            # 批量推理
            tab_feats = sensor_enc(sensor_tensors) # [B, T_downsampled, 128]
            vid_feats = video_enc(video_tensors)   # [B, 5, 768]
            
            # --- 核心新增: 对齐 Mask 的长度 ---
            # CNN 缩小了 8 倍，Mask 也需要用 MaxPool1d 缩小 8 倍
            # [B, T] -> [B, 1, T] -> MaxPool -> [B, T/8]
            downsampled_masks = F.max_pool1d(
                attention_masks.float().unsqueeze(1), 
                kernel_size=8, 
                stride=8
            ).squeeze(1) > 0
            
            # 移回 CPU
            tab_feats = tab_feats.cpu()
            vid_feats = vid_feats.cpu()
            downsampled_masks = downsampled_masks.cpu()
            
            for i in range(len(user_ids)):
                uid = user_ids[i]
                category = cats[i]
                
                out_tab_dir = os.path.join(output_root, 'tabular_features', category)
                out_vid_dir = os.path.join(output_root, 'video_features', category)
                
                # --- 核心新增: 将特征和对应的 Mask 打包保存 ---
                # 后续 Transformer 可以直接读取 mask 给 attention 层使用
                sensor_dict = {
                    'feature': tab_feats[i],       # [T/8, 128]
                    'mask': downsampled_masks[i]   # [T/8] (布尔值)
                }
                
                torch.save(sensor_dict, os.path.join(out_tab_dir, f"{uid}.pt"))
                torch.save(vid_feats[i], os.path.join(out_vid_dir, f"action_{uid}.pt"))
                
            if (batch_idx + 1) % 10 == 0:
                print(f"[+] 已处理 {batch_idx + 1} 批次...")
                
    print("[+] 离线批量特征提取完成！")

# ----------------------------------------------------
# 4. 执行主程序
# ----------------------------------------------------
if __name__ == "__main__":
    # 配置路径
    sensor_dir = './dataset/sensor_data'
    video_dir = './dataset/video_data'
    output_dir = './dataset/feature_root'
    model_name = "google/siglip-base-patch16-224"
    
    # 1. 实例化模型、Processor 并移至设备
    processor = AutoProcessor.from_pretrained(model_name)
    video_encoder = SiglipVideoEncoder(model_name=model_name).eval().to(device)
    sensor_encoder = SensorSequenceEncoder().eval().to(device)
    
    # 2. 构建 Dataset 和 DataLoader
    dataset = MultimodalFeatureDataset(
        src_tab_dir=sensor_dir, 
        src_vid_dir=video_dir, 
        processor=processor, 
        num_frames=5, 
        fixed_sensor_len=256  # 设定你需要的统一长度
    )
    
    dataloader = DataLoader(
        dataset, 
        batch_size=8,        # 因为 torchvision 是全量读取再切片，这里稍微调小了默认 batch_size 防爆显存
        shuffle=False, 
        num_workers=4,       # 开启多进程加速数据加载
        pin_memory=True      # 加速 CPU 到 GPU 的数据传输
    )
    
    # 3. 启动提取
    batch_extract_and_save(dataloader, video_encoder, sensor_encoder, output_dir)