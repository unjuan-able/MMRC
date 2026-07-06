import os
import glob
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.nn.utils.rnn import pad_sequence
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import warnings

# 忽略 sklearn 的 ZeroDivision 警告
warnings.filterwarnings('ignore', category=UserWarning)

# ==========================================
# 1. 数据对齐与 Dataset 定义
# ==========================================
def build_feature_indexes(feature_root):
    """构建特征文件的索引和标签"""
    data_pairs = []
    categories = ['normal', 'abnormal']
    label_map = {'normal': 0, 'abnormal': 1}
    
    for cat in categories:
        tab_cat_dir = os.path.join(feature_root, 'tabular_features', cat)
        vid_cat_dir = os.path.join(feature_root, 'video_features', cat)
        
        if not os.path.exists(tab_cat_dir) or not os.path.exists(vid_cat_dir):
            continue
            
        tab_feat_files = glob.glob(os.path.join(tab_cat_dir, "*.pt"))
        for tab_path in tab_feat_files:
            user_id = os.path.basename(tab_path).replace('.pt', '')
            vid_path = os.path.join(vid_cat_dir, f"action_{user_id}.pt")
            
            if os.path.exists(vid_path):
                data_pairs.append({
                    'user_id': user_id,
                    'tab_feat_path': tab_path,
                    'vid_feat_path': vid_path,
                    'label': label_map[cat]
                })
    return data_pairs

def custom_collate_fn(batch):
    tab_list = []
    vid_list = []
    label_list = []
    
    for tab, vid, label in batch:
        if tab.dim() == 1:
            tab = tab.unsqueeze(0)
        if vid.dim() == 1:
            vid = vid.unsqueeze(0)
            
        tab_list.append(tab)
        vid_list.append(vid)
        label_list.append(label)
    
    # 记录每个序列的真实长度
    tab_lengths = torch.tensor([len(t) for t in tab_list])
    vid_lengths = torch.tensor([len(v) for v in vid_list])
        
    tab_padded = pad_sequence(tab_list, batch_first=True)
    vid_padded = pad_sequence(vid_list, batch_first=True)
    labels = torch.stack(label_list)
    
    # 生成 Mask (True 表示该位置是填充的无效数据，Transformer 会忽略它)
    B, max_tab_len, _ = tab_padded.shape
    B, max_vid_len, _ = vid_padded.shape
    
    tab_mask = torch.arange(max_tab_len)[None, :] >= tab_lengths[:, None]
    vid_mask = torch.arange(max_vid_len)[None, :] >= vid_lengths[:, None]
    
    return tab_padded, vid_padded, labels, tab_mask, vid_mask

class MultiModalFeatureDataset(Dataset):
    def __init__(self, data_pairs):
        self.data_pairs = data_pairs

    def __len__(self):
        return len(self.data_pairs)

    def __getitem__(self, idx):
        item = self.data_pairs[idx]
        tab_feature = torch.load(item['tab_feat_path'], weights_only=True).clone()
        vid_feature = torch.load(item['vid_feat_path'], weights_only=True).clone()
        label = torch.tensor(item['label'], dtype=torch.long)
        
        return tab_feature, vid_feature, label

# ==========================================
# 2. 多模态 Transformer 融合模型定义 (加入对比学习)
# ==========================================
class MultiModalTransformer(nn.Module):
    def __init__(self, video_dim=768, sensor_dim=128, embed_dim=256, num_classes=2, num_heads=4, num_layers=2):
        super(MultiModalTransformer, self).__init__()
        
        # 1. 维度统一映射层
        self.vid_proj = nn.Linear(video_dim, embed_dim)
        self.sen_proj = nn.Linear(sensor_dim, embed_dim)
        
        # 2. 独立的 LayerNorm 消除模态尺度的数值差异
        self.vid_norm = nn.LayerNorm(embed_dim)
        self.sen_norm = nn.LayerNorm(embed_dim)
        
        # 4. 分类专用 Token (已移除 InfoNCE 需要的 logit_scale)
        self.cls_token = nn.Parameter(torch.randn(1, 1, embed_dim))
        
        # 5. 模态类型编码 
        self.modality_embed = nn.Embedding(2, embed_dim) 
        
        # 6. 时间位置编码 (缩小初始化的方差以稳定训练)
        self.vid_pos_embed = nn.Parameter(torch.randn(1, 512, embed_dim) * 0.02)
        self.sen_pos_embed = nn.Parameter(torch.randn(1, 512, embed_dim) * 0.02)
        
        # 7. 主体 Transformer Encoder
        encoder_layer = nn.TransformerEncoderLayer(d_model=embed_dim, nhead=num_heads, batch_first=True, dropout=0.3)
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        
        # 8. 分类头 
        self.mlp_head = nn.Sequential(
            nn.LayerNorm(embed_dim),
            nn.Linear(embed_dim, 64),
            nn.GELU(), 
            nn.Dropout(0.2),
            nn.Linear(64, num_classes)
        )

    def _masked_mean_pooling(self, feat, mask):
        """忽略 Padding 部分，安全地计算序列的全局平均特征，用于对比学习"""
        # mask 中 True 表示 Padding，所以有效位是 ~mask
        valid_mask = (~mask).float().unsqueeze(-1) # [B, T, 1]
        sum_feat = (feat * valid_mask).sum(dim=1)  # [B, D]
        valid_counts = valid_mask.sum(dim=1).clamp(min=1e-9) # 防止除零
        return sum_feat / valid_counts

    def forward(self, vid_seq, sen_seq, vid_mask=None, sen_mask=None):
        if vid_seq.dim() == 2:
            vid_seq = vid_seq.unsqueeze(1)
        if sen_seq.dim() == 2:
            sen_seq = sen_seq.unsqueeze(1)
            
        B, T_v, _ = vid_seq.shape
        B, T_s, _ = sen_seq.shape
        
        # A. 映射维度与归一化
        v_feat_proj = self.vid_norm(self.vid_proj(vid_seq))
        s_feat_proj = self.sen_norm(self.sen_proj(sen_seq))
        
        # ==========================================
        # 新增核心：提取全局表征用于交叉模态对比学习
        # ==========================================
        # 如果未提供 Mask，默认全部为有效数据
        v_mask_valid = vid_mask if vid_mask is not None else torch.zeros(B, T_v, dtype=torch.bool, device=vid_seq.device)
        s_mask_valid = sen_mask if sen_mask is not None else torch.zeros(B, T_s, dtype=torch.bool, device=sen_seq.device)
        
        v_global = self._masked_mean_pooling(v_feat_proj, v_mask_valid)
        s_global = self._masked_mean_pooling(s_feat_proj, s_mask_valid)
        
        # B. 加入位置编码与模态标识
        v_feat = v_feat_proj + self.vid_pos_embed[:, :T_v, :]
        s_feat = s_feat_proj + self.sen_pos_embed[:, :T_s, :]
        
        v_feat = v_feat + self.modality_embed(torch.tensor(0, device=v_feat.device))
        s_feat = s_feat + self.modality_embed(torch.tensor(1, device=s_feat.device))
        
        # C. 拼接序列 -> [CLS, Video_Tokens, Sensor_Tokens]
        cls_tokens = self.cls_token.expand(B, -1, -1)
        fused_seq = torch.cat((cls_tokens, v_feat, s_feat), dim=1) 
        
        # D. 处理 Attention Mask 
        if vid_mask is not None and sen_mask is not None:
            cls_mask = torch.zeros(B, 1, dtype=torch.bool, device=vid_seq.device)
            fused_mask = torch.cat((cls_mask, vid_mask, sen_mask), dim=1)
        else:
            fused_mask = None
            
        # E. Transformer 融合学习
        out_seq = self.transformer(fused_seq, src_key_padding_mask=fused_mask)
        
        # F. 取出第0个位置的 CLS Token 结果进行分类
        cls_out = out_seq[:, 0, :]
        logits = self.mlp_head(cls_out)
        
        # 返回分类 logits 的同时，返回提取的全局特征
        return logits, v_global, s_global

# ==========================================
# 新增: 切片 Wasserstein 距离 (Sliced Wasserstein Distance)
# ==========================================
def sliced_wasserstein_distance(x, y, num_projections=50):
    """
    计算两个特征分布之间的 Sliced Wasserstein Distance (SWD)。
    通过随机投影将高维分布降维到 1D 进行排序匹配，实现宏观模态分布的对齐。
    """
    dim = x.size(1)
    # 1. 生成随机投影矩阵并归一化 [dim, num_projections]
    projections = torch.randn(dim, num_projections, device=x.device)
    projections = F.normalize(projections, p=2, dim=0)
    
    # 2. 将高维特征投影到 1D
    x_proj = x.matmul(projections) # [B, num_projections]
    y_proj = y.matmul(projections) # [B, num_projections]
    
    # 3. 对投影后的 1D 特征进行排序 (按 Batch 维度)
    x_proj_sorted, _ = torch.sort(x_proj, dim=0)
    y_proj_sorted, _ = torch.sort(y_proj, dim=0)
    
    # 4. 计算 1D Wasserstein 距离 (即排序后的均方误差)
    wasserstein_dist = torch.mean((x_proj_sorted - y_proj_sorted) ** 2)
    return wasserstein_dist

# ==========================================
# 3. 训练循环逻辑 (双重损失优化)
# ==========================================
def train_model(dataloader, num_epochs=30, align_weight=0.1):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[*] 启动训练，使用设备: {device}")

    # 动态获取第一批数据以自适应特征维度
    sample_tab, sample_vid, _, _, _ = next(iter(dataloader))
    v_dim = sample_vid.shape[-1]
    s_dim = sample_tab.shape[-1]
    
    print(f"[*] 检测到特征维度 -> 视频: {v_dim}, 传感器: {s_dim}")
    model = MultiModalTransformer(video_dim=v_dim, sensor_dim=s_dim, embed_dim=256, num_classes=2).to(device)
    
    criterion_cls = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.0005, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.5)

    print("\n--- 开始训练 Transformer 融合网络 (联合 Wasserstein 距离对齐) ---")
    best_f1 = 0.0
    best_acc = 0.0
    
    for epoch in range(num_epochs):
        model.train()
        running_loss = 0.0
        running_loss_cls = 0.0
        running_loss_ws = 0.0
        correct_preds = 0
        total_preds = 0
        all_preds = []
        all_labels = []
        
        for batch_idx, (tab_feats, vid_feats, labels, tab_masks, vid_masks) in enumerate(dataloader):
            tab_feats = tab_feats.to(device)
            vid_feats = vid_feats.to(device)
            labels = labels.to(device)
            tab_masks = tab_masks.to(device)
            vid_masks = vid_masks.to(device)
            
            optimizer.zero_grad()
            
            # 模型除了返回分类结果，还返回两个模态的全局特征
            outputs, v_global, s_global = model(vid_feats, tab_feats, vid_masks, tab_masks)
            
            # 1. 计算监督分类损失
            loss_cls = criterion_cls(outputs, labels)
            
            # 2. 计算跨模态特征分布对齐损失 (Sliced Wasserstein Distance)
            loss_ws = sliced_wasserstein_distance(v_global, s_global)
            
            # 3. 总损失合并 (由 align_weight 控制对齐强度)
            # Wasserstein 距离通常比 InfoNCE 数值小且更平滑，因此建议其权重略小或保持在 0.1 - 1.0 之间
            loss = loss_cls + align_weight * loss_ws
            
            loss.backward()
            
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            
            running_loss += loss.item()
            running_loss_cls += loss_cls.item()
            running_loss_ws += loss_ws.item()
            
            _, predicted = torch.max(outputs, 1)
            total_preds += labels.size(0)
            correct_preds += (predicted == labels).sum().item()
            
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            
        scheduler.step()
        
        num_batches = len(dataloader)
        epoch_loss = running_loss / num_batches
        epoch_loss_cls = running_loss_cls / num_batches
        epoch_loss_ws = running_loss_ws / num_batches
        epoch_acc = (correct_preds / total_preds) * 100
        
        epoch_precision = precision_score(all_labels, all_preds, zero_division=0)
        epoch_recall = recall_score(all_labels, all_preds, zero_division=0)
        epoch_f1 = f1_score(all_labels, all_preds, zero_division=0)
        
        # 详细打印分类和 Wasserstein 对齐两种 Loss
        print(f"Epoch [{epoch+1}/{num_epochs}] | Total Loss: {epoch_loss:.4f} (Cls: {epoch_loss_cls:.4f} + WS: {epoch_loss_ws:.4f})")
        print(f"                  Acc: {epoch_acc:.2f}% | P: {epoch_precision:.4f} | R: {epoch_recall:.4f} | F1: {epoch_f1:.4f}")
        
        if epoch_f1 > best_f1:
            best_f1 = epoch_f1
            best_acc = epoch_acc
            torch.save(model.state_dict(), "best_multimodal_transformer.pth")

    print(f"\n--- 训练完成! 最佳 F1: {best_f1:.4f} (对应准确率: {best_acc:.2f}%) ---")
    print("[*] 最佳模型权重已保存至: best_multimodal_transformer.pth")
    return model

# ==========================================
# 4. 主程序入口
# ==========================================
if __name__ == "__main__":
    feature_root_dir = "./dataset/feature_root" 
    
    feature_pairs = build_feature_indexes(feature_root_dir)
    if len(feature_pairs) == 0:
        print("错误：未找到任何对齐的特征数据，请检查路径！")
    else:
        print(f"[*] 成功构建索引，样本总数: {len(feature_pairs)}")
        
        feature_dataset = MultiModalFeatureDataset(feature_pairs)
        feature_dataloader = DataLoader(
            dataset=feature_dataset,
            batch_size=32,       
            shuffle=True,
            num_workers=2,
            pin_memory=True,
            collate_fn=custom_collate_fn  
        )
        
        # 您可以调整 align_weight 参数控制 Wasserstein 距离对齐的力度 (推荐 0.1 左右)
        trained_model = train_model(feature_dataloader, num_epochs=30, align_weight=0.1)