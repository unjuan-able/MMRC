import os
import glob
import torch
import torch.nn as nn
import torch.optim as optim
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

# ==========================================
# 改进 1: 生成 Padding Mask
# ==========================================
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
# 2. 多模态 Transformer 融合模型定义
# ==========================================
class MultiModalTransformer(nn.Module):
    def __init__(self, video_dim=768, sensor_dim=128, embed_dim=256, num_classes=2, num_heads=4, num_layers=2):
        super(MultiModalTransformer, self).__init__()
        
        # 1. 维度统一映射层
        self.vid_proj = nn.Linear(video_dim, embed_dim)
        self.sen_proj = nn.Linear(sensor_dim, embed_dim)
        
        # 改进 2: 添加独立的 LayerNorm 消除模态尺度的数值差异
        self.vid_norm = nn.LayerNorm(embed_dim)
        self.sen_norm = nn.LayerNorm(embed_dim)
        
        # 2. 分类专用 Token
        self.cls_token = nn.Parameter(torch.randn(1, 1, embed_dim))
        
        # 3. 模态类型编码 
        self.modality_embed = nn.Embedding(2, embed_dim) 
        
        # 4. 时间位置编码 (缩小初始化的方差以稳定训练)
        self.vid_pos_embed = nn.Parameter(torch.randn(1, 512, embed_dim) * 0.02)
        self.sen_pos_embed = nn.Parameter(torch.randn(1, 512, embed_dim) * 0.02)
        
        # 5. 主体 Transformer Encoder
        encoder_layer = nn.TransformerEncoderLayer(d_model=embed_dim, nhead=num_heads, batch_first=True, dropout=0.3)
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        
        # 6. 分类头 
        self.mlp_head = nn.Sequential(
            nn.LayerNorm(embed_dim),
            nn.Linear(embed_dim, 64),
            nn.GELU(), # GELU 通常比 ReLU 在 Transformer 里表现更好
            nn.Dropout(0.2),
            nn.Linear(64, num_classes)
        )

    def forward(self, vid_seq, sen_seq, vid_mask=None, sen_mask=None):
        if vid_seq.dim() == 2:
            vid_seq = vid_seq.unsqueeze(1)
        if sen_seq.dim() == 2:
            sen_seq = sen_seq.unsqueeze(1)
            
        B, T_v, _ = vid_seq.shape
        B, T_s, _ = sen_seq.shape
        
        # A. 映射维度、归一化并加入位置编码
        v_feat = self.vid_norm(self.vid_proj(vid_seq)) + self.vid_pos_embed[:, :T_v, :]
        s_feat = self.sen_norm(self.sen_proj(sen_seq)) + self.sen_pos_embed[:, :T_s, :]
        
        # B. 加入模态标识
        v_feat = v_feat + self.modality_embed(torch.tensor(0, device=v_feat.device))
        s_feat = s_feat + self.modality_embed(torch.tensor(1, device=s_feat.device))
        
        # C. 拼接序列 -> [CLS, Video_Tokens, Sensor_Tokens]
        cls_tokens = self.cls_token.expand(B, -1, -1)
        fused_seq = torch.cat((cls_tokens, v_feat, s_feat), dim=1) 
        
        # D. 处理 Attention Mask 
        # CLS token 永远是有效的 (False)，拼接顺序必须和特征序列一致
        if vid_mask is not None and sen_mask is not None:
            cls_mask = torch.zeros(B, 1, dtype=torch.bool, device=vid_seq.device)
            fused_mask = torch.cat((cls_mask, vid_mask, sen_mask), dim=1)
        else:
            fused_mask = None
            
        # 改进 1 核心: 将 Padding Mask 喂给 Transformer
        out_seq = self.transformer(fused_seq, src_key_padding_mask=fused_mask)
        
        # E. 取出第0个位置的 CLS Token 结果进行分类
        cls_out = out_seq[:, 0, :]
        logits = self.mlp_head(cls_out)
        
        return logits

# ==========================================
# 3. 训练循环逻辑
# ==========================================
def train_model(dataloader, num_epochs=30):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[*] 启动训练，使用设备: {device}")

    # 动态获取第一批数据以自适应特征维度
    sample_tab, sample_vid, _, _, _ = next(iter(dataloader))
    v_dim = sample_vid.shape[-1]
    s_dim = sample_tab.shape[-1]
    
    print(f"[*] 检测到特征维度 -> 视频: {v_dim}, 传感器: {s_dim}")
    model = MultiModalTransformer(video_dim=v_dim, sensor_dim=s_dim, embed_dim=256, num_classes=2).to(device)
    
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.0005, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.5)

    print("\n--- 开始训练 Transformer 融合网络 ---")
    best_f1 = 0.0
    best_acc = 0.0
    
    for epoch in range(num_epochs):
        model.train()
        running_loss = 0.0
        correct_preds = 0
        total_preds = 0
        all_preds = []
        all_labels = []
        
        # 解包时接收 Mask
        for batch_idx, (tab_feats, vid_feats, labels, tab_masks, vid_masks) in enumerate(dataloader):
            tab_feats = tab_feats.to(device)
            vid_feats = vid_feats.to(device)
            labels = labels.to(device)
            tab_masks = tab_masks.to(device)
            vid_masks = vid_masks.to(device)
            
            optimizer.zero_grad()
            
            # 传入特征和 Mask
            outputs = model(vid_feats, tab_feats, vid_masks, tab_masks)
            
            loss = criterion(outputs, labels)
            loss.backward()
            
            # 添加梯度裁剪，防止 Transformer 早期训练不稳定
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            
            running_loss += loss.item()
            _, predicted = torch.max(outputs, 1)
            total_preds += labels.size(0)
            correct_preds += (predicted == labels).sum().item()
            
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            
        scheduler.step()
        
        epoch_loss = running_loss / len(dataloader)
        epoch_acc = (correct_preds / total_preds) * 100
        
        # 添加 zero_division=0 防止除 0 警告
        epoch_precision = precision_score(all_labels, all_preds, zero_division=0)
        epoch_recall = recall_score(all_labels, all_preds, zero_division=0)
        epoch_f1 = f1_score(all_labels, all_preds, zero_division=0)
        
        print(f"Epoch [{epoch+1}/{num_epochs}] | Loss: {epoch_loss:.4f} | Acc: {epoch_acc:.2f}% | P: {epoch_precision:.4f} | R: {epoch_recall:.4f} | F1: {epoch_f1:.4f}")
        
        # 修复逻辑 Bug：同步更新 best_acc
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
        
        trained_model = train_model(feature_dataloader, num_epochs=30)