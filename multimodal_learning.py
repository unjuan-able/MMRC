import os
import glob
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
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
from torch.nn.utils.rnn import pad_sequence

# ==========================================
# 自定义批处理函数 (解决序列长度不一致导致的报错)
# ==========================================
def custom_collate_fn(batch):
    tab_list = []
    vid_list = []
    label_list = []
    
    for tab, vid, label in batch:
        # 确保输入至少是 2D 的 [Sequence_Length, Feature_Dim]
        if tab.dim() == 1:
            tab = tab.unsqueeze(0)
        if vid.dim() == 1:
            vid = vid.unsqueeze(0)
            
        tab_list.append(tab)
        vid_list.append(vid)
        label_list.append(label)
        
    # batch_first=True 会将列表打包成 [Batch_Size, Max_Seq_Len, Feature_Dim]
    # 较短的序列会自动用 0 填充
    tab_padded = pad_sequence(tab_list, batch_first=True)
    vid_padded = pad_sequence(vid_list, batch_first=True)
    labels = torch.stack(label_list)
    
    return tab_padded, vid_padded, labels
    
class MultiModalFeatureDataset(Dataset):
    def __init__(self, data_pairs):
        self.data_pairs = data_pairs

    def __len__(self):
        return len(self.data_pairs)

    def __getitem__(self, idx):
        item = self.data_pairs[idx]
        
        # 加载离线提取的特征张量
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
        
        # 1. 维度统一映射层 (将 768 和 128 统一映射到 embed_dim)
        self.vid_proj = nn.Linear(video_dim, embed_dim)
        self.sen_proj = nn.Linear(sensor_dim, embed_dim)
        
        # 2. 分类专用 Token ([CLS] Token)
        self.cls_token = nn.Parameter(torch.randn(1, 1, embed_dim))
        
        # 3. 模态类型编码 (区分哪个是视频，哪个是传感器)
        self.modality_embed = nn.Embedding(2, embed_dim) # 0: Video, 1: Sensor
        
        # 4. 时间位置编码 (最大支持序列长度为)
        self.vid_pos_embed = nn.Parameter(torch.randn(1, 512, embed_dim))
        self.sen_pos_embed = nn.Parameter(torch.randn(1, 512, embed_dim))
        
        # 5. 主体 Transformer Encoder
        encoder_layer = nn.TransformerEncoderLayer(d_model=embed_dim, nhead=num_heads, batch_first=True, dropout=0.3)
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        
        # 6. 分类头 (基于 CLS Token 输出分类)
        self.mlp_head = nn.Sequential(
            nn.LayerNorm(embed_dim),
            nn.Linear(embed_dim, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, num_classes)
        )

    def forward(self, vid_seq, sen_seq):
        # 兼容处理：如果输入是二维 [Batch, Dim]，扩展为序列 [Batch, 1, Dim]
        if vid_seq.dim() == 2:
            vid_seq = vid_seq.unsqueeze(1)
        if sen_seq.dim() == 2:
            sen_seq = sen_seq.unsqueeze(1)
            
        B, T_v, _ = vid_seq.shape
        _, T_s, _ = sen_seq.shape
        
        # A. 映射维度并加入位置编码
        v_feat = self.vid_proj(vid_seq) + self.vid_pos_embed[:, :T_v, :]
        s_feat = self.sen_proj(sen_seq) + self.sen_pos_embed[:, :T_s, :]
        
        # B. 加入模态标识
        v_feat = v_feat + self.modality_embed(torch.tensor(0, device=v_feat.device))
        s_feat = s_feat + self.modality_embed(torch.tensor(1, device=s_feat.device))
        
        # C. 拼接序列 -> [CLS, Video_Tokens, Sensor_Tokens]
        cls_tokens = self.cls_token.expand(B, -1, -1)
        fused_seq = torch.cat((cls_tokens, v_feat, s_feat), dim=1) 
        
        # D. Transformer 自注意力跨模态交互
        out_seq = self.transformer(fused_seq)
        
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

    # 实例化模型 (注意维度：您的视频特征是768，传感器是128)
    model = MultiModalTransformer(video_dim=1152, sensor_dim=128, embed_dim=256, num_classes=2).to(device)
    
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.0005, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.5) # 学习率衰减

    print("\n--- 开始训练 Transformer 融合网络 ---")
    best_f1=0.0
    best_acc=0.0
    for epoch in range(num_epochs):
        model.train()
        running_loss = 0.0
        correct_preds = 0
        total_preds = 0
        all_preds=[]
        all_labels=[]
        for batch_idx, (tab_feats, vid_feats, labels) in enumerate(dataloader):
            # 将数据移动到设备
            tab_feats = tab_feats.to(device)
            vid_feats = vid_feats.to(device)
            labels = labels.to(device)
            
            optimizer.zero_grad()
            
            # 前向传播 (注意传入顺序: 先 Video, 后 Sensor)
            outputs = model(vid_feats, tab_feats)
            
            # 计算损失并反向传播
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            # 统计
            running_loss += loss.item()
            _, predicted = torch.max(outputs, 1)
            total_preds += labels.size(0)
            correct_preds += (predicted == labels).sum().item()
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
        scheduler.step() # 更新学习率
        
        # 当前 Epoch 指标
        epoch_loss = running_loss / len(dataloader)
        epoch_acc = (correct_preds / total_preds) * 100
        epoch_precision = precision_score(all_labels, all_preds)
        epoch_recall = recall_score(all_labels, all_preds)
        epoch_f1 = f1_score(all_labels, all_preds)
        
        print(f"Epoch [{epoch+1}/{num_epochs}] | Loss: {epoch_loss:.4f} | Accuracy: {epoch_acc:.2f}% | Precision: {epoch_precision:.4f} | Recall: {epoch_recall:.4f} | F1 Score: {epoch_f1:.4f}")
        
        # 保存最佳模型
        if epoch_f1 > best_f1:
            best_f1 = epoch_f1
            torch.save(model.state_dict(), "best_multimodal_transformer.pth")

    print(f"\n--- 训练完成! 最高准确率: {best_acc:.2f}% ---")
    print("[*] 最佳模型权重已保存至: best_multimodal_transformer.pth")
    return model

# ==========================================
# 4. 主程序入口
# ==========================================
if __name__ == "__main__":
    # 1. 设定您的特征存放路径
    feature_root_dir = "./dataset/feature_root" 
    
    # 2. 构建 DataLoader
    feature_pairs = build_feature_indexes(feature_root_dir)
    if len(feature_pairs) == 0:
        print("错误：未找到任何对齐的特征数据，请检查路径！")
    else:
        print(f"[*] 成功构建索引，对齐的样本总数: {len(feature_pairs)}")
        
        feature_dataset = MultiModalFeatureDataset(feature_pairs)
        feature_dataloader = DataLoader(
            dataset=feature_dataset,
            batch_size=32,       # 可根据显存大小调整
            shuffle=True,
            num_workers=2,
            pin_memory=True,
            collate_fn=custom_collate_fn  # 使用自定义批处理函数
        )
        
        # 3. 运行训练
        trained_model = train_model(feature_dataloader, num_epochs=30)