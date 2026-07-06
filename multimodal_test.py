import torch
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

def evaluate_testset(model, test_loader, device):
    model.eval()
    all_preds, all_labels = [], []
    
    with torch.no_grad():
        for tab_feats, vid_feats, labels in test_loader:
            # 前向推理
            outputs = model(vid_feats.to(device), tab_feats.to(device))
            # 保存预测结果和真实标签
            all_preds.extend(outputs.argmax(dim=1).cpu().numpy())
            all_labels.extend(labels.numpy())
            
    # 计算并打印四大指标 (使用 macro 平均考虑两个类别的综合表现)
    print(f"准确率 (Accuracy): {accuracy_score(all_labels, all_preds):.4f}")
    print(f"精确率 (Precision):{precision_score(all_labels, all_preds):.4f}")
    print(f"召回率 (Recall):   {recall_score(all_labels, all_preds):.4f}")
    print(f"F1 Score:         {f1_score(all_labels, all_preds):.4f}")

# ==========================================
# 极简调用示例 (放在你的 if __name__ == "__main__": 底部)
# ==========================================
# 1. 初始化模型并加载权重
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = MultiModalTransformer(video_dim=1152, max_seq_len=512).to(device)
model.load_state_dict(torch.load("best_multimodal_transformer.pth", map_location=device))

# 2. 假设你的 test_dataloader 已经准备好 (和之前的构建方式一模一样)
evaluate_testset(model, test_dataloader, device)