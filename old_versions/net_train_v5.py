import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, Subset, ConcatDataset
import os
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
import glob
from tqdm import tqdm

# --- 全局参数 ---
TRAIN_RATIO = 0.75
VAL_RATIO = 0.15
TEST_RATIO = 0.1
BATCH_SIZE = 64 # 适当减小 Batch Size 以适应加权 Loss 的波动
LEARNING_RATE = 0.001
NUM_EPOCHS = 3000

# 加权 Loss 的超参数
LOSS_WEIGHT_FACTOR = 5.0 # 控制对大位移点的关注程度 (越大越关注大位移)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f'Global: Using device: {device}')

# --- 1. 自定义加权损失函数 ---
class DisplacementWeightedMSELoss(nn.Module):
    """
    加权 MSE 损失函数
    根据 Ground Truth 的位移模长对 Loss 进行加权。
    位移越大的点，其对应的 Loss 权重越大。
    Weight = 1.0 + alpha * |Displacement|
    """
    def __init__(self, alpha=1.0):
        super().__init__()
        self.alpha = alpha

    def forward(self, pred, target):
        """
        Args:
            pred: (B, N, 3) 预测的位移 (归一化后的)
            target: (B, N, 3) 真实的位移 (归一化后的)
        """
        # 1. 计算每个点的位移模长 (B, N, 1)
        # 注意：这里使用的是归一化后的数值计算权重，这通常足够有效且数值稳定
        displacement_magnitude = torch.norm(target, dim=2, keepdim=True)
        
        # 2. 计算权重
        # 基础权重为 1.0，位移越大权重越大
        weights = 1.0 + self.alpha * displacement_magnitude
        
        # 3. 计算加权 MSE
        # (pred - target)^2 * weights
        loss = (pred - target) ** 2
        weighted_loss = loss * weights
        
        return weighted_loss.mean()

# --- 2. 数据集类 (目标改为位移) ---
class MarkerDisplacementDataset(Dataset):
    """
    双输入数据集类：
    Input 1: 初始点 2D 坐标 (N, 2)
    Input 2: 当前点 2D 坐标 (N, 2)
    Target:  3D 位移向量 (N, 3) = Current_3D - Original_3D
    """
    def __init__(self, marker_2d_path: str, marker_3d_path: str, 
                 original_markers_2d: np.ndarray, original_markers_3d: np.ndarray,
                 stats_2d=None, stats_disp=None):
        """
        Args:
            marker_2d_path: 当前2D坐标CSV
            marker_3d_path: 当前3D坐标CSV
            original_markers_2d: 初始 2D (N, 2)
            original_markers_3d: 初始 3D (N, 3) - 用于计算位移
            stats_2d: 2D 归一化参数
            stats_disp: 3D 位移归一化参数
        """
        # 加载数据
        df_2d = pd.read_csv(marker_2d_path)
        df_3d = pd.read_csv(marker_3d_path)
        
        if len(df_2d) != len(df_3d):
            raise ValueError(f"行数不一致")
        
        # 当前 2D
        self.markers_2d = df_2d[['u', 'v']].values.astype(np.float32)
        
        # 当前 3D
        current_3d = df_3d[['deformed_x', 'deformed_y', 'deformed_z']].values.astype(np.float32)
        
        # 存储初始状态 (Reference)
        self.original_markers_2d = original_markers_2d.astype(np.float32)
        self.original_markers_3d = original_markers_3d.astype(np.float32)
        
        # --- 核心修改：计算目标位移 ---
        # Target = 当前3D - 初始3D
        self.target_displacement = current_3d - self.original_markers_3d
        
        # 检查点数
        if len(self.original_markers_2d) != len(self.markers_2d):
            raise ValueError("点数不匹配")
        
        # 统计信息
        self.stats_2d = stats_2d 
        self.stats_disp = stats_disp # (mean, std) for displacement
    
    def __len__(self):
        return 1 
    
    def __getitem__(self, idx):
        # 1. Input 1: 初始 2D
        original_t = torch.tensor(self.original_markers_2d, dtype=torch.float32)
        # 2. Input 2: 当前 2D
        deformed_input_t = torch.tensor(self.markers_2d, dtype=torch.float32)
        # 3. Target: 3D 位移
        target_t = torch.tensor(self.target_displacement, dtype=torch.float32)
        
        # --- 归一化 ---
        if self.stats_2d is not None:
            mean_2d = torch.tensor(self.stats_2d[0], dtype=torch.float32)
            std_2d = torch.tensor(self.stats_2d[1], dtype=torch.float32)
            original_t = (original_t - mean_2d) / std_2d
            deformed_input_t = (deformed_input_t - mean_2d) / std_2d
            
        if self.stats_disp is not None:
            mean_disp = torch.tensor(self.stats_disp[0], dtype=torch.float32)
            std_disp = torch.tensor(self.stats_disp[1], dtype=torch.float32)
            target_t = (target_t - mean_disp) / std_disp
        
        return original_t, deformed_input_t, target_t


# --- 3. 模型类 (保持双流 PointNet 架构) ---
class MarkerDisplacementPredictor(nn.Module):
    """
    输出预测的是 "位移" 而不是 "绝对坐标"
    """
    def __init__(self, num_points: int = 80):
        super().__init__()
        self.num_points = num_points
        self.features_dim = 256
        
        # 共享编码器
        self.encoder_2d = nn.Sequential(
            nn.Linear(2, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Linear(64, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Linear(128, self.features_dim),
            nn.BatchNorm1d(self.features_dim),
            nn.ReLU(),
        )
        self.encoder_original = self.encoder_2d
        self.encoder_deformed = self.encoder_2d
        
        # 解码器
        # 策略：Global (Ref+Def) + Local (Def) -> Output
        self.decoder = nn.Sequential(
            nn.Linear(self.features_dim * 3, 512),
            nn.ReLU(),
            nn.Dropout(0.5), # 保持较高的 Dropout 防止过拟合
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(256, 3) # 输出 (dx, dy, dz)
        )

    def forward(self, original_markers, deformed_markers):
        batch_size = original_markers.size(0)
        num_points = original_markers.size(1)
        
        # Flatten
        orig_flat = original_markers.view(-1, 2)
        def_flat = deformed_markers.view(-1, 2)
        
        # Encode
        feat_orig = self.encoder_original(orig_flat)
        feat_def = self.encoder_deformed(def_flat)
        
        # Reshape
        feat_orig = feat_orig.view(batch_size, num_points, self.features_dim)
        feat_def = feat_def.view(batch_size, num_points, self.features_dim)
        
        # Global Pooling
        global_orig = feat_orig.max(dim=1).values
        global_def = feat_def.max(dim=1).values
        
        # Concat Globals
        global_combined = torch.cat((global_orig, global_def), dim=1) # (B, 512)
        
        # Expand Global
        global_expanded = global_combined.unsqueeze(1).expand(-1, num_points, -1)
        
        # Local + Global Fusion
        final_features = torch.cat((feat_def, global_expanded), dim=2) 
        
        # Decode
        final_flat = final_features.reshape(-1, self.features_dim * 3)
        outputs_flat = self.decoder(final_flat)
        
        # Output Displacement
        displacement_3d = outputs_flat.view(batch_size, num_points, 3)
        
        return displacement_3d

# --- 辅助函数 ---
def compute_normalization_stats(data_list):
    all_data = np.concatenate(data_list, axis=0)
    mean = np.mean(all_data, axis=0)
    std = np.std(all_data, axis=0)
    std = np.where(std < 1e-8, 1.0, std)
    return mean, std

def denormalize_3d(normalized_data, stats):
    if stats is None: return normalized_data
    mean, std = stats[0], stats[1]
    if isinstance(normalized_data, torch.Tensor):
        mean_t = torch.tensor(mean, dtype=normalized_data.dtype, device=normalized_data.device)
        std_t = torch.tensor(std, dtype=normalized_data.dtype, device=normalized_data.device)
        return normalized_data * std_t + mean_t
    else:
        return normalized_data * std + mean

def calculate_accuracy(predicted_disp, target_disp, thresholds):
    """
    比较预测位移和真实位移的距离 (等价于比较绝对坐标的距离)
    """
    if predicted_disp.size == 0: return {}
    # 距离 = |Pred_Disp - True_Disp|
    distances = np.linalg.norm(predicted_disp - target_disp, axis=2)
    total_points = distances.size
    results = {}
    for t in thresholds:
        correct = np.sum(distances < t)
        results[f'< {t:.2f}mm'] = (correct / total_points) * 100 if total_points > 0 else 0.0
    return results

# --- 主程序 ---
if __name__ == "__main__":
    os.chdir(os.path.dirname(os.path.abspath(__file__)))

    marker_2d_dir = 'marker_2D'
    marker_3d_dir = 'marker_3D'
    accuracy_thresholds_global = [0.05, 0.1, 0.2, 0.3, 0.5, 1.0]

    print("===== STARTING TRAINING (DISPLACEMENT PREDICTION + WEIGHTED LOSS) =====")
    
    marker_2d_files = sorted(glob.glob(os.path.join(marker_2d_dir, '*.csv')))
    marker_3d_files = sorted(glob.glob(os.path.join(marker_3d_dir, '*.csv')))
    
    if len(marker_2d_files) == 0:
        print("错误: 没有找到数据文件")
        exit()

    # --- 1. 加载 Reference Data (Initial State) ---
    original_2d_path = 'markers_points_2d.csv'
    original_3d_path = 'marker_points.csv'
    
    if not os.path.exists(original_2d_path) or not os.path.exists(original_3d_path):
        print("错误: 找不到初始参考文件")
        exit()
        
    print("Loading Reference Data...")
    ref_2d_df = pd.read_csv(original_2d_path)
    ref_3d_df = pd.read_csv(original_3d_path)
    
    original_markers_2d = ref_2d_df[['u', 'v']].values.astype(np.float32)
    
    # 兼容 x,y,z 或 deformed_x...
    if 'x' in ref_3d_df.columns:
        original_markers_3d = ref_3d_df[['x', 'y', 'z']].values.astype(np.float32)
    else:
        original_markers_3d = ref_3d_df[['deformed_x', 'deformed_y', 'deformed_z']].values.astype(np.float32)

    num_points = len(original_markers_2d)
    print(f"Reference Loaded. Points: {num_points}")

    # --- 2. 预扫描数据计算位移统计信息 (Normalization Stats) ---
    print("\nPre-scanning data for Normalization Stats...")
    all_2d_data = []
    all_disp_data = [] # 存储位移数据
    
    valid_files = [] # 存储有效的文件对
    
    for file_2d, file_3d in zip(marker_2d_files, marker_3d_files):
        try:
            if os.path.basename(file_2d) != os.path.basename(file_3d): continue
            
            # 读取
            d2 = pd.read_csv(file_2d)[['u', 'v']].values.astype(np.float32)
            d3 = pd.read_csv(file_3d)[['deformed_x', 'deformed_y', 'deformed_z']].values.astype(np.float32)
            
            # 2D 数据收集
            all_2d_data.append(d2)
            
            # 位移数据收集 (Current - Original)
            disp = d3 - original_markers_3d
            all_disp_data.append(disp)
            
            valid_files.append((file_2d, file_3d))
        except Exception:
            continue
            
    # 添加 Reference 2D 到统计
    all_2d_data.append(original_markers_2d)
    
    stats_2d = compute_normalization_stats(all_2d_data)
    stats_disp = compute_normalization_stats(all_disp_data) # 计算位移的均值和方差
    
    print(f"2D Stats: mean={stats_2d[0]}, std={stats_2d[1]}")
    print(f"Displacement Stats: mean={stats_disp[0]}, std={stats_disp[1]}")
    
    # --- 3. 创建数据集 ---
    datasets = []
    for f2, f3 in valid_files:
        ds = MarkerDisplacementDataset(
            f2, f3, 
            original_markers_2d, original_markers_3d,
            stats_2d=stats_2d, stats_disp=stats_disp # 传入位移统计
        )
        datasets.append(ds)
        
    print(f"Total Samples: {len(datasets)}")
    
    # Split
    idx = list(range(len(datasets)))
    train_idx, temp_idx = train_test_split(idx, test_size=(1-TRAIN_RATIO), random_state=42)
    val_idx, test_idx = train_test_split(temp_idx, test_size=(TEST_RATIO/(VAL_RATIO+TEST_RATIO)), random_state=42)
    
    train_ds = ConcatDataset([datasets[i] for i in train_idx])
    val_ds = ConcatDataset([datasets[i] for i in val_idx])
    test_ds = ConcatDataset([datasets[i] for i in test_idx])

    # --- 4. 模型与训练设置 ---
    model = MarkerDisplacementPredictor(num_points=num_points).to(device)
    
    # 使用自定义加权损失
    print(f"Using Weighted Displacement Loss (Factor={LOSS_WEIGHT_FACTOR})")
    criterion = DisplacementWeightedMSELoss(alpha=LOSS_WEIGHT_FACTOR)
    
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=1e-4) # 保持正则化
    
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=50, min_lr=1e-6
    )

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False)

    # --- 5. 训练循环 ---
    train_losses, val_losses = [], []
    train_maes, val_maes = [], []
    val_acc_history = {k:[] for k in accuracy_thresholds_global}
    
    pbar = tqdm(range(NUM_EPOCHS), desc='Training', ncols=120)
    best_val_loss = float('inf')
    
    for epoch in pbar:
        # Train
        model.train()
        run_loss, run_mae, cnt = 0.0, 0.0, 0
        
        for orig, curr, target_disp in train_loader:
            orig, curr, target_disp = orig.to(device), curr.to(device), target_disp.to(device)
            
            optimizer.zero_grad()
            pred_disp = model(orig, curr)
            
            loss = criterion(pred_disp, target_disp) # 加权 Loss
            loss.backward()
            optimizer.step()
            
            run_loss += loss.item()
            
            # 计算 MAE (需要反归一化)
            with torch.no_grad():
                p_real = denormalize_3d(pred_disp, stats_disp)
                t_real = denormalize_3d(target_disp, stats_disp)
                run_mae += torch.mean(torch.abs(p_real - t_real)).item()
            cnt += 1
            
        train_losses.append(run_loss/cnt)
        train_maes.append(run_mae/cnt)
        
        # Validation
        model.eval()
        val_loss, val_mae, v_cnt = 0.0, 0.0, 0
        all_p, all_t = [], []
        
        with torch.no_grad():
            for orig, curr, target_disp in val_loader:
                orig, curr, target_disp = orig.to(device), curr.to(device), target_disp.to(device)
                pred_disp = model(orig, curr)
                
                loss = criterion(pred_disp, target_disp)
                val_loss += loss.item()
                
                p_real = denormalize_3d(pred_disp, stats_disp)
                t_real = denormalize_3d(target_disp, stats_disp)
                val_mae += torch.mean(torch.abs(p_real - t_real)).item()
                v_cnt += 1
                
                all_p.append(p_real.cpu().numpy())
                all_t.append(t_real.cpu().numpy())
        
        avg_val_loss = val_loss/v_cnt
        val_losses.append(avg_val_loss)
        val_maes.append(val_mae/v_cnt)
        
        scheduler.step(avg_val_loss)
        
        # Val Accuracy
        if all_p:
            acc_res = calculate_accuracy(np.concatenate(all_p), np.concatenate(all_t), accuracy_thresholds_global)
            for k,v in acc_res.items(): 
                if k not in val_acc_history: val_acc_history[k] = []
                val_acc_history[k].append(v)
            val_acc_01 = acc_res.get('< 0.10mm', 0.0)
        else:
            val_acc_01 = 0.0
            
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            torch.save(model.state_dict(), 'best_model_disp_weighted.pth')
            
        pbar.set_postfix({
            'TL': f'{train_losses[-1]:.4f}',
            'VL': f'{avg_val_loss:.4f}',
            'VMae': f'{val_maes[-1]:.3f}',
            'VAcc<0.1': f'{val_acc_01:.1f}%'
        })

    print("\n===== TRAINING FINISHED =====")
    
    # --- 6. Final Test ---
    print("Evaluating Test Set...")
    model.eval()
    test_mae = 0.0
    all_p, all_t = [], []
    with torch.no_grad():
        for orig, curr, target_disp in test_loader:
            orig, curr, target_disp = orig.to(device), curr.to(device), target_disp.to(device)
            pred_disp = model(orig, curr)
            
            p_real = denormalize_3d(pred_disp, stats_disp)
            t_real = denormalize_3d(target_disp, stats_disp)
            
            test_mae += torch.mean(torch.abs(p_real - t_real)).item()
            all_p.append(p_real.cpu().numpy())
            all_t.append(t_real.cpu().numpy())
            
    print(f"Test MAE: {test_mae/len(test_loader):.4f}mm")
    if all_p:
        acc = calculate_accuracy(np.concatenate(all_p), np.concatenate(all_t), accuracy_thresholds_global)
        print(f"Test Accuracy: {acc}")
        
    # 保存 Config
    torch.save({
        'model_type': 'Displacement_Weighted',
        'stats_2d': stats_2d,
        'stats_disp': stats_disp
    }, 'model_config_disp.pth')

    # 绘图代码 (略微简化)
    plt.figure(figsize=(12, 5))
    plt.subplot(1, 2, 1); plt.plot(train_losses, label='T'); plt.plot(val_losses, label='V'); plt.title('Weighted Loss'); plt.yscale('log'); plt.legend()
    plt.subplot(1, 2, 2); plt.plot(train_maes, label='T'); plt.plot(val_maes, label='V'); plt.title('Real MAE (mm)'); plt.legend()
    plt.show()