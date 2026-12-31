import os
import argparse
import time
from datetime import datetime
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import transforms
from PIL import Image
from dataset import CT3DDataset         # 你已有的数据集类
from simclr_model import SimCLRModel    # 先前定义的 SimCLR 模型

# -------------------------------
# NT‑Xent 对比损失
# -------------------------------
class NTXentLoss(nn.Module):
    def __init__(self, temperature=0.5):
        super().__init__()
        self.temperature = temperature
        self.criterion = nn.CrossEntropyLoss()

    def forward(self, z_i, z_j):
        batch_size = z_i.size(0)
        z = torch.cat([z_i, z_j], dim=0)                # [2B, D]
        sim = torch.mm(z, z.t()) / self.temperature     # [2B, 2B]
        sim_i_j = torch.diag(sim, batch_size)           # (B,)
        sim_j_i = torch.diag(sim, -batch_size)          # (B,)
        positive_samples = torch.cat([sim_i_j, sim_j_i], dim=0).view(2 * batch_size, 1)

        mask = torch.eye(2 * batch_size, dtype=torch.bool, device=z.device)
        negative_samples = sim[~mask].view(2 * batch_size, -1)

        logits = torch.cat([positive_samples, negative_samples], dim=1)
        labels = torch.zeros(2 * batch_size, dtype=torch.long, device=z.device)
        loss = self.criterion(logits, labels)
        return loss

# -------------------------------
# 切片级数据集包装器
# -------------------------------
class SliceDatasetWrapper(torch.utils.data.Dataset):
    """将 CT3DDataset 以切片为单位组织，并过滤全黑切片"""
    def __init__(self, volume_dataset, transform=None, filter_black=True):
        self.dataset = volume_dataset
        self.transform = transform
        self.index_map = []          # 元素: (patient_idx, slice_idx)

        if filter_black:
            self._build_index_filter_black()
        else:
            self._build_index_all()

    def _build_index_all(self):
        for idx in range(len(self.dataset)):
            num_slices = self.dataset.get_num_slices(idx)
            for s in range(num_slices):
                self.index_map.append((idx, s))
        print(f"总切片数（含填充）: {len(self.index_map)}")

    def _build_index_filter_black(self, threshold=1e-4):
        for idx in range(len(self.dataset)):
            volume = self.dataset.get_volume(idx)   # (D, H, W)
            num_slices = volume.shape[0]
            for s in range(num_slices):
                if np.max(volume[s]) > threshold:
                    self.index_map.append((idx, s))
        print(f"有效切片数: {len(self.index_map)}")

    def __len__(self):
        return len(self.index_map)

    def __getitem__(self, index):
        pat_idx, slice_idx = self.index_map[index]
        slice_img = self.dataset.get_slice(pat_idx, slice_idx)   # (H, W) float32 in [0,1]
        # 转为 PIL 灰度图
        img_uint8 = (slice_img * 255).astype(np.uint8)
        pil_img = Image.fromarray(img_uint8, mode='L')
        if self.transform:
            view1 = self.transform(pil_img)
            view2 = self.transform(pil_img)
            return view1, view2
        else:
            t = torch.tensor(slice_img, dtype=torch.float32).unsqueeze(0)
            return t, t.clone()

# -------------------------------
# 对比学习训练主函数
# -------------------------------
def train_simclr(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # ================= 训练数据集 =================
    base_dataset = CT3DDataset(
        root_dir=args.data_root,
        id_label_csv=args.id_label_csv,
        max_slices=args.max_slices,
        voxel_size=(2.0, 0.8, 0.8),   # 可根据实际情况调整
        cache_dir=args.cache_dir,
        img_size=(args.img_size, args.img_size),
        aux_feature_size=0             # 无辅助特征
    )

    # 训练数据增强（随机性）
    train_transform = transforms.Compose([
        transforms.RandomResizedCrop(args.img_size, scale=(0.8, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5], std=[0.5])
    ])

    slice_dataset = SliceDatasetWrapper(
        base_dataset,
        transform=train_transform,
        filter_black=True
    )

    train_loader = DataLoader(
        slice_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=True
    )

    # ================= 验证数据集（可选） =================
    val_loader = None
    if args.val_data_root and args.val_data_root.lower() != 'none':
        print(f"加载验证集: {args.val_data_root}")
        val_base_dataset = CT3DDataset(
            root_dir=args.val_data_root,
            id_label_csv=args.val_id_label_csv if args.val_id_label_csv else args.id_label_csv,
            max_slices=args.max_slices,
            voxel_size=(2.0, 0.8, 0.8),
            cache_dir=args.val_cache_dir,
            img_size=(args.img_size, args.img_size),
            aux_feature_size=0
        )
        # 验证数据增强（确定性，无需随机操作）
        val_transform = transforms.Compose([
            transforms.Resize((args.img_size, args.img_size)),
            transforms.CenterCrop(args.img_size),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5], std=[0.5])
        ])

        val_slice_dataset = SliceDatasetWrapper(
            val_base_dataset,
            transform=val_transform,
            filter_black=True
        )

        val_loader = DataLoader(
            val_slice_dataset,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            pin_memory=True,
            drop_last=False   # 验证时保留所有数据，不丢弃最后batch
        )
    else:
        print("未提供验证集，仅使用训练损失进行模型选择。")

    # ================= 模型与优化器 =================
    model = SimCLRModel(feature_dim=args.feature_dim, in_channels=1).to(device)
    optimizer = optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    criterion = NTXentLoss(temperature=args.temperature)

    # ================= 日志目录 =================
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    log_dir = f"logs_simclr/{args.exp_name}_{timestamp}"
    os.makedirs(log_dir, exist_ok=True)

    # ================= 早停相关变量 =================
    best_loss = float('inf')
    best_epoch = 0
    best_model_path = None
    early_stop_counter = 0
    patience = args.patience if val_loader is not None else 0   # 无验证集时自动禁用早停
    if patience > 0:
        print(f"启用早停策略: patience={patience} (根据验证集loss)")

    for epoch in range(1, args.epochs + 1):
        # ---------- 训练 ----------
        model.train()
        epoch_loss = 0.0
        start = time.time()

        for batch_idx, (view1, view2) in enumerate(train_loader):
            view1, view2 = view1.to(device), view2.to(device)
            optimizer.zero_grad()

            z1 = model(view1)
            z2 = model(view2)
            loss = criterion(z1, z2)
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()
            if (batch_idx + 1) % 20 == 0:
                print(f"Epoch {epoch} [{batch_idx+1}/{len(train_loader)}] loss={loss.item():.4f}")

        avg_train_loss = epoch_loss / len(train_loader)
        elapsed = time.time() - start
        train_str = f"Train Loss: {avg_train_loss:.4f}"

        # ---------- 验证 ----------
        avg_val_loss = None
        if val_loader is not None:
            model.eval()
            val_loss = 0.0
            with torch.no_grad():
                for view1, view2 in val_loader:
                    view1, view2 = view1.to(device), view2.to(device)
                    z1 = model(view1)
                    z2 = model(view2)
                    loss = criterion(z1, z2)
                    val_loss += loss.item()
            avg_val_loss = val_loss / len(val_loader)
            val_str = f"Val Loss: {avg_val_loss:.4f}"
            monitor_loss = avg_val_loss
        else:
            monitor_loss = avg_train_loss
            val_str = ""

        print(f"Epoch {epoch} [{elapsed:.1f}s] {train_str} {val_str}")

        # ---------- 模型保存 & 早停判断 ----------
        if monitor_loss < best_loss:
            best_loss = monitor_loss
            best_epoch = epoch
            best_model_path = os.path.join(log_dir, 'best_model.pth')
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'train_loss': avg_train_loss,
                'val_loss': avg_val_loss if val_loader else None,
            }, best_model_path)
            print(f"  -> saved best model (monitor_loss={monitor_loss:.4f})")
            early_stop_counter = 0   # 重置计数器
        else:
            if patience > 0:
                early_stop_counter += 1
                print(f"  -> 验证损失未降低 ({early_stop_counter}/{patience})")
                if early_stop_counter >= patience:
                    print(f"早停触发! 在第 {epoch} 个 epoch 停止训练。最佳 epoch: {best_epoch}, 最佳损失: {best_loss:.4f}")
                    break

    # 训练结束后，加载最佳模型（若路径存在）
    if best_model_path and os.path.exists(best_model_path):
        checkpoint = torch.load(best_model_path, map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
        print(f"已加载最佳模型 (epoch {checkpoint['epoch']}) 至 model")

    print("SimCLR pretraining finished.")
    if best_model_path:
        print(f"最佳模型已保存至: {best_model_path}")

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    # 训练数据
    parser.add_argument('--data_root', type=str, default='data/unlabeled_ct',
                        help='包含无标签 DICOM 子目录的根目录')
    parser.add_argument('--id_label_csv', type=str, default='./id_label_unlabeled.csv',
                        help='两列 (id,label) 的 CSV；label 可全设为0')
    parser.add_argument('--max_slices', type=int, default=512)
    parser.add_argument('--cache_dir', type=str, default='./cache_simclr')
    parser.add_argument('--img_size', type=int, default=128,
                        help='切片最终大小 (模型输入尺寸)')
    # 验证数据
    parser.add_argument('--val_data_root', type=str, default='data/new_dataset',
                        help='验证集根目录，留空或设为 "none" 则跳过验证')
    parser.add_argument('--val_id_label_csv', type=str, default='./id_label_unlabeled.csv',
                        help='验证集 CSV，若不提供则使用训练集 CSV')
    parser.add_argument('--val_cache_dir', type=str, default='cache',
                        help='验证集缓存路径')
    # 训练超参数
    parser.add_argument('--batch_size', type=int, default=128)
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--weight_decay', type=float, default=1e-4)
    parser.add_argument('--temperature', type=float, default=0.5)
    parser.add_argument('--feature_dim', type=int, default=128)
    # 早停参数
    parser.add_argument('--patience', type=int, default=15,
                        help='验证损失未降低的容忍轮数，0 表示禁用早停')
    # 系统
    parser.add_argument('--num_workers', type=int, default=8)
    parser.add_argument('--gpu', type=str, default='0')
    parser.add_argument('--exp_name', type=str, default='simclr_pretrain')

    args,_  = parser.parse_known_args()
    os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu
    train_simclr(args)