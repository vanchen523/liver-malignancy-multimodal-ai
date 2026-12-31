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

    # 1. 基础数据集 – 调整 img_size 以便保留更多细节
    base_dataset = CT3DDataset(
        root_dir=args.data_root,
        id_label_csv=args.id_label_csv,
        max_slices=args.max_slices,
        voxel_size=(2.0, 0.8, 0.8),   # 可根据实际情况调整
        cache_dir=args.cache_dir,
        img_size=(args.img_size, args.img_size),
        aux_feature_size=0             # 无辅助特征
    )

    # 2. 数据增强
    train_transform = transforms.Compose([
        transforms.RandomResizedCrop(args.img_size, scale=(0.8, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5], std=[0.5])
    ])

    # 3. 切片包装器
    slice_dataset = SliceDatasetWrapper(
        base_dataset,
        transform=train_transform,
        filter_black=True
    )

    # 4. DataLoader
    train_loader = DataLoader(
        slice_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=True
    )

    # 5. 模型与优化器
    model = SimCLRModel(feature_dim=args.feature_dim, in_channels=1).to(device)
    optimizer = optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    criterion = NTXentLoss(temperature=args.temperature)

    # 6. 日志目录
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    log_dir = f"logs_simclr/{args.exp_name}_{timestamp}"
    os.makedirs(log_dir, exist_ok=True)

    best_loss = float('inf')
    for epoch in range(1, args.epochs + 1):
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

        avg_loss = epoch_loss / len(train_loader)
        elapsed = time.time() - start
        print(f"Epoch {epoch} [{elapsed:.1f}s] avg_loss={avg_loss:.4f}")

        # 保存最佳模型
        if avg_loss < best_loss:
            best_loss = avg_loss
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'loss': avg_loss,
            }, os.path.join(log_dir, 'best_model.pth'))
            print(f"  -> saved best model (loss={avg_loss:.4f})")

    print("SimCLR pretraining finished.")

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    # 数据
    parser.add_argument('--data_root', type=str, default='data/unlabeled_ct',
                        help='包含无标签 DICOM 子目录的根目录')
    parser.add_argument('--id_label_csv', type=str, default='./id_label_unlabeled.csv',
                        help='两列 (id,label) 的 CSV；label 可全设为0')
    parser.add_argument('--max_slices', type=int, default=512)
    parser.add_argument('--cache_dir', type=str, default='./cache_simclr')
    parser.add_argument('--img_size', type=int, default=128,
                        help='切片最终大小 (模型输入尺寸)')
    # 训练
    parser.add_argument('--batch_size', type=int, default=128)
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--weight_decay', type=float, default=1e-4)
    parser.add_argument('--temperature', type=float, default=0.5)
    parser.add_argument('--feature_dim', type=int, default=128)
    # 系统
    parser.add_argument('--num_workers', type=int, default=8)
    parser.add_argument('--gpu', type=str, default='0')
    parser.add_argument('--exp_name', type=str, default='simclr_pretrain')

    args,_  = parser.parse_known_args()
    os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu
    train_simclr(args)
