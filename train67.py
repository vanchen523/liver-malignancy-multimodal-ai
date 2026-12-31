import os
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
import numpy as np
import pandas as pd
import argparse
import time
import random
from datetime import datetime
from collections import Counter
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import confusion_matrix, classification_report
from sklearn.metrics import roc_curve, auc
from sklearn.calibration import calibration_curve
from statsmodels.stats.proportion import proportion_confint
import matplotlib.pyplot as plt
import traceback

# 导入自定义模块（请确认路径正确）
from dataset import CT3DDataset
from model import SimpleAxialClassifier, SimClassifier


def parse_arguments():
    parser = argparse.ArgumentParser(description='3D CT 分类模型训练')
    # 数据参数
    parser.add_argument('--data_root', type=str, default='data/new_dataset',
                        help='数据集根目录')
    parser.add_argument('--id_label_csv', type=str, default='./id_label_2_jia7_7.csv',
                        help='ID 标签文件')
    parser.add_argument('--cache_dir', type=str, default='cache',
                        help='缓存目录')
    parser.add_argument('--max_slices', type=int, default=512,
                        help='最大切片数')
    # 训练参数
    parser.add_argument('--batch_size', type=int, default=1)
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--lr', type=float, default=5e-4)
    parser.add_argument('--weight_decay', type=float, default=1e-2)
    parser.add_argument('--patience', type=int, default=15)
    parser.add_argument('--seed', type=int, default=1988)
    # 模型参数
    parser.add_argument('--in_channels', type=int, default=1)
    parser.add_argument('--num_classes', type=int, default=2)
    parser.add_argument('--feature_dim', type=int, default=128)
    parser.add_argument('--hidden_size', type=int, default=64)
    parser.add_argument('--aux_feature_size', type=int, default=7)
    parser.add_argument('--pretrained_path', type=str,
                        default='pretrained/simclr_best.pth')
    # 系统参数
    parser.add_argument('--num_workers', type=int, default=8)
    parser.add_argument('--gpu', type=str, default='1')
    parser.add_argument('--exp_name', type=str, default='rf+7')
    return parser.parse_known_args()


def create_kfold_dataset(args, seed):
    """
    使用分层K折划分数据集，保证类别分布一致。
    返回: dataset, folds (列表，每个元素为 (train_indices, val_indices)), all_ids
    """
    random.seed(1988)
    np.random.seed(1988)
    torch.manual_seed(1988)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(1988)

    dataset = CT3DDataset(
        root_dir=args.data_root,
        id_label_csv=args.id_label_csv,
        max_slices=args.max_slices,
        cache_dir=args.cache_dir,
        aux_feature_size=args.aux_feature_size
    )
    all_ids = dataset.all_id

    # 提取标签用于分层划分
    labels = [dataset[i]['label'] for i in range(len(dataset))]

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=1988)
    folds = list(skf.split(np.zeros(len(dataset)), labels))

    print(f"数据集大小: {len(dataset)}")
    for i, (train_idx, val_idx) in enumerate(folds):
        print(f"Fold {i}: train={len(train_idx)}, val={len(val_idx)}, "
              f"train class dist={Counter([labels[j] for j in train_idx])}")

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    return dataset, folds, all_ids


def train_epoch(args, model, loader, optimizer, criterion, scaler, device, epoch):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    start_time = time.time()

    for i, data in enumerate(loader):
        volumes = data['volume'].to(device)
        features = data['features'].to(device)
        labels = data['label'].to(device)
        depths = data['depth'].to(device)

        optimizer.zero_grad()
        with torch.amp.autocast(device_type='cuda', dtype=torch.float16):
            if args.exp_name[:2] == 'rf':
                outputs = model(volumes, features, depths)
            else:
                outputs = model(features)
            loss = criterion(outputs, labels)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        running_loss += loss.item() * volumes.size(0)
        _, predicted = torch.max(outputs, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()

        if (i + 1) % 10 == 0:
            avg_loss = running_loss / total
            accuracy = 100 * correct / total
            print(f'Epoch [{epoch}] Batch [{i + 1}/{len(loader)}] '
                  f'Loss: {avg_loss:.4f} Acc: {accuracy:.2f}%')

    epoch_loss = running_loss / total
    epoch_acc = 100 * correct / total
    elapsed = time.time() - start_time
    print(f'Epoch [{epoch}] Train Loss: {epoch_loss:.4f} Acc: {epoch_acc:.2f}% Time: {elapsed:.2f}s')
    return epoch_loss, epoch_acc


def validate(args, model, loader, criterion, device):
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for data in loader:
            volumes = data['volume'].to(device)
            features = data['features'].to(device)
            labels = data['label'].to(device)
            depths = data['depth'].to(device)

            if args.exp_name[:2] == 'rf':
                outputs = model(volumes, features, depths)
            else:
                outputs = model(features)
            loss = criterion(outputs, labels)

            running_loss += loss.item() * volumes.size(0)
            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    val_loss = running_loss / total
    val_acc = 100 * correct / total
    conf_matrix = confusion_matrix(all_labels, all_preds)
    class_report = classification_report(all_labels, all_preds, output_dict=True)
    return val_loss, val_acc, conf_matrix, class_report


def save_model(model, optimizer, epoch, loss, acc, path):
    torch.save({
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'loss': loss,
        'acc': acc
    }, path)
    print(f"模型已保存至 {path}")


def plot_training_curves(train_losses, val_losses, train_accs, val_accs, save_dir):
    epochs = range(1, len(train_losses) + 1)
    plt.figure(figsize=(12, 5))
    plt.subplot(1, 2, 1)
    plt.plot(epochs, train_losses, 'b-', label='Train Loss')
    plt.plot(epochs, val_losses, 'r-', label='Val Loss')
    plt.title('Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True)

    plt.subplot(1, 2, 2)
    plt.plot(epochs, train_accs, 'b-', label='Train Acc')
    plt.plot(epochs, val_accs, 'r-', label='Val Acc')
    plt.title('Accuracy')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy (%)')
    plt.legend()
    plt.grid(True)

    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'training_curves.png'), dpi=300)
    plt.close()


def plot_roc_curve(y_true, y_scores, save_path):
    fpr, tpr, _ = roc_curve(y_true, y_scores)
    roc_auc = auc(fpr, tpr)

    plt.rcParams.update({'font.size': 14, 'lines.linewidth': 2})
    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, color='darkorange', label=f'ROC (AUC = {roc_auc:.4f})')
    plt.plot([0, 1], [0, 1], color='navy', linestyle='--')
    plt.xlim([-0.01, 1.02])
    plt.ylim([-0.01, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('ROC Curve')
    plt.legend(loc='lower right')
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()
    return roc_auc


def plot_calibration_curve(y_true, y_scores, save_path, n_bins=10):
    fraction_of_positives, mean_predicted_value = calibration_curve(
        y_true, y_scores, n_bins=n_bins)
    plt.figure(figsize=(8, 6))
    plt.plot(mean_predicted_value, fraction_of_positives, 's-', label='Model')
    plt.plot([0, 1], [0, 1], 'k:', label='Perfect')
    plt.xlabel('Mean Predicted Probability')
    plt.ylabel('Fraction of Positives')
    plt.title('Calibration Curve')
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()

def calculate_net_benefit(y_true, y_pred, threshold):
    """计算单个阈值的净收益"""
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred >= threshold).ravel()

    n = len(y_true)
    net_benefit = (tp / n) - (fp / n) * (threshold / (1 - threshold))
    return net_benefit

def plot_decision_curve(y_true, y_scores, save_path):
    """绘制决策曲线"""
    thresholds = np.linspace(0.01, 0.99, 50)

    # 计算预测所有样本为阳性的净收益（简单策略）
    net_benefit_all = np.zeros_like(thresholds)
    for i, t in enumerate(thresholds):
        net_benefit_all[i] = (y_true.mean() - (1 - y_true.mean()) * t / (1 - t))

    # 计算实际模型的净收益
    net_benefit_model = np.zeros_like(thresholds)
    for i, t in enumerate(thresholds):
        y_pred = y_scores >= t
        net_benefit_model[i] = calculate_net_benefit(y_true, y_pred, t)

    # 计算预测所有样本为阴性的净收益（默认策略）
    net_benefit_none = np.zeros_like(thresholds)

    plt.figure(figsize=(8, 6))
    plt.plot(thresholds, net_benefit_model, label='Model', color='blue', lw=2)
    plt.plot(thresholds, net_benefit_all, label='Treat All', color='red', linestyle='--', lw=2)
    plt.plot(thresholds, net_benefit_none, label='Treat None', color='green', linestyle='--', lw=2)

    plt.xlim([0.0, 1.0])
    plt.ylim([min(net_benefit_model.min(), -0.05), net_benefit_model.max() + 0.02])
    plt.xlabel('Threshold Probability')
    plt.ylabel('Net Benefit')
    plt.title('Decision Curve Analysis')
    plt.legend(loc='upper right')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()

    print(f"决策曲线保存至: {save_path}")


def calculate_confidence_intervals(y_true, y_pred, n_bootstrap=1000):
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    n = len(y_true)

    accuracy = (tp + tn) / n
    acc_ci = proportion_confint(tp + tn, n, alpha=0.05, method='beta')

    sensitivity = tp / (tp + fn) if tp + fn > 0 else 0
    sens_ci = proportion_confint(tp, tp + fn, alpha=0.05, method='beta') if tp + fn > 0 else (0, 0)

    # 精确率 CI 使用 Clopper-Pearson
    precision = tp / (tp + fp) if tp + fp > 0 else 0
    prec_ci = proportion_confint(tp, tp + fp, alpha=0.05, method='beta') if tp + fp > 0 else (0, 0)

    # F1 的 CI 使用 bootstrap
    f1_scores = []
    for _ in range(n_bootstrap):
        indices = np.random.choice(n, n, replace=True)
        yt, yp = y_true[indices], y_pred[indices]
        tn_r, fp_r, fn_r, tp_r = confusion_matrix(yt, yp).ravel()
        prec_r = tp_r / (tp_r + fp_r) if tp_r + fp_r > 0 else 0
        rec_r = tp_r / (tp_r + fn_r) if tp_r + fn_r > 0 else 0
        f1 = 2 * prec_r * rec_r / (prec_r + rec_r) if (prec_r + rec_r) > 0 else 0
        f1_scores.append(f1)
    f1_mean = 2 * precision * sensitivity / (precision + sensitivity) if (precision + sensitivity) > 0 else 0
    f1_ci = np.percentile(f1_scores, [2.5, 97.5])

    return {
        'accuracy': {'value': accuracy, 'ci': acc_ci},
        'sensitivity': {'value': sensitivity, 'ci': sens_ci},
        'precision': {'value': precision, 'ci': prec_ci},
        'f1_score': {'value': f1_mean, 'ci': (f1_ci[0], f1_ci[1])}
    }


def evaluate_model(args, model, dataloader, criterion, device):
    model.eval()
    all_ids = []
    all_labels = []
    all_preds = []
    all_probs = []

    with torch.no_grad():
        for batch in dataloader:
            volumes = batch['volume'].to(device)
            features = batch['features'].to(device)
            labels = batch['label'].to(device)
            depths = batch['depth'].to(device)
            ids = batch['id']  # list of IDs

            if args.exp_name[:2] == 'rf':
                outputs = model(volumes, features, depths)
            else:
                outputs = model(features)
            _ = criterion(outputs, labels)  # 仅统计，不用 loss

            probs = torch.softmax(outputs, dim=1).cpu().numpy()
            _, preds = torch.max(outputs, 1)

            # 注意这里 batch['id'] 是一个 list，但 DataLoader 的 collate 会返回 list
            # 原始的 collate 返回的是 list，直接 extend
            all_ids.extend(ids)
            all_labels.extend(labels.cpu().numpy())
            all_preds.extend(preds.cpu().numpy())
            all_probs.extend(probs[:, 1])  # 正类概率

    test_labels = np.array(all_labels)
    test_probs = np.array(all_probs)
    accuracy = (test_labels == np.array(all_preds)).mean() * 100
    conf_matrix = confusion_matrix(all_labels, all_preds)
    class_report = classification_report(all_labels, all_preds, output_dict=True)

    results_df = pd.DataFrame({
        'ID': all_ids,
        'True_Label': all_labels,
        'Predicted_Label': all_preds,
        'Probability': all_probs
    })
    cis = calculate_confidence_intervals(test_labels, np.array(all_preds))
    return results_df, test_labels, test_probs, accuracy, conf_matrix, class_report, cis


class FocalLoss(nn.Module):
    """Focal Loss with optional class weights"""
    def __init__(self, alpha=None, gamma=2.0, reduction='mean'):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, inputs, targets):
        ce_loss = F.cross_entropy(inputs, targets, weight=self.alpha, reduction='none')
        pt = torch.exp(-ce_loss)
        focal_loss = (1 - pt) ** self.gamma * ce_loss
        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        else:
            return focal_loss


def main(args, trial, seed, fold_idx, folds, all_ids, dataset):
    start_time = time.time()
    device, log_dir, model_dir = setup_environment(args, seed)

    # 获取当前折的 train / val 索引
    # folds 是列表，每个元素为 (train_indices, val_indices)
    train_indices = folds[fold_idx][0]
    val_indices   = folds[fold_idx][1]

    # 构建训练、验证数据集子集（这里 dataset 需要从外层传入或重新创建？）
    # 注意：main 函数中需要使用 dataset，但这里没有传进来，需要从 create_kfold_dataset 返回后保留
    # 我们在调用 main 时传入 dataset? 当前 main 参数没有 dataset，需要补充。
    # 暂时假定 main 外已经定义了 dataset，或修改 main 接收 dataset 参数。
    # 代码稍后调整：在 main 参数列表中添加 dataset
    #dataset = create_kfold_dataset() #后返回的那个, 但这里需要全局或参数传递
    # 为了代码简洁，我们将 dataset 作为参数传入 main。
    # 但原设计 main 接收 args, trial, seed, fold_idx, folds, all_ids，我们添加 dataset。

    # 在下方我将假设 main 的签名改为 main(args, trial, seed, fold_idx, folds, all_ids, dataset)

    train_loader = DataLoader(
        Subset(dataset, train_indices),
        batch_size=args.batch_size,
        collate_fn=CT3DDataset.collate_fn,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True
    )
    val_loader = DataLoader(
        Subset(dataset, val_indices),
        batch_size=args.batch_size,
        collate_fn=CT3DDataset.collate_fn,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True
    )

    # 模型初始化
    if args.exp_name[:2] == 'rf':
        model = SimpleAxialClassifier(
            num_classes=args.num_classes,
            in_channels=args.in_channels,
            aux_feature_size=args.aux_feature_size,
            pretrained_path=args.pretrained_path,
            freeze_encoder=True
        )
    else:
        model = SimClassifier(
            num_classes=args.num_classes,
            aux_feature_size=args.aux_feature_size
        )
    model = model.to(device)

    # 在训练循环前添加
    def print_trainable_params(model):
        total = 0
        trainable = 0
        for name, param in model.named_parameters():
            total += param.numel()
            if param.requires_grad:
                trainable += param.numel()
        print(f"总参数: {total / 1e6:.2f}M, 可训练参数: {trainable / 1e3:.1f}K")
        print(f"冻结比例: {(total - trainable) / total * 100:.1f}%")

    print_trainable_params(model)

    # if torch.cuda.device_count() > 1:
    #     print(f"使用 {torch.cuda.device_count()} GPU!")
    #     model = nn.DataParallel(model)

    # 计算类别权重 (基于 train_indices)
    train_labels_list = [dataset[i]['label'] for i in train_indices]
    label_counts = Counter(train_labels_list)
    total = len(train_labels_list)
    weights = []
    for i in range(args.num_classes):
        count = label_counts.get(i, 0)
        if count == 0:
            weights.append(1.0)  # 理论不会发生，分层K折保证每折都有各类别
        else:
            weights.append(total / count)
    class_weights = torch.tensor(weights, dtype=torch.float).to(device)

    # 使用 Focal Loss
    criterion = FocalLoss(alpha=class_weights, gamma=2.0)

    optimizer = optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()),
                            lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
        optimizer, T_0=10, T_mult=2, eta_min=1e-6)
    scaler = torch.amp.GradScaler()

    # 早停
    best_val_loss = float('inf')
    patience_counter = 0
    train_losses, val_losses = [], []
    train_accs, val_accs = [], []

    model_path = os.path.join(model_dir, f"{args.exp_name}_best_model.pth")

    for epoch in range(1, args.epochs + 1):
        print(f"\n{'=' * 20} seed {seed} fold {fold_idx} Epoch {epoch}/{args.epochs} {'=' * 20}")

        train_loss, train_acc = train_epoch(args, model, train_loader, optimizer, criterion, scaler, device, epoch)
        val_loss, val_acc, conf_matrix, class_report = validate(args, model, val_loader, criterion, device)

        train_losses.append(train_loss)
        train_accs.append(train_acc)
        val_losses.append(val_loss)
        val_accs.append(val_acc)

        print(f"验证集 - Loss: {val_loss:.4f} Acc: {val_acc:.2f}%")

        # scheduler step (这里之前用了 scheduler.step(val_loss)，但 CosineAnnealingWarmRestarts 不需要外部 loss)
        scheduler.step()
        current_lr = optimizer.param_groups[0]['lr']
        print(f"当前学习率: {current_lr:.2e}")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch = epoch
            patience_counter = 0
            save_model(model, optimizer, epoch, val_loss, val_acc, model_path)
        else:
            patience_counter += 1
            print(f"早停计数器: {patience_counter}/{args.patience}")

        if patience_counter >= args.patience:
            print(f"验证 loss 在 {args.patience} 轮内未下降，提前停止训练")
            break

    # 测试阶段（使用最佳模型）
    print("\n加载最佳模型并在训练/验证集上评估...")
    checkpoint = torch.load(model_path)
    model.load_state_dict(checkpoint['model_state_dict'])

    # 重建 batch_size=1 的数据加载器以逐个样本获取概率
    eval_batch_size = 1
    train_loader_eval = DataLoader(
        Subset(dataset, train_indices),
        batch_size=eval_batch_size,
        collate_fn=CT3DDataset.collate_fn,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True
    )
    val_loader_eval = DataLoader(
        Subset(dataset, val_indices),
        batch_size=eval_batch_size,
        collate_fn=CT3DDataset.collate_fn,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True
    )

    for name, dataloader in [('train', train_loader_eval), ('val', val_loader_eval)]:
        results_df, test_labels, test_probs, accuracy, conf_matrix, class_report, cis = evaluate_model(
            args, model, dataloader, criterion, device)

        # 保存曲线及报告
        roc_auc = plot_roc_curve(test_labels, test_probs, os.path.join(log_dir, f'{name}_roc_curve.png'))
        plot_calibration_curve(test_labels, test_probs, os.path.join(log_dir, f'{name}_calibration_curve.png'))
        plot_decision_curve(test_labels, test_probs, os.path.join(log_dir, f'{name}_decision_curve.png'))

        results_df.to_csv(os.path.join(log_dir, f'{name}_predictions.csv'), index=False)

        # 生成报告
        ci_report = "\n置信区间 (95% CI):\n"
        ci_report += f"{'指标':<12}{'估计值':<15}{'置信区间':<25}\n"
        for metric, data in cis.items():
            value = round(data['value'] * 100, 2)
            ci_low = round(data['ci'][0] * 100, 2)
            ci_high = round(data['ci'][1] * 100, 2)
            ci_report += f"{metric:<12}{value}%{'':<5}[{ci_low}% - {ci_high}%]\n"

        report_path = os.path.join(log_dir, f'{name}_evaluation_report.txt')
        with open(report_path, 'w') as f:
            f.write(f"Seed: {seed}\n")
            f.write(f"Fold: {fold_idx}\n")
            f.write(f"Accuracy: {accuracy:.2f}%\n")
            f.write("Confusion Matrix:\n")
            f.write(np.array2string(conf_matrix, prefix=' '))
            f.write(f"\nROC AUC: {roc_auc:.4f}\n")
            f.write("Classification Report:\n")
            f.write(str(class_report))
            f.write(ci_report)
        print(f"{name} 评估报告已保存至 {report_path}")

    # 保存训练曲线
    plot_training_curves(train_losses, val_losses, train_accs, val_accs, log_dir)

    # 重命名日志目录（包含关键指标）
    new_log_dir = f"{log_dir}_trial{trial}_seed{seed}_fold{fold_idx}_epoch{best_epoch}_valacc{val_acc:.2f}"
    os.rename(log_dir, new_log_dir)

    # 返回验证集最佳 accuracy（用于记录）
    best_val_acc = checkpoint['acc']  # 保存时的 acc
    return best_val_acc, best_val_loss

def setup_environment(args, seed):
    # 按物理编号选择 GPU（不要改动环境变量）
    if torch.cuda.is_available():
        if args.gpu.isdigit():
            torch.cuda.set_device(int(args.gpu))
        else:
            # 支持原有的 "0(v100)" 格式，提取数字部分
            gpu_id = args.gpu.split('(')[0] if '(' in args.gpu else args.gpu
            torch.cuda.set_device(int(gpu_id))
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"使用设备: {device} - {torch.cuda.get_device_name(device)}")

    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    log_dir = f"logs30seedsrf67/{args.exp_name}_{timestamp}"
    log_dir = f"logs30seed920/{args.exp_name}_{timestamp}"
    os.makedirs(log_dir, exist_ok=True)
    model_dir = "saved_models_"
    os.makedirs(model_dir, exist_ok=True)
    return device, log_dir, model_dir

if __name__ == "__main__":
    args, _ = parse_arguments()
    args.gpu = '0'
    args.batch_size = 4
    args.seed = 1988

    # 定义要尝试的种子列表（可根据需要调整）
    seeds = [22 + (trial + 0) * 31 for trial in range(0, 31)]
    # 也可改为固定几个种子: seeds = [1988]

    for trial, seed in enumerate(seeds):
        # 七种配置，依序测试
        configs = [
            # {'id_label_csv': './id_label_2_jia7_7.csv', 'aux_feature_size': 7, 'exp_name': 'only7'}, #完成
            # {'id_label_csv': './id_label_2_jia7_6.csv', 'aux_feature_size': 6, 'exp_name': 'only6'}, #完成
            # {'id_label_csv': './id_label_2_jia7_50.csv', 'aux_feature_size': 50, 'exp_name': 'only50(a)'}, #完成
            # {'id_label_csv': './id_label_2_jia7_56.csv', 'aux_feature_size': 56, 'exp_name': 'only56'}, #完成
            # {'id_label_csv': './id_label_2_jia7.csv', 'aux_feature_size': 57, 'exp_name': 'only57(b)'}, #完成
            # {'id_label_csv': './id_label_rf.csv', 'aux_feature_size': 0, 'exp_name': 'rf(c)'}, #完成
            # {'id_label_csv': './id_label_2_jia7_6.csv', 'aux_feature_size': 6, 'exp_name': 'rf+6'},
            # {'id_label_csv': './id_label_2_jia7_7.csv', 'aux_feature_size': 7, 'exp_name': 'rf+7'},
            # {'id_label_csv': './id_label_2_jia7_50.csv', 'aux_feature_size': 50, 'exp_name': 'rf+50(d)'},
            # {'id_label_csv': './id_label_2_jia7.csv', 'aux_feature_size': 57, 'exp_name': 'rf+57(e)'},
            # {'id_label_csv': './id_label_2_jia7_56.csv', 'aux_feature_size': 56, 'exp_name': 'rf+56'}
            # {'id_label_csv': './id_label_5.csv', 'aux_feature_size': 5, 'exp_name': 'Clinical5'},
            # {'id_label_csv': './id_label_51.csv', 'aux_feature_size': 51, 'exp_name': 'Clinical51'},
            # {'id_label_csv': './id_label_55.csv', 'aux_feature_size': 55, 'exp_name': 'Clinical55'},
            # {'id_label_csv': './id_label_5.csv', 'aux_feature_size': 5, 'exp_name': 'rf+5'},
            # {'id_label_csv': './id_label_51.csv', 'aux_feature_size': 51, 'exp_name': 'rf+51'},
            # {'id_label_csv': './id_label_56.csv', 'aux_feature_size': 56, 'exp_name': 'rf+56'},
            {'id_label_csv': './id_label_55.csv', 'aux_feature_size': 55, 'exp_name': 'rf+55'},
            # {'id_label_csv': './id_label_2_jia7_56.csv', 'aux_feature_size': 56, 'exp_name': 'rf+56'}
        ]

        for cfg in configs:
            args.id_label_csv = cfg['id_label_csv']
            args.aux_feature_size = cfg['aux_feature_size']
            args.exp_name = cfg['exp_name']

            # 创建数据集和分层K折（相同seed保证划分一致）
            dataset, folds, all_ids = create_kfold_dataset(args, seed)

            for fold_idx in range(5):
                # 注意：main 需要接收 dataset 参数，这里传入
                test_acc, test_loss = main(args, trial, seed, fold_idx, folds, all_ids, dataset)

                print(f"Trial {trial}, Seed {seed}, Config {cfg['exp_name']}, Fold {fold_idx}: "
                      f"Best Val Acc = {test_acc:.2f}%")