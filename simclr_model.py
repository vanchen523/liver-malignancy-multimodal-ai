import torch
import torch.nn as nn
from torchvision import models


class SimCLRModel(nn.Module):
    """用于CT切片对比学习的SimCLR模型"""

    def __init__(self, feature_dim=64, in_channels=1):
        super().__init__()

        # 使用ResNet50作为基础编码器
        base_model = models.resnet50(weights=None)

        # 适配单通道输入
        original_conv = base_model.conv1
        self.encoder = nn.Sequential(
            nn.Conv2d(
                in_channels,
                original_conv.out_channels,
                kernel_size=original_conv.kernel_size,
                stride=original_conv.stride,
                padding=original_conv.padding,
                bias=False
            ),
            base_model.bn1,
            base_model.relu,
            base_model.maxpool,
            base_model.layer1,
            base_model.layer2,
            base_model.layer3,
            base_model.layer4,
            nn.AdaptiveAvgPool2d(1)
        )

        # 原始ResNet的输出维度
        encoder_dim = base_model.fc.in_features
        self.feature_dim = encoder_dim

        # 投影头（MLP）
        self.projection = nn.Sequential(
            nn.Linear(encoder_dim, encoder_dim),
            nn.ReLU(inplace=True),
            nn.Linear(encoder_dim, feature_dim)
        )

        # 打印模型信息
        print(f"初始化SimCLR模型: 输入通道={in_channels}, 特征维度={feature_dim}")

    def forward(self, x, return_features=False):
        """前向传播
        输入: [batch_size, channels, height, width]
        输出:
            - 投影特征 [batch_size, feature_dim]
            - (可选)原始特征 [batch_size, encoder_dim]
        """
        features = self.encoder(x)
        features = torch.flatten(features, 1)  # [batch, encoder_dim]

        z = self.projection(features)  # [batch, feature_dim]

        if return_features:
            return z, features
        return z