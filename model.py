import torch
import torch.nn as nn
from torchvision import models
from BiGRUmodel import BiGRUModel
from simclr_model import SimCLRModel  # 导入对比学习模型


class SimpleAxialClassifier(nn.Module):
    def __init__(self, num_classes=2, in_channels=1, gru_hidden_size=64,
                 gru_num_layers=1, gru_dropout=0.3, adaptive_slice=512,
                 aux_feature_size=25, pretrained_path=None, freeze_encoder=True):
        super().__init__()

        # 添加辅助特征大小
        self.aux_feature_size = aux_feature_size
        # 自适应切片处理
        self.adaptive_slice = adaptive_slice
        # 轴位特征提取网络 - 使用SimCLR预训练模型
        if pretrained_path:
            simclr_model = SimCLRModel(feature_dim=0, in_channels=in_channels)
            checkpoint = torch.load(pretrained_path, map_location='cpu')
            state_dict = checkpoint['model_state_dict']
            encoder_state_dict = {
                k.replace('encoder.', ''): v
                for k, v in state_dict.items()
                if k.startswith('encoder.')
            }
            simclr_model.encoder.load_state_dict(encoder_state_dict)
            self.axial_net = simclr_model.encoder
            if freeze_encoder:
                for param in self.axial_net.parameters():
                    param.requires_grad = False  # 真正冻结
                # for param in self.axial_net[4].parameters():
                #     param.requires_grad = True
                # for param in self.axial_net[5].parameters():
                #     param.requires_grad = True
                for param in self.axial_net[6].parameters():
                    param.requires_grad = True
                for param in self.axial_net[7].parameters():
                    param.requires_grad = True
                print(f"成功加载并冻结预训练编码器: {pretrained_path}")
            else:
                # 如果不冻结，则允许微调（此处无需操作，默认就是 True）
                print(f"成功加载并微调解码器: {pretrained_path}")
        else:
            self.axial_net = self._create_resnet(in_channels)

        # 分类头前特征维度
        self.feature_dim = 2048
        # 冻结所有轴向网络参数
        # for param in self.axial_net.parameters():
        #     param.requires_grad = True  # 保持微调能力

        # BiGRU时间建模
        self.temporal_model = BiGRUModel(
            input_size=self.feature_dim + aux_feature_size,  # 修改输入尺寸
            hidden_size=gru_hidden_size,
            num_layers=gru_num_layers,
            dropout=gru_dropout
        )
        # 确定BiGRU输出维度
        gru_output_dim = self.temporal_model.output_dimension

        # 分类头
        self.classifier = nn.Sequential(
            nn.Linear(gru_output_dim, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.4),
            nn.Linear(128, num_classes)
        )

        # 打印模型信息
        print(f"初始化SimpleAxialClassifier: 输入通道={in_channels}, 输出类别={num_classes}")
        print(f"BiGRU配置: hidden_size={gru_hidden_size}, layers={gru_num_layers}")
        self._print_param_count()

    def _print_param_count(self):
        """打印模型参数数量"""
        total_params = sum(p.numel() for p in self.parameters())
        param_count = f"模型总参数: {total_params / 1e6:.2f}M"

        # 逐层参数统计
        layers = {
            "axial_net": self.axial_net,
            "temporal_model": self.temporal_model,
            "classifier": self.classifier
        }

        print("----- 各层参数统计 -----")
        for name, module in layers.items():
            module_params = sum(p.numel() for p in module.parameters())
            ratio = module_params / total_params * 100
            print(f"{name}: {module_params / 1e6:.2f}M ({ratio:.1f}%)")

        print("-" * 40)
        print(param_count)
        print("-" * 40)

    def _create_resnet(self, in_channels):
        """创建2D ResNet并调整输入通道"""
        # 使用预训练的ResNet50
        base_model = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)

        # 替换第一层卷积以适应输入通道数
        original_conv = base_model.conv1
        new_conv = nn.Conv2d(
            in_channels,
            original_conv.out_channels,
            kernel_size=original_conv.kernel_size,
            stride=original_conv.stride,
            padding=original_conv.padding,
            bias=False
        )

        # 复制权重（如果是单通道输入）
        if in_channels == 1:
            # 对所有RGB通道取平均作为灰度权重
            new_conv.weight.data = original_conv.weight.data.mean(dim=1, keepdim=True)
        else:
            # 随机初始化增加的通道权重
            new_conv.weight.data = original_conv.weight.data[:, :in_channels, :, :].clone()

        # 构建新的网络
        return nn.Sequential(
            new_conv,
            base_model.bn1,
            base_model.relu,
            base_model.maxpool,
            base_model.layer1,
            base_model.layer2,
            base_model.layer3,
            base_model.layer4
        )

    def adaptive_resize(self, features, target_slices):
        """
        修复后的自适应调整特征序列长度方法
        输入: [batch_size, slices, features]
        """
        # 不需要调整
        current_slices = features.size(1)
        if current_slices == target_slices:
            return features
        # 重塑为 [batch, features, slices]
        features = features.permute(0, 2, 1)  # [batch, features, slices]
        # 使用正确的插值参数
        if current_slices > target_slices:
            # 下采样使用 area 模式且不设置 align_corners
            resized = torch.nn.functional.interpolate(
                features,
                size=target_slices,
                mode='area'
            )
        else:
            # 上采样保留线性插值并设置 align_corners=False
            resized = torch.nn.functional.interpolate(
                features,
                size=target_slices,
                mode='linear',
                align_corners=False
            )
        return resized.permute(0, 2, 1)  # [batch, target_slices, features]

    def forward(self, x, aux_features, lengths=None):
        """
        前向传播
        输入:
            x: (batch, channels, depth, height, width)
            lengths: 各体积实际切片数 (batch,)
        输出: (batch, num_classes)
        """
        batch, _, depth, h, w = x.size()

        # 重塑输入为(batch*depth, channels, h, w)
        x = x.permute(0, 2, 1, 3, 4).contiguous()  # (batch, depth, channels, h, w)
        x = x.view(batch * depth, -1, h, w)

        # 提取空间特征
        spatial_features = self.axial_net(x)  # (batch*depth, 2048, h', w')

        # 全局平均池化
        pooled_features = torch.mean(spatial_features, dim=[2, 3])  # (batch*depth, 2048)

        # 重塑为序列 (batch, depth, features=2048)
        temporal_features = pooled_features.view(batch, depth, -1)

        # 自适应调整序列长度
        if self.adaptive_slice is not None:
            temporal_features = self.adaptive_resize(
                temporal_features,
                self.adaptive_slice
            )
        if self.aux_feature_size > 0:
            aux_expanded = aux_features.unsqueeze(1)  # (batch, 1, F)
            aux_expanded = aux_expanded.expand(-1, temporal_features.size(1), -1)  # (batch, depth, F)
            combined_features = torch.cat((temporal_features, aux_expanded), dim=-1)
        else:
            combined_features = temporal_features  # 直接使用切片特征，维度 2048
            
        # BiGRU时间建模 - 使用组合特征
        gru_output = self.temporal_model(combined_features, lengths)

        # 分类
        return self.classifier(gru_output)

class SimClassifier(nn.Module):
    def __init__(self, num_classes=2,aux_feature_size=25):  # 添加辅助特征维度参数
        super().__init__()

        self.classifier = nn.Sequential(
            nn.Linear(aux_feature_size, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.4),
            nn.Linear(128, num_classes)
        )

    def forward(self,aux_features):
        # aux_features = aux_features.unsqueeze(1)  # (batch, 1, aux_feature_size)
        x = self.classifier(aux_features)
        # print(x)
        return x