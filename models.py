# -*- coding: utf-8 -*-
"""
模型定义模块
包含 SE 注意力模块、CBAM 注意力模块、以及基于 ResNet 的分类模型
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models
from config import config


class SEAttention(nn.Module):
    """
    SE (Squeeze-and-Excitation) 注意力模块

    核心思想：通过显式建模通道之间的相互依赖关系，自适应地重新校准通道的特征响应

    流程：
    1. Squeeze: 全局平均池化，将空间信息压缩到通道描述符中
    2. Excitation: 两个全连接层，学习通道之间的非线性关系
    3. Scale: 将学习到的权重乘以原始特征

    论文: Squeeze-and-Excitation Networks (CVPR 2018)
    """

    def __init__(self, channel, reduction=16):
        """
        初始化 SE 注意力模块

        Args:
            channel: 输入特征的通道数
            reduction: 压缩比例，用于减少第一个全连接层的参数数量
        """
        super(SEAttention, self).__init__()

        # Squeeze: 全局平均池化
        self.avg_pool = nn.AdaptiveAvgPool2d(1)

        # Excitation: 两个全连接层 + Sigmoid
        self.fc = nn.Sequential(
            nn.Linear(channel, channel // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channel // reduction, channel, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        """
        前向传播

        Args:
            x: 输入特征图 [B, C, H, W]

        Returns:
            加权后的特征图 [B, C, H, W]
        """
        b, c, _, _ = x.size()

        # Squeeze: 全局平均池化 [B, C, 1, 1] -> [B, C]
        y = self.avg_pool(x).view(b, c)

        # Excitation: 学习通道权重 [B, C]
        y = self.fc(y).view(b, c, 1, 1)

        # Scale: 应用通道权重
        return x * y.expand_as(x)


class ChannelAttention(nn.Module):
    """
    CBAM 的通道注意力模块

    核心思想：同时使用平均池化和最大池化来聚合特征图的空间信息

    论文: CBAM: Convolutional Block Attention Module (ECCV 2018)
    """

    def __init__(self, channel, reduction=16):
        """
        初始化通道注意力模块

        Args:
            channel: 输入特征的通道数
            reduction: 压缩比例
        """
        super(ChannelAttention, self).__init__()

        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)

        # 共享的 MLP
        self.mlp = nn.Sequential(
            nn.Conv2d(channel, channel // reduction, 1, bias=False),
            nn.ReLU(),
            nn.Conv2d(channel // reduction, channel, 1, bias=False)
        )

        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        """
        前向传播

        Args:
            x: 输入特征图 [B, C, H, W]

        Returns:
            通道注意力权重 [B, C, 1, 1]
        """
        # 平均池化分支
        avg_out = self.mlp(self.avg_pool(x))

        # 最大池化分支
        max_out = self.mlp(self.max_pool(x))

        # 融合并激活
        out = avg_out + max_out
        return self.sigmoid(out)


class SpatialAttention(nn.Module):
    """
    CBAM 的空间注意力模块

    核心思想：沿着通道方向进行平均池化和最大池化，然后通过卷积学习空间权重
    """

    def __init__(self, kernel_size=7):
        """
        初始化空间注意力模块

        Args:
            kernel_size: 卷积核大小，通常为 7 或 3
        """
        super(SpatialAttention, self).__init__()

        assert kernel_size in (3, 7), "kernel size must be 3 or 7"
        padding = 3 if kernel_size == 7 else 1

        # 拼接后通道数为 2（平均池化 + 最大池化）
        self.conv = nn.Conv2d(2, 1, kernel_size, padding=padding, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        """
        前向传播

        Args:
            x: 输入特征图 [B, C, H, W]

        Returns:
            空间注意力权重 [B, 1, H, W]
        """
        # 沿通道维度进行平均池化和最大池化
        avg_out = torch.mean(x, dim=1, keepdim=True)  # [B, 1, H, W]
        max_out, _ = torch.max(x, dim=1, keepdim=True)  # [B, 1, H, W]

        # 拼接
        x = torch.cat([avg_out, max_out], dim=1)  # [B, 2, H, W]

        # 卷积和激活
        x = self.conv(x)
        return self.sigmoid(x)


class CBAMAttention(nn.Module):
    """
    CBAM (Convolutional Block Attention Module) 注意力模块

    先应用通道注意力，再应用空间注意力

    流程：
    F' = ChannelAttention(F) ⊗ F
    F'' = SpatialAttention(F') ⊗ F'

    其中 ⊗ 表示逐元素相乘
    """

    def __init__(self, channel, reduction=16, kernel_size=7):
        """
        初始化 CBAM 注意力模块

        Args:
            channel: 输入特征的通道数
            reduction: 通道注意力的压缩比例
            kernel_size: 空间注意力的卷积核大小
        """
        super(CBAMAttention, self).__init__()

        self.channel_attention = ChannelAttention(channel, reduction)
        self.spatial_attention = SpatialAttention(kernel_size)

    def forward(self, x):
        """
        前向传播

        Args:
            x: 输入特征图 [B, C, H, W]

        Returns:
            加权后的特征图 [B, C, H, W]
        """
        # 应用通道注意力
        x = x * self.channel_attention(x)

        # 应用空间注意力
        x = x * self.spatial_attention(x)

        return x


class ResNetWithAttention(nn.Module):
    """
    带有注意力模块的 ResNet 分类模型

    支持：
    - SE 注意力
    - CBAM 注意力
    - 无注意力（原始 ResNet）
    """

    def __init__(self, num_classes, backbone="resnet18", attention_type="CBAM"):
        """
        初始化模型

        Args:
            num_classes: 分类类别数
            backbone: 骨干网络，可选 "resnet18", "resnet34", "resnet50"
            attention_type: 注意力类型，可选 "CBAM", "SE", "None"
        """
        super(ResNetWithAttention, self).__init__()

        self.attention_type = attention_type

        # 加载预训练的 ResNet
        if backbone == "resnet18":
            self.backbone = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
            in_channels_list = [64, 128, 256, 512]
        elif backbone == "resnet34":
            self.backbone = models.resnet34(weights=models.ResNet34_Weights.IMAGENET1K_V1)
            in_channels_list = [64, 128, 256, 512]
        elif backbone == "resnet50":
            self.backbone = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1)
            in_channels_list = [256, 512, 1024, 2048]
        else:
            raise ValueError(f"不支持的骨干网络: {backbone}")

        # 提取特征层（去掉最后的全连接层）
        self.conv1 = self.backbone.conv1
        self.bn1 = self.backbone.bn1
        self.relu = self.backbone.relu
        self.maxpool = self.backbone.maxpool

        self.layer1 = self.backbone.layer1
        self.layer2 = self.backbone.layer2
        self.layer3 = self.backbone.layer3
        self.layer4 = self.backbone.layer4

        # 添加注意力模块
        if attention_type != "None":
            self.attention1 = self._create_attention(attention_type, in_channels_list[0])
            self.attention2 = self._create_attention(attention_type, in_channels_list[1])
            self.attention3 = self._create_attention(attention_type, in_channels_list[2])
            self.attention4 = self._create_attention(attention_type, in_channels_list[3])

        # 全局平均池化
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))

        # 分类头
        in_features = self.backbone.fc.in_features
        self.fc = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(in_features, num_classes)
        )

        # 初始化新添加的层
        if attention_type != "None":
            self._initialize_weights()

    def _create_attention(self, attention_type, in_channels):
        """
        创建注意力模块

        Args:
            attention_type: 注意力类型
            in_channels: 输入通道数

        Returns:
            注意力模块实例
        """
        if attention_type == "CBAM":
            return CBAMAttention(in_channels)
        elif attention_type == "SE":
            return SEAttention(in_channels)
        else:
            raise ValueError(f"不支持的注意力类型: {attention_type}")

    def _initialize_weights(self):
        """
        初始化新添加层的权重
        """
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def forward(self, x):
        """
        前向传播

        Args:
            x: 输入图像 [B, 3, H, W]

        Returns:
            分类结果 [B, num_classes]
        """
        # 基础特征提取
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)

        # Layer 1 + 注意力
        x = self.layer1(x)
        if self.attention_type != "None":
            x = self.attention1(x)

        # Layer 2 + 注意力
        x = self.layer2(x)
        if self.attention_type != "None":
            x = self.attention2(x)

        # Layer 3 + 注意力
        x = self.layer3(x)
        if self.attention_type != "None":
            x = self.attention3(x)

        # Layer 4 + 注意力
        x = self.layer4(x)
        if self.attention_type != "None":
            x = self.attention4(x)

        # 分类
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.fc(x)

        return x


def get_model():
    """
    根据配置创建模型实例

    Returns:
        ResNetWithAttention: 模型实例
    """
    model = ResNetWithAttention(
        num_classes=config.num_classes,
        backbone=config.backbone,
        attention_type=config.attention_type
    )
    return model
