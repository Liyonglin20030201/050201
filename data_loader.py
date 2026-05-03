# -*- coding: utf-8 -*-
"""
数据加载模块
包含数据预处理、数据增强、类别权重计算、加权采样等功能
"""

import os
import torch
from torch.utils.data import DataLoader, WeightedRandomSampler
from torchvision import datasets, transforms
from config import config


def get_train_transforms():
    """
    获取训练集的数据增强和预处理变换

    Returns:
        transforms.Compose: 包含所有变换的组合
    """
    transform_list = [
        transforms.Resize((config.image_size, config.image_size)),
    ]

    # 随机水平翻转
    if config.augmentation.get("horizontal_flip", False):
        transform_list.append(transforms.RandomHorizontalFlip(p=0.5))

    # 随机垂直翻转
    if config.augmentation.get("vertical_flip", False):
        transform_list.append(transforms.RandomVerticalFlip(p=0.5))

    # 随机旋转
    rotation_range = config.augmentation.get("rotation_range", 0)
    if rotation_range > 0:
        transform_list.append(transforms.RandomRotation(degrees=rotation_range))

    # 颜色抖动
    if config.augmentation.get("color_jitter", False):
        transform_list.append(
            transforms.ColorJitter(
                brightness=0.2,
                contrast=0.2,
                saturation=0.2,
                hue=0.1
            )
        )

    # 转换为张量
    transform_list.append(transforms.ToTensor())

    # 归一化（使用 ImageNet 均值和标准差）
    transform_list.append(transforms.Normalize(mean=config.mean, std=config.std))

    # 随机擦除
    if config.augmentation.get("random_erasing", False):
        transform_list.append(
            transforms.RandomErasing(
                p=0.5,
                scale=(0.02, 0.33),
                ratio=(0.3, 3.3),
                value=0
            )
        )

    return transforms.Compose(transform_list)


def get_test_transforms():
    """
    获取测试集的预处理变换（仅包含必要的预处理，无数据增强）

    Returns:
        transforms.Compose: 包含所有变换的组合
    """
    transform_list = [
        transforms.Resize((config.image_size, config.image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=config.mean, std=config.std)
    ]
    return transforms.Compose(transform_list)


def calculate_class_weights(dataset):
    """
    计算类别权重，用于处理样本不平衡问题

    权重计算公式: weight = total_samples / (num_classes * class_samples)

    Args:
        dataset: 数据集对象（ImageFolder）

    Returns:
        torch.Tensor: 每个类别的权重
    """
    # 获取每个类别的样本数量
    class_counts = {}
    for target in dataset.targets:
        if target not in class_counts:
            class_counts[target] = 0
        class_counts[target] += 1

    # 按类别顺序整理计数
    num_classes = len(dataset.classes)
    counts = [class_counts.get(i, 0) for i in range(num_classes)]

    # 计算权重
    total_samples = sum(counts)
    weights = []
    for count in counts:
        if count == 0:
            weight = 0.0
        else:
            # 逆频率加权
            weight = total_samples / (num_classes * count)
        weights.append(weight)

    return torch.tensor(weights, dtype=torch.float32)


def get_weighted_sampler(dataset):
    """
    创建加权随机采样器，用于在训练时平衡不同类别的采样概率

    Args:
        dataset: 数据集对象

    Returns:
        WeightedRandomSampler: 加权采样器
    """
    # 计算每个样本的权重（基于其所属类别的逆频率）
    class_counts = {}
    for target in dataset.targets:
        if target not in class_counts:
            class_counts[target] = 0
        class_counts[target] += 1

    num_classes = len(dataset.classes)
    counts = [class_counts.get(i, 0) for i in range(num_classes)]
    total_samples = sum(counts)

    # 计算每个类别的权重
    class_weights = []
    for count in counts:
        if count == 0:
            weight = 0.0
        else:
            weight = total_samples / count
        class_weights.append(weight)

    # 为每个样本分配权重
    sample_weights = [class_weights[target] for target in dataset.targets]
    sample_weights = torch.tensor(sample_weights, dtype=torch.float32)

    # 创建加权采样器
    sampler = WeightedRandomSampler(
        weights=sample_weights,
        num_samples=len(sample_weights),
        replacement=True
    )

    return sampler


def get_data_loaders():
    """
    创建训练集和测试集的数据加载器

    Returns:
        tuple: (train_loader, test_loader, class_weights, train_dataset)
            - train_loader: 训练集数据加载器
            - test_loader: 测试集数据加载器
            - class_weights: 类别权重（用于加权损失函数）
            - train_dataset: 训练集数据集对象
    """
    # 获取变换
    train_transform = get_train_transforms()
    test_transform = get_test_transforms()

    # 创建数据集
    train_dataset = datasets.ImageFolder(
        root=config.train_dir,
        transform=train_transform
    )

    test_dataset = datasets.ImageFolder(
        root=config.test_dir,
        transform=test_transform
    )

    # 计算类别权重
    class_weights = calculate_class_weights(train_dataset)
    print(f"类别权重: {class_weights.numpy()}")
    print(f"训练集样本数: {len(train_dataset)}")
    print(f"测试集样本数: {len(test_dataset)}")
    print(f"类别数: {len(train_dataset.classes)}")

    # 创建采样器（如果启用加权采样）
    if config.use_weighted_sampler:
        train_sampler = get_weighted_sampler(train_dataset)
        shuffle = False  # 使用采样器时不能使用 shuffle
    else:
        train_sampler = None
        shuffle = True

    # 创建数据加载器
    train_loader = DataLoader(
        dataset=train_dataset,
        batch_size=config.batch_size,
        sampler=train_sampler,
        shuffle=shuffle,
        num_workers=0,  # Windows 下建议设为 0
        pin_memory=True if torch.cuda.is_available() else False
    )

    test_loader = DataLoader(
        dataset=test_dataset,
        batch_size=config.batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=True if torch.cuda.is_available() else False
    )

    return train_loader, test_loader, class_weights, train_dataset


def check_data_structure():
    """
    检查数据集目录结构是否正确

    Returns:
        bool: 目录结构是否正确
    """
    required_dirs = [config.train_dir, config.test_dir]

    for directory in required_dirs:
        if not os.path.exists(directory):
            print(f"警告: 目录不存在: {directory}")
            print(f"请确保数据集目录结构如下:")
            print(f"  data/")
            print(f"    train/")
            print(f"      class1/")
            print(f"      class2/")
            print(f"      ...")
            print(f"    test/")
            print(f"      class1/")
            print(f"      class2/")
            print(f"      ...")
            return False

        # 检查是否有子目录（类别）
        subdirs = [d for d in os.listdir(directory) if os.path.isdir(os.path.join(directory, d))]
        if len(subdirs) == 0:
            print(f"警告: {directory} 下没有类别子目录")
            return False

    return True
