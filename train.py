# -*- coding: utf-8 -*-
"""
训练模块
包含训练循环、验证、损失函数、优化器、学习率调度、早停等功能
"""

import os
import time
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import StepLR
from torch.utils.tensorboard import SummaryWriter

from config import config
from models import get_model
from data_loader import get_data_loaders


class EarlyStopping:
    """
    早停机制
    当验证损失在指定的 patience 轮数内没有改善时，提前停止训练
    """

    def __init__(self, patience=10, min_delta=0.001, mode="min"):
        """
        初始化早停

        Args:
            patience: 容忍的轮数
            min_delta: 最小改善阈值
            mode: "min" 表示损失越小越好，"max" 表示准确率越大越好
        """
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode
        self.counter = 0
        self.best_score = None
        self.early_stop = False

        if mode == "min":
            self.is_better = lambda score, best: score < best - min_delta
        else:
            self.is_better = lambda score, best: score > best + min_delta

    def __call__(self, score):
        """
        检查是否需要早停

        Args:
            score: 当前分数（损失或准确率）

        Returns:
            bool: 是否达到早停条件
        """
        if self.best_score is None:
            self.best_score = score
            return False

        if self.is_better(score, self.best_score):
            self.best_score = score
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True

        return self.early_stop


def train_one_epoch(model, train_loader, criterion, optimizer, device, epoch):
    """
    训练一个 epoch

    Args:
        model: 模型
        train_loader: 训练数据加载器
        criterion: 损失函数
        optimizer: 优化器
        device: 设备
        epoch: 当前 epoch 编号

    Returns:
        tuple: (平均损失, 准确率)
    """
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    start_time = time.time()

    for batch_idx, (images, labels) in enumerate(train_loader):
        images = images.to(device)
        labels = labels.to(device)

        # 前向传播
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)

        # 反向传播和优化
        loss.backward()
        optimizer.step()

        # 统计
        running_loss += loss.item() * images.size(0)
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()

        # 打印进度
        if (batch_idx + 1) % 10 == 0:
            print(f"  Batch [{batch_idx + 1}/{len(train_loader)}] "
                  f"Loss: {loss.item():.4f}")

    epoch_loss = running_loss / total
    epoch_acc = correct / total
    epoch_time = time.time() - start_time

    print(f"训练 Epoch [{epoch + 1}/{config.num_epochs}] "
          f"Loss: {epoch_loss:.4f} "
          f"Acc: {epoch_acc:.4f} "
          f"Time: {epoch_time:.2f}s")

    return epoch_loss, epoch_acc


def validate(model, test_loader, criterion, device):
    """
    在验证集上评估模型

    Args:
        model: 模型
        test_loader: 测试/验证数据加载器
        criterion: 损失函数
        device: 设备

    Returns:
        tuple: (平均损失, 准确率)
    """
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)
            loss = criterion(outputs, labels)

            running_loss += loss.item() * images.size(0)
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()

    val_loss = running_loss / total
    val_acc = correct / total

    print(f"验证 Loss: {val_loss:.4f} Acc: {val_acc:.4f}")

    return val_loss, val_acc


def train():
    """
    完整的训练流程
    """
    # 设置随机种子
    torch.manual_seed(config.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(config.seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

    # 创建输出目录
    os.makedirs(config.save_dir, exist_ok=True)
    os.makedirs(config.log_dir, exist_ok=True)

    # 设备
    device = config.device
    print(f"使用设备: {device}")

    # 获取数据
    print("加载数据...")
    train_loader, test_loader, class_weights, train_dataset = get_data_loaders()

    # 创建模型
    print(f"创建模型 (骨干网络: {config.backbone}, 注意力: {config.attention_type})...")
    model = get_model()
    model = model.to(device)

    # 打印模型结构
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"模型参数量: {total_params:,} (可训练: {trainable_params:,})")

    # 损失函数（带类别权重，处理样本不平衡）
    if config.use_class_weights:
        class_weights = class_weights.to(device)
        criterion = nn.CrossEntropyLoss(weight=class_weights)
        print(f"使用加权损失函数，类别权重: {class_weights.cpu().numpy()}")
    else:
        criterion = nn.CrossEntropyLoss()
        print("使用普通损失函数")

    # 优化器
    optimizer = optim.AdamW(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay
    )

    # 学习率调度器
    scheduler = StepLR(
        optimizer,
        step_size=config.lr_step_size,
        gamma=config.lr_gamma
    )

    # 早停
    early_stopping = EarlyStopping(
        patience=config.early_stopping_patience,
        min_delta=config.early_stopping_min_delta,
        mode="min"
    )

    # TensorBoard 记录器
    writer = SummaryWriter(config.log_dir)

    # 训练循环
    print("开始训练...")
    print("=" * 60)

    best_val_acc = 0.0
    best_epoch = 0

    for epoch in range(config.num_epochs):
        current_lr = optimizer.param_groups[0]["lr"]
        print(f"\nEpoch [{epoch + 1}/{config.num_epochs}] - LR: {current_lr:.6f}")

        # 训练
        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, device, epoch
        )

        # 验证
        val_loss, val_acc = validate(
            model, test_loader, criterion, device
        )

        # 更新学习率
        scheduler.step()

        # 记录到 TensorBoard
        writer.add_scalar("Loss/train", train_loss, epoch)
        writer.add_scalar("Loss/val", val_loss, epoch)
        writer.add_scalar("Acc/train", train_acc, epoch)
        writer.add_scalar("Acc/val", val_acc, epoch)
        writer.add_scalar("LR", current_lr, epoch)

        # 保存最佳模型
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_epoch = epoch
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "best_val_acc": best_val_acc,
                "config": {
                    "backbone": config.backbone,
                    "attention_type": config.attention_type,
                    "num_classes": config.num_classes,
                    "image_size": config.image_size,
                    "class_names": config.class_names
                }
            }, config.model_save_path)
            print(f"保存最佳模型 (验证准确率: {best_val_acc:.4f})")

        # 早停检查
        if early_stopping(val_loss):
            print(f"\n早停触发！在 epoch {epoch + 1} 停止训练")
            print(f"最佳验证准确率: {best_val_acc:.4f} (epoch {best_epoch + 1})")
            break

    writer.close()

    print("\n" + "=" * 60)
    print("训练完成！")
    print(f"最佳验证准确率: {best_val_acc:.4f}")
    print(f"模型保存位置: {config.model_save_path}")

    return model, best_val_acc


if __name__ == "__main__":
    train()
