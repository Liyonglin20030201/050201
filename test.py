# -*- coding: utf-8 -*-
"""
测试模块
包含模型评估、混淆矩阵绘制、分类报告生成等功能
"""

import os
import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
import itertools
from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    precision_recall_fscore_support,
    accuracy_score
)

from config import config
from models import get_model, ResNetWithAttention
from data_loader import get_data_loaders


def load_model(model_path, device=None):
    """
    加载训练好的模型

    Args:
        model_path: 模型文件路径
        device: 设备

    Returns:
        tuple: (模型, 配置信息)
    """
    if device is None:
        device = config.device

    # 加载检查点
    checkpoint = torch.load(model_path, map_location=device)

    # 从检查点获取配置
    model_config = checkpoint.get("config", {})
    backbone = model_config.get("backbone", config.backbone)
    attention_type = model_config.get("attention_type", config.attention_type)
    num_classes = model_config.get("num_classes", config.num_classes)

    # 创建模型
    model = ResNetWithAttention(
        num_classes=num_classes,
        backbone=backbone,
        attention_type=attention_type
    )

    # 加载权重
    model.load_state_dict(checkpoint["model_state_dict"])
    model = model.to(device)
    model.eval()

    print(f"模型加载成功！")
    print(f"  - 骨干网络: {backbone}")
    print(f"  - 注意力模块: {attention_type}")
    print(f"  - 类别数: {num_classes}")
    print(f"  - 最佳验证准确率: {checkpoint.get('best_val_acc', 'N/A')}")

    return model, model_config


def predict(model, test_loader, device):
    """
    在测试集上进行预测

    Args:
        model: 模型
        test_loader: 测试数据加载器
        device: 设备

    Returns:
        tuple: (所有真实标签, 所有预测标签, 所有预测概率)
    """
    model.eval()

    all_labels = []
    all_preds = []
    all_probs = []

    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)
            probs = torch.softmax(outputs, dim=1)
            _, preds = outputs.max(1)

            all_labels.append(labels.cpu().numpy())
            all_preds.append(preds.cpu().numpy())
            all_probs.append(probs.cpu().numpy())

    all_labels = np.concatenate(all_labels)
    all_preds = np.concatenate(all_preds)
    all_probs = np.concatenate(all_probs)

    return all_labels, all_preds, all_probs


def plot_confusion_matrix(
    cm,
    classes,
    normalize=False,
    title="混淆矩阵",
    cmap=plt.cm.Blues
):
    """
    绘制混淆矩阵

    Args:
        cm: 混淆矩阵
        classes: 类别名称列表
        normalize: 是否归一化
        title: 图表标题
        cmap: 颜色映射
    """
    if normalize:
        cm = cm.astype("float") / cm.sum(axis=1)[:, np.newaxis]
        print("归一化混淆矩阵")
    else:
        print("混淆矩阵（无归一化）")

    print(cm)

    plt.figure(figsize=(12, 10))
    plt.imshow(cm, interpolation="nearest", cmap=cmap)
    plt.title(title, fontsize=16, fontweight="bold")
    plt.colorbar()

    tick_marks = np.arange(len(classes))
    plt.xticks(tick_marks, classes, rotation=45, ha="right", fontsize=10)
    plt.yticks(tick_marks, classes, fontsize=10)

    # 设置文字格式
    fmt = ".2f" if normalize else "d"
    thresh = cm.max() / 2.0

    for i, j in itertools.product(range(cm.shape[0]), range(cm.shape[1])):
        plt.text(
            j, i,
            format(cm[i, j], fmt),
            horizontalalignment="center",
            verticalalignment="center",
            color="white" if cm[i, j] > thresh else "black",
            fontsize=11,
            fontweight="medium"
        )

    plt.ylabel("真实标签", fontsize=12)
    plt.xlabel("预测标签", fontsize=12)
    plt.tight_layout()

    return plt.gcf()


def generate_classification_report(y_true, y_pred, class_names):
    """
    生成详细的分类报告

    Args:
        y_true: 真实标签
        y_pred: 预测标签
        class_names: 类别名称

    Returns:
        str: 分类报告文本
    """
    # sklearn 的分类报告
    report = classification_report(
        y_true,
        y_pred,
        target_names=class_names,
        digits=4
    )

    # 额外计算一些指标
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, average=None
    )

    accuracy = accuracy_score(y_true, y_pred)

    print("\n" + "=" * 70)
    print("分类报告")
    print("=" * 70)
    print(report)
    print(f"总体准确率: {accuracy:.4f}")

    return report


def evaluate_model(
    model_path=None,
    test_loader=None,
    save_dir=None,
    class_names=None
):
    """
    完整的模型评估流程

    Args:
        model_path: 模型路径，默认使用 config.model_save_path
        test_loader: 测试数据加载器，如果为 None 则自动加载
        save_dir: 结果保存目录
        class_names: 类别名称列表

    Returns:
        tuple: (真实标签, 预测标签, 混淆矩阵)
    """
    # 默认参数
    if model_path is None:
        model_path = config.model_save_path

    if save_dir is None:
        save_dir = config.save_dir

    if class_names is None:
        class_names = config.class_names

    # 设备
    device = config.device
    print(f"使用设备: {device}")

    # 加载模型
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"模型文件不存在: {model_path}")

    print(f"\n加载模型: {model_path}")
    model, model_config = load_model(model_path, device)

    # 加载测试数据
    if test_loader is None:
        print("\n加载测试数据...")
        _, test_loader, _, _ = get_data_loaders()

    # 进行预测
    print("\n开始预测...")
    y_true, y_pred, y_probs = predict(model, test_loader, device)
    print(f"预测完成，共 {len(y_true)} 个样本")

    # 生成分类报告
    generate_classification_report(y_true, y_pred, class_names)

    # 计算混淆矩阵
    cm = confusion_matrix(y_true, y_pred)

    # 创建保存目录
    os.makedirs(save_dir, exist_ok=True)

    # 绘制并保存混淆矩阵（无归一化）
    print("\n保存混淆矩阵...")
    fig1 = plot_confusion_matrix(
        cm,
        classes=class_names,
        normalize=False,
        title="混淆矩阵 (样本数)"
    )
    cm_path1 = os.path.join(save_dir, "confusion_matrix.png")
    fig1.savefig(cm_path1, dpi=300, bbox_inches="tight")
    plt.close(fig1)
    print(f"  已保存: {cm_path1}")

    # 绘制并保存归一化混淆矩阵
    fig2 = plot_confusion_matrix(
        cm,
        classes=class_names,
        normalize=True,
        title="混淆矩阵 (归一化)"
    )
    cm_path2 = os.path.join(save_dir, "confusion_matrix_normalized.png")
    fig2.savefig(cm_path2, dpi=300, bbox_inches="tight")
    plt.close(fig2)
    print(f"  已保存: {cm_path2}")

    # 保存指标到文本文件
    report_path = os.path.join(save_dir, "evaluation_report.txt")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("=" * 70 + "\n")
        f.write("模型评估报告\n")
        f.write("=" * 70 + "\n\n")

        f.write("模型配置:\n")
        f.write(f"  骨干网络: {model_config.get('backbone', 'N/A')}\n")
        f.write(f"  注意力模块: {model_config.get('attention_type', 'N/A')}\n")
        f.write(f"  类别数: {model_config.get('num_classes', 'N/A')}\n\n")

        f.write("分类报告:\n")
        f.write(classification_report(
            y_true, y_pred, target_names=class_names, digits=4
        ))
        f.write(f"\n总体准确率: {accuracy_score(y_true, y_pred):.4f}\n\n")

        f.write("混淆矩阵 (样本数):\n")
        f.write(str(cm))
        f.write("\n\n")

        f.write("混淆矩阵 (归一化):\n")
        cm_normalized = cm.astype("float") / cm.sum(axis=1)[:, np.newaxis]
        f.write(np.array2string(cm_normalized, precision=4, suppress_small=True))

    print(f"  已保存: {report_path}")

    print("\n" + "=" * 70)
    print("评估完成！")
    print("=" * 70)

    return y_true, y_pred, cm


def test_single_image(model, image_tensor, device, class_names=None):
    """
    测试单张图片

    Args:
        model: 模型
        image_tensor: 预处理后的图像张量 [1, 3, H, W]
        device: 设备
        class_names: 类别名称列表

    Returns:
        tuple: (预测类别索引, 预测类别名, 概率列表)
    """
    if class_names is None:
        class_names = config.class_names

    model.eval()
    image_tensor = image_tensor.to(device)

    with torch.no_grad():
        output = model(image_tensor)
        probs = torch.softmax(output, dim=1)
        _, pred = output.max(1)

    pred_idx = pred.item()
    pred_name = class_names[pred_idx]
    prob_list = probs[0].cpu().numpy().tolist()

    return pred_idx, pred_name, prob_list


if __name__ == "__main__":
    # 设置 Matplotlib 中文字体
    plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "Arial Unicode MS"]
    plt.rcParams["axes.unicode_minus"] = False

    # 运行评估
    evaluate_model()
