# -*- coding: utf-8 -*-
"""
配置文件
包含所有超参数、路径设置等
"""

import torch
import os


class Config:
    # 设备配置
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 数据配置
    # 数据集目录结构:
    # data/
    #   train/
    #     class1/
    #     class2/
    #     ...
    #   test/
    #     class1/
    #     class2/
    #     ...
    data_root = "./data"
    train_dir = os.path.join(data_root, "train")
    test_dir = os.path.join(data_root, "test")

    # 图像配置
    image_size = 224
    mean = [0.485, 0.456, 0.406]  # ImageNet 均值
    std = [0.229, 0.224, 0.225]   # ImageNet 标准差

    # 类别名称（水稻害虫类别）
    class_names = [
        "稻飞虱",   # Rice planthopper
        "二化螟",   # Striped rice stem borer
        "三化螟",   # Yellow rice stem borer
        "稻纵卷叶螟",  # Rice leaf roller
        "稻苞虫",   # Rice skipper
        "稻象甲",   # Rice weevil
        "稻蓟马",   # Rice thrips
        "稻螟蛉"    # Rice green caterpillar
    ]
    num_classes = len(class_names)

    # 训练配置
    batch_size = 32
    num_epochs = 50
    learning_rate = 1e-4
    weight_decay = 1e-4
    momentum = 0.9

    # 学习率调度
    lr_step_size = 15
    lr_gamma = 0.1

    # 模型配置
    # 可选择: "resnet18", "resnet34", "resnet50"
    backbone = "resnet18"
    # 注意力模块选择: "CBAM", "SE", "None"
    attention_type = "CBAM"

    # 样本不平衡处理
    use_class_weights = True  # 是否使用类别权重
    use_weighted_sampler = True  # 是否使用加权采样

    # 数据增强配置
    augmentation = {
        "horizontal_flip": True,
        "vertical_flip": True,
        "rotation_range": 30,
        "color_jitter": True,
        "random_erasing": True
    }

    # 保存配置
    save_dir = "./outputs"
    model_save_path = os.path.join(save_dir, "best_model.pth")
    log_dir = os.path.join(save_dir, "logs")

    # 早停配置
    early_stopping_patience = 10
    early_stopping_min_delta = 0.001

    # 随机种子
    seed = 42


config = Config()
