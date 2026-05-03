# -*- coding: utf-8 -*-
"""
主入口文件
提供命令行接口，支持训练和测试两种模式
"""

import argparse
import os
import matplotlib.pyplot as plt

# 设置中文字体
plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "Arial Unicode MS"]
plt.rcParams["axes.unicode_minus"] = False


def parse_args():
    """
    解析命令行参数

    Returns:
        argparse.Namespace: 解析后的参数
    """
    parser = argparse.ArgumentParser(
        description="水稻害虫识别系统 - 使用注意力机制的 CNN 分类器",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
使用示例:
  # 训练模型
  python main.py --mode train

  # 训练时指定参数
  python main.py --mode train --epochs 100 --batch_size 16 --lr 0.001

  # 使用 SE 注意力模块训练
  python main.py --mode train --attention SE

  # 测试/评估模型
  python main.py --mode test

  # 测试指定模型
  python main.py --mode test --model_path ./outputs/best_model.pth
        """
    )

    # 模式选择
    parser.add_argument(
        "--mode",
        type=str,
        default="train",
        choices=["train", "test"],
        help="运行模式: train (训练) 或 test (测试)"
    )

    # 数据配置
    parser.add_argument(
        "--data_root",
        type=str,
        default=None,
        help="数据集根目录"
    )
    parser.add_argument(
        "--image_size",
        type=int,
        default=None,
        help="输入图像大小"
    )

    # 模型配置
    parser.add_argument(
        "--backbone",
        type=str,
        default=None,
        choices=["resnet18", "resnet34", "resnet50"],
        help="骨干网络选择"
    )
    parser.add_argument(
        "--attention",
        type=str,
        default=None,
        choices=["CBAM", "SE", "None"],
        help="注意力模块类型"
    )

    # 训练配置
    parser.add_argument(
        "--epochs",
        type=int,
        default=None,
        help="训练轮数"
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=None,
        help="批次大小"
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=None,
        help="学习率"
    )
    parser.add_argument(
        "--weight_decay",
        type=float,
        default=None,
        help="权重衰减"
    )

    # 样本不平衡处理
    parser.add_argument(
        "--no_class_weights",
        action="store_true",
        help="不使用类别权重"
    )
    parser.add_argument(
        "--no_weighted_sampler",
        action="store_true",
        help="不使用加权采样"
    )

    # 测试配置
    parser.add_argument(
        "--model_path",
        type=str,
        default=None,
        help="测试时使用的模型路径"
    )

    return parser.parse_args()


def update_config(args):
    """
    根据命令行参数更新配置

    Args:
        args: 命令行参数
    """
    from config import config

    if args.data_root is not None:
        config.data_root = args.data_root
        config.train_dir = os.path.join(args.data_root, "train")
        config.test_dir = os.path.join(args.data_root, "test")

    if args.image_size is not None:
        config.image_size = args.image_size

    if args.backbone is not None:
        config.backbone = args.backbone

    if args.attention is not None:
        config.attention_type = args.attention

    if args.epochs is not None:
        config.num_epochs = args.epochs

    if args.batch_size is not None:
        config.batch_size = args.batch_size

    if args.lr is not None:
        config.learning_rate = args.lr

    if args.weight_decay is not None:
        config.weight_decay = args.weight_decay

    if args.no_class_weights:
        config.use_class_weights = False

    if args.no_weighted_sampler:
        config.use_weighted_sampler = False


def main():
    """
    主函数
    """
    # 解析命令行参数
    args = parse_args()

    # 更新配置
    update_config(args)

    # 导入配置
    from config import config

    print("=" * 70)
    print("水稻害虫识别系统")
    print("=" * 70)
    print(f"运行模式: {args.mode}")
    print(f"设备: {config.device}")
    print(f"骨干网络: {config.backbone}")
    print(f"注意力模块: {config.attention_type}")
    print("=" * 70)

    if args.mode == "train":
        # 训练模式
        print("\n【训练模式】")
        print(f"数据集目录: {config.data_root}")
        print(f"训练轮数: {config.num_epochs}")
        print(f"批次大小: {config.batch_size}")
        print(f"学习率: {config.learning_rate}")
        print(f"类别权重: {'启用' if config.use_class_weights else '禁用'}")
        print(f"加权采样: {'启用' if config.use_weighted_sampler else '禁用'}")
        print()

        # 检查数据结构
        from data_loader import check_data_structure
        if not check_data_structure():
            print("\n错误: 数据集目录结构不正确，请检查后重试。")
            return

        # 开始训练
        from train import train
        train()

    elif args.mode == "test":
        # 测试模式
        print("\n【测试模式】")

        model_path = args.model_path or config.model_save_path
        if not os.path.exists(model_path):
            print(f"错误: 模型文件不存在: {model_path}")
            print("请先训练模型或指定正确的模型路径。")
            return

        print(f"模型路径: {model_path}")
        print()

        # 检查数据结构
        from data_loader import check_data_structure
        if not check_data_structure():
            print("\n警告: 数据集目录结构可能不正确。")

        # 开始评估
        from test import evaluate_model
        evaluate_model(model_path=model_path)


if __name__ == "__main__":
    main()
