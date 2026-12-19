# data_loading.py
import os
import pandas as pd

def load_housing_data():
    """
    从指定路径加载Kaggle房价数据集
    返回:
        train_df (DataFrame): 训练数据
        test_df (DataFrame): 测试数据
    """
    print("="*80)
    print("HomeValuePro - 数据加载模块")
    print("="*80)

    base_path = os.path.dirname(os.path.abspath(__file__))
    train_path = os.path.join(base_path, "train.csv")
    test_path = os.path.join(base_path, "test.csv")

    print(f"从以下路径加载训练数据: {train_path}")
    train_df = pd.read_csv(train_path)

    print(f"从以下路径加载测试数据: {test_path}")
    test_df = pd.read_csv(test_path)

    print("\n数据集概述:")
    print(f"训练集大小: {train_df.shape[0]} 行, {train_df.shape[1]} 列")
    print(f"测试集大小: {test_df.shape[0]} 行, {test_df.shape[1]} 列")

    return train_df, test_df