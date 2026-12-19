import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np
import os
import matplotlib.font_manager as fm


def setup_plotting():
    """设置兼容所有matplotlib版本的绘图样式"""
    try:
        sns.set_theme(style="whitegrid")
        print("已设置seaborn whitegrid主题")
    except Exception as e:
        print(f"设置seaborn主题失败: {e}. 使用matplotlib默认设置")

    # 获取系统所有可用字体
    system_fonts = set(f.name for f in fm.fontManager.ttflist)

    # 创建优先级字体列表（含备选方案）
    preferred_fonts = [
        'Microsoft YaHei',  # Windows
        'SimHei',  # Windows
        'STHeiti',  # macOS
        'WenQuanYi Micro Hei',  # Linux
        'Arial Unicode MS',
        'DejaVu Sans'
    ]

    # 选择第一个可用的字体
    selected_font = next((f for f in preferred_fonts if f in system_fonts), 'DejaVu Sans')

    # 设置字体
    plt.rcParams['font.family'] = selected_font
    plt.rcParams['axes.unicode_minus'] = False

    # 设置基础样式
    plt.rcParams['figure.figsize'] = (12, 8)
    plt.rcParams['grid.color'] = '#DDDDDD'
    plt.rcParams['grid.linestyle'] = '--'
    plt.rcParams['grid.alpha'] = 0.5

    print(f"中文显示设置完成，使用字体: {selected_font}")


def visualize_results(evaluation_results, test_predictions):
    """
    可视化模型评估结果和预测分布
    """
    results_df = pd.DataFrame(evaluation_results)

    # 创建评估结果图形
    fig, axs = plt.subplots(2, 2, figsize=(16, 12))
    fig.suptitle('房价预测模型性能比较', fontsize=16)

    results_df.plot(x='模型', y='R2', kind='bar', ax=axs[0, 0], legend=False, color='skyblue')
    axs[0, 0].set_title('模型准确度 (R²得分)')
    axs[0, 0].set_ylabel('R²')
    axs[0, 0].set_ylim(0, 1.0)

    results_df.plot(x='模型', y='RMSE', kind='bar', ax=axs[0, 1], legend=False, color='salmon')
    axs[0, 1].set_title('预测误差 (RMSE)')
    axs[0, 1].set_ylabel('根均方误差')

    results_df.plot(x='模型', y='交叉验证R2', kind='bar', ax=axs[1, 0], legend=False, color='lightgreen')
    axs[1, 0].set_title('模型稳定性 (交叉验证R²)')
    axs[1, 0].set_ylabel('交叉验证R²')
    axs[1, 0].set_ylim(0, 1.0)

    results_df.plot(x='模型', y='训练时间(秒)', kind='bar', ax=axs[1, 1], legend=False, color='gold')
    axs[1, 1].set_title('训练效率 (训练时间)')
    axs[1, 1].set_ylabel('训练时间 (秒)')

    plt.tight_layout()
    plt.subplots_adjust(top=0.92)
    plt.savefig('model_comparison.png', dpi=300, bbox_inches='tight')
    plt.show()

    # 预测分布图形
    plt.figure(figsize=(12, 8))
    for model_name in test_predictions.columns:
        plt.hist(test_predictions[model_name], bins=30, alpha=0.6, label=model_name)

    plt.title('测试集房价预测分布', fontsize=16)
    plt.xlabel('预测房价 ($)', fontsize=12)
    plt.ylabel('频率', fontsize=12)
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.savefig('prediction_distribution.png', dpi=300, bbox_inches='tight')
    plt.show()

    # 模型预测结果箱线图
    plt.figure(figsize=(10, 6))
    plt.boxplot([test_predictions[col] for col in test_predictions.columns],
                labels=test_predictions.columns)
    plt.title('模型预测结果分布', fontsize=16)
    plt.xlabel('模型', fontsize=12)
    plt.ylabel('预测房价 ($)', fontsize=12)
    plt.xticks(rotation=20)
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.savefig('model_predictions_boxplot.png', dpi=300, bbox_inches='tight')
    plt.show()


def exploratory_data_visualization(train_df):
    """
    执行探索性数据分析可视化 - 所有标题已改为中文
    """
    print("\n" + "=" * 80)
    print("HomeValuePro - 探索性数据分析")
    print("=" * 80)

    # 创建保存EDA图表的目录
    eda_dir = "eda_plots"
    if not os.path.exists(eda_dir):
        os.makedirs(eda_dir)

    # 1. 离散数据分布直方图
    plt.figure(figsize=(15, 10))
    discrete_features = train_df.select_dtypes(include=['int64']).columns
    # 排除Id和SalePrice（如果是离散的，但SalePrice是目标变量，我们单独处理）
    discrete_features = discrete_features.drop(['Id', 'SalePrice'], errors='ignore')
    # 只取前9个特征
    for i, feature in enumerate(discrete_features[:9], 1):
        plt.subplot(3, 3, i)
        sns.histplot(train_df[feature], kde=False, bins=30, color='skyblue')
        plt.title(f'{feature}分布', fontsize=10)
        plt.xlabel('')
    plt.tight_layout()
    plt.suptitle('离散特征分布直方图', fontsize=16, y=1.02)
    plt.savefig(f'{eda_dir}/discrete_features_hist.png', dpi=300, bbox_inches='tight')
    plt.show()

    # 2. 连续数据分布直方图
    plt.figure(figsize=(15, 10))
    continuous_features = train_df.select_dtypes(include=['float64']).columns
    # 只取前9个特征
    for i, feature in enumerate(continuous_features[:9], 1):
        plt.subplot(3, 3, i)
        sns.histplot(train_df[feature], kde=True, color='salmon')
        plt.title(f'{feature}分布', fontsize=10)
        plt.xlabel('')
    plt.tight_layout()
    plt.suptitle('连续特征分布直方图', fontsize=16, y=1.02)
    plt.savefig(f'{eda_dir}/continuous_features_hist.png', dpi=300, bbox_inches='tight')
    plt.show()

    # 3. 数值型特征与房价的线性关系
    plt.figure(figsize=(15, 10))
    numerical_features = train_df.select_dtypes(include=['int64', 'float64']).columns
    # 排除Id和SalePrice（目标变量）
    numerical_features = numerical_features.drop(['Id', 'SalePrice'], errors='ignore')
    # 只取前9个特征
    for i, feature in enumerate(numerical_features[:9], 1):
        plt.subplot(3, 3, i)
        sns.scatterplot(x=train_df[feature], y=train_df['SalePrice'], alpha=0.6, color='teal')
        plt.title(f'{feature}与房价关系', fontsize=10)
        plt.xlabel('')
    plt.tight_layout()
    plt.suptitle('数值特征与房价关系', fontsize=16, y=1.02)
    plt.savefig(f'{eda_dir}/numerical_vs_price.png', dpi=300, bbox_inches='tight')
    plt.show()

    # 4. 非数值型特征的分布直方图（类别特征）
    plt.figure(figsize=(15, 10))
    categorical_features = train_df.select_dtypes(include=['object']).columns
    # 只取前9个特征
    for i, feature in enumerate(categorical_features[:9], 1):
        plt.subplot(3, 3, i)
        # 每个特征只取出现频率最高的前10个类别
        value_counts = train_df[feature].value_counts().head(10)
        sns.barplot(x=value_counts.values, y=value_counts.index, palette='viridis')
        plt.title(f'{feature}分布', fontsize=10)
        plt.xlabel('数量')
    plt.tight_layout()
    plt.suptitle('类别特征分布', fontsize=16, y=1.02)
    plt.savefig(f'{eda_dir}/categorical_features.png', dpi=300, bbox_inches='tight')
    plt.show()

    # 5. 缺失值填充前后的分布对比（在data_preprocessing中处理）

    # 6. 时序特征分析
    if 'YrSold' in train_df.columns and 'MoSold' in train_df.columns:
        plt.figure(figsize=(16, 8))

        # 按年份分析房价
        plt.subplot(2, 1, 1)
        year_avg = train_df.groupby('YrSold')['SalePrice'].mean()
        sns.lineplot(x=year_avg.index, y=year_avg.values, marker='o', color='darkblue')
        plt.title('不同年份的平均房价')
        plt.xlabel('销售年份')
        plt.ylabel('平均房价 ($)')

        # 按月分析房价
        plt.subplot(2, 1, 2)
        month_avg = train_df.groupby('MoSold')['SalePrice'].mean()
        sns.barplot(x=month_avg.index, y=month_avg.values, palette='coolwarm')
        plt.title('不同月份的平均房价')
        plt.xlabel('销售月份')
        plt.ylabel('平均房价 ($)')

        plt.tight_layout()
        plt.savefig(f'{eda_dir}/time_series_analysis.png', dpi=300, bbox_inches='tight')
        plt.show()

    # 7. 数值型特征相关性热图
    plt.figure(figsize=(16, 14))
    corr = train_df.select_dtypes(include=['int64', 'float64']).corr()

    # 只显示与房价相关性高的特征（绝对值大于0.4）
    high_corr_features = corr.index[abs(corr['SalePrice']) > 0.4]
    high_corr = corr.loc[high_corr_features, high_corr_features]

    sns.heatmap(high_corr, annot=True, fmt=".2f", cmap='coolwarm',
                cbar=True, square=True, linewidths=.5)
    plt.title('数值特征相关性热图 (|corr| > 0.4)', fontsize=16)
    plt.savefig(f'{eda_dir}/numerical_correlation.png', dpi=300, bbox_inches='tight')
    plt.show()