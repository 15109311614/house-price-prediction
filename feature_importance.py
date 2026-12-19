# feature_importance.py
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
from sklearn.inspection import permutation_importance
import os


def analyze_feature_importance(trained_models, feature_names, X_val, y_val):
    """
    逐个模型分析特征重要性
    """
    print("\n开始特征重要性分析...")

    # 创建保存图表的目录
    output_dir = "feature_importance_plots"
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    for model_name, model in trained_models.items():
        print(f"\n分析 {model_name} 的特征重要性...")
        plt.figure(figsize=(12, 8))

        try:
            # 获取不同模型的重要性
            if hasattr(model, 'feature_importances_'):
                # 树模型：使用内置特征重要性
                importances = model.feature_importances_
                importance_type = "内置特征重要性"
            elif hasattr(model, 'coef_') and len(model.coef_.shape) == 1:
                # 线性模型：使用系数的绝对值
                importances = np.abs(model.coef_)
                importance_type = "系数绝对值"
            else:
                # 其他模型：使用排列重要性
                print(f"  正在计算 {model_name} 的排列重要性...")
                result = permutation_importance(
                    model, X_val, y_val, n_repeats=10, random_state=42, n_jobs=-1
                )
                importances = result.importances_mean
                importance_type = "排列重要性"

            # 创建重要性DataFrame
            importance_df = pd.DataFrame({
                '特征': feature_names,
                '重要性': importances
            }).sort_values(by='重要性', ascending=False).head(15)  # 显示前15个重要特征

            # 绘制水平条形图
            plt.barh(importance_df['特征'], importance_df['重要性'], color='dodgerblue')
            plt.title(f'{model_name} - Top 15 重要特征\n({importance_type})', fontsize=16)
            plt.xlabel('重要性得分', fontsize=12)
            plt.ylabel('特征', fontsize=12)
            plt.grid(True, linestyle='--', alpha=0.3, axis='x')
            plt.gca().invert_yaxis()
            plt.tight_layout()

            # 保存图表
            filename = os.path.join(output_dir, f'feature_importance_{model_name.replace(" ", "_")}.png')
            plt.savefig(filename, dpi=300, bbox_inches='tight')
            print(f"  已保存 {model_name} 的特征重要性图表到: {filename}")

            # 显示图表
            plt.show()

            # 打印最重要的特征
            print(f"\n{model_name} 最重要的特征:")
            print(importance_df.head(10).to_string(index=False))

        except Exception as e:
            print(f"分析 {model_name} 特征重要性时出错: {e}")
            plt.close()

    print("\n特征重要性分析完成!")