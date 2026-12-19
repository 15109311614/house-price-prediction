import time
from utils import setup_plotting
from data_loading import load_housing_data
from data_preprocessing import preprocess_data
from model_training import train_and_evaluate_models
from visualization import visualize_results, exploratory_data_visualization
from feature_importance import analyze_feature_importance
from save_predictions import save_predictions


def main():
    print("=" * 80)
    print("HomeValuePro - 住宅房产价值预测系统 ")
    print("=" * 80)
    start_time = time.time()

    setup_plotting()

    print("\n1️.加载数据集...")
    train_df, test_df = load_housing_data()

    # 新增：探索性数据分析可视化（使用原始训练数据）
    print("\n1.5️.执行探索性数据分析...")
    exploratory_data_visualization(train_df.copy())  # 使用副本以防修改原始数据

    print("\n2️.预处理数据...")
    X_train, X_test, y_train, test_ids, _, feature_names = preprocess_data(train_df, test_df)

    print("\n3️.训练和评估模型...")
    # 接收所有5个返回值
    (trained_models,
     evaluation_results,
     test_predictions,
     X_val,
     y_val) = train_and_evaluate_models(X_train, X_test, y_train)

    print("\n4️.可视化评估结果...")
    visualize_results(evaluation_results, test_predictions)

    print("\n5️.分析特征重要性...")
    analyze_feature_importance(trained_models, feature_names, X_val, y_val)

    save_predictions(test_ids, test_predictions)

    total_time = time.time() - start_time
    mins, secs = divmod(total_time, 60)
    print("\n" + "=" * 80)
    print(f"房价预测分析完成! 总用时: {int(mins)}分{secs:.2f}秒")
    print("=" * 80)


if __name__ == "__main__":
    main()