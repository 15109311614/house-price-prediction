# model_training.py
import time
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.svm import SVR
from xgboost import XGBRegressor
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error

def train_and_evaluate_models(X_train, X_test, y_train):
    """
    训练和评估四种房价预测模型
    返回:
        trained_models: 包含所有模型的字典
        evaluation_results: 包含评估结果的字典
        test_predictions: 测试集预测结果DataFrame
        X_val: 验证集特征（用于特征重要性分析）
        y_val: 验证集目标值（用于特征重要性分析）
    """
    print("\n" + "="*80)
    print("HomeValuePro - 模型训练与评估模块")
    print("="*80)

    # 拆分训练集和验证集
    X_train, X_val, y_train, y_val = train_test_split(
        X_train, y_train, test_size=0.2, random_state=42
    )

    models = {
        '线性回归': LinearRegression(),
        '随机森林': RandomForestRegressor(
            n_estimators=200, max_depth=15, min_samples_split=5,
            max_features='sqrt', n_jobs=-1, random_state=42
        ),
        'XGBoost': XGBRegressor(
            n_estimators=800, learning_rate=0.05, max_depth=3,
            subsample=0.8, colsample_bytree=0.8, random_state=42, n_jobs=-1
        ),
        '支持向量回归': SVR(C=1.5, epsilon=0.1, kernel='rbf')
    }

    trained_models = {}
    evaluation_results = {
        '模型': [], 'RMSE': [], 'MAE': [], 'R2': [],
        '交叉验证R2': [], '训练时间(秒)': []
    }
    test_predictions = pd.DataFrame()

    for name, model in models.items():
        print(f"\n训练模型: {name}")
        start_time = time.time()
        model.fit(X_train, y_train)
        training_time = time.time() - start_time

        trained_models[name] = model
        y_pred_val = model.predict(X_val)

        rmse = np.sqrt(mean_squared_error(y_val, y_pred_val))
        mae = mean_absolute_error(y_val, y_pred_val)
        r2 = r2_score(y_val, y_pred_val)
        cv_r2 = cross_val_score(model, X_train, y_train, cv=5, scoring='r2', n_jobs=-1).mean()

        evaluation_results['模型'].append(name)
        evaluation_results['RMSE'].append(rmse)
        evaluation_results['MAE'].append(mae)
        evaluation_results['R2'].append(r2)
        evaluation_results['交叉验证R2'].append(cv_r2)
        evaluation_results['训练时间(秒)'].append(training_time)

        if X_test is not None:
            y_pred_test = model.predict(X_test)
            test_predictions[name] = y_pred_test

        print("模型评估结果:")
        print(f"  RMSE: {rmse:.2f}")
        print(f"  MAE: {mae:.2f}")
        print(f"  R²: {r2:.4f}")
        print(f"  交叉验证R²: {cv_r2:.4f}")
        print(f"  训练时间: {training_time:.2f}秒")
        print("-" * 80)

    return trained_models, evaluation_results, test_predictions, X_val, y_val