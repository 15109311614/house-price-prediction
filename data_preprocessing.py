import pandas as pd
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
import os
import matplotlib.pyplot as plt
import seaborn as sns


def preprocess_data(train_df, test_df):
    """
    数据预处理
    返回:
        X_train, X_test, y_train: 预处理后的训练和测试数据
        test_ids: 测试集的Id
        preprocessor: 数据预处理器
        feature_names: 所有特征名称
    """
    print("\n" + "=" * 80)
    print("HomeValuePro - 数据预处理模块")
    print("=" * 80)

    test_ids = test_df['Id']

    train_df['is_train'] = 1
    test_df['is_train'] = 0
    combined = pd.concat([train_df, test_df], axis=0)
    combined.drop('Id', axis=1, inplace=True)

    print("\n特征工程...")
    combined['TotalSF'] = combined['TotalBsmtSF'] + combined['1stFlrSF'] + combined['2ndFlrSF']
    combined['TotalBath'] = combined['FullBath'] + combined['HalfBath'] * 0.5
    combined['Age'] = combined['YrSold'] - combined['YearBuilt']
    combined['RemodelAge'] = combined['YrSold'] - combined['YearRemodAdd']
    combined['HasPool'] = combined['PoolArea'].apply(lambda x: 1 if x > 0 else 0)
    combined['HasFireplace'] = combined['Fireplaces'].apply(lambda x: 1 if x > 0 else 0)
    combined['Has2ndFloor'] = combined['2ndFlrSF'].apply(lambda x: 1 if x > 0 else 0)
    combined['HasBsmt'] = combined['TotalBsmtSF'].apply(lambda x: 1 if x > 0 else 0)

    # 创建目录保存预处理图表
    prep_dir = "preprocessing_plots"
    if not os.path.exists(prep_dir):
        os.makedirs(prep_dir)

    # 选择几个有缺失值的数值型特征，用于展示填充前后的分布
    num_features_with_na = [col for col in combined.columns if
                            combined[col].isnull().any() and combined[col].dtype in ['int64', 'float64']]
    if num_features_with_na:
        # 选择前三个特征（如果存在）
        features_to_plot = num_features_with_na[:3] if len(num_features_with_na) >= 3 else num_features_with_na

        # 绘制填充前的分布
        plt.figure(figsize=(15, 5))
        for i, feature in enumerate(features_to_plot, 1):
            plt.subplot(1, len(features_to_plot), i)
            sns.histplot(combined[feature], kde=True, color='skyblue', alpha=0.7)
            plt.title(f'{feature}分布 (填充前)', fontsize=12)
            plt.xlabel('值')
        plt.tight_layout()
        plt.suptitle('缺失值填充前特征分布', fontsize=16, y=1.05)
        plt.savefig(f'{prep_dir}/before_imputation.png', dpi=300, bbox_inches='tight')
        plt.close()

    print("\n处理缺失值...")
    categorical_cols = combined.select_dtypes(include=['object']).columns
    numerical_cols = combined.select_dtypes(include=['int64', 'float64']).columns
    numerical_cols = [col for col in numerical_cols if col not in ['is_train', 'SalePrice']]  # 排除标签和标记列

    # 使用assign替代inplace
    combined = combined.assign(**{
        col: combined[col].fillna('None')
        for col in categorical_cols
    })

    combined = combined.assign(**{
        col: combined[col].fillna(combined[col].median())
        for col in numerical_cols
    })

    # 绘制填充后的分布
    if num_features_with_na:
        plt.figure(figsize=(15, 5))
        for i, feature in enumerate(features_to_plot, 1):
            plt.subplot(1, len(features_to_plot), i)
            sns.histplot(combined[feature], kde=True, color='salmon', alpha=0.7)
            plt.title(f'{feature}分布 (填充后)', fontsize=12)
            plt.xlabel('值')
        plt.tight_layout()
        plt.suptitle('缺失值填充后特征分布', fontsize=16, y=1.05)
        plt.savefig(f'{prep_dir}/after_imputation.png', dpi=300, bbox_inches='tight')
        plt.close()

    train_df = combined[combined['is_train'] == 1].copy()
    test_df = combined[combined['is_train'] == 0].copy()

    train_df.drop('is_train', axis=1, inplace=True)
    test_df.drop('is_train', axis=1, inplace=True)

    y_train = train_df['SalePrice']
    X_train = train_df.drop('SalePrice', axis=1)
    X_test = test_df.drop('SalePrice', axis=1, errors='ignore')

    print("\n处理异常值...")
    outlier_indices = y_train[y_train > 500000].index
    if len(outlier_indices) > 0:
        print(f"删除 {len(outlier_indices)} 个高价值异常值")
        X_train.drop(outlier_indices, inplace=True)
        y_train.drop(outlier_indices, inplace=True)

    large_area_idx = X_train[X_train['GrLivArea'] > 4000].index
    if len(large_area_idx) > 0:
        print(f"删除 {len(large_area_idx)} 个大面积异常值")
        X_train.drop(large_area_idx, inplace=True)
        y_train.drop(large_area_idx, inplace=True)

    numerical_features = X_train.select_dtypes(include=['int64', 'float64']).columns.tolist()
    categorical_features = X_train.select_dtypes(include=['object']).columns.tolist()

    numerical_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])

    categorical_transformer = Pipeline(steps=[
        ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numerical_transformer, numerical_features),
            ('cat', categorical_transformer, categorical_features)
        ]
    )

    print("\n应用数据转换器...")
    X_train_processed = preprocessor.fit_transform(X_train)
    X_test_processed = preprocessor.transform(X_test)

    feature_names = numerical_features.copy()
    onehot = preprocessor.named_transformers_['cat'].named_steps['onehot']
    if hasattr(onehot, 'get_feature_names_out'):
        cat_feature_names = onehot.get_feature_names_out(categorical_features)
        feature_names.extend(cat_feature_names)
    else:
        cat_feature_names = []
        for idx, col in enumerate(categorical_features):
            n_categories = len(onehot.categories_[idx])
            for i in range(n_categories):
                cat_feature_names.append(f"{col}_{i}")
        feature_names.extend(cat_feature_names)

    print(f"预处理完成: 训练集形状 {X_train_processed.shape} | 测试集形状 {X_test_processed.shape}")
    print(f"总特征数: {len(feature_names)}")

    return X_train_processed, X_test_processed, y_train, test_ids, preprocessor, feature_names