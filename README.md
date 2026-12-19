# HomeValuePro 住宅房价预测

机器学习课程实践，针对住宅属性表格数据，实现数据检查、清洗、特征工程、模型训练、评估、可视化和结果导出。

- Pandas 数据加载、缺失值处理、异常样本筛查与衍生特征。
- scikit-learn 数值标准化、类别独热编码和特征转换。
- 线性回归、随机森林、XGBoost、支持向量回归四类模型对比。
- RMSE、MAE、R²、交叉验证、特征重要性，输出分析图及预测 CSV。

## 使用

从 Kaggle 的 House Prices: Advanced Regression Techniques 竞赛页面取得数据，将 `train.csv` 和 `test.csv` 放在仓库根目录。

```bash
pip install -r requirements.txt
python main.py
```

输出探索性分析图、预处理前后图表、模型对比、特征重要性和预测文件。仓库保留课程实现，数据由使用者从原始渠道获取。原实验在合并数据后填充缺失值，并在训练验证拆分前拟合转换器，因此模型指标仅用于课程探索；严谨评估需要将预处理放到训练折内部。
