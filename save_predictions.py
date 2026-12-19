# save_predictions.py
import os
import pandas as pd


def save_predictions(test_ids, test_predictions):
    """
    保存各模型的预测结果
    """
    print("\n保存预测结果...")

    output_dir = "predictions"
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    for model_name in test_predictions.columns:
        clean_name = model_name.replace(" ", "_").replace(".", "")
        submission = pd.DataFrame({
            'Id': test_ids,
            'SalePrice': test_predictions[model_name]
        })
        filename = os.path.join(output_dir, f'submission_{clean_name}.csv')
        submission.to_csv(filename, index=False)
        print(f"  已保存 {model_name} 的预测结果到: {filename}")

    # 保存所有模型的平均预测值
    avg_prediction = pd.DataFrame({
        'Id': test_ids,
        'SalePrice': test_predictions.mean(axis=1)
    })
    avg_filename = os.path.join(output_dir, 'submission_average.csv')
    avg_prediction.to_csv(avg_filename, index=False)
    print(f"  已保存所有模型平均预测值到: {avg_filename}")