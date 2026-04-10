import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import os
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import confusion_matrix, classification_report
import warnings

def evaluate_models():
    input_file = "data/processed_matrix.csv"
    models_dir = "results/models"
    figures_dir = "results/figures"
    tables_dir = "results/tables"
    
    df = pd.read_csv(input_file)
    X = df.drop(columns=['SampleID', 'Variety'])
    y = df['Variety']
    
    perf_file = f"{tables_dir}/model_performance_nestedCV.csv"
    if not os.path.exists(perf_file):
        print("Performance file not found. Run 04 first.")
        return
        
    df_perf = pd.read_csv(perf_file)
    
    # 画柱状图比较
    df_melt = df_perf.melt(id_vars='Model', var_name='Metric', value_name='Score')
    plt.figure(figsize=(10,6))
    sns.barplot(data=df_melt, x='Model', y='Score', hue='Metric')
    plt.title('Nested CV Performance of Models')
    plt.ylim(0, 1.1)
    plt.tight_layout()
    plt.savefig(f"{figures_dir}/model_comparison.png", dpi=300)
    plt.close()
    
    # 找到最好的模型 (按 Balanced_Accuracy)
    best_model_name = df_perf.sort_values(by='Balanced_Accuracy', ascending=False).iloc[0]['Model']
    print(f"Best model determined as {best_model_name}")
    
    # 载入最好的模型，在全集上输出混淆矩阵 
    # (由于全集训练，可能存在过拟合反映，为了准确，应在 CV 中收集预测结果。
    # 这里为了简便和展示，我们在 cross_val_predict)
    from sklearn.model_selection import cross_val_predict
    best_model = joblib.load(f"{models_dir}/best_{best_model_name}.pkl")
    
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    y_pred = cross_val_predict(best_model, X, y, cv=cv)
    
    # 混淆矩阵
    cm = confusion_matrix(y, y_pred, labels=best_model.classes_)
    plt.figure(figsize=(8,6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=best_model.classes_, 
                yticklabels=best_model.classes_)
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.title(f'Confusion Matrix - {best_model_name} (5-Fold CV)')
    plt.tight_layout()
    plt.savefig(f"{figures_dir}/confusion_matrix_{best_model_name}.png", dpi=300)
    plt.close()

    # Classification Report
    cr = classification_report(y, y_pred, target_names=best_model.classes_, output_dict=True)
    df_cr = pd.DataFrame(cr).transpose()
    df_cr.to_csv(f"{tables_dir}/classification_report_{best_model_name}.csv")

if __name__ == '__main__':
    evaluate_models()
