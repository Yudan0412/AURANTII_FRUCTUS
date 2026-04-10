import pandas as pd
import numpy as np
import joblib
import sys
import os
import warnings

warnings.filterwarnings("ignore")

from sklearn.base import BaseEstimator, TransformerMixin

class ZeroImputerLog2Transformer(BaseEstimator, TransformerMixin):
    def __init__(self):
        self.min_non_zero_ = None
    
    def fit(self, X, y=None):
        df = pd.DataFrame(X)
        self.min_non_zero_ = df.replace(0, np.nan).min() / 2
        return self
        
    def transform(self, X):
        df = pd.DataFrame(X)
        df = df.replace(0, np.nan).fillna(self.min_non_zero_).fillna(1e-6)
        return np.log2(df.values)

def predict_one_sample(sample_id="SC12"):
    input_file = "data/processed_matrix.csv"
    models_dir = "results/models"
    
    df = pd.read_csv(input_file)
    row = df[df["SampleID"] == sample_id]
    
    if row.empty:
        print(f"Error: 在数据中没有找到样本编号为 '{sample_id}' 的数据。")
        return
        
    true_label = row["Variety"].iloc[0]
    
    # 核心：在这里把这1个样本的"所有代谢物的峰面积"剥离出来，作为完全纯净的 X_sample 矩阵！
    X_sample = row.drop(columns=["SampleID", "Variety"])
    
    print("\n" + "="*55)
    print(f"  输入样本: {sample_id} | 真实已知品种: {true_label}")
    print(f"  (系统已将该样本背后的 {X_sample.shape[1]} 个代谢物特征) ")
    print(f"  (纯净提取，并将这1374个特征分别输入3个模型) ")
    print("="*55)
    
    models_to_test = ['Random_Forest', 'Linear_SVM', 'Logistic_Regression']
    
    for m_name in models_to_test:
        model_path = f"{models_dir}/best_{m_name}.pkl"
        if not os.path.exists(model_path):
            print(f"尚未找到模型 {m_name}")
            continue
            
        model = joblib.load(model_path)
        
        # 喂纯代谢物数据测试预测！
        pred_label = model.predict(X_sample)[0]
        
        print(f"\n▶ 正在使用测试模型: {m_name}")
        print(f"   模型闭卷预测出的品种 : {pred_label}")
        if pred_label == true_label:
            print("   模型判断结论 : 【正确】 ✔")
        else:
            print("   模型判断结论 : 【错误】 ✘")
            
        # 如果模型有概率输出，打印前3名最高概率的看眼倾向
        if hasattr(model.named_steps.get('clf', model), "predict_proba"):
            try:
               proba = model.predict_proba(X_sample)[0]
               classes = model.classes_
               prob_dist = sorted(zip(classes, proba), key=lambda x: x[1], reverse=True)
               print("   [内部概率分布倾向]: ", end="")
               for cls, p in prob_dist[:3]: 
                   print(f"{cls}({p*100:.1f}%) ", end="")
               print("")
            except:
               pass

    print("\n" + "="*55 + "\n")

if __name__ == '__main__':
    target_sample = sys.argv[1] if len(sys.argv) > 1 else "SC12"
    predict_one_sample(target_sample)
