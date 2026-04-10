import pandas as pd
import numpy as np
import joblib
import warnings
warnings.filterwarnings("ignore")

# 加载模型所需的环境依赖
from sklearn.base import BaseEstimator, TransformerMixin
class ZeroImputerLog2Transformer(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        df = pd.DataFrame(X)
        self.min_non_zero_ = df.replace(0, np.nan).min() / 2
        return self
    def transform(self, X):
        df = pd.DataFrame(X)
        df = df.replace(0, np.nan).fillna(self.min_non_zero_).fillna(1e-6)
        return np.log2(df.values)

def main():
    df = pd.read_csv("data/processed_matrix.csv")
    X = df.drop(columns=['SampleID', 'Variety'])
    features_all = X.columns
    
    # 读取最优的随机森林模型
    model = joblib.load("results/models/best_Random_Forest.pkl")
    
    # 模拟 Pipeline 获取被选中的特征
    selector = model.named_steps['anova']
    clf = model.named_steps['clf']
    
    support = selector.get_support()
    selected_features = features_all[support]
    
    # 提取特征重要性
    importances = clf.feature_importances_
    
    # 构建 DataFrame 并计算百分比占比
    imp_df = pd.DataFrame({'Metabolite': selected_features, 'Importance': importances})
    imp_df['Percentage'] = (imp_df['Importance'] / imp_df['Importance'].sum()) * 100
    
    # 提取 Top 50
    top_50 = imp_df.sort_values(by='Importance', ascending=False).head(50)
    top_50.to_csv("results/tables/top50_metabolites_RF_importance.csv", index=False)
    
    print("="*80)
    print(f"🥇 Random Forest 模型中对品种区分贡献最大的 Top 50 标志代谢物")
    print("="*80)
    print(f"{'排名':<4} | {'化合物名称 (Metabolite name)':<50} | {'重要性占比 (%)':<10}")
    print("-" * 80)
    for i, (_, row) in enumerate(top_50.iterrows(), 1):
        name = str(row['Metabolite'])[:48] # 截断超长名称以便对齐
        print(f"{i:<4} | {name:<50} | {row['Percentage']:>6.2f}%")
    print("="*80)
    print("注：完整列表已保存至 results/tables/top50_metabolites_RF_importance.csv")

if __name__ == '__main__':
    main()
