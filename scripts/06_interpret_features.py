import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import os
import shap

def interpret_features():
    input_file = "data/processed_matrix.csv"
    models_dir = "results/models"
    figures_dir = "results/figures"
    tables_dir = "results/tables"
    
    df = pd.read_csv(input_file)
    X = df.drop(columns=['SampleID', 'Variety'])
    y = df['Variety']
    features_all = X.columns
    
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
            df = df.replace(0, np.nan)
            df = df.fillna(self.min_non_zero_)
            df = df.fillna(1e-6)
            return np.log2(df.values)
    
    # 找寻全集中最优模型 
    perf_file = f"{tables_dir}/model_performance_nestedCV.csv"
    if not os.path.exists(perf_file): return
    df_perf = pd.read_csv(perf_file)
    best_model_name = df_perf.sort_values(by='Balanced_Accuracy', ascending=False).iloc[0]['Model']
    
    print(f"Interpreting best model: {best_model_name}")
    model = joblib.load(f"{models_dir}/best_{best_model_name}.pkl")
    
    # 模拟数据流通过 pipeline，获取被选择的特征索引
    imputer = model.named_steps['impute_log']
    scaler = model.named_steps['scaler']
    selector = model.named_steps['anova']
    clf = model.named_steps['clf']
    
    X_prep = imputer.transform(X)
    X_scaled = scaler.transform(X_prep)
    X_sel = selector.transform(X_scaled)
    
    support = selector.get_support()
    selected_features = features_all[support]

    # RF Importance 或者 Linear SVM weights
    importance_df = None
    
    if hasattr(clf, 'feature_importances_'):
        importances = clf.feature_importances_
        importance_df = pd.DataFrame({'Metabolite': selected_features, 'Importance': importances})
        
    elif hasattr(clf, 'coef_'):
        # 对于多分类SVM/Logistic，coef_是 (n_classes, n_features)
        # 用绝对值的均值或最大值代表重要性
        importances = np.mean(np.abs(clf.coef_), axis=0) 
        importance_df = pd.DataFrame({'Metabolite': selected_features, 'Importance': importances})
        
    if importance_df is not None:
        importance_df = importance_df.sort_values(by='Importance', ascending=False)
        top_20 = importance_df.head(20)
        top_20.to_csv(f"{tables_dir}/top_20_features_{best_model_name}.csv", index=False)
        
        # 绘制条形图
        plt.figure(figsize=(10, 8))
        sns.barplot(data=top_20, x='Importance', y='Metabolite', palette='viridis')
        plt.title(f'Top 20 Features Importance - {best_model_name}')
        plt.tight_layout()
        plt.savefig(f"{figures_dir}/feature_importance_top20.png", dpi=300)
        plt.close()
        
        # 绘制关键特征热图
        top_20_names = top_20['Metabolite'].values
        # 用原始X的数据做热图
        X_top_raw = X[top_20_names]
        X_top_log = np.log2(X_top_raw.replace(0, np.nan).fillna(X_top_raw.replace(0, np.nan).min()/2))
        X_top_scaled = pd.DataFrame(scaler.fit_transform(X_top_log), columns=top_20_names, index=df['SampleID'])
        
        lut = dict(zip(y.unique(), sns.color_palette('tab10', len(y.unique()))))
        row_colors = y.map(lut)
        row_colors.index = X_top_scaled.index
        
        sns.clustermap(X_top_scaled, row_colors=row_colors, cmap='vlag', center=0, figsize=(10,12))
        plt.savefig(f"{figures_dir}/heatmap_top20_features.png", dpi=300)
        plt.close()

if __name__ == '__main__':
    interpret_features()
