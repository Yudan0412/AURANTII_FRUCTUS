import pandas as pd
import numpy as np
import os
from sklearn.feature_selection import f_classif
from sklearn.feature_selection import VarianceThreshold

def exploratory_feature_selection():
    input_file = "data/processed_matrix.csv"
    output_dir = "results/tables"
    os.makedirs(output_dir, exist_ok=True)
    
    df = pd.read_csv(input_file)
    X = df.drop(columns=['SampleID', 'Variety'])
    y = df['Variety']
    
    # 填补零值与缺失值
    min_non_zero = X.replace(0, np.nan).min() / 2
    X = X.replace(0, np.nan).fillna(min_non_zero).fillna(1e-6)
    
    # log2
    X_log = np.log2(X)
    
    # 低方差过滤
    vt = VarianceThreshold(threshold=0.01)
    vt.fit(X_log)
    X_var = X_log.loc[:, vt.get_support()]
    
    # ANOVA单变量过滤
    F, p_values = f_classif(X_var, y)
    
    results = pd.DataFrame({
        'Metabolite': X_var.columns,
        'F_score': F,
        'p_value': p_values
    }).sort_values('F_score', ascending=False)
    
    # 分别保存 Top 50, 100, 200
    for n in [50, 100, 200]:
        top_n = results.head(n)
        top_n.to_csv(f"{output_dir}/top{n}_features_exploration.csv", index=False)
        print(f"Saved exploratory top {n} features.")

if __name__ == '__main__':
    exploratory_feature_selection()
