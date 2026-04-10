import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
import os

def run_eda():
    input_file = "data/processed_matrix.csv"
    output_dir = "results/figures"
    
    # 读入数据
    df = pd.read_csv(input_file)
    print(f"Loaded matrix: {df.shape}")
    
    # 提取特征
    X = df.drop(columns=['SampleID', 'Variety'])
    y = df['Variety']
    
    # 填补零值与缺失值
    print("Handling zero and missing values...")
    # 对每列(代谢物)，找到最小非零值
    # 此处假设数据是数值型峰面积
    min_non_zero = X.replace(0, np.nan).min() / 2
    
    X = X.replace(0, np.nan)
    X = X.fillna(min_non_zero)
    X = X.fillna(X.min() / 2) # 如果某些列全为零/nan
    X = X.fillna(1e-6) # 极少数处理失败的兜底
    
    # log2
    print("Log2 transforming...")
    X_log = np.log2(X)
    
    # Standardization
    print("Standardizing...")
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_log)
    
    # PCA
    print("Running PCA...")
    pca = PCA(n_components=2)
    X_pca = pca.fit_transform(X_scaled)
    var_exp = pca.explained_variance_ratio_
    
    pca_df = pd.DataFrame(X_pca, columns=['PC1', 'PC2'])
    pca_df['Variety'] = y
    
    plt.figure(figsize=(10, 8))
    sns.scatterplot(
        x='PC1', y='PC2', hue='Variety',
        data=pca_df, s=100, alpha=0.8, palette='tab10'
    )
    plt.title(f'PCA of Citrus Samples\nPC1 ({var_exp[0]:.2%}), PC2 ({var_exp[1]:.2%})')
    plt.legend(bbox_to_anchor=(1.05, 1), loc=2, borderaxespad=0.)
    plt.tight_layout()
    plt.savefig(f"{output_dir}/pca_plot.png", dpi=300)
    plt.close()
    
    # Heatmap (clustermap)
    print("Plotting clustermap...")
    # 为了展示好看，随机选100个变异度较高的基因
    var_series = pd.DataFrame(X_scaled).var()
    top_var_idx = var_series.nlargest(100).index
    X_top = pd.DataFrame(X_scaled).iloc[:, top_var_idx]
    
    lut = dict(zip(y.unique(), sns.color_palette('tab10', len(y.unique()))))
    row_colors = y.map(lut)
    row_colors.index = X_top.index
    
    cg = sns.clustermap(
        X_top, row_colors=row_colors, cmap="vlag", 
        figsize=(12, 10), center=0, xticklabels=False, yticklabels=df['SampleID']
    )
    plt.savefig(f"{output_dir}/clustermap_top100_var.png", dpi=300)
    plt.close()
    print("EDA finished.")

if __name__ == '__main__':
    run_eda()
