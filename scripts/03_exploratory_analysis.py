import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.decomposition import PCA
import os

os.makedirs('results/exploratory', exist_ok=True)
os.makedirs('figures', exist_ok=True)

print("开始执行 03_exploratory_analysis.py...")

df_scaled = pd.read_csv('data_processed/filtered_metabolite_matrix_scaled.csv')
sample_ids = df_scaled['sample_id']
varieties = df_scaled['variety']
feat_cols = df_scaled.columns[2:]
X = df_scaled[feat_cols]

# 1. PCA
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X)

pca_df = pd.DataFrame(data=X_pca, columns=['PC1', 'PC2'])
pca_df['sample_id'] = sample_ids
pca_df['variety'] = varieties
pca_df.to_csv('results/exploratory/pca_results.csv', index=False)

explained_variance = pca.explained_variance_ratio_

variety_colors = {
    'YC': '#E64B35', 'CC': '#4DBBD5', 'DD': '#00A087',
    'HP': '#3C5488', 'SC': '#F39B7F', 'ZL': '#8491B4'
}

plt.figure(figsize=(10, 8))
for var, color in variety_colors.items():
    idx = pca_df['variety'] == var
    plt.scatter(pca_df.loc[idx, 'PC1'], pca_df.loc[idx, 'PC2'], c=color, label=var, s=80, alpha=0.8, edgecolors='k')

# Annotate sample ids
for i, row in pca_df.iterrows():
    plt.annotate(row['sample_id'], (row['PC1'], row['PC2']), xytext=(5,5), textcoords='offset points', fontsize=8, alpha=0.7)

plt.xlabel(f"PC1 ({explained_variance[0]*100:.1f}%)", fontsize=12)
plt.ylabel(f"PC2 ({explained_variance[1]*100:.1f}%)", fontsize=12)
plt.title("图5: 样本 PCA 散点图", fontsize=14)
plt.legend(title='Variety', bbox_to_anchor=(1.05, 1), loc='upper left')
plt.tight_layout()
plt.savefig('figures/图5_PCA散点图.png', dpi=600, bbox_inches='tight')
plt.close()

# 2. 层次聚类热图 (Top 50 高变代谢物)
# 计算每个代谢物的方差
variances = X.var()
top_50_features = variances.nlargest(50).index

# 数据框
df_heatmap = X[top_50_features]
df_heatmap.index = df_scaled['sample_id'] + "_" + df_scaled['variety']

# 取转置 (代谢物为行, 样本为列) 适合常见的表达谱热图
df_heatmap_t = df_heatmap.T 

# 品种颜色注释
lut = dict(zip(df_scaled['variety'].unique(), sns.color_palette("muted", n_colors=6)))
row_colors = df_scaled['variety'].map(variety_colors).values

g = sns.clustermap(df_heatmap_t, 
                   method='ward',
                   cmap='viridis',
                   figsize=(14, 10),
                   col_cluster=True,
                   row_cluster=True,
                   standard_scale=0, # 对于已经 standard scale 的数据可以选 0 按行缩放或不缩放
                   col_colors=row_colors,
                   xticklabels=True,
                   yticklabels=False)

# Add Legend manually
for label, color in variety_colors.items():
    g.ax_col_dendrogram.bar(0, 0, color=color, label=label, linewidth=0)
g.ax_col_dendrogram.legend(loc="center", ncol=6, bbox_to_anchor=(0.5, 1.2))

plt.title('图6: Top 50 高变代谢物的分层聚类热图', loc='center', pad=20, fontsize=14)
plt.savefig('figures/图6_高变代谢物热图.png', dpi=600, bbox_inches='tight')
plt.close()

print("03_exploratory_analysis.py 执行完毕！\n" + "-"*40)
