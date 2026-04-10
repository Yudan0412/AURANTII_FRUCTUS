import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
import os

print("开始执行 07_integrate_markers.py...")

varieties = ['YC', 'CC', 'DD', 'HP', 'SC', 'ZL']
os.makedirs('results/final_markers', exist_ok=True)
os.makedirs('figures/final_markers', exist_ok=True)

all_markers = []
marker_counts = {}

df_scaled = pd.read_csv('data_processed/filtered_metabolite_matrix_scaled.csv')
X = df_scaled.drop(columns=['sample_id', 'variety'])
sample_varieties = df_scaled['variety']
sample_ids = df_scaled['sample_id']

for var in varieties:
    stats_df = pd.read_csv(f'results/one_vs_rest/{var}/{var}_stats_results.csv')
    imp_df = pd.read_csv(f'results/one_vs_rest/{var}/{var}_feature_importance.csv')
    shap_df = pd.read_csv(f'results/one_vs_rest/{var}/{var}_shap_values.csv')

    merged = stats_df.merge(imp_df, on='metabolite').merge(shap_df, on='metabolite')
    
    # Criteria:
    # 1. FDR < 0.05
    # 2. log2FC >= 1
    # 3. ml_importance_rank <= 30
    # 4. shap_mean_target ensures it's predictive
    cond = (merged['FDR'] < 0.05) & (merged['log2FC'] >= 1.0) & (merged['ml_importance_rank'] <= 30)
    
    final_markers = merged[cond].copy()
    final_markers['final_marker'] = True
    final_markers['variety'] = var
    
    final_markers.to_csv(f'results/final_markers/{var}_final_markers.csv', index=False)
    all_markers.append(final_markers)
    marker_counts[var] = len(final_markers)

final_all = pd.concat(all_markers, ignore_index=True)
final_all.to_csv('results/final_markers/all_varieties_final_markers_summary.csv', index=False)

unique_markers = final_all['metabolite'].unique()

print(f"所有品种的 Final Markers 总计: {len(unique_markers)}")

# 图28：6 个品种 marker 数量柱状图
plt.figure(figsize=(8, 6))
plt.bar(marker_counts.keys(), marker_counts.values(), color='mediumseagreen')
plt.title('图28: 每个品种的最终候选差异代谢物数量')
plt.xlabel('Variety')
plt.ylabel('Number of Markers')
for k, v in marker_counts.items():
    plt.text(k, v+0.5, str(v), ha='center')
plt.tight_layout()
plt.savefig('figures/图28_各品种marker数量柱状图.png', dpi=600)
plt.close()

# 图29：最终 marker 热图
if len(unique_markers) > 0:
    df_heatmap = X[unique_markers].T
    df_heatmap.columns = sample_ids + "_" + sample_varieties
    
    variety_colors = {
        'YC': '#E64B35', 'CC': '#4DBBD5', 'DD': '#00A087',
        'HP': '#3C5488', 'SC': '#F39B7F', 'ZL': '#8491B4'
    }
    row_colors = sample_varieties.map(variety_colors).values
    
    g = sns.clustermap(df_heatmap, method='ward', cmap='RdBu_r', 
                       col_colors=row_colors, xticklabels=False, yticklabels=True)
                       
    # 手动添加表示品种颜色的图例
    for label, color in variety_colors.items():
        g.ax_col_dendrogram.bar(0, 0, color=color, label=label, linewidth=0)
    g.ax_col_dendrogram.legend(loc="center", ncol=6, bbox_to_anchor=(0.5, 1.15), title="Variety")
    
    g.fig.suptitle('图29: 最终候选标志代谢物聚类热图', fontsize=14, y=1.05)
    g.savefig('figures/图29_最终marker热图.png', dpi=600, bbox_inches='tight')
    plt.close()

print("07_integrate_markers.py 执行完毕！\n" + "-"*40)
