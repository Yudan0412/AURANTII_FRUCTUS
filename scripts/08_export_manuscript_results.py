import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import os

print("开始执行 08_export_manuscript_results.py...")

varieties = ['YC', 'CC', 'DD', 'HP', 'SC', 'ZL']
df_raw = pd.read_csv('data_processed/final_analysis_matrix_raw.csv')

os.makedirs('results/manuscript_tables', exist_ok=True)
os.makedirs('figures/boxplots', exist_ok=True)

final_all = pd.read_csv('results/final_markers/all_varieties_final_markers_summary.csv')

variety_colors = {
    'YC': '#E64B35', 'CC': '#4DBBD5', 'DD': '#00A087',
    'HP': '#3C5488', 'SC': '#F39B7F', 'ZL': '#8491B4'
}

# 图 30... 系列，每个 marker 的箱线图
for var in varieties:
    var_markers = final_all[final_all['variety'] == var]
    
    # 按照综合分数（例如 log2FC, FDR）降序取 top 5
    top5 = var_markers.sort_values(by='log2FC', ascending=False).head(5)
    
    for i, row in enumerate(top5.itertuples()):
        met = row.metabolite
        
        plt.figure(figsize=(6, 5))
        sns.boxplot(x='variety', y=met, data=df_raw, palette=variety_colors, width=0.6, fliersize=2)
        sns.stripplot(x='variety', y=met, data=df_raw, color='black', alpha=0.5, size=4)
        
        plt.title(f'Candidate Marker for {var}: \n{met}', fontsize=10)
        plt.ylabel('Raw Peak Area')
        plt.xlabel('Variety')
        plt.yscale('log') # 使用 log 轴便于可视化大跨度数据
        plt.tight_layout()
        plt.savefig(f'figures/boxplots/{var}_marker_{i+1}_boxplot.png', dpi=600)
        plt.close()

# 导出表1 样本信息表
sample_count = []
# 读取 metadata 
metadata = pd.read_csv('data_processed/sample_metadata.csv')
for var in varieties:
    pts = metadata[metadata['variety'] == var]['sample_id'].values
    sample_count.append({
        'Variety': var,
        'Samples': ", ".join(pts),
        'Count': len(pts)
    })
pd.DataFrame(sample_count).to_csv('results/manuscript_tables/Table1_Sample_Information.csv', index=False)

# 写入 markdowns
with open('report/analysis_summary.md', 'w') as f:
    f.write("# 柑橘代谢组学分析汇总报告\n\n")
    f.write("此分析针对 6 个柑橘品种进行了差异代谢物筛选：采用一对其余 (one-vs-rest) 策略进行差异分析 (FDR<0.05, log2FC>=1)。\n")
    f.write("引入 CatBoost 机器学习和 SHAP 值评估贡献，得到了高置信度且有生物学分类意义的候选标志代谢物。\n\n")
    
    f.write("每个品种最终筛出的 Marker 数量:\n")
    counts = final_all['variety'].value_counts()
    for v, c in counts.items():
        f.write(f"- {v}: {c}\n")

with open('report/methods_for_manuscript.md', 'w') as f:
    f.write("# 论文材料与方法段落 (中文模板)\n\n")
    f.write("## 统计分析与差异代谢物筛选\n")
    f.write("为了识别不同柑橘品种间的关键差异特征，研究首先使用 log2(x+1) 对原峰面积数据进行中心化和缩放以降低极值效应，然后进行 Z-score 标准化。采用基于 Repeated Stratified K-fold 交叉验证的最佳机器学习算法（如 CatBoost）。为全面筛选各品种特异性标志物，采用一对其余（One-vs-Rest）的策略，同时评估变量在单变量统计与机器学习分类中的有效性。仅保留满足 Benjamini-Hochberg FDR < 0.05，Fold Change 提升超过两倍 (log2FC ≥ 1)，并在基于梯度提升树的随机森林/CatBoost 模型重要性评估中位于前30，且依据 SHAP 理论对当前品种正向分类起核心贡献的代谢物，界定为该品种相关的特征候选标志代谢物。\n")

print("08_export_manuscript_results.py 执行完毕！项目全流程成功。\n" + "="*40)
