import pandas as pd
import numpy as np
import os
import matplotlib.pyplot as plt

# 设置各种目录
os.makedirs('data_processed', exist_ok=True)
os.makedirs('results/qc', exist_ok=True)
os.makedirs('figures', exist_ok=True)

# 配置文件名
raw_target = "data_raw/柑橘代谢物信噪比-整体大于80%（整理版）.csv"
raw_data = "data_raw/柑橘代谢物总结.csv"

# 品种及样本映射
varieties = {
    'YC': ['SC01', 'SC08', 'SC12', 'SC13', 'SC20', 'SC24', 'SC25', 'SC32', 'SC36'],
    'CC': ['SC37', 'SC38', 'SC39', 'SC40', 'SC41', 'SC42', 'SC44', 'SC45', 'SC46'],
    'DD': ['SC47', 'SC48', 'SC49', 'SC50', 'SC51', 'SC52', 'SC53', 'SC54', 'SC55', 'SC56', 'SC57', 'SC58'],
    'HP': ['SC59', 'SC60', 'SC61', 'SC62', 'SC63', 'SC64', 'SC65', 'SC66', 'SC67'],
    'SC': ['SC76', 'SC77', 'SC78', 'SC81', 'SC82', 'SC83', 'SC84', 'SC85', 'SC86'],
    'ZL': ['SC90', 'SC91', 'SC92', 'SC93', 'SC94']
}

print("开始执行 01_load_and_filter.py...")

# 1. 读取文件
if not os.path.exists(raw_target) or not os.path.exists(raw_data):
    raise FileNotFoundError("找不到输入文件，请确保 data_raw 目录下包含所需的两个 CSV 文件。")

df_target = pd.read_csv(raw_target)
df_data = pd.read_csv(raw_data)

# 2. 标准化名称
def normalize_name(name):
    if pd.isna(name): return name
    return ' '.join(str(name).strip().split())

df_target['normalized_name'] = df_target['Metabolite name'].apply(normalize_name)
df_data['normalized_name'] = df_data['Metabolite name'].apply(normalize_name)

# 3. 提取目标代谢物
target_names = df_target['normalized_name'].dropna().unique()
pd.DataFrame({'normalized_name': target_names}).to_csv('data_processed/target_metabolites_738.csv', index=False)

# 4. 在总结表中匹配
df_filtered = df_data[df_data['normalized_name'].isin(target_names)].copy()
matched_names = df_filtered['normalized_name'].unique()
unmatched_names = set(target_names) - set(matched_names)

print(f"整理版表格中的目标代谢物数: {len(target_names)}")
print(f"总结表中成功匹配到的代谢物数: {len(matched_names)}")
print(f"未匹配到的代谢物数: {len(unmatched_names)}")

pd.DataFrame({'unmatched_metabolite': list(unmatched_names)}).to_csv('results/qc/unmatched_metabolites.csv', index=False)

# 5. 保留特定样本列
valid_samples = []
for var, samples in varieties.items():
    valid_samples.extend(samples)

cols_to_keep = ['Metabolite name', 'normalized_name'] + [s for s in valid_samples if s in df_filtered.columns]
df_filtered = df_filtered[cols_to_keep]
df_filtered.to_csv('data_processed/filtered_metabolite_matrix_raw.csv', index=False)

# 6. 生成质控图1：样本分布柱状图
sample_counts = {var: len([s for s in samples if s in df_filtered.columns]) for var, samples in varieties.items()}

plt.figure(figsize=(8, 6))
plt.bar(sample_counts.keys(), sample_counts.values(), color='skyblue', edgecolor='black')
plt.title('Sample Count per Variety', fontsize=14)
plt.xlabel('Variety', fontsize=12)
plt.ylabel('Number of Samples', fontsize=12)
plt.grid(axis='y', linestyle='--', alpha=0.7)
plt.tight_layout()
plt.savefig('figures/图1_样本分布柱状图.png', dpi=600, bbox_inches='tight')
plt.close()

print("图1 样本分布柱状图 保存完成。")
print("01_load_and_filter.py 执行完毕！\n" + "-"*40)
