import pandas as pd
import numpy as np
import os
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler

os.makedirs('data_processed', exist_ok=True)
os.makedirs('results/qc', exist_ok=True)
os.makedirs('figures', exist_ok=True)

print("开始执行 02_preprocess.py...")

df = pd.read_csv('data_processed/filtered_metabolite_matrix_raw.csv')

# Samples lists
varieties = {
    'YC': ['SC01', 'SC08', 'SC12', 'SC13', 'SC20', 'SC24', 'SC25', 'SC32', 'SC36'],
    'CC': ['SC37', 'SC38', 'SC39', 'SC40', 'SC41', 'SC42', 'SC44', 'SC45', 'SC46'],
    'DD': ['SC47', 'SC48', 'SC49', 'SC50', 'SC51', 'SC52', 'SC53', 'SC54', 'SC55', 'SC56', 'SC57', 'SC58'],
    'HP': ['SC59', 'SC60', 'SC61', 'SC62', 'SC63', 'SC64', 'SC65', 'SC66', 'SC67'],
    'SC': ['SC76', 'SC77', 'SC78', 'SC81', 'SC82', 'SC83', 'SC84', 'SC85', 'SC86'],
    'ZL': ['SC90', 'SC91', 'SC92', 'SC93', 'SC94']
}

sample_to_var = {}
for var, samples in varieties.items():
    for s in samples:
        sample_to_var[s] = var

sample_cols = [c for c in df.columns if c in sample_to_var]

# 1. 转换非数字为主数值
df[sample_cols] = df[sample_cols].apply(pd.to_numeric, errors='coerce')

# 2. 缺失比例检查 (>20% 删除)
missing_ratio = df[sample_cols].isnull().mean(axis=1)
df['missing_ratio'] = missing_ratio

df_to_keep = df[df['missing_ratio'] <= 0.2].copy()
df_to_drop = df[df['missing_ratio'] > 0.2].copy()
df_to_drop.to_csv('results/qc/dropped_metabolites_due_to_missing.csv', index=False)
print(f"因缺失值>20%被删除的代谢物数量: {len(df_to_drop)}")

# 行列转置
df_t = df_to_keep.set_index('normalized_name')[sample_cols].T

df_t.index.name = 'sample_id'
df_t = df_t.reset_index()
df_t['variety'] = df_t['sample_id'].map(sample_to_var)

# 列重排 (sample_id, variety, met1, met2...)
cols = ['sample_id', 'variety'] + [c for c in df_t.columns if c not in ['sample_id', 'variety']]
df_t = df_t[cols]

# 3. 填补缺失值 (最小值的一半)
feat_cols = df_t.columns[2:]

for col in feat_cols:
    # 找到代谢物的最小非0值
    valid_vals = df_t[col][df_t[col] > 0].dropna()
    min_non_zero = valid_vals.min() if len(valid_vals) > 0 else 0.001
    fill_value = min_non_zero / 2.0
    
    # 填补 NaN
    df_t[col] = df_t[col].fillna(fill_value)
    
    # 将 0 也视为未检出并替换
    df_t[col] = df_t[col].replace(0, fill_value)

# 留存数值化原始矩阵
df_t.to_csv('data_processed/final_analysis_matrix_raw.csv', index=False)

# 4. 图2：原始峰面积分布
all_values_raw = df_t[feat_cols].values.flatten()
plt.figure(figsize=(8, 6))
plt.hist(all_values_raw, bins=100, color='coral', log=True)
plt.title('原始数据分布 (log scale Y)')
plt.savefig('figures/图2_原始峰面积分布图.png', dpi=600, bbox_inches='tight')
plt.close()

# 5. Log2 转换
df_log = df_t.copy()
df_log[feat_cols] = np.log2(df_t[feat_cols] + 1)
df_log.to_csv('data_processed/filtered_metabolite_matrix_log2.csv', index=False)

# 图3：log2 转换后分布
all_values_log2 = df_log[feat_cols].values.flatten()
plt.figure(figsize=(8, 6))
plt.hist(all_values_log2, bins=100, color='lightgreen')
plt.title('Log2 处理后数据分布')
plt.savefig('figures/图3_log2后数据分布图.png', dpi=600, bbox_inches='tight')
plt.close()

# 6. Z-score 标准化
scaler = StandardScaler()
df_scaled = df_log.copy()
df_scaled[feat_cols] = scaler.fit_transform(df_log[feat_cols])
df_scaled.to_csv('data_processed/filtered_metabolite_matrix_scaled.csv', index=False)

# 图4：标准化后分布
all_values_scaled = df_scaled[feat_cols].values.flatten()
plt.figure(figsize=(8, 6))
plt.hist(all_values_scaled, bins=100, color='plum')
plt.title('Standard Scaled (Z-score) 数据分布')
plt.savefig('figures/图4_标准化后数据分布图.png', dpi=600, bbox_inches='tight')
plt.close()

# 保存 Metadata
df_t[['sample_id', 'variety']].to_csv('data_processed/sample_metadata.csv', index=False)

print("02_preprocess.py 执行完毕！\n" + "-"*40)