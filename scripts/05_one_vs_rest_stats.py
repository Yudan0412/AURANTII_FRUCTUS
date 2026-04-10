import pandas as pd
import numpy as np
from scipy import stats
import statsmodels.stats.multitest as smt
import matplotlib.pyplot as plt
import os

print("开始执行 05_one_vs_rest_stats.py...")

df_raw = pd.read_csv('data_processed/final_analysis_matrix_raw.csv')
df_log = pd.read_csv('data_processed/filtered_metabolite_matrix_log2.csv')

varieties = ['YC', 'CC', 'DD', 'HP', 'SC', 'ZL']
feat_cols = df_raw.columns[2:]

os.makedirs('results/one_vs_rest', exist_ok=True)
os.makedirs('figures/volcano', exist_ok=True)

fig_idx = 10
for var in varieties:
    os.makedirs(f'results/one_vs_rest/{var}', exist_ok=True)
    
    target_idx = df_raw['variety'] == var
    rest_idx = ~target_idx
    
    res = []
    
    for f in feat_cols:
        target_raw = df_raw.loc[target_idx, f]
        rest_raw = df_raw.loc[rest_idx, f]
        
        target_log = df_log.loc[target_idx, f]
        rest_log = df_log.loc[rest_idx, f]
        
        mean_t = target_raw.mean()
        mean_r = rest_raw.mean()
        
        fc = (mean_t + 1e-6) / (mean_r + 1e-6)
        log2fc = np.log2(fc)
        
        try:
            stat_val, p_val = stats.mannwhitneyu(target_log, rest_log, alternative='two-sided')
        except ValueError:
            p_val = 1.0
            
        res.append({
            'metabolite': f,
            'target_mean': mean_t,
            'rest_mean': mean_r,
            'FC': fc,
            'log2FC': log2fc,
            'p_value': p_val
        })
        
    res_df = pd.DataFrame(res)
    
    # FDR
    valid_p = res_df['p_value'].notna()
    _, fdr, _, _ = smt.multipletests(res_df.loc[valid_p, 'p_value'], method='fdr_bh')
    res_df.loc[valid_p, 'FDR'] = fdr
    res_df['FDR'] = res_df['FDR'].fillna(1.0)
    
    # Regulation
    def get_reg(row):
        if row['FDR'] < 0.05 and row['log2FC'] >= 1:
            return 'up in target'
        elif row['FDR'] < 0.05 and row['log2FC'] <= -1:
            return 'down in target'
        return 'no_change'
        
    res_df['regulation'] = res_df.apply(get_reg, axis=1)
    res_df.to_csv(f'results/one_vs_rest/{var}/{var}_stats_results.csv', index=False)
    
    # Plot
    plt.figure(figsize=(8, 6))
    
    up = res_df[res_df['regulation'] == 'up in target']
    down = res_df[res_df['regulation'] == 'down in target']
    nonsig = res_df[res_df['regulation'] == 'no_change']
    
    msg_up = f"Up: {len(up)}"
    msg_down = f"Down: {len(down)}"
    
    plt.scatter(nonsig['log2FC'], -np.log10(nonsig['FDR']), color='gray', alpha=0.5, label='No Change')
    plt.scatter(up['log2FC'], -np.log10(up['FDR']), color='red', alpha=0.8, label=msg_up)
    plt.scatter(down['log2FC'], -np.log10(down['FDR']), color='blue', alpha=0.8, label=msg_down)
    
    plt.axvline(1, color='k', linestyle='--', alpha=0.5)
    plt.axvline(-1, color='k', linestyle='--', alpha=0.5)
    plt.axhline(-np.log10(0.05), color='k', linestyle='--', alpha=0.5)
    
    plt.title(f'图{fig_idx}: Volcano Plot for {var} vs Rest')
    plt.xlabel('log2(Fold Change)')
    plt.ylabel('-log10(FDR)')
    plt.legend()
    plt.tight_layout()
    plt.savefig(f'figures/volcano/图{fig_idx}_{var}_volcano.png', dpi=600)
    plt.close()
    
    fig_idx += 1

print("05_one_vs_rest_stats.py 执行完毕！\n" + "-"*40)
