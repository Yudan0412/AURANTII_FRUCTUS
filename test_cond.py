import pandas as pd
df = pd.read_csv('results/one_vs_rest/YC/YC_stats_results.csv')
print("FDR<0.05:", len(df[df['FDR']<0.05]))
print("FC>=2:", len(df[df['log2FC']>=1.0]))
print("Both:", len(df[(df['FDR']<0.05) & (df['log2FC']>=1.0)]))
