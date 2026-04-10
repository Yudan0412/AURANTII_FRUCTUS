import pandas as pd
import numpy as np
import os

def prepare_data():
    input_file = "data/柑橘代谢物总结.csv"
    output_file = "data/processed_matrix.csv"
    
    # 读入数据
    print(f"Reading data from {input_file}...")
    df = pd.read_csv(input_file)
    
    # 定义类别映射
    variety_mapping = {
        'HC': ['HX01', 'HX02', 'HX03'],
        'YC': ['SC01', 'SC08', 'SC12', 'SC13', 'SC20', 'SC24', 'SC25', 'SC32', 'SC36'],
        'CC': ['SC37', 'SC38', 'SC39', 'SC40', 'SC41', 'SC42', 'SC44', 'SC45', 'SC46'],
        'DD': ['SC47', 'SC48', 'SC49', 'SC50', 'SC51', 'SC52', 'SC53', 'SC54', 'SC55', 'SC56', 'SC57', 'SC58'],
        'HP': ['SC59', 'SC60', 'SC61', 'SC62', 'SC63', 'SC64', 'SC65', 'SC66', 'SC67'],
        'LC': ['SC69', 'SC72', 'SC73'],
        'SC': ['SC76', 'SC77', 'SC78', 'SC81', 'SC82', 'SC83', 'SC84', 'SC85', 'SC86'],
        'TC': ['SC88', 'SC89'],
        'ZL': ['SC90', 'SC91', 'SC92', 'SC93', 'SC94']
    }
    
    sample_to_variety = {}
    for variety, samples in variety_mapping.items():
        for sample in samples:
            sample_to_variety[sample] = variety
            
    # 从第二列(Formula)之后是样本列
    sample_columns = df.columns[2:]
    
    # 检查重名代谢物
    metabolites = df['Metabolite name'].values
    unique_metabolites = []
    seen = {}
    for m in metabolites:
        m_str = str(m)
        if m_str in seen:
            seen[m_str] += 1
            unique_metabolites.append(f"{m_str}_{seen[m_str]}")
        else:
            seen[m_str] = 0
            unique_metabolites.append(m_str)
            
    df['Metabolite name'] = unique_metabolites
            
    # 提取需要的矩阵部分并转置
    # 行：样本，列：代谢物
    data_df = df.set_index('Metabolite name')[sample_columns].T
    
    # 添加属性列
    data_df.index.name = 'SampleID'
    data_df = data_df.reset_index()
    
    # 映射品种
    data_df['Variety'] = data_df['SampleID'].apply(lambda x: sample_to_variety.get(x, 'Unknown'))
    
    # 把 Variety 列移到前排
    cols = ['SampleID', 'Variety'] + [c for c in data_df.columns if c not in ['SampleID', 'Variety']]
    data_df = data_df[cols]
    
    # 保存结果
    data_df.to_csv(output_file, index=False)
    print(f"Data prepared successfully. Output shape: {data_df.shape}")
    print(data_df['Variety'].value_counts())

if __name__ == '__main__':
    prepare_data()
