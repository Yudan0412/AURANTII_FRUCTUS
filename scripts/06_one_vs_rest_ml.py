import pandas as pd
import numpy as np
from catboost import CatBoostClassifier
from sklearn.model_selection import RepeatedStratifiedKFold, cross_validate
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score, average_precision_score
import shap
import matplotlib.pyplot as plt
import os

print("开始执行 06_one_vs_rest_ml.py...")

df_scaled = pd.read_csv('data_processed/filtered_metabolite_matrix_scaled.csv')
X = df_scaled.drop(columns=['sample_id', 'variety'])
y_all = df_scaled['variety']

varieties = ['YC', 'CC', 'DD', 'HP', 'SC', 'ZL']
cv = RepeatedStratifiedKFold(n_splits=3, n_repeats=20, random_state=42)

os.makedirs('results/one_vs_rest', exist_ok=True)
os.makedirs('figures/shap', exist_ok=True)
os.makedirs('figures/importance', exist_ok=True)

fig_idx_shap = 16
fig_idx_imp = 22

for var in varieties:
    print(f"  Training CatBoost for {var} vs Rest...")
    
    y_binary = (y_all == var).astype(int)
    
    model = CatBoostClassifier(iterations=100, verbose=0, random_seed=42, auto_class_weights='Balanced')
    
    scoring = ('roc_auc', 'average_precision', 'accuracy', 'f1', 'recall', 'precision')
    cv_res = cross_validate(model, X, y_binary, cv=cv, scoring=scoring, n_jobs=-1, error_score='raise')
    
    metrics = {
        'Variety': var,
        'ROC_AUC': np.mean(cv_res['test_roc_auc']),
        'PR_AUC': np.mean(cv_res['test_average_precision']),
        'Accuracy': np.mean(cv_res['test_accuracy']),
        'F1': np.mean(cv_res['test_f1']),
        'Recall': np.mean(cv_res['test_recall']),
        'Precision': np.mean(cv_res['test_precision'])
    }
    pd.DataFrame([metrics]).to_csv(f'results/one_vs_rest/{var}/{var}_ml_metrics.csv', index=False)
    
    # Train full model for SHAP & Feature Importance
    model.fit(X, y_binary)
    importances = model.get_feature_importance()
    
    feat_imp = pd.DataFrame({
        'metabolite': X.columns,
        'importance': importances
    }).sort_values(by='importance', ascending=False)
    
    feat_imp['ml_importance_rank'] = feat_imp['importance'].rank(ascending=False, method='min')
    feat_imp.to_csv(f'results/one_vs_rest/{var}/{var}_feature_importance.csv', index=False)
    
    # SHAP
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X)
    
    # positive means contributing toward class 1
    # Calculate mean SHAP specifically for the target variety to see its true contribution
    mean_shap_target = np.mean(shap_values[y_binary == 1], axis=0)
    
    shap_res = pd.DataFrame({
        'metabolite': X.columns,
        'shap_mean': mean_shap_target,
        'shap_abs_mean': np.mean(np.abs(shap_values), axis=0)
    }).sort_values(by='shap_abs_mean', ascending=False)
    
    shap_res.to_csv(f'results/one_vs_rest/{var}/{var}_shap_values.csv', index=False)
    
    # 图16-21 SHAP Summary
    plt.figure(figsize=(10, 8))
    shap.summary_plot(shap_values, X, plot_type="dot", show=False, max_display=20)
    plt.title(f'图{fig_idx_shap}: SHAP Summary Plot for {var}', fontsize=14)
    plt.savefig(f'figures/shap/图{fig_idx_shap}_{var}_shap.png', dpi=600, bbox_inches='tight')
    plt.close()
    
    # 图22-27 Feature Importance Plot
    top20 = feat_imp.head(20)
    plt.figure(figsize=(8, 6))
    plt.barh(top20['metabolite'][::-1], top20['importance'][::-1], color='steelblue')
    plt.title(f'图{fig_idx_imp}: Top 20 Feature Importance for {var}')
    plt.xlabel('Importance')
    plt.tight_layout()
    plt.savefig(f'figures/importance/图{fig_idx_imp}_{var}_importance.png', dpi=600)
    plt.close()
    
    fig_idx_shap += 1
    fig_idx_imp += 1

print("06_one_vs_rest_ml.py 执行完毕！\n" + "-"*40)
