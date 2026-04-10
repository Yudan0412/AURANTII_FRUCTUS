import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from catboost import CatBoostClassifier
from sklearn.model_selection import RepeatedStratifiedKFold, cross_validate, cross_val_predict
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score, confusion_matrix, roc_curve, auc
import matplotlib.pyplot as plt
import seaborn as sns
import os

os.makedirs('results/global_ml', exist_ok=True)
os.makedirs('figures', exist_ok=True)

print("开始执行 04_global_multiclass_ml.py (生成TIFF图B、C、D、E)...")

df_scaled = pd.read_csv('data_processed/filtered_metabolite_matrix_scaled.csv')
X = df_scaled.drop(columns=['sample_id', 'variety'])
y = df_scaled['variety']

# 模型初始化
models = {
    'LR': LogisticRegression(penalty='l1', solver='liblinear', random_state=42, max_iter=2000, multi_class='ovr'),
    'RF': RandomForestClassifier(n_estimators=100, random_state=42, class_weight='balanced'),
    'CatBoost': CatBoostClassifier(iterations=100, verbose=0, random_seed=42, auto_class_weights='Balanced')
}

cv = RepeatedStratifiedKFold(n_splits=3, n_repeats=20, random_state=42)

results = []
for name, model in models.items():
    print(f"  Training {name}...")
    scoring = ('accuracy', 'f1_macro', 'f1_weighted', 'precision_macro', 'recall_macro', 'roc_auc_ovo_weighted')
    
    cv_results = cross_validate(model, X, y, cv=cv, scoring=scoring, n_jobs=-1, error_score='raise')
    
    res_dict = {
        'Model': name,
        'Accuracy': np.mean(cv_results['test_accuracy']),
        'Acc_std': np.std(cv_results['test_accuracy']),
        'Macro_F1': np.mean(cv_results['test_f1_macro']),
        'Precision': np.mean(cv_results['test_precision_macro']),
        'Recall': np.mean(cv_results['test_recall_macro']),
        'ROC_AUC_OVO': np.mean(cv_results['test_roc_auc_ovo_weighted'])
    }
    results.append(res_dict)

res_df = pd.DataFrame(results)
res_df.to_csv('results/global_ml/global_model_performance.csv', index=False)

# -------- 图 B: Accuracy with error bars -----------
print("  Generating 图 B...")
colors = ['#A2DED0', '#E78C81', '#B2E2D1'] # Soft colors

plt.figure(figsize=(6, 4))
bars = plt.bar(res_df['Model'], res_df['Accuracy'], yerr=res_df['Acc_std'], 
               capsize=5, color=colors, alpha=0.9, width=0.5)
plt.ylabel('Accuracy', fontsize=14)
plt.title('B', loc='left', fontsize=18, fontweight='bold', x=-0.08)
plt.xticks(fontsize=12)
plt.yticks(fontsize=12)
plt.ylim(0, 1.0)
plt.tight_layout()
plt.savefig('figures/图B_模型Accuracy.tiff', format='tiff', dpi=600)
plt.close()

# -------- 图 C: ROC曲线 -----------
print("  Generating 图 C...")
best_model = models['CatBoost']
from sklearn.model_selection import StratifiedKFold
cv_roc = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
y_prob = cross_val_predict(best_model, X, y, cv=cv_roc, method='predict_proba', n_jobs=-1)

classes = np.unique(y)
y_bin = pd.get_dummies(y)[classes].values.astype(int)

plt.figure(figsize=(6, 5))
roc_aucs = []
for i, c in enumerate(classes):
    fpr, tpr, _ = roc_curve(y_bin[:, i], y_prob[:, i])
    roc_auc = auc(fpr, tpr)
    roc_aucs.append(roc_auc)
    plt.plot(fpr, tpr, label=f'{c} (AUC = {roc_auc:.2f})')

mean_auc = np.mean(roc_aucs)
plt.plot([], [], ' ', label=f'Mean AUC = {mean_auc:.2f}')
plt.plot([0, 1], [0, 1], 'k--')
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('False Positive Rate', fontsize=14)
plt.ylabel('True Positive Rate', fontsize=14)
plt.title('C', loc='left', fontsize=18, fontweight='bold', x=-0.08)
plt.legend(loc="lower right", fontsize=10)
plt.tight_layout()
plt.savefig('figures/图C_CatBoost_ROC曲线.tiff', format='tiff', dpi=600)
plt.close()

# -------- 图 D: 混淆矩阵 -----------
print("  Generating 图 D...")
y_pred_cv = cross_val_predict(best_model, X, y, cv=cv_roc, n_jobs=-1)
cm = confusion_matrix(y, y_pred_cv, labels=classes)

plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, cmap='Blues', fmt='.1f', xticklabels=classes, yticklabels=classes,
            cbar_kws={'shrink': 1.0}, annot_kws={'size': 12})
plt.xlabel('Predicted label', fontsize=14)
plt.ylabel('True label', fontsize=14)
plt.xticks(fontsize=11)
plt.yticks(fontsize=11)
plt.title('D', loc='left', fontsize=18, fontweight='bold', x=-0.08)
plt.tight_layout()
plt.savefig('figures/图D_CatBoost_混淆矩阵.tiff', format='tiff', dpi=600)
plt.close()

# -------- 图 E: 雷达图 -----------
print("  Generating 图 E...")
cb_stats = res_df[res_df['Model'] == 'CatBoost'].iloc[0]
metrics = ['Accuracy', 'Recall', 'Precision', 'F1 score', 'AUC']
values = [
    cb_stats['Accuracy'], 
    cb_stats['Recall'], 
    cb_stats['Precision'], 
    cb_stats['Macro_F1'], 
    cb_stats['ROC_AUC_OVO']
]

angles = np.linspace(0, 2 * np.pi, len(metrics), endpoint=False).tolist()
values.append(values[0])
angles.append(angles[0])

fig, ax = plt.subplots(figsize=(6, 6), subplot_kw=dict(polar=True))
ax.plot(angles, values, color='blue', linewidth=2)
ax.fill(angles, values, color='blue', alpha=0.1)

ax.set_theta_offset(np.pi / 2)
ax.set_theta_direction(-1)
ax.set_xticks(angles[:-1])
ax.set_xticklabels(metrics, fontsize=14)
ax.set_ylim(0, 1.0)
ax.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
ax.set_yticklabels(['0.2', '0.4', '0.6', '0.8', '1.0'], color="grey", size=10)

plt.title('E', loc='left', fontsize=18, fontweight='bold', x=-0.15, y=1.05)
plt.tight_layout()
plt.savefig('figures/图E_CatBoost_雷达图.tiff', format='tiff', dpi=600)
plt.close()

# 更新特征重要性
best_model.fit(X, y)
importances = best_model.get_feature_importance()
feat_imp_df = pd.DataFrame({'Metabolite': X.columns, 'Importance': importances}).sort_values(by='Importance', ascending=False)
feat_imp_df.to_csv('results/global_ml/catboost_feature_importance.csv', index=False)

print("04_global_multiclass_ml.py 执行完毕！图片均已保存为 TIFF 格式。\n" + "-"*40)