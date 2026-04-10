import pandas as pd
import numpy as np
import os
import joblib
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.model_selection import StratifiedKFold, GridSearchCV
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
import warnings
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")

# 自定义填充零值的转换器 (为了不数据泄露)
from sklearn.base import BaseEstimator, TransformerMixin

class ZeroImputerLog2Transformer(BaseEstimator, TransformerMixin):
    def __init__(self):
        self.min_non_zero_ = None
    
    def fit(self, X, y=None):
        df = pd.DataFrame(X)
        self.min_non_zero_ = df.replace(0, np.nan).min() / 2
        return self
        
    def transform(self, X):
        df = pd.DataFrame(X)
        df = df.replace(0, np.nan)
        df = df.fillna(self.min_non_zero_)
        df = df.fillna(1e-6)
        return np.log2(df.values)


def train_models():
    input_file = "data/processed_matrix.csv"
    models_dir = "results/models"
    tables_dir = "results/tables"
    os.makedirs(models_dir, exist_ok=True)
    
    df = pd.read_csv(input_file)
    X = df.drop(columns=['SampleID', 'Variety'])
    y = df['Variety']
    
    # 构建pipeline - SVM Linear
    pipe_svm_lin = Pipeline([
        ('impute_log', ZeroImputerLog2Transformer()),
        ('scaler', StandardScaler()),
        ('anova', SelectKBest(f_classif)),
        ('clf', SVC(kernel='linear', class_weight='balanced'))
    ])
    
    pipe_rf = Pipeline([
        ('impute_log', ZeroImputerLog2Transformer()),
        ('scaler', StandardScaler()),
        ('anova', SelectKBest(f_classif)),
        ('clf', RandomForestClassifier(class_weight='balanced', random_state=42))
    ])
    
    pipe_lr = Pipeline([
        ('impute_log', ZeroImputerLog2Transformer()),
        ('scaler', StandardScaler()),
        ('anova', SelectKBest(f_classif)),
        ('clf', LogisticRegression(class_weight='balanced', max_iter=1000, solver='saga', penalty='l1'))
    ])
    
    # Params for nested CV
    param_grid_svm_lin = {
        'anova__k': [50, 100],
        'clf__C': [0.1, 1, 10]
    }
    
    param_grid_rf = {
        'anova__k': [50, 100],
        'clf__n_estimators': [100, 200]
    }
    
    param_grid_lr = {
        'anova__k': [50, 100],
        'clf__C': [0.1, 1, 10]
    }
    
    models = {
        'Linear_SVM': (pipe_svm_lin, param_grid_svm_lin),
        'Random_Forest': (pipe_rf, param_grid_rf),
        'Logistic_Regression': (pipe_lr, param_grid_lr)
    }
    
    outer_cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    
    final_results = []
    
    for name, (pipe, param_grid) in models.items():
        print(f"Training and Evaluating {name}...")
        
        accs, b_accs, macro_f1s, weight_f1s = [], [], [], []
        
        # 为了保留全数据模型
        inner_cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
        grid = GridSearchCV(pipe, param_grid, cv=inner_cv, scoring='balanced_accuracy', n_jobs=-1)
        
        # Nested CV loops manually to collect metrics properly on outer folds
        for train_idx, test_idx in outer_cv.split(X, y):
            X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
            y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
            
            grid.fit(X_train, y_train)
            best_model = grid.best_estimator_
            y_pred = best_model.predict(X_test)
            
            accs.append(accuracy_score(y_test, y_pred))
            b_accs.append(balanced_accuracy_score(y_test, y_pred))
            macro_f1s.append(f1_score(y_test, y_pred, average='macro'))
            weight_f1s.append(f1_score(y_test, y_pred, average='weighted'))
            
        res = {
            'Model': name,
            'Accuracy': np.mean(accs),
            'Balanced_Accuracy': np.mean(b_accs),
            'Macro-F1': np.mean(macro_f1s),
            'Weighted-F1': np.mean(weight_f1s)
        }
        final_results.append(res)
        
        # 训练全数据保存模型
        grid.fit(X, y)
        best_full = grid.best_estimator_
        # 移除保存列名的尝试，直接由后续脚本使用全集列名
        joblib.dump(best_full, f"{models_dir}/best_{name}.pkl")
        print(f"Best full {name} param: {grid.best_params_}")
        
    df_res = pd.DataFrame(final_results)
    df_res.to_csv(f"{tables_dir}/model_performance_nestedCV.csv", index=False)
    print("Model training finished. Results saved.")

if __name__ == '__main__':
    train_models()
