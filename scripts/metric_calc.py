import pandas as pd
import numpy as np
import joblib
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
import warnings

# Ignore warnings for clean output
warnings.filterwarnings("ignore")

# Redefine for loading
from sklearn.base import BaseEstimator, TransformerMixin
class ZeroImputerLog2Transformer(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        df = pd.DataFrame(X)
        self.min_non_zero_ = df.replace(0, np.nan).min() / 2
        return self
    def transform(self, X):
        df = pd.DataFrame(X)
        df = df.replace(0, np.nan).fillna(self.min_non_zero_).fillna(1e-6)
        return np.log2(df.values)

def main():
    df = pd.read_csv("data/processed_matrix.csv")
    X = df.drop(columns=['SampleID', 'Variety'])
    y = df['Variety']

    # Load the best models
    models_to_eval = ['Random_Forest', 'Linear_SVM', 'Logistic_Regression']
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    
    print("\n" + "="*40)
    for m_name in models_to_eval:
        try:
            model = joblib.load(f"results/models/best_{m_name}.pkl")
            y_pred = cross_val_predict(model, X, y, cv=cv)
            
            acc = accuracy_score(y, y_pred)
            prec = precision_score(y, y_pred, average='macro', zero_division=0)
            rec = recall_score(y, y_pred, average='macro', zero_division=0)
            f1 = f1_score(y, y_pred, average='macro', zero_division=0)
            
            if hasattr(model.named_steps['clf'], "predict_proba"):
                y_proba = cross_val_predict(model, X, y, cv=cv, method='predict_proba')
                auc = roc_auc_score(y, y_proba, multi_class='ovr', average='macro')
                auc_str = f"{auc:.4f}"
            else:
                auc_str = "N/A (No predict_proba)"
                
            print(f"Metrics for {m_name}:")
            print(f"  Accuracy  = {acc:.4f}")
            print(f"  Precision = {prec:.4f}")
            print(f"  Recall    = {rec:.4f}")
            print(f"  F1-score  = {f1:.4f}")
            print(f"  AUC       = {auc_str}")
            print("-" * 40)
        except Exception as e:
            pass

if __name__ == '__main__':
    main()
