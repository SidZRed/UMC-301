import numpy as np 
import pandas as pd 

import os
for dirname, _, filenames in os.walk('/kaggle/input'):
    for filename in filenames:
        print(os.path.join(dirname, filename))
 
test = pd.read_csv("/kaggle/input/iisc-umc-301-kaggle-competition-1/test.csv")
train = pd.read_csv("/kaggle/input/iisc-umc-301-kaggle-competition-1/train.csv")
 
print(test.columns)
 
import xgboost as xgb
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, accuracy_score
 

target = "song_popularity"
X = train.drop(columns=["id", target])
y = train[target]
X_test = test.drop(columns=["id"])
 
X_train, X_val, y_train, y_val = train_test_split(
    X, y, test_size=0.1, random_state=27, stratify=y
)
 
dtrain = xgb.DMatrix(X_train, label=y_train)
dval = xgb.DMatrix(X_val, label=y_val)
dtest = xgb.DMatrix(X_test)

param_list = [
    {"objective": "binary:logistic", "eval_metric": "auc", "learning_rate": 0.013, "max_depth": 6, "subsample": 0.8,  "colsample_bytree": 0.8,  "random_state": 11},
    {"objective": "binary:logistic", "eval_metric": "auc", "learning_rate": 0.012, "max_depth": 8, "subsample": 0.85, "colsample_bytree": 0.75, "random_state": 12},
    {"objective": "binary:logistic", "eval_metric": "auc", "learning_rate": 0.003, "max_depth": 10,"subsample": 0.93,  "colsample_bytree": 0.9,  "random_state": 41},
    {"objective": "binary:logistic", "eval_metric": "auc", "learning_rate": 0.02,  "max_depth": 7, "subsample": 0.7,  "colsample_bytree": 0.7,  "random_state": 14},
    {"objective": "binary:logistic", "eval_metric": "auc", "learning_rate": 0.015, "max_depth": 5, "subsample": 0.65, "colsample_bytree": 0.9,  "random_state": 15},
    {"objective": "binary:logistic", "eval_metric": "auc", "learning_rate": 0.013,  "max_depth": 6, "subsample": 0.95, "colsample_bytree": 0.68, "random_state": 16},
    {"objective": "binary:logistic", "eval_metric": "auc", "learning_rate": 0.015, "max_depth": 7, "subsample": 0.752, "colsample_bytree": 0.85, "random_state": 17},
    {"objective": "binary:logistic", "eval_metric": "auc", "learning_rate": 0.03,  "max_depth": 8, "subsample": 0.8,  "colsample_bytree": 0.8,  "random_state": 38},
    {"objective": "binary:logistic", "eval_metric": "auc", "learning_rate": 0.025, "max_depth": 5, "subsample": 0.9,  "colsample_bytree": 0.7,  "random_state": 19},
    {"objective": "binary:logistic", "eval_metric": "auc", "learning_rate": 0.02,  "max_depth": 6, "subsample": 0.85, "colsample_bytree": 0.75, "random_state": 20},
    {"objective": "binary:logistic", "eval_metric": "auc", "learning_rate": 0.01,  "max_depth": 7, "subsample": 0.82,  "colsample_bytree": 0.9,  "random_state": 21},
    {"objective": "binary:logistic", "eval_metric": "auc", "learning_rate": 0.02,  "max_depth": 9, "subsample": 0.7,  "colsample_bytree": 0.8, "random_state": 22},
    {"objective": "binary:logistic", "eval_metric": "auc", "learning_rate": 0.027, "max_depth": 8, "subsample": 0.752, "colsample_bytree": 0.8,  "random_state": 23},
    {"objective": "binary:logistic", "eval_metric": "auc", "learning_rate": 0.01,  "max_depth": 7, "subsample": 0.891,  "colsample_bytree": 0.87,  "random_state": 24},
    {"objective": "binary:logistic", "eval_metric": "auc", "learning_rate": 0.005, "max_depth": 11,"subsample": 0.75,  "colsample_bytree": 0.8,  "random_state": 35},
    {"objective": "binary:logistic", "eval_metric": "auc", "learning_rate": 0.018,  "max_depth": 9, "subsample": 0.85, "colsample_bytree": 0.6,  "random_state": 29},
    {"objective": "binary:logistic", "eval_metric": "auc", "learning_rate": 0.015, "max_depth": 7, "subsample": 0.65, "colsample_bytree": 0.95, "random_state": 27},
    {"objective": "binary:logistic", "eval_metric": "auc", "learning_rate": 0.009,  "max_depth": 9, "subsample": 0.95, "colsample_bytree": 0.7,  "random_state": 28},
    {"objective": "binary:logistic", "eval_metric": "auc", "learning_rate": 0.018,  "max_depth": 8, "subsample": 0.91,  "colsample_bytree": 0.65, "random_state": 42},
    {"objective": "binary:logistic", "eval_metric": "auc", "learning_rate": 0.015, "max_depth": 9, "subsample": 0.8,  "colsample_bytree": 0.85, "random_state": 30},
     {"objective": "binary:logistic", "eval_metric": "auc", "learning_rate": 0.023,  "max_depth": 8, "subsample": 0.91,  "colsample_bytree": 0.65, "random_state": 43},
    {"objective": "binary:logistic", "eval_metric": "auc", "learning_rate": 0.015, "max_depth": 9, "subsample": 0.8,  "colsample_bytree": 0.85, "random_state": 31},
]
 
 
val_preds = np.zeros(len(y_val))
test_preds = np.zeros(len(X_test))
 

ACCURACY_THRESHOLD = 0.59  
 
used_models = 0  
 
for i, params in enumerate(param_list):
    print(f"Training model {i+1}...")
    model = xgb.train(
        params,
        dtrain,
        num_boost_round=5000,
        evals=[(dtrain, "train"), (dval, "valid")],
        early_stopping_rounds=150,
        verbose_eval=False
    )
    
    val_pred = model.predict(dval, iteration_range=(0, model.best_iteration))
    acc = accuracy_score(y_val, (val_pred > 0.5).astype(int))
 
    if acc >= ACCURACY_THRESHOLD:
        print(f"✅ Model {i+1} kept (accuracy = {acc:.4f})")
        val_preds += val_pred
        test_preds += model.predict(dtest, iteration_range=(0, model.best_iteration))
        used_models += 1
    else:
        print(f"❌ Model {i+1} skipped (accuracy = {acc:.4f})")
 
if used_models > 0:
    val_preds /= used_models
    test_preds /= used_models
else:
    raise ValueError("No models passed the accuracy threshold!")
 
# -----------------------------
# Evaluation
# -----------------------------
print(f"Used {used_models}/{len(param_list)} models.")
print("Validation AUC:", roc_auc_score(y_val, val_preds))
print("Validation Accuracy:", accuracy_score(y_val, (val_preds > 0.5).astype(int)))
 
submission = pd.DataFrame({
    "id": test["id"],
    "song_popularity": test_preds  
})
submission.to_csv("submission.csv", index=False)
print("Saved submission.csv")