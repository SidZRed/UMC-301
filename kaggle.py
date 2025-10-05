import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, accuracy_score
import optuna
import warnings

warnings.filterwarnings("ignore")

# Data Loading
train = pd.read_csv("/kaggle/input/iisc-umc-301-kaggle-competition-1/train.csv")
test = pd.read_csv("/kaggle/input/iisc-umc-301-kaggle-competition-1/test.csv")

target = "song_popularity"
X = train.drop(columns=["id", target])
y = train[target]
X_test = test.drop(columns=["id"])

# Breaking datset into train and validation sets
X_train, X_val, y_train, y_val = train_test_split(
    X, y, test_size=0.1, random_state=27, stratify=y
)

dtrain = xgb.DMatrix(X_train, label=y_train)
dval = xgb.DMatrix(X_val, label=y_val)
dtest = xgb.DMatrix(X_test)


def objective(trial):
    params = {
        "objective": "binary:logistic",
        "eval_metric": "auc",
        "tree_method": "hist",
        "max_depth": trial.suggest_int("max_depth", 3, 12),
        "learning_rate": trial.suggest_float("learning_rate", 0.002, 0.05, log=True),
        "subsample": trial.suggest_float("subsample", 0.6, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
        "lambda": trial.suggest_float("lambda", 1e-4, 10.0, log=True),
        "alpha": trial.suggest_float("alpha", 1e-4, 10.0, log=True),
        "min_child_weight": trial.suggest_int("min_child_weight", 1, 15),
    }

    model = xgb.train(
        params,
        dtrain,
        num_boost_round=2000,
        evals=[(dval, "valid")],
        early_stopping_rounds=100,
        verbose_eval=False,
    )

    preds = model.predict(dval, iteration_range=(0, model.best_iteration))
    return roc_auc_score(y_val, preds)

study = optuna.create_study(direction="maximize")
study.optimize(objective, n_trials=50) 

best_params = study.best_params
print("Best parameters:", best_params)

# Ensemble with multiple seeds
ACCURACY_THRESHOLD = 0.59
used_models = 0
val_preds = np.zeros(len(y_val))
test_preds = np.zeros(len(X_test))

for seed in [11, 12, 19, 21, 26, 27, 28, 29, 30, 35, 38, 41, 42]:
    params = best_params.copy()
    params.update({
        "objective": "binary:logistic",
        "eval_metric": "auc",
        "tree_method": "hist",
        "random_state": seed
    })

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
        val_preds += val_pred
        test_preds += model.predict(dtest, iteration_range=(0, model.best_iteration))
        used_models += 1

if used_models == 0:
    raise ValueError()

val_preds /= used_models
test_preds /= used_models

# Evals on validation
print(f"Used {used_models} models.")
print("Validation AUC:", roc_auc_score(y_val, val_preds))
print("Validation Accuracy:", accuracy_score(y_val, (val_preds > 0.5).astype(int)))


submission = pd.DataFrame({
    "id": test["id"],
    "song_popularity": test_preds
})
submission.to_csv("submission.csv", index=False)
print("Saved submission.csv")