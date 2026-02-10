"""
Gradient Boosting Models
Contains training functions for LightGBM, XGBoost, and CatBoost
"""

import numpy as np
import lightgbm as lgb
import xgboost as xgb
import torch
from sklearn.model_selection import KFold
from sklearn.metrics import mean_absolute_error

try:
    import catboost as cb
    CATBOOST_AVAILABLE = True
except ImportError:
    CATBOOST_AVAILABLE = False


# ============================================================================
# LIGHTGBM
# ============================================================================

def train_lgb_cv(X_train, y_train, X_test, n_splits=4):
    """Train LightGBM with cross-validation"""
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=42)
    oof = np.zeros(len(X_train))
    test_pred = np.zeros(len(X_test))

    for fold, (train_idx, val_idx) in enumerate(kf.split(X_train)):
        X_tr, X_val = X_train.iloc[train_idx], X_train.iloc[val_idx]
        y_tr, y_val = y_train.iloc[train_idx], y_train.iloc[val_idx]

        params = {
            'objective': 'mae',
            'metric': 'mae',
            'num_leaves': 31,
            'learning_rate': 0.02,
            'feature_fraction': 0.8,
            'bagging_fraction': 0.8,
            'bagging_freq': 5,
            'verbose': -1
        }

        train_data = lgb.Dataset(X_tr, label=y_tr)
        val_data = lgb.Dataset(X_val, label=y_val, reference=train_data)
        model = lgb.train(params, train_data, num_boost_round=1000,
                         valid_sets=[val_data],
                         callbacks=[lgb.early_stopping(50), lgb.log_evaluation(0)])

        oof[val_idx] = model.predict(X_val)
        test_pred += model.predict(X_test) / n_splits
        print(f"  Fold {fold+1} - MAE: {mean_absolute_error(y_val, oof[val_idx]):.5f}")

    return oof, test_pred


# ============================================================================
# XGBOOST
# ============================================================================

def train_xgb_cv(X_train, y_train, X_test, n_splits=4):
    """Train XGBoost with cross-validation"""
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=42)
    oof = np.zeros(len(X_train))
    test_pred = np.zeros(len(X_test))

    for fold, (train_idx, val_idx) in enumerate(kf.split(X_train)):
        X_tr, X_val = X_train.iloc[train_idx], X_train.iloc[val_idx]
        y_tr, y_val = y_train.iloc[train_idx], y_train.iloc[val_idx]

        params = {
            'objective': 'reg:absoluteerror',
            'max_depth': 6,
            'learning_rate': 0.02,
            'tree_method': 'hist',
            'device': 'cuda' if torch.cuda.is_available() else 'cpu',
            'subsample': 0.8,
            'colsample_bytree': 0.8,
        }

        dtrain = xgb.DMatrix(X_tr, label=y_tr)
        dval = xgb.DMatrix(X_val, label=y_val)
        model = xgb.train(params, dtrain, num_boost_round=1000,
                         evals=[(dval, 'val')], early_stopping_rounds=50,
                         verbose_eval=False)

        oof[val_idx] = model.predict(dval)
        test_pred += model.predict(xgb.DMatrix(X_test)) / n_splits
        print(f"  Fold {fold+1} - MAE: {mean_absolute_error(y_val, oof[val_idx]):.5f}")

    return oof, test_pred


# ============================================================================
# CATBOOST
# ============================================================================

def train_catboost_cv(X_train, y_train, X_test, n_splits=3):
    """Train CatBoost with cross-validation"""
    if not CATBOOST_AVAILABLE:
        raise ImportError("CatBoost is not installed. Install with: pip install catboost")

    print(f"\n{'='*70}")
    print("Training: CatBoost")
    print(f"{'='*70}")

    kf = KFold(n_splits=n_splits, shuffle=True, random_state=42)
    oof = np.zeros(len(X_train))
    test_pred = np.zeros(len(X_test))

    for fold, (train_idx, val_idx) in enumerate(kf.split(X_train)):
        X_tr, X_val = X_train.iloc[train_idx], X_train.iloc[val_idx]
        y_tr, y_val = y_train.iloc[train_idx], y_train.iloc[val_idx]

        model = cb.CatBoostRegressor(
            loss_function='MAE',
            learning_rate=0.02,
            depth=6,
            iterations=1000,
            verbose=0,
            early_stopping_rounds=50,
            task_type='GPU' if torch.cuda.is_available() else 'CPU'
        )

        model.fit(X_tr, y_tr, eval_set=(X_val, y_val), verbose=False)

        oof[val_idx] = model.predict(X_val)
        test_pred += model.predict(X_test) / n_splits
        print(f"  Fold {fold+1} - MAE: {mean_absolute_error(y_val, oof[val_idx]):.5f}")

    final_mae = mean_absolute_error(y_train, oof)
    print(f"FINAL OOF MAE: {final_mae:.5f}")
    return oof, test_pred