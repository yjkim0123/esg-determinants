"""
10_full_experiments.py
Full experiment suite for ESG Rating Prediction with financial statements
Exp1-9: Various feature combinations, temporal, new company, sub-component, SHAP
"""
import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings('ignore')

import os
import json
import time
from collections import OrderedDict

from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (accuracy_score, f1_score, confusion_matrix,
                             classification_report)
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

import xgboost as xgb
import lightgbm as lgb

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import seaborn as sns
import shap

# ─── Font Setup ───────────────────────────────────────
def setup_korean_font():
    font_candidates = [
        '/System/Library/Fonts/AppleSDGothicNeo.ttc',
        '/System/Library/Fonts/Supplemental/AppleGothic.ttf',
    ]
    for fp in font_candidates:
        if os.path.exists(fp):
            fm.fontManager.addfont(fp)
            prop = fm.FontProperties(fname=fp)
            plt.rcParams['font.family'] = prop.get_name()
            plt.rcParams['axes.unicode_minus'] = False
            return True
    plt.rcParams['font.family'] = 'sans-serif'
    plt.rcParams['axes.unicode_minus'] = False
    return False

setup_korean_font()

# ─── Paths ────────────────────────────────────────────
DATA_DIR = '../data'
RESULTS_DIR = '../data/results'
FIG_DIR = '../paper/figures'
os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(FIG_DIR, exist_ok=True)

# ─── Constants ────────────────────────────────────────
GRADE_MAP = {'S': 6, 'A+': 5, 'A': 4, 'B+': 3, 'B': 2, 'C': 1, 'D': 0}
GRADE_LABELS_7 = ['D', 'C', 'B', 'B+', 'A', 'A+', 'S']
CLASS3_LABELS = ['Low', 'Medium', 'High']
RANDOM_STATE = 42
N_SPLITS = 5

# Feature groups
STOCK_PRICE_FEATURES = [
    'avg_close', 'avg_volume', 'price_std', 'price_return', 'volatility',
    'max_price', 'min_price', 'price_range', 'trading_days', 'avg_daily_amount',
    'market_cap', 'shares', 'log_market_cap',
]

FINANCIAL_STMT_FEATURES = [
    'revenue', 'operating_income', 'net_income',
    'operating_margin', 'net_margin', 'roe',
    'debt_ratio', 'quick_ratio',
    'eps', 'per', 'bps', 'pbr',
]

BINARY_FEATURES = ['sustainability_report', 'governance_report']


# ─── Helper: Convert numpy types ─────────────────────
def convert_types(obj):
    if isinstance(obj, dict):
        return {k: convert_types(v) for k, v in obj.items()}
    elif isinstance(obj, (np.integer,)):
        return int(obj)
    elif isinstance(obj, (np.floating,)):
        return float(obj)
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, list):
        return [convert_types(i) for i in obj]
    return obj


# ─── Model Factory ────────────────────────────────────
def get_models():
    return OrderedDict([
        ('XGBoost', xgb.XGBClassifier(
            n_estimators=300, max_depth=6, learning_rate=0.1,
            subsample=0.8, colsample_bytree=0.8,
            use_label_encoder=False, eval_metric='mlogloss',
            random_state=RANDOM_STATE, n_jobs=-1, verbosity=0
        )),
        ('LightGBM', lgb.LGBMClassifier(
            n_estimators=300, max_depth=6, learning_rate=0.1,
            subsample=0.8, colsample_bytree=0.8,
            random_state=RANDOM_STATE, n_jobs=-1, verbose=-1
        )),
        ('RandomForest', RandomForestClassifier(
            n_estimators=300, max_depth=15, min_samples_leaf=5,
            random_state=RANDOM_STATE, n_jobs=-1
        )),
        ('SVM', Pipeline([
            ('scaler', StandardScaler()),
            ('svm', SVC(kernel='rbf', C=10, gamma='scale', random_state=RANDOM_STATE))
        ])),
        ('MLP', Pipeline([
            ('scaler', StandardScaler()),
            ('mlp', MLPClassifier(
                hidden_layer_sizes=(256, 128, 64), max_iter=500,
                early_stopping=True, random_state=RANDOM_STATE
            ))
        ])),
        ('LogisticRegression', Pipeline([
            ('scaler', StandardScaler()),
            ('lr', LogisticRegression(max_iter=1000, C=1.0, random_state=RANDOM_STATE))
        ])),
    ])

def clone_model(name):
    return get_models()[name]


# ─── CV Runner ────────────────────────────────────────
def run_cv(X, y, model_names=None, n_splits=N_SPLITS):
    """Run stratified K-fold CV, return {model: {metric: value}}"""
    if model_names is None:
        model_names = list(get_models().keys())
    
    results = {}
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE)
    
    for name in model_names:
        accs, macro_f1s, weighted_f1s = [], [], []
        for train_idx, test_idx in skf.split(X, y):
            X_tr, X_te = X.iloc[train_idx], X.iloc[test_idx]
            y_tr, y_te = y.iloc[train_idx], y.iloc[test_idx]
            
            model = clone_model(name)
            model.fit(X_tr, y_tr)
            y_pred = model.predict(X_te)
            
            accs.append(accuracy_score(y_te, y_pred))
            macro_f1s.append(f1_score(y_te, y_pred, average='macro', zero_division=0))
            weighted_f1s.append(f1_score(y_te, y_pred, average='weighted', zero_division=0))
        
        results[name] = {
            'accuracy': float(np.mean(accs)),
            'accuracy_std': float(np.std(accs)),
            'macro_f1': float(np.mean(macro_f1s)),
            'macro_f1_std': float(np.std(macro_f1s)),
            'weighted_f1': float(np.mean(weighted_f1s)),
            'weighted_f1_std': float(np.std(weighted_f1s)),
        }
        print(f"    {name}: Acc={results[name]['accuracy']:.4f}±{results[name]['accuracy_std']:.4f}  "
              f"MF1={results[name]['macro_f1']:.4f}  WF1={results[name]['weighted_f1']:.4f}")
    
    return results


def build_features(df, feature_cols, add_sector_dummies=True):
    """Build feature matrix with optional sector dummies."""
    X = df[feature_cols].copy()
    if add_sector_dummies:
        sector_dummies = pd.get_dummies(df['sector_group'], prefix='sector')
        X = pd.concat([X.reset_index(drop=True), sector_dummies.reset_index(drop=True)], axis=1)
    X = X.fillna(0)
    return X


# ══════════════════════════════════════════════════════
#  LOAD DATA
# ══════════════════════════════════════════════════════
print("=" * 70)
print("LOADING MERGED DATA")
print("=" * 70)

df_all = pd.read_csv(f'{DATA_DIR}/merged_all.csv')
df_all['stock_code'] = df_all['stock_code'].astype(str).str.zfill(6)
print(f"  Total: {df_all.shape}")

# Main dataset: has prev_esg
df = df_all.dropna(subset=['prev_esg']).copy().reset_index(drop=True)
print(f"  With prev_esg: {df.shape}")
print(f"  Years: {sorted(df['year'].unique())}")
print(f"  Companies: {df['stock_code'].nunique()}")

y_7 = df['target_7'].astype(int)
y_3 = df['target_3'].astype(int)

# ══════════════════════════════════════════════════════
#  EXP1: ALL FEATURES (stock price + financial + prev_esg)
# ══════════════════════════════════════════════════════
print("\n" + "=" * 70)
print("EXP1: ALL FEATURES (stock price + financial statements + prev_esg)")
print("=" * 70)

exp1_features = STOCK_PRICE_FEATURES + FINANCIAL_STMT_FEATURES + BINARY_FEATURES + ['prev_esg']
X_exp1 = build_features(df, exp1_features)
print(f"  Features: {X_exp1.shape[1]} ({len(exp1_features)} numeric + sector dummies)")
exp1_feature_names = list(X_exp1.columns)

print("\n  --- 7-Class ---")
exp1_7 = run_cv(X_exp1, y_7)
print("\n  --- 3-Class ---")
exp1_3 = run_cv(X_exp1, y_3)


# ══════════════════════════════════════════════════════
#  EXP2: STOCK PRICE ONLY (+ prev_esg, for comparison with original)
# ══════════════════════════════════════════════════════
print("\n" + "=" * 70)
print("EXP2: STOCK PRICE ONLY (+ prev_esg) — baseline comparison")
print("=" * 70)

exp2_features = STOCK_PRICE_FEATURES + BINARY_FEATURES + ['prev_esg']
X_exp2 = build_features(df, exp2_features)
print(f"  Features: {X_exp2.shape[1]}")

print("\n  --- 7-Class ---")
exp2_7 = run_cv(X_exp2, y_7)
print("\n  --- 3-Class ---")
exp2_3 = run_cv(X_exp2, y_3)


# ══════════════════════════════════════════════════════
#  EXP3: FINANCIAL STATEMENTS ONLY (+ prev_esg)
# ══════════════════════════════════════════════════════
print("\n" + "=" * 70)
print("EXP3: FINANCIAL STATEMENTS ONLY (+ prev_esg)")
print("=" * 70)

exp3_features = FINANCIAL_STMT_FEATURES + BINARY_FEATURES + ['prev_esg']
X_exp3 = build_features(df, exp3_features)
print(f"  Features: {X_exp3.shape[1]}")

print("\n  --- 7-Class ---")
exp3_7 = run_cv(X_exp3, y_7)
print("\n  --- 3-Class ---")
exp3_3 = run_cv(X_exp3, y_3)


# ══════════════════════════════════════════════════════
#  EXP4: NO prev_esg (stock price + financial statements)
# ══════════════════════════════════════════════════════
print("\n" + "=" * 70)
print("EXP4: NO prev_esg (stock price + financial statements) — ablation")
print("=" * 70)

exp4_features = STOCK_PRICE_FEATURES + FINANCIAL_STMT_FEATURES + BINARY_FEATURES
X_exp4 = build_features(df, exp4_features)
print(f"  Features: {X_exp4.shape[1]}")

print("\n  --- 7-Class ---")
exp4_7 = run_cv(X_exp4, y_7)
print("\n  --- 3-Class ---")
exp4_3 = run_cv(X_exp4, y_3)


# ══════════════════════════════════════════════════════
#  EXP5: prev_esg ONLY (baseline)
# ══════════════════════════════════════════════════════
print("\n" + "=" * 70)
print("EXP5: prev_esg ONLY (baseline)")
print("=" * 70)

X_exp5 = df[['prev_esg']].copy()
print(f"  Features: {X_exp5.shape[1]}")

print("\n  --- 7-Class ---")
exp5_7 = run_cv(X_exp5, y_7)
print("\n  --- 3-Class ---")
exp5_3 = run_cv(X_exp5, y_3)

# Also compute majority class baseline
majority_7 = y_7.value_counts().max() / len(y_7)
majority_3 = y_3.value_counts().max() / len(y_3)
print(f"\n  Majority class baselines:")
print(f"    7-class: {majority_7:.4f}")
print(f"    3-class: {majority_3:.4f}")


# ══════════════════════════════════════════════════════
#  EXP6: TEMPORAL SPLIT (Train 2022-2023, Test 2024-2025)
# ══════════════════════════════════════════════════════
print("\n" + "=" * 70)
print("EXP6: TEMPORAL SPLIT (Train 2022-2023, Test 2024-2025)")
print("=" * 70)

# Use all features
X_all = build_features(df, exp1_features)
# Align index with df
X_all.index = df.index

train_mask = df['year'].isin([2022, 2023])
test_mask = df['year'].isin([2024, 2025])

X_train_t = X_all[train_mask]
X_test_t = X_all[test_mask]
y_train_7t = y_7[train_mask]
y_test_7t = y_7[test_mask]
y_train_3t = y_3[train_mask]
y_test_3t = y_3[test_mask]

print(f"  Train (2022-2023): {X_train_t.shape[0]} samples")
print(f"  Test  (2024-2025): {X_test_t.shape[0]} samples")

exp6_results = {'7-class': {}, '3-class': {}}

for name in get_models():
    # 7-class
    model = clone_model(name)
    model.fit(X_train_t, y_train_7t)
    y_pred_7 = model.predict(X_test_t)
    
    # 3-class
    model_3 = clone_model(name)
    model_3.fit(X_train_t, y_train_3t)
    y_pred_3 = model_3.predict(X_test_t)
    
    exp6_results['7-class'][name] = {
        'accuracy': float(accuracy_score(y_test_7t, y_pred_7)),
        'macro_f1': float(f1_score(y_test_7t, y_pred_7, average='macro', zero_division=0)),
        'weighted_f1': float(f1_score(y_test_7t, y_pred_7, average='weighted', zero_division=0)),
    }
    exp6_results['3-class'][name] = {
        'accuracy': float(accuracy_score(y_test_3t, y_pred_3)),
        'macro_f1': float(f1_score(y_test_3t, y_pred_3, average='macro', zero_division=0)),
        'weighted_f1': float(f1_score(y_test_3t, y_pred_3, average='weighted', zero_division=0)),
    }
    
    print(f"  {name}:")
    print(f"    7-class: Acc={exp6_results['7-class'][name]['accuracy']:.4f}, WF1={exp6_results['7-class'][name]['weighted_f1']:.4f}")
    print(f"    3-class: Acc={exp6_results['3-class'][name]['accuracy']:.4f}, WF1={exp6_results['3-class'][name]['weighted_f1']:.4f}")

# Also run temporal split WITHOUT financial statements for comparison
print("\n  --- Temporal split: stock price only (no financial statements) ---")
X_sp_only = build_features(df, exp2_features)
X_sp_only.index = df.index
X_train_sp = X_sp_only[train_mask]
X_test_sp = X_sp_only[test_mask]

exp6_stockonly = {'7-class': {}, '3-class': {}}
for name in ['XGBoost', 'LightGBM', 'RandomForest']:
    model = clone_model(name)
    model.fit(X_train_sp, y_train_7t)
    y_pred_7 = model.predict(X_test_sp)
    model_3 = clone_model(name)
    model_3.fit(X_train_sp, y_train_3t)
    y_pred_3 = model_3.predict(X_test_sp)
    
    exp6_stockonly['7-class'][name] = {
        'accuracy': float(accuracy_score(y_test_7t, y_pred_7)),
        'macro_f1': float(f1_score(y_test_7t, y_pred_7, average='macro', zero_division=0)),
        'weighted_f1': float(f1_score(y_test_7t, y_pred_7, average='weighted', zero_division=0)),
    }
    exp6_stockonly['3-class'][name] = {
        'accuracy': float(accuracy_score(y_test_3t, y_pred_3)),
        'macro_f1': float(f1_score(y_test_3t, y_pred_3, average='macro', zero_division=0)),
        'weighted_f1': float(f1_score(y_test_3t, y_pred_3, average='weighted', zero_division=0)),
    }
    print(f"  {name} (stock price only): 7c-WF1={exp6_stockonly['7-class'][name]['weighted_f1']:.4f}, 3c-WF1={exp6_stockonly['3-class'][name]['weighted_f1']:.4f}")


# ══════════════════════════════════════════════════════
#  EXP7: NEW COMPANY PREDICTION (no prev_esg available)
# ══════════════════════════════════════════════════════
print("\n" + "=" * 70)
print("EXP7: NEW COMPANY PREDICTION (no prev_esg)")
print("=" * 70)

# Companies without prev_esg = first year in dataset
df_no_prev = df_all[df_all['prev_esg'].isna()].copy().reset_index(drop=True)
print(f"  New company samples (no prev_esg): {len(df_no_prev)}")

# Use financial + stock price features (no prev_esg)
new_features = STOCK_PRICE_FEATURES + FINANCIAL_STMT_FEATURES + BINARY_FEATURES
X_new_test = build_features(df_no_prev, new_features)
y_new_7 = df_no_prev['target_7'].astype(int)
y_new_3 = df_no_prev['target_3'].astype(int)

# Train on companies WITH prev_esg but using same feature set (no prev_esg)
X_train_new = build_features(df, new_features)

exp7_results = {'7-class': {}, '3-class': {}}

for name in ['XGBoost', 'LightGBM', 'RandomForest', 'SVM', 'MLP', 'LogisticRegression']:
    model = clone_model(name)
    model.fit(X_train_new, y_7)
    y_pred_7 = model.predict(X_new_test)
    
    model_3 = clone_model(name)
    model_3.fit(X_train_new, y_3)
    y_pred_3 = model_3.predict(X_new_test)
    
    exp7_results['7-class'][name] = {
        'accuracy': float(accuracy_score(y_new_7, y_pred_7)),
        'macro_f1': float(f1_score(y_new_7, y_pred_7, average='macro', zero_division=0)),
        'weighted_f1': float(f1_score(y_new_7, y_pred_7, average='weighted', zero_division=0)),
    }
    exp7_results['3-class'][name] = {
        'accuracy': float(accuracy_score(y_new_3, y_pred_3)),
        'macro_f1': float(f1_score(y_new_3, y_pred_3, average='macro', zero_division=0)),
        'weighted_f1': float(f1_score(y_new_3, y_pred_3, average='weighted', zero_division=0)),
    }
    print(f"  {name}: 7c-Acc={exp7_results['7-class'][name]['accuracy']:.4f}, 3c-Acc={exp7_results['3-class'][name]['accuracy']:.4f}")

# Also test with stock price only for comparison
print("\n  --- Stock price only (no financial, no prev_esg) ---")
X_train_sp_only = build_features(df, STOCK_PRICE_FEATURES + BINARY_FEATURES)
X_test_sp_only = build_features(df_no_prev, STOCK_PRICE_FEATURES + BINARY_FEATURES)

exp7_stockonly = {'7-class': {}, '3-class': {}}
for name in ['XGBoost', 'LightGBM', 'RandomForest']:
    model = clone_model(name)
    model.fit(X_train_sp_only, y_7)
    y_pred_7 = model.predict(X_test_sp_only)
    model_3 = clone_model(name)
    model_3.fit(X_train_sp_only, y_3)
    y_pred_3 = model_3.predict(X_test_sp_only)
    
    exp7_stockonly['7-class'][name] = {
        'accuracy': float(accuracy_score(y_new_7, y_pred_7)),
        'macro_f1': float(f1_score(y_new_7, y_pred_7, average='macro', zero_division=0)),
        'weighted_f1': float(f1_score(y_new_7, y_pred_7, average='weighted', zero_division=0)),
    }
    exp7_stockonly['3-class'][name] = {
        'accuracy': float(accuracy_score(y_new_3, y_pred_3)),
        'macro_f1': float(f1_score(y_new_3, y_pred_3, average='macro', zero_division=0)),
        'weighted_f1': float(f1_score(y_new_3, y_pred_3, average='weighted', zero_division=0)),
    }
    print(f"  {name} (stock only): 7c-Acc={exp7_stockonly['7-class'][name]['accuracy']:.4f}, 3c-Acc={exp7_stockonly['3-class'][name]['accuracy']:.4f}")


# ══════════════════════════════════════════════════════
#  EXP8: E/S/G SUB-COMPONENT PREDICTION
# ══════════════════════════════════════════════════════
print("\n" + "=" * 70)
print("EXP8: E/S/G SUB-COMPONENT PREDICTION")
print("=" * 70)

exp8_results = {}
exp8_shap = {}

for comp, comp_label in [('kcgs_env', 'Environment'), ('kcgs_soc', 'Social'), ('kcgs_gov', 'Governance')]:
    print(f"\n  --- {comp_label} ({comp}) ---")
    
    # Features: all + prev component rating
    comp_features = exp1_features.copy()
    # Replace prev_esg with prev_component
    X_comp = build_features(df, [f for f in comp_features if f != 'prev_esg'])
    X_comp['prev_component'] = df[f'prev_{comp}'].fillna(0).values
    
    y_comp = df[f'target_{comp}'].astype(int)
    valid = y_comp.notna()
    X_comp = X_comp[valid].reset_index(drop=True)
    y_comp = y_comp[valid].reset_index(drop=True)
    
    comp_model_results = {}
    for name in get_models():
        accs, macro_f1s, weighted_f1s = [], [], []
        skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)
        for train_idx, test_idx in skf.split(X_comp, y_comp):
            model = clone_model(name)
            model.fit(X_comp.iloc[train_idx], y_comp.iloc[train_idx])
            y_pred = model.predict(X_comp.iloc[test_idx])
            accs.append(accuracy_score(y_comp.iloc[test_idx], y_pred))
            macro_f1s.append(f1_score(y_comp.iloc[test_idx], y_pred, average='macro', zero_division=0))
            weighted_f1s.append(f1_score(y_comp.iloc[test_idx], y_pred, average='weighted', zero_division=0))
        
        comp_model_results[name] = {
            'accuracy': float(np.mean(accs)),
            'accuracy_std': float(np.std(accs)),
            'macro_f1': float(np.mean(macro_f1s)),
            'macro_f1_std': float(np.std(macro_f1s)),
            'weighted_f1': float(np.mean(weighted_f1s)),
            'weighted_f1_std': float(np.std(weighted_f1s)),
        }
        print(f"    {name}: Acc={np.mean(accs):.4f}  MF1={np.mean(macro_f1s):.4f}  WF1={np.mean(weighted_f1s):.4f}")
    
    exp8_results[comp_label] = comp_model_results
    
    # SHAP for sub-component
    shap_model = clone_model('XGBoost')
    shap_model.fit(X_comp, y_comp)
    explainer = shap.TreeExplainer(shap_model)
    shap_values = explainer.shap_values(X_comp)
    
    if isinstance(shap_values, list):
        shap_mean = np.mean([np.abs(sv) for sv in shap_values], axis=0)
    elif shap_values.ndim == 3:
        shap_mean = np.mean(np.abs(shap_values), axis=2)
    else:
        shap_mean = np.abs(shap_values)
    
    feat_imp = pd.DataFrame({
        'feature': list(X_comp.columns),
        'mean_abs_shap': np.mean(shap_mean, axis=0)
    }).sort_values('mean_abs_shap', ascending=False)
    
    exp8_shap[comp_label] = feat_imp.head(10).to_dict('records')
    print(f"    Top 5 SHAP: {', '.join(feat_imp['feature'].head(5).tolist())}")


# ══════════════════════════════════════════════════════
#  EXP9: SHAP ANALYSIS (Full features)
# ══════════════════════════════════════════════════════
print("\n" + "=" * 70)
print("EXP9: SHAP ANALYSIS (Full feature set)")
print("=" * 70)

# Train XGBoost on all data with all features
shap_model = clone_model('XGBoost')
shap_model.fit(X_exp1, y_7)

explainer = shap.TreeExplainer(shap_model)
shap_values = explainer.shap_values(X_exp1)

if isinstance(shap_values, list):
    shap_mean_abs = np.mean([np.abs(sv) for sv in shap_values], axis=0)
    shap_values_for_plot = shap_values
elif shap_values.ndim == 3:
    shap_mean_abs = np.mean(np.abs(shap_values), axis=2)
    shap_values_for_plot = [shap_values[:, :, i] for i in range(shap_values.shape[2])]
else:
    shap_mean_abs = np.abs(shap_values)
    shap_values_for_plot = shap_values

feature_importance_shap = pd.DataFrame({
    'feature': exp1_feature_names,
    'mean_abs_shap': np.mean(shap_mean_abs, axis=0)
}).sort_values('mean_abs_shap', ascending=False)

print(f"\n  Top 20 features by SHAP importance:")
print(feature_importance_shap.head(20).to_string(index=False))

# Save SHAP feature importance
feature_importance_shap.to_csv(f'{RESULTS_DIR}/shap_feature_importance.csv', index=False)

# Also do SHAP for 3-class
shap_model_3 = clone_model('XGBoost')
shap_model_3.fit(X_exp1, y_3)
explainer_3 = shap.TreeExplainer(shap_model_3)
shap_values_3 = explainer_3.shap_values(X_exp1)

if isinstance(shap_values_3, list):
    shap_mean_abs_3 = np.mean([np.abs(sv) for sv in shap_values_3], axis=0)
elif shap_values_3.ndim == 3:
    shap_mean_abs_3 = np.mean(np.abs(shap_values_3), axis=2)
else:
    shap_mean_abs_3 = np.abs(shap_values_3)

feature_importance_shap_3 = pd.DataFrame({
    'feature': exp1_feature_names,
    'mean_abs_shap': np.mean(shap_mean_abs_3, axis=0)
}).sort_values('mean_abs_shap', ascending=False)
feature_importance_shap_3.to_csv(f'{RESULTS_DIR}/shap_feature_importance_3class.csv', index=False)


# ══════════════════════════════════════════════════════
#  CONFUSION MATRIX (best model, full features)
# ══════════════════════════════════════════════════════
print("\n" + "=" * 70)
print("CONFUSION MATRICES (Best Model - XGBoost, All Features)")
print("=" * 70)

# Cross-validated confusion matrix
skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)

all_y_true_7, all_y_pred_7 = [], []
all_y_true_3, all_y_pred_3 = [], []

for train_idx, test_idx in skf.split(X_exp1, y_7):
    model_7 = clone_model('XGBoost')
    model_7.fit(X_exp1.iloc[train_idx], y_7.iloc[train_idx])
    all_y_true_7.extend(y_7.iloc[test_idx].tolist())
    all_y_pred_7.extend(model_7.predict(X_exp1.iloc[test_idx]).tolist())
    
    model_3 = clone_model('XGBoost')
    model_3.fit(X_exp1.iloc[train_idx], y_3.iloc[train_idx])
    all_y_true_3.extend(y_3.iloc[test_idx].tolist())
    all_y_pred_3.extend(model_3.predict(X_exp1.iloc[test_idx]).tolist())

cm_7 = confusion_matrix(all_y_true_7, all_y_pred_7)
cm_3 = confusion_matrix(all_y_true_3, all_y_pred_3)

existing_classes_7 = sorted(set(all_y_true_7) | set(all_y_pred_7))
existing_labels_7 = [GRADE_LABELS_7[i] for i in existing_classes_7]

report_7 = classification_report(all_y_true_7, all_y_pred_7,
                                  labels=existing_classes_7,
                                  target_names=existing_labels_7)
report_3 = classification_report(all_y_true_3, all_y_pred_3,
                                  target_names=CLASS3_LABELS)

print(f"  7-Class Report:\n{report_7}")
print(f"  3-Class Report:\n{report_3}")

# Save reports
with open(f'{RESULTS_DIR}/classification_report_7class.txt', 'w') as f:
    f.write(f"Model: XGBoost (All Features)\n\n{report_7}")
with open(f'{RESULTS_DIR}/classification_report_3class.txt', 'w') as f:
    f.write(f"Model: XGBoost (All Features)\n\n{report_3}")


# ══════════════════════════════════════════════════════
#  ADDITIONAL: Exp4b — stock price only, no prev_esg (for comparison)
# ══════════════════════════════════════════════════════
print("\n" + "=" * 70)
print("EXP4b: STOCK PRICE ONLY, NO prev_esg (ablation comparison)")
print("=" * 70)

exp4b_features = STOCK_PRICE_FEATURES + BINARY_FEATURES
X_exp4b = build_features(df, exp4b_features)
print(f"  Features: {X_exp4b.shape[1]}")

print("\n  --- 7-Class ---")
exp4b_7 = run_cv(X_exp4b, y_7)
print("\n  --- 3-Class ---")
exp4b_3 = run_cv(X_exp4b, y_3)


# ══════════════════════════════════════════════════════
#  GENERATE ALL FIGURES
# ══════════════════════════════════════════════════════
print("\n" + "=" * 70)
print("GENERATING FIGURES")
print("=" * 70)

# ─── Figure 1: ESG Distribution ──────────────────────
print("  [1/8] ESG Distribution...")
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

grade_counts = df['kcgs_esg'].value_counts()
grade_order_present = [g for g in GRADE_LABELS_7 if g in grade_counts.index]
colors_7 = sns.color_palette("RdYlGn", len(grade_order_present))
bars = axes[0].bar(range(len(grade_order_present)),
                   [grade_counts.get(g, 0) for g in grade_order_present],
                   color=colors_7, edgecolor='black', linewidth=0.5)
axes[0].set_xticks(range(len(grade_order_present)))
axes[0].set_xticklabels(grade_order_present)
axes[0].set_xlabel('ESG Grade')
axes[0].set_ylabel('Count')
axes[0].set_title('(a) 7-Class ESG Grade Distribution')
for bar, g in zip(bars, grade_order_present):
    axes[0].text(bar.get_x() + bar.get_width()/2., bar.get_height() + 5,
                 str(grade_counts.get(g, 0)), ha='center', va='bottom', fontsize=9)

class3_counts = df['esg_3class'].value_counts()
colors_3 = ['#d73027', '#fee08b', '#1a9850']
c3_order = ['Low', 'Medium', 'High']
bars3 = axes[1].bar(c3_order, [class3_counts.get(c, 0) for c in c3_order],
                    color=colors_3, edgecolor='black', linewidth=0.5)
axes[1].set_xlabel('ESG Class')
axes[1].set_ylabel('Count')
axes[1].set_title('(b) 3-Class ESG Grade Distribution')
for bar, c in zip(bars3, c3_order):
    axes[1].text(bar.get_x() + bar.get_width()/2., bar.get_height() + 5,
                 str(class3_counts.get(c, 0)), ha='center', va='bottom', fontsize=9)

plt.tight_layout()
plt.savefig(f'{FIG_DIR}/esg_distribution.png', dpi=300, bbox_inches='tight')
plt.close()

# ─── Figure 2: Feature Set Comparison ─────────────────
print("  [2/8] Feature Set Comparison...")
fig, axes = plt.subplots(1, 2, figsize=(16, 6))

# Compare experiments: Exp1 (all), Exp2 (stock+prev), Exp3 (fin+prev), Exp4 (no prev), Exp5 (prev only)
exp_names = ['All Features\n(Exp1)', 'Stock Price\n+prev_esg\n(Exp2)', 'Financial\n+prev_esg\n(Exp3)',
             'Stock+Fin\nno prev_esg\n(Exp4)', 'prev_esg\nonly\n(Exp5)', 'Majority\nBaseline']

for idx, (cls_label, exp_results_list, baseline) in enumerate([
    ('7-class', [exp1_7, exp2_7, exp3_7, exp4_7, exp5_7], majority_7),
    ('3-class', [exp1_3, exp2_3, exp3_3, exp4_3, exp5_3], majority_3),
]):
    ax = axes[idx]
    x = np.arange(len(exp_names))
    width = 0.25
    
    # Best model (XGBoost) for each experiment
    accs = [r['XGBoost']['accuracy'] for r in exp_results_list] + [baseline]
    wf1s = [r['XGBoost']['weighted_f1'] for r in exp_results_list] + [0]
    mf1s = [r['XGBoost']['macro_f1'] for r in exp_results_list] + [0]
    
    ax.bar(x - width, accs, width, label='Accuracy', color='#4e79a7', edgecolor='black', linewidth=0.5)
    ax.bar(x, mf1s, width, label='Macro-F1', color='#f28e2b', edgecolor='black', linewidth=0.5)
    ax.bar(x + width, wf1s, width, label='Weighted-F1', color='#59a14f', edgecolor='black', linewidth=0.5)
    
    ax.set_xlabel('Feature Set')
    ax.set_ylabel('Score')
    ax.set_title(f'{cls_label} Performance by Feature Set (XGBoost)')
    ax.set_xticks(x)
    ax.set_xticklabels(exp_names, fontsize=8)
    ax.legend(loc='lower right', fontsize=8)
    ax.set_ylim(0, 1.0)
    ax.grid(axis='y', alpha=0.3)

plt.tight_layout()
plt.savefig(f'{FIG_DIR}/feature_set_comparison.png', dpi=300, bbox_inches='tight')
plt.close()

# ─── Figure 3: Model Comparison (All Features) ───────
print("  [3/8] Model Comparison (All Features)...")
fig, axes = plt.subplots(1, 2, figsize=(16, 6))

model_names = list(exp1_7.keys())
x = np.arange(len(model_names))
width = 0.25

for idx, (cls_label, results) in enumerate([('7-class', exp1_7), ('3-class', exp1_3)]):
    ax = axes[idx]
    accs = [results[m]['accuracy'] for m in model_names]
    mf1s = [results[m]['macro_f1'] for m in model_names]
    wf1s = [results[m]['weighted_f1'] for m in model_names]
    
    ax.bar(x - width, accs, width, label='Accuracy', color='#4e79a7', edgecolor='black', linewidth=0.5)
    ax.bar(x, mf1s, width, label='Macro-F1', color='#f28e2b', edgecolor='black', linewidth=0.5)
    ax.bar(x + width, wf1s, width, label='Weighted-F1', color='#59a14f', edgecolor='black', linewidth=0.5)
    
    ax.set_xlabel('Model')
    ax.set_ylabel('Score')
    ax.set_title(f'{cls_label} CV Performance (All Features)')
    ax.set_xticks(x)
    ax.set_xticklabels(model_names, rotation=30, ha='right')
    ax.legend(loc='lower right')
    ax.set_ylim(0, 1.0)
    ax.grid(axis='y', alpha=0.3)

plt.tight_layout()
plt.savefig(f'{FIG_DIR}/model_comparison.png', dpi=300, bbox_inches='tight')
plt.close()

# ─── Figure 4: Confusion Matrices ────────────────────
print("  [4/8] Confusion Matrices...")
fig, axes = plt.subplots(1, 2, figsize=(16, 6))

sns.heatmap(cm_7, annot=True, fmt='d', cmap='Blues',
            xticklabels=existing_labels_7, yticklabels=existing_labels_7,
            ax=axes[0])
axes[0].set_xlabel('Predicted')
axes[0].set_ylabel('True')
axes[0].set_title('(a) 7-Class Confusion Matrix (XGBoost)')

sns.heatmap(cm_3, annot=True, fmt='d', cmap='Greens',
            xticklabels=CLASS3_LABELS, yticklabels=CLASS3_LABELS,
            ax=axes[1])
axes[1].set_xlabel('Predicted')
axes[1].set_ylabel('True')
axes[1].set_title('(b) 3-Class Confusion Matrix (XGBoost)')

plt.tight_layout()
plt.savefig(f'{FIG_DIR}/confusion_matrices.png', dpi=300, bbox_inches='tight')
plt.close()

# ─── Figure 5: SHAP Summary Bar ──────────────────────
print("  [5/8] SHAP Summary...")
fig, ax = plt.subplots(figsize=(10, 8))

top_n = 20
top_features = feature_importance_shap.head(top_n)
colors = sns.color_palette("viridis", top_n)
ax.barh(range(top_n), top_features['mean_abs_shap'].values[::-1],
        color=colors[::-1], edgecolor='black', linewidth=0.5)
ax.set_yticks(range(top_n))
ax.set_yticklabels(top_features['feature'].values[::-1])
ax.set_xlabel('Mean |SHAP value|')
ax.set_title('SHAP Feature Importance (XGBoost, 7-Class, All Features)')
ax.grid(axis='x', alpha=0.3)

plt.tight_layout()
plt.savefig(f'{FIG_DIR}/shap_summary.png', dpi=300, bbox_inches='tight')
plt.close()

# ─── Figure 5b: SHAP Beeswarm ────────────────────────
print("  [5b] SHAP Beeswarm...")
try:
    if isinstance(shap_values_for_plot, list):
        shap_vals_avg = np.mean(np.abs(np.array(shap_values_for_plot)), axis=0)
    elif isinstance(shap_values_for_plot, np.ndarray) and shap_values_for_plot.ndim == 3:
        shap_vals_avg = np.mean(np.abs(shap_values_for_plot), axis=2)
    else:
        shap_vals_avg = np.abs(shap_values_for_plot) if not isinstance(shap_values_for_plot, list) else shap_values_for_plot
    
    shap_explanation = shap.Explanation(
        values=shap_vals_avg,
        data=X_exp1.values,
        feature_names=exp1_feature_names
    )
    fig = plt.figure(figsize=(12, 8))
    shap.plots.beeswarm(shap_explanation, max_display=20, show=False)
    plt.tight_layout()
    plt.savefig(f'{FIG_DIR}/shap_beeswarm.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("    Saved beeswarm plot")
except Exception as e:
    print(f"    Beeswarm failed: {e}")

# ─── Figure 6: Sub-component Comparison ──────────────
print("  [6/8] Sub-component Comparison...")
fig, ax = plt.subplots(figsize=(12, 6))

comp_labels = list(exp8_results.keys())
# Add overall ESG for reference
comp_labels_all = comp_labels + ['Overall ESG']
x = np.arange(len(comp_labels_all))
width = 0.2

for i, metric in enumerate(['accuracy', 'macro_f1', 'weighted_f1']):
    vals = []
    for comp in comp_labels:
        best_val = max(exp8_results[comp][m][metric] for m in exp8_results[comp])
        vals.append(best_val)
    # Add overall ESG best
    vals.append(max(exp1_7[m][metric] for m in exp1_7))
    
    colors = ['#4e79a7', '#f28e2b', '#59a14f']
    labels = ['Accuracy', 'Macro-F1', 'Weighted-F1']
    ax.bar(x + (i - 1) * width, vals, width, label=labels[i],
           color=colors[i], edgecolor='black', linewidth=0.5)

ax.set_xlabel('Component')
ax.set_ylabel('Score')
ax.set_title('Sub-component Prediction Performance (Best Model)')
ax.set_xticks(x)
ax.set_xticklabels(comp_labels_all)
ax.legend()
ax.set_ylim(0, 1.0)
ax.grid(axis='y', alpha=0.3)

plt.tight_layout()
plt.savefig(f'{FIG_DIR}/subcomponent_comparison.png', dpi=300, bbox_inches='tight')
plt.close()

# ─── Figure 7: Temporal Performance ──────────────────
print("  [7/8] Temporal Performance...")
fig, axes = plt.subplots(1, 2, figsize=(16, 6))

for idx, cls_label in enumerate(['7-class', '3-class']):
    ax = axes[idx]
    cls_results = exp6_results[cls_label]
    model_names_t = list(cls_results.keys())
    x = np.arange(len(model_names_t))
    width = 0.25
    
    accs = [cls_results[m]['accuracy'] for m in model_names_t]
    mf1s = [cls_results[m]['macro_f1'] for m in model_names_t]
    wf1s = [cls_results[m]['weighted_f1'] for m in model_names_t]
    
    ax.bar(x - width, accs, width, label='Accuracy', color='#4e79a7', edgecolor='black', linewidth=0.5)
    ax.bar(x, mf1s, width, label='Macro-F1', color='#f28e2b', edgecolor='black', linewidth=0.5)
    ax.bar(x + width, wf1s, width, label='Weighted-F1', color='#59a14f', edgecolor='black', linewidth=0.5)
    ax.set_xlabel('Model')
    ax.set_ylabel('Score')
    ax.set_title(f'{cls_label} Temporal Split (Train: 2022-2023 → Test: 2024-2025)')
    ax.set_xticks(x)
    ax.set_xticklabels(model_names_t, rotation=30, ha='right')
    ax.legend(loc='lower right')
    ax.set_ylim(0, 1.0)
    ax.grid(axis='y', alpha=0.3)

plt.tight_layout()
plt.savefig(f'{FIG_DIR}/temporal_performance.png', dpi=300, bbox_inches='tight')
plt.close()

# ─── Figure 8: Ablation / Feature Contribution ───────
print("  [8/8] Ablation Chart...")
fig, axes = plt.subplots(1, 2, figsize=(16, 6))

# Show how adding features improves performance (XGBoost)
for idx, (cls_label, results_list) in enumerate([
    ('7-class', [
        ('Majority', majority_7, 0),
        ('prev_esg only', exp5_7['XGBoost']['accuracy'], exp5_7['XGBoost']['weighted_f1']),
        ('Stock price\n(no prev_esg)', exp4b_7['XGBoost']['accuracy'], exp4b_7['XGBoost']['weighted_f1']),
        ('Stock+Fin\n(no prev_esg)', exp4_7['XGBoost']['accuracy'], exp4_7['XGBoost']['weighted_f1']),
        ('Stock+prev_esg', exp2_7['XGBoost']['accuracy'], exp2_7['XGBoost']['weighted_f1']),
        ('Fin+prev_esg', exp3_7['XGBoost']['accuracy'], exp3_7['XGBoost']['weighted_f1']),
        ('All Features', exp1_7['XGBoost']['accuracy'], exp1_7['XGBoost']['weighted_f1']),
    ]),
    ('3-class', [
        ('Majority', majority_3, 0),
        ('prev_esg only', exp5_3['XGBoost']['accuracy'], exp5_3['XGBoost']['weighted_f1']),
        ('Stock price\n(no prev_esg)', exp4b_3['XGBoost']['accuracy'], exp4b_3['XGBoost']['weighted_f1']),
        ('Stock+Fin\n(no prev_esg)', exp4_3['XGBoost']['accuracy'], exp4_3['XGBoost']['weighted_f1']),
        ('Stock+prev_esg', exp2_3['XGBoost']['accuracy'], exp2_3['XGBoost']['weighted_f1']),
        ('Fin+prev_esg', exp3_3['XGBoost']['accuracy'], exp3_3['XGBoost']['weighted_f1']),
        ('All Features', exp1_3['XGBoost']['accuracy'], exp1_3['XGBoost']['weighted_f1']),
    ]),
]):
    ax = axes[idx]
    names = [r[0] for r in results_list]
    accs = [r[1] for r in results_list]
    wf1s = [r[2] for r in results_list]
    
    x = np.arange(len(names))
    width = 0.35
    
    ax.bar(x - width/2, accs, width, label='Accuracy', color='#4e79a7', edgecolor='black', linewidth=0.5)
    ax.bar(x + width/2, wf1s, width, label='Weighted-F1', color='#59a14f', edgecolor='black', linewidth=0.5)
    
    ax.set_xlabel('Feature Configuration')
    ax.set_ylabel('Score')
    ax.set_title(f'{cls_label} Ablation Study (XGBoost)')
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=45, ha='right', fontsize=7)
    ax.legend()
    ax.set_ylim(0, 1.0)
    ax.grid(axis='y', alpha=0.3)

plt.tight_layout()
plt.savefig(f'{FIG_DIR}/ablation_study.png', dpi=300, bbox_inches='tight')
plt.close()

# ─── Figure 9: Sub-component SHAP comparison ─────────
print("  [9] Sub-component SHAP comparison...")
fig, axes = plt.subplots(1, 3, figsize=(18, 6))

for idx, (comp_label, shap_data) in enumerate(exp8_shap.items()):
    ax = axes[idx]
    feats = [d['feature'] for d in shap_data][::-1]
    vals = [d['mean_abs_shap'] for d in shap_data][::-1]
    colors = sns.color_palette("viridis", len(feats))
    ax.barh(range(len(feats)), vals, color=colors, edgecolor='black', linewidth=0.5)
    ax.set_yticks(range(len(feats)))
    ax.set_yticklabels(feats, fontsize=8)
    ax.set_xlabel('Mean |SHAP value|')
    ax.set_title(f'{comp_label} - Top 10 Features')
    ax.grid(axis='x', alpha=0.3)

plt.suptitle('SHAP Feature Importance by ESG Sub-component', fontsize=14, y=1.02)
plt.tight_layout()
plt.savefig(f'{FIG_DIR}/subcomponent_shap.png', dpi=300, bbox_inches='tight')
plt.close()


# ══════════════════════════════════════════════════════
#  SAVE ALL RESULTS
# ══════════════════════════════════════════════════════
print("\n" + "=" * 70)
print("SAVING ALL RESULTS")
print("=" * 70)

full_results = {
    'dataset': {
        'total_rows': int(len(df_all)),
        'rows_with_prev_esg': int(len(df)),
        'rows_without_prev_esg': int(len(df_no_prev)),
        'companies': int(df['stock_code'].nunique()),
        'years': sorted([int(y) for y in df['year'].unique()]),
        'feature_groups': {
            'stock_price': STOCK_PRICE_FEATURES,
            'financial_statements': FINANCIAL_STMT_FEATURES,
            'binary': BINARY_FEATURES,
        },
        'total_features_exp1': int(X_exp1.shape[1]),
    },
    'baselines': {
        'majority_7class': float(majority_7),
        'majority_3class': float(majority_3),
    },
    'exp1_all_features': {
        '7-class': exp1_7,
        '3-class': exp1_3,
    },
    'exp2_stock_price_only': {
        '7-class': exp2_7,
        '3-class': exp2_3,
    },
    'exp3_financial_only': {
        '7-class': exp3_7,
        '3-class': exp3_3,
    },
    'exp4_no_prev_esg': {
        '7-class': exp4_7,
        '3-class': exp4_3,
    },
    'exp4b_stock_only_no_prev': {
        '7-class': exp4b_7,
        '3-class': exp4b_3,
    },
    'exp5_prev_esg_only': {
        '7-class': exp5_7,
        '3-class': exp5_3,
    },
    'exp6_temporal': {
        'train_years': [2022, 2023],
        'test_years': [2024, 2025],
        'train_size': int(X_train_t.shape[0]),
        'test_size': int(X_test_t.shape[0]),
        'all_features': exp6_results,
        'stock_price_only': exp6_stockonly,
    },
    'exp7_new_company': {
        'n_samples': int(len(df_no_prev)),
        'all_features_no_prev': exp7_results,
        'stock_only_no_prev': exp7_stockonly,
    },
    'exp8_subcomponents': exp8_results,
    'exp8_subcomponent_shap': {k: v for k, v in exp8_shap.items()},
    'exp9_shap': {
        'top_20_features_7class': feature_importance_shap.head(20).to_dict('records'),
        'top_20_features_3class': feature_importance_shap_3.head(20).to_dict('records'),
    },
    'confusion_matrix_7class': cm_7.tolist(),
    'confusion_matrix_3class': cm_3.tolist(),
    'confusion_matrix_labels_7': existing_labels_7,
    'confusion_matrix_labels_3': CLASS3_LABELS,
}

full_results = convert_types(full_results)

with open(f'{RESULTS_DIR}/full_experiment_results.json', 'w') as f:
    json.dump(full_results, f, indent=2, ensure_ascii=False)
print(f"  Saved: {RESULTS_DIR}/full_experiment_results.json")

# ─── Print Final Summary ─────────────────────────────
print("\n" + "=" * 70)
print("FINAL EXPERIMENT SUMMARY")
print("=" * 70)

print(f"\nDataset: {len(df)} samples (with prev_esg), {df['stock_code'].nunique()} companies")
print(f"Feature groups: Stock price ({len(STOCK_PRICE_FEATURES)}), Financial stmt ({len(FINANCIAL_STMT_FEATURES)}), Binary ({len(BINARY_FEATURES)}), prev_esg (1)")
print(f"Total features (Exp1): {X_exp1.shape[1]}")

print(f"\n{'Experiment':<35} {'7c-Acc':>8} {'7c-WF1':>8} {'3c-Acc':>8} {'3c-WF1':>8}")
print("-" * 75)

exp_summary = [
    ('Majority baseline', majority_7, 0, majority_3, 0),
    ('Exp5: prev_esg only', exp5_7['XGBoost']['accuracy'], exp5_7['XGBoost']['weighted_f1'],
     exp5_3['XGBoost']['accuracy'], exp5_3['XGBoost']['weighted_f1']),
    ('Exp4b: Stock price (no prev)', exp4b_7['XGBoost']['accuracy'], exp4b_7['XGBoost']['weighted_f1'],
     exp4b_3['XGBoost']['accuracy'], exp4b_3['XGBoost']['weighted_f1']),
    ('Exp4: Stock+Fin (no prev)', exp4_7['XGBoost']['accuracy'], exp4_7['XGBoost']['weighted_f1'],
     exp4_3['XGBoost']['accuracy'], exp4_3['XGBoost']['weighted_f1']),
    ('Exp2: Stock+prev_esg', exp2_7['XGBoost']['accuracy'], exp2_7['XGBoost']['weighted_f1'],
     exp2_3['XGBoost']['accuracy'], exp2_3['XGBoost']['weighted_f1']),
    ('Exp3: Fin+prev_esg', exp3_7['XGBoost']['accuracy'], exp3_7['XGBoost']['weighted_f1'],
     exp3_3['XGBoost']['accuracy'], exp3_3['XGBoost']['weighted_f1']),
    ('Exp1: All features', exp1_7['XGBoost']['accuracy'], exp1_7['XGBoost']['weighted_f1'],
     exp1_3['XGBoost']['accuracy'], exp1_3['XGBoost']['weighted_f1']),
]

for name, a7, w7, a3, w3 in exp_summary:
    print(f"  {name:<33} {a7:>8.4f} {w7:>8.4f} {a3:>8.4f} {w3:>8.4f}")

print(f"\nTemporal (Train 2022-23 → Test 2024-25):")
for m in ['XGBoost', 'LightGBM', 'RandomForest']:
    t7 = exp6_results['7-class'][m]
    t3 = exp6_results['3-class'][m]
    print(f"  {m:<20} 7c-WF1={t7['weighted_f1']:.4f}  3c-WF1={t3['weighted_f1']:.4f}")

print(f"\nNew Company (no prev_esg, XGBoost):")
print(f"  Stock+Fin: 7c-Acc={exp7_results['7-class']['XGBoost']['accuracy']:.4f}  3c-Acc={exp7_results['3-class']['XGBoost']['accuracy']:.4f}")

print(f"\nSub-component (best model WF1):")
for comp in exp8_results:
    best = max(exp8_results[comp].items(), key=lambda x: x[1]['weighted_f1'])
    print(f"  {comp}: {best[0]} ({best[1]['weighted_f1']:.4f})")

print(f"\nTop 5 SHAP features (7-class): {', '.join(feature_importance_shap['feature'].head(5).tolist())}")

print(f"\nFigures saved to: {FIG_DIR}/")
print(f"Results saved to: {RESULTS_DIR}/")
print("\n✅ ALL EXPERIMENTS COMPLETE!")
