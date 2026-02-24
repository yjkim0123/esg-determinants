"""
ESG Rating Prediction - Ablation Experiments & New Company Prediction
1) Without prev_esg: same 6 models, 5-fold CV
2) Leave-one-out ablation on top-10 features
3) New company prediction (companies with no previous ESG rating)
"""
import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings('ignore')

import os
import json
from collections import OrderedDict

from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, classification_report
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

# ─── Font setup ───────────────────────────────────────
def setup_korean_font():
    font_candidates = [
        '/System/Library/Fonts/AppleSDGothicNeo.ttc',
        '/System/Library/Fonts/Supplemental/AppleGothic.ttf',
        '/Library/Fonts/NanumGothic.ttf',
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

# ─── Grade Mapping (same as 04) ──────────────────────
GRADE_MAP = {'S': 6, 'A+': 5, 'A': 4, 'B+': 3, 'B': 2, 'C': 1, 'D': 0}
GRADE_LABELS_7 = ['D', 'C', 'B', 'B+', 'A', 'A+', 'S']

def to_3class(grade):
    if grade in ['S', 'A+', 'A']:
        return 'High'
    elif grade in ['B+', 'B']:
        return 'Medium'
    else:
        return 'Low'

CLASS3_MAP = {'High': 2, 'Medium': 1, 'Low': 0}
CLASS3_LABELS = ['Low', 'Medium', 'High']

# ─── Sector Grouping (same as 04) ────────────────────
SECTOR_GROUPS = {
    '제조': ['제조업', '제조'],
    '금융': ['금융', '보험', '은행', '증권', '캐피탈'],
    'IT': ['소프트웨어', '반도체', '전자부품', '컴퓨터', '통신', '정보'],
    '의약': ['의약', '의료', '바이오'],
    '화학': ['화학', '화합물'],
    '자동차': ['자동차'],
    '건설': ['건설', '건축'],
    '유통': ['도매', '소매', '유통', '편의점', '판매'],
    '에너지': ['에너지', '전기', '가스', '석유', '발전'],
    '식품': ['식품', '음료', '식료'],
    '철강': ['철강', '금속', '비철'],
    '기계': ['기계'],
    '운송': ['운송', '운수', '항공', '해운', '물류'],
    '서비스': ['서비스', '용역'],
    '미디어': ['방송', '영상', '출판', '게임', '엔터'],
    '섬유': ['섬유', '의류', '의복'],
}

def group_sector(sector_name):
    if pd.isna(sector_name) or sector_name == '':
        return 'Unknown'
    for group, keywords in SECTOR_GROUPS.items():
        for kw in keywords:
            if kw in str(sector_name):
                return group
    return 'Other'

# ─── Model definitions (same as 04) ──────────────────
def get_models():
    return OrderedDict([
        ('XGBoost', xgb.XGBClassifier(
            n_estimators=300, max_depth=6, learning_rate=0.1,
            subsample=0.8, colsample_bytree=0.8,
            use_label_encoder=False, eval_metric='mlogloss',
            random_state=42, n_jobs=-1, verbosity=0
        )),
        ('LightGBM', lgb.LGBMClassifier(
            n_estimators=300, max_depth=6, learning_rate=0.1,
            subsample=0.8, colsample_bytree=0.8,
            random_state=42, n_jobs=-1, verbose=-1
        )),
        ('RandomForest', RandomForestClassifier(
            n_estimators=300, max_depth=15, min_samples_leaf=5,
            random_state=42, n_jobs=-1
        )),
        ('SVM', Pipeline([
            ('scaler', StandardScaler()),
            ('svm', SVC(kernel='rbf', C=10, gamma='scale', random_state=42, cache_size=500))
        ])),
        ('MLP', Pipeline([
            ('scaler', StandardScaler()),
            ('mlp', MLPClassifier(
                hidden_layer_sizes=(128, 64), max_iter=300,
                early_stopping=True, random_state=42
            ))
        ])),
        ('LogisticRegression', Pipeline([
            ('scaler', StandardScaler()),
            ('lr', LogisticRegression(max_iter=1000, C=1.0, random_state=42))
        ])),
    ])

def _clone_model(name):
    return get_models()[name]


# ══════════════════════════════════════════════════════
#  DATA LOADING (same pipeline as 04)
# ══════════════════════════════════════════════════════
print("=" * 60)
print("LOADING DATA (same as 04_ml_experiments.py)")
print("=" * 60)

esg = pd.read_csv(f'{DATA_DIR}/kcgs_esg_ratings.csv')
fin = pd.read_csv(f'{DATA_DIR}/financial_features.csv')
sector_info = pd.read_csv(f'{DATA_DIR}/krx_sector_info.csv')

esg['stock_code'] = esg['stock_code'].astype(str).str.zfill(6)
fin['stock_code'] = fin['stock_code'].astype(str).str.zfill(6)
sector_info['Code'] = sector_info['Code'].astype(str).str.zfill(6)

esg = esg[esg['kcgs_esg'] != '-'].copy()

sector_info = sector_info.rename(columns={'Code': 'stock_code', 'Sector': 'sector_detail'})
sector_info['sector_group'] = sector_info['sector_detail'].apply(group_sector)

df = esg.merge(fin, on=['stock_code', 'year'], how='inner')
df = df.merge(sector_info[['stock_code', 'sector_group']].drop_duplicates('stock_code'),
              on='stock_code', how='left')
df['sector_group'] = df['sector_group'].fillna('Unknown')

df['log_market_cap'] = np.log1p(df['market_cap'])
df['sustainability_report'] = (df['sustainability_report'] == 'Y').astype(int)
df['governance_report'] = (df['governance_report'] == 'Y').astype(int)

df['kcgs_esg_num'] = df['kcgs_esg'].map(GRADE_MAP)
df = df.sort_values(['stock_code', 'year'])
df['prev_esg'] = df.groupby('stock_code')['kcgs_esg_num'].shift(1)

# Keep full df for new company analysis
df_all = df.copy()

# Standard dataset: with prev_esg (same as 04)
df_with_prev = df.dropna(subset=['prev_esg']).copy()

df_with_prev['target_7'] = df_with_prev['kcgs_esg_num'].astype(int)
df_with_prev['esg_3class'] = df_with_prev['kcgs_esg'].apply(to_3class)
df_with_prev['target_3'] = df_with_prev['esg_3class'].map(CLASS3_MAP).astype(int)

print(f"  Samples with prev_esg: {len(df_with_prev)}")
print(f"  Companies: {df_with_prev['stock_code'].nunique()}")

# ─── Features (same as 04) ───────────────────────────
NUMERIC_FEATURES = [
    'avg_close', 'avg_volume', 'price_std', 'price_return', 'volatility',
    'max_price', 'min_price', 'price_range', 'trading_days', 'avg_daily_amount',
    'market_cap', 'shares', 'log_market_cap',
    'sustainability_report', 'governance_report', 'prev_esg'
]

sector_dummies = pd.get_dummies(df_with_prev['sector_group'], prefix='sector')
X_numeric = df_with_prev[NUMERIC_FEATURES].copy()
X_full = pd.concat([X_numeric, sector_dummies], axis=1).fillna(0)
feature_names_full = list(X_full.columns)

y_7 = df_with_prev['target_7']
y_3 = df_with_prev['target_3']

print(f"  Full feature set: {len(feature_names_full)} features")


# ═══════════════════════════════════════════════════════
#  HELPER: run CV for a given X, y
# ═══════════════════════════════════════════════════════
def run_cv(X, y, n_splits=5, model_names=None):
    """Run 5-fold stratified CV for all (or selected) models. Returns dict."""
    results = {}
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    if model_names is None:
        model_names = list(get_models().keys())
    
    for name in model_names:
        accs, mf1s, wf1s = [], [], []
        for train_idx, test_idx in skf.split(X, y):
            X_tr, X_te = X.iloc[train_idx], X.iloc[test_idx]
            y_tr, y_te = y.iloc[train_idx], y.iloc[test_idx]
            model = _clone_model(name)
            model.fit(X_tr, y_tr)
            yp = model.predict(X_te)
            accs.append(accuracy_score(y_te, yp))
            mf1s.append(f1_score(y_te, yp, average='macro', zero_division=0))
            wf1s.append(f1_score(y_te, yp, average='weighted', zero_division=0))
        results[name] = {
            'accuracy': float(np.mean(accs)),
            'accuracy_std': float(np.std(accs)),
            'macro_f1': float(np.mean(mf1s)),
            'macro_f1_std': float(np.std(mf1s)),
            'weighted_f1': float(np.mean(wf1s)),
            'weighted_f1_std': float(np.std(wf1s)),
        }
    return results


# ══════════════════════════════════════════════════════
#  EXPERIMENT 1: Without prev_esg
# ══════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("EXPERIMENT 1: WITHOUT prev_esg")
print("=" * 60)

# Remove prev_esg from features
cols_no_prev = [c for c in X_full.columns if c != 'prev_esg']
X_no_prev = X_full[cols_no_prev].copy()
print(f"  Features without prev_esg: {len(cols_no_prev)}")

print("\n--- 7-Class without prev_esg ---")
results_no_prev_7 = run_cv(X_no_prev, y_7)
for m, r in results_no_prev_7.items():
    print(f"  {m:<20} Acc={r['accuracy']:.4f}±{r['accuracy_std']:.4f}  "
          f"MF1={r['macro_f1']:.4f}  WF1={r['weighted_f1']:.4f}")

print("\n--- 3-Class without prev_esg ---")
results_no_prev_3 = run_cv(X_no_prev, y_3)
for m, r in results_no_prev_3.items():
    print(f"  {m:<20} Acc={r['accuracy']:.4f}±{r['accuracy_std']:.4f}  "
          f"MF1={r['macro_f1']:.4f}  WF1={r['weighted_f1']:.4f}")

# Also get confusion matrix for best model without prev_esg
best_no_prev_7 = max(results_no_prev_7, key=lambda k: results_no_prev_7[k]['weighted_f1'])
best_no_prev_3 = max(results_no_prev_3, key=lambda k: results_no_prev_3[k]['weighted_f1'])

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
all_yt7, all_yp7 = [], []
for train_idx, test_idx in skf.split(X_no_prev, y_7):
    m = _clone_model(best_no_prev_7)
    m.fit(X_no_prev.iloc[train_idx], y_7.iloc[train_idx])
    yp = m.predict(X_no_prev.iloc[test_idx])
    all_yt7.extend(y_7.iloc[test_idx].tolist())
    all_yp7.extend(yp.tolist())
cm_no_prev_7 = confusion_matrix(all_yt7, all_yp7)
report_no_prev_7 = classification_report(all_yt7, all_yp7,
    labels=sorted(set(all_yt7) | set(all_yp7)),
    target_names=[GRADE_LABELS_7[i] for i in sorted(set(all_yt7) | set(all_yp7))])

all_yt3, all_yp3 = [], []
for train_idx, test_idx in skf.split(X_no_prev, y_3):
    m = _clone_model(best_no_prev_3)
    m.fit(X_no_prev.iloc[train_idx], y_3.iloc[train_idx])
    yp = m.predict(X_no_prev.iloc[test_idx])
    all_yt3.extend(y_3.iloc[test_idx].tolist())
    all_yp3.extend(yp.tolist())
cm_no_prev_3 = confusion_matrix(all_yt3, all_yp3)
report_no_prev_3 = classification_report(all_yt3, all_yp3, target_names=CLASS3_LABELS)

print(f"\n  Best 7-class (no prev_esg): {best_no_prev_7}")
print(report_no_prev_7)
print(f"\n  Best 3-class (no prev_esg): {best_no_prev_3}")
print(report_no_prev_3)


# ══════════════════════════════════════════════════════
#  EXPERIMENT 2: Leave-One-Out Ablation (Top 10 Features)
# ══════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("EXPERIMENT 2: LEAVE-ONE-OUT ABLATION (Top 10 Features)")
print("=" * 60)

# Load SHAP importance to determine top 10
shap_df = pd.read_csv(f'{RESULTS_DIR}/shap_feature_importance.csv')
top10_features = shap_df['feature'].head(10).tolist()
print(f"  Top 10 features: {top10_features}")

# Use only tree-based models for speed (most relevant for the paper)
ablation_models = ['XGBoost', 'LightGBM', 'RandomForest']

ablation_results = {}
# Baseline (all features)
print("\n  [Baseline] All features...")
baseline_7 = run_cv(X_full, y_7, model_names=ablation_models)
baseline_3 = run_cv(X_full, y_3, model_names=ablation_models)
ablation_results['baseline'] = {'7class': baseline_7, '3class': baseline_3}

for feat in top10_features:
    print(f"  [Ablation] Removing: {feat}...")
    cols_minus = [c for c in X_full.columns if c != feat]
    X_minus = X_full[cols_minus]
    r7 = run_cv(X_minus, y_7, model_names=ablation_models)
    r3 = run_cv(X_minus, y_3, model_names=ablation_models)
    ablation_results[f'without_{feat}'] = {'7class': r7, '3class': r3}


# ══════════════════════════════════════════════════════
#  EXPERIMENT 3: New Company Prediction
# ══════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("EXPERIMENT 3: NEW COMPANY PREDICTION")
print("=" * 60)

# New companies = rows where prev_esg is NaN (first rating year)
df_new = df_all[df_all['prev_esg'].isna()].copy()
df_new['target_7'] = df_new['kcgs_esg_num'].astype(int)
df_new['esg_3class'] = df_new['kcgs_esg'].apply(to_3class)
df_new['target_3'] = df_new['esg_3class'].map(CLASS3_MAP).astype(int)

print(f"  New company samples (no prev_esg): {len(df_new)}")
print(f"  New companies: {df_new['stock_code'].nunique()}")
print(f"  Year distribution: {df_new['year'].value_counts().sort_index().to_dict()}")

# Features WITHOUT prev_esg (since they don't have it)
NUMERIC_NO_PREV = [f for f in NUMERIC_FEATURES if f != 'prev_esg']

# We need consistent sector dummies - use same columns as X_full minus prev_esg
# Build features for new companies
X_new_numeric = df_new[NUMERIC_NO_PREV].copy()
sector_dummies_new = pd.get_dummies(df_new['sector_group'], prefix='sector')
X_new = pd.concat([X_new_numeric, sector_dummies_new], axis=1).fillna(0)

# Ensure same columns as X_no_prev
for c in cols_no_prev:
    if c not in X_new.columns:
        X_new[c] = 0
X_new = X_new[cols_no_prev]

y_new_7 = df_new['target_7']
y_new_3 = df_new['target_3']

print(f"  New company 7-class dist: {y_new_7.value_counts().sort_index().to_dict()}")
print(f"  New company 3-class dist: {y_new_3.value_counts().sort_index().to_dict()}")

# Strategy A: Train on all existing companies (with prev) but WITHOUT prev_esg feature,
#             test on new companies
print("\n  Strategy: Train on existing companies (no prev_esg), predict new companies")
new_company_results = {}

for name in get_models():
    model = _clone_model(name)
    
    # Train on existing data without prev_esg
    model.fit(X_no_prev, y_7)
    yp7 = model.predict(X_new)
    acc7 = accuracy_score(y_new_7, yp7)
    mf17 = f1_score(y_new_7, yp7, average='macro', zero_division=0)
    wf17 = f1_score(y_new_7, yp7, average='weighted', zero_division=0)
    
    model3 = _clone_model(name)
    model3.fit(X_no_prev, y_3)
    yp3 = model3.predict(X_new)
    acc3 = accuracy_score(y_new_3, yp3)
    mf13 = f1_score(y_new_3, yp3, average='macro', zero_division=0)
    wf13 = f1_score(y_new_3, yp3, average='weighted', zero_division=0)
    
    new_company_results[name] = {
        '7class': {'accuracy': float(acc7), 'macro_f1': float(mf17), 'weighted_f1': float(wf17)},
        '3class': {'accuracy': float(acc3), 'macro_f1': float(mf13), 'weighted_f1': float(wf13)},
    }
    print(f"  {name:<20} 7-class Acc={acc7:.4f} WF1={wf17:.4f}  |  3-class Acc={acc3:.4f} WF1={wf13:.4f}")

# Confusion matrix for best new company model
best_new_7 = max(new_company_results, key=lambda k: new_company_results[k]['7class']['weighted_f1'])
best_new_3 = max(new_company_results, key=lambda k: new_company_results[k]['3class']['weighted_f1'])

m7 = _clone_model(best_new_7)
m7.fit(X_no_prev, y_7)
yp_new_7 = m7.predict(X_new)
cm_new_7 = confusion_matrix(y_new_7, yp_new_7)
report_new_7 = classification_report(y_new_7, yp_new_7,
    labels=sorted(set(y_new_7.tolist()) | set(yp_new_7.tolist())),
    target_names=[GRADE_LABELS_7[i] for i in sorted(set(y_new_7.tolist()) | set(yp_new_7.tolist()))])

m3 = _clone_model(best_new_3)
m3.fit(X_no_prev, y_3)
yp_new_3 = m3.predict(X_new)
cm_new_3 = confusion_matrix(y_new_3, yp_new_3)
report_new_3 = classification_report(y_new_3, yp_new_3, target_names=CLASS3_LABELS)

print(f"\n  Best new company 7-class model: {best_new_7}")
print(report_new_7)
print(f"\n  Best new company 3-class model: {best_new_3}")
print(report_new_3)


# Strategy B: Cross-validation on NEW companies only (tree-based models only for speed)
print("\n  Strategy B: 5-fold CV on new company data only (tree-based models)")
new_cv_results = {}
if len(df_new) >= 50:
    tree_models = ['XGBoost', 'LightGBM', 'RandomForest']
    new_cv_7 = run_cv(X_new, y_new_7, model_names=tree_models)
    new_cv_3 = run_cv(X_new, y_new_3, model_names=tree_models)
    new_cv_results = {'7class': new_cv_7, '3class': new_cv_3}
    print("\n  New company CV results:")
    for name in new_cv_7:
        print(f"    {name:<20} 7-class Acc={new_cv_7[name]['accuracy']:.4f} WF1={new_cv_7[name]['weighted_f1']:.4f}  |  "
              f"3-class Acc={new_cv_3[name]['accuracy']:.4f} WF1={new_cv_3[name]['weighted_f1']:.4f}")
else:
    print(f"  Only {len(df_new)} new company samples - skipping CV")


# ══════════════════════════════════════════════════════
#  SAVE RESULTS
# ══════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("SAVING RESULTS")
print("=" * 60)

# Ablation results
ablation_output = {
    'without_prev_esg': {
        '7class': results_no_prev_7,
        '3class': results_no_prev_3,
        'best_model_7class': best_no_prev_7,
        'best_model_3class': best_no_prev_3,
        'classification_report_7class': report_no_prev_7,
        'classification_report_3class': report_no_prev_3,
    },
    'leave_one_out': ablation_results,
    'top10_features': top10_features,
    'performance_drop': {},
}

# Compute performance drop for each ablated feature
for feat in top10_features:
    key = f'without_{feat}'
    drop_7 = {}
    drop_3 = {}
    for m in ablation_models:
        base_acc_7 = ablation_results['baseline']['7class'][m]['accuracy']
        abl_acc_7 = ablation_results[key]['7class'][m]['accuracy']
        base_acc_3 = ablation_results['baseline']['3class'][m]['accuracy']
        abl_acc_3 = ablation_results[key]['3class'][m]['accuracy']
        drop_7[m] = {
            'accuracy_drop': float(base_acc_7 - abl_acc_7),
            'accuracy_drop_pct': float((base_acc_7 - abl_acc_7) / base_acc_7 * 100),
        }
        drop_3[m] = {
            'accuracy_drop': float(base_acc_3 - abl_acc_3),
            'accuracy_drop_pct': float((base_acc_3 - abl_acc_3) / base_acc_3 * 100),
        }
    ablation_output['performance_drop'][feat] = {'7class': drop_7, '3class': drop_3}

with open(f'{RESULTS_DIR}/ablation_results.json', 'w') as f:
    json.dump(ablation_output, f, indent=2, ensure_ascii=False)
print(f"  Saved: {RESULTS_DIR}/ablation_results.json")

# New company results
new_company_output = {
    'dataset': {
        'total_new_samples': len(df_new),
        'new_companies': int(df_new['stock_code'].nunique()),
        'year_distribution': {str(k): int(v) for k, v in df_new['year'].value_counts().sort_index().items()},
        'grade_distribution_7': {str(k): int(v) for k, v in y_new_7.value_counts().sort_index().items()},
        'grade_distribution_3': {str(k): int(v) for k, v in y_new_3.value_counts().sort_index().items()},
    },
    'train_on_existing_predict_new': new_company_results,
    'best_model_7class': best_new_7,
    'best_model_3class': best_new_3,
    'classification_report_7class': report_new_7,
    'classification_report_3class': report_new_3,
}
if new_cv_results:
    new_company_output['cv_on_new_companies'] = new_cv_results

with open(f'{RESULTS_DIR}/new_company_results.json', 'w') as f:
    json.dump(new_company_output, f, indent=2, ensure_ascii=False)
print(f"  Saved: {RESULTS_DIR}/new_company_results.json")


# ══════════════════════════════════════════════════════
#  GENERATE FIGURES
# ══════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("GENERATING FIGURES")
print("=" * 60)

# ─── Figure: Ablation Comparison ──────────────────────
print("  [1/2] Ablation comparison bar chart...")

fig, axes = plt.subplots(1, 2, figsize=(18, 8))

# Compute average accuracy drop across ablation models for each feature
feat_labels = []
drops_7 = []
drops_3 = []
for feat in top10_features:
    feat_labels.append(feat)
    key = f'without_{feat}'
    # Average drop across models
    d7 = np.mean([ablation_results['baseline']['7class'][m]['accuracy'] -
                   ablation_results[key]['7class'][m]['accuracy']
                   for m in ablation_models])
    d3 = np.mean([ablation_results['baseline']['3class'][m]['accuracy'] -
                   ablation_results[key]['3class'][m]['accuracy']
                   for m in ablation_models])
    drops_7.append(d7 * 100)  # Convert to percentage
    drops_3.append(d3 * 100)

# Sort by 7-class drop
sort_idx = np.argsort(drops_7)[::-1]
feat_sorted = [feat_labels[i] for i in sort_idx]
drops_7_sorted = [drops_7[i] for i in sort_idx]
drops_3_sorted = [drops_3[i] for i in sort_idx]

x = np.arange(len(feat_sorted))
width = 0.35

# 7-class panel
colors_7 = ['#e74c3c' if d > 0 else '#2ecc71' for d in drops_7_sorted]
bars7 = axes[0].bar(x, drops_7_sorted, width, color=colors_7, edgecolor='black', linewidth=0.5)
axes[0].set_xlabel('Removed Feature', fontsize=12)
axes[0].set_ylabel('Accuracy Drop (%)', fontsize=12)
axes[0].set_title('7-Class: Impact of Feature Removal', fontsize=14)
axes[0].set_xticks(x)
axes[0].set_xticklabels(feat_sorted, rotation=45, ha='right', fontsize=9)
axes[0].axhline(y=0, color='black', linewidth=0.5, linestyle='--')
axes[0].grid(axis='y', alpha=0.3)
for bar, val in zip(bars7, drops_7_sorted):
    axes[0].text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.1,
                 f'{val:.1f}%', ha='center', va='bottom', fontsize=8)

# 3-class panel
colors_3 = ['#e74c3c' if d > 0 else '#2ecc71' for d in drops_3_sorted]
bars3 = axes[1].bar(x, drops_3_sorted, width, color=colors_3, edgecolor='black', linewidth=0.5)
axes[1].set_xlabel('Removed Feature', fontsize=12)
axes[1].set_ylabel('Accuracy Drop (%)', fontsize=12)
axes[1].set_title('3-Class: Impact of Feature Removal', fontsize=14)
axes[1].set_xticks(x)
axes[1].set_xticklabels(feat_sorted, rotation=45, ha='right', fontsize=9)
axes[1].axhline(y=0, color='black', linewidth=0.5, linestyle='--')
axes[1].grid(axis='y', alpha=0.3)
for bar, val in zip(bars3, drops_3_sorted):
    axes[1].text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.1,
                 f'{val:.1f}%', ha='center', va='bottom', fontsize=8)

plt.tight_layout()
plt.savefig(f'{FIG_DIR}/ablation_comparison.png', dpi=300, bbox_inches='tight')
plt.close()
print(f"    Saved: {FIG_DIR}/ablation_comparison.png")

# ─── Figure: With vs Without prev_esg ────────────────
print("  [2/2] With vs Without prev_esg comparison...")

fig, axes = plt.subplots(1, 2, figsize=(16, 6))

# Load original results for comparison
with open(f'{RESULTS_DIR}/experiment_summary.json', 'r') as f:
    orig_summary = json.load(f)

model_names = list(results_no_prev_7.keys())
x = np.arange(len(model_names))
width = 0.35

# 7-class
acc_with = [orig_summary['cv_results_7class'][m]['accuracy'] for m in model_names]
acc_without = [results_no_prev_7[m]['accuracy'] for m in model_names]

axes[0].bar(x - width/2, acc_with, width, label='With prev_esg', color='#3498db',
            edgecolor='black', linewidth=0.5)
axes[0].bar(x + width/2, acc_without, width, label='Without prev_esg', color='#e74c3c',
            edgecolor='black', linewidth=0.5)
axes[0].set_xlabel('Model')
axes[0].set_ylabel('Accuracy')
axes[0].set_title('7-Class: With vs Without prev_esg')
axes[0].set_xticks(x)
axes[0].set_xticklabels(model_names, rotation=30, ha='right')
axes[0].legend()
axes[0].set_ylim(0, 0.8)
axes[0].grid(axis='y', alpha=0.3)

# 3-class
acc_with_3 = [orig_summary['cv_results_3class'][m]['accuracy'] for m in model_names]
acc_without_3 = [results_no_prev_3[m]['accuracy'] for m in model_names]

axes[1].bar(x - width/2, acc_with_3, width, label='With prev_esg', color='#3498db',
            edgecolor='black', linewidth=0.5)
axes[1].bar(x + width/2, acc_without_3, width, label='Without prev_esg', color='#e74c3c',
            edgecolor='black', linewidth=0.5)
axes[1].set_xlabel('Model')
axes[1].set_ylabel('Accuracy')
axes[1].set_title('3-Class: With vs Without prev_esg')
axes[1].set_xticks(x)
axes[1].set_xticklabels(model_names, rotation=30, ha='right')
axes[1].legend()
axes[1].set_ylim(0, 1.0)
axes[1].grid(axis='y', alpha=0.3)

plt.tight_layout()
plt.savefig(f'{FIG_DIR}/ablation_prev_esg_comparison.png', dpi=300, bbox_inches='tight')
plt.close()
print(f"    Saved: {FIG_DIR}/ablation_prev_esg_comparison.png")


# ─── Summary ──────────────────────────────────────────
print("\n" + "=" * 60)
print("ABLATION EXPERIMENT SUMMARY")
print("=" * 60)

print(f"\n1. Without prev_esg:")
print(f"   Best 7-class: {best_no_prev_7} Acc={results_no_prev_7[best_no_prev_7]['accuracy']:.4f}")
print(f"   Best 3-class: {best_no_prev_3} Acc={results_no_prev_3[best_no_prev_3]['accuracy']:.4f}")
print(f"   vs With prev_esg: 7-class={orig_summary['cv_results_7class']['XGBoost']['accuracy']:.4f}, "
      f"3-class={orig_summary['cv_results_3class']['XGBoost']['accuracy']:.4f}")

print(f"\n2. Leave-one-out ablation (avg accuracy drop across XGB/LGBM/RF):")
for feat, d7, d3 in zip(feat_sorted, drops_7_sorted, drops_3_sorted):
    print(f"   {feat:<25} 7-class: {d7:+.2f}%  3-class: {d3:+.2f}%")

print(f"\n3. New company prediction:")
print(f"   Samples: {len(df_new)}, Companies: {df_new['stock_code'].nunique()}")
print(f"   Best 7-class: {best_new_7} Acc={new_company_results[best_new_7]['7class']['accuracy']:.4f}")
print(f"   Best 3-class: {best_new_3} Acc={new_company_results[best_new_3]['3class']['accuracy']:.4f}")

print("\n✅ ALL ABLATION EXPERIMENTS COMPLETE!")
