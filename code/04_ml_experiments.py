"""
ESG Rating Prediction - ML Experiments
Comprehensive analysis with multiple models, SHAP, sub-component analysis, temporal validation
"""
import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings('ignore')

import os
import json
from collections import OrderedDict

from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import (accuracy_score, f1_score, confusion_matrix,
                             classification_report, make_scorer)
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

# Try to use Korean font
def setup_korean_font():
    """Setup Korean font for matplotlib"""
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
            print(f"  Using Korean font: {prop.get_name()}")
            return True
    # fallback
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

# ─── Grade Mapping ────────────────────────────────────
GRADE_MAP = {'S': 6, 'A+': 5, 'A': 4, 'B+': 3, 'B': 2, 'C': 1, 'D': 0}
GRADE_LABELS_7 = ['D', 'C', 'B', 'B+', 'A', 'A+', 'S']

# 3-class mapping
def to_3class(grade):
    if grade in ['S', 'A+', 'A']:
        return 'High'
    elif grade in ['B+', 'B']:
        return 'Medium'
    else:  # C, D
        return 'Low'

CLASS3_MAP = {'High': 2, 'Medium': 1, 'Low': 0}
CLASS3_LABELS = ['Low', 'Medium', 'High']

# ─── Sector Grouping ─────────────────────────────────
# Group 162 fine-grained sectors into broader categories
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


# ══════════════════════════════════════════════════════
#  1. DATA LOADING & MERGING
# ══════════════════════════════════════════════════════
print("=" * 60)
print("1. LOADING DATA")
print("=" * 60)

esg = pd.read_csv(f'{DATA_DIR}/kcgs_esg_ratings.csv')
fin = pd.read_csv(f'{DATA_DIR}/financial_features.csv')
sector_info = pd.read_csv(f'{DATA_DIR}/krx_sector_info.csv')

# Fix stock_code types
esg['stock_code'] = esg['stock_code'].astype(str).str.zfill(6)
fin['stock_code'] = fin['stock_code'].astype(str).str.zfill(6)
sector_info['Code'] = sector_info['Code'].astype(str).str.zfill(6)

print(f"  ESG: {esg.shape}")
print(f"  Financial: {fin.shape}")
print(f"  Sector info: {sector_info.shape}")

# Remove ESG entries with '-' grade
esg = esg[esg['kcgs_esg'] != '-'].copy()
print(f"  ESG after removing '-': {esg.shape}")

# Add sector from KRX-DESC
sector_info = sector_info.rename(columns={'Code': 'stock_code', 'Sector': 'sector_detail'})
sector_info['sector_group'] = sector_info['sector_detail'].apply(group_sector)

# Merge ESG + Financial
df = esg.merge(fin, on=['stock_code', 'year'], how='inner')
print(f"  After ESG-Financial merge: {df.shape}")

# Add sector info
df = df.merge(sector_info[['stock_code', 'sector_group']].drop_duplicates('stock_code'),
              on='stock_code', how='left')
df['sector_group'] = df['sector_group'].fillna('Unknown')
print(f"  After adding sector: {df.shape}")
print(f"  Sector distribution:\n{df['sector_group'].value_counts()}")

# ─── Create log_market_cap ────────────────────────────
df['log_market_cap'] = np.log1p(df['market_cap'])

# ─── Binary encode reports ────────────────────────────
df['sustainability_report'] = (df['sustainability_report'] == 'Y').astype(int)
df['governance_report'] = (df['governance_report'] == 'Y').astype(int)

# ─── Previous year ESG rating ────────────────────────
df['kcgs_esg_num'] = df['kcgs_esg'].map(GRADE_MAP)
df = df.sort_values(['stock_code', 'year'])
df['prev_esg'] = df.groupby('stock_code')['kcgs_esg_num'].shift(1)

# For sub-component previous year
for comp in ['kcgs_env', 'kcgs_soc', 'kcgs_gov']:
    df[f'{comp}_num'] = df[comp].map(GRADE_MAP)
    df[f'prev_{comp}'] = df.groupby('stock_code')[f'{comp}_num'].shift(1)

# Drop rows without previous year ESG (first year for each company)
df_with_prev = df.dropna(subset=['prev_esg']).copy()
print(f"  After adding prev_esg (dropping first year): {df_with_prev.shape}")

# ─── Map targets ──────────────────────────────────────
df_with_prev['target_7'] = df_with_prev['kcgs_esg_num'].astype(int)
df_with_prev['esg_3class'] = df_with_prev['kcgs_esg'].apply(to_3class)
df_with_prev['target_3'] = df_with_prev['esg_3class'].map(CLASS3_MAP).astype(int)

# Sub-component targets
for comp in ['kcgs_env', 'kcgs_soc', 'kcgs_gov']:
    df_with_prev[f'target_{comp}'] = df_with_prev[f'{comp}_num'].astype(int)

print(f"\n  7-class distribution:")
print(f"  {df_with_prev['target_7'].value_counts().sort_index().to_dict()}")
print(f"  3-class distribution:")
print(f"  {df_with_prev['target_3'].value_counts().sort_index().to_dict()}")

# ══════════════════════════════════════════════════════
#  2. FEATURE ENGINEERING
# ══════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("2. FEATURE ENGINEERING")
print("=" * 60)

NUMERIC_FEATURES = [
    'avg_close', 'avg_volume', 'price_std', 'price_return', 'volatility',
    'max_price', 'min_price', 'price_range', 'trading_days', 'avg_daily_amount',
    'market_cap', 'shares', 'log_market_cap',
    'sustainability_report', 'governance_report', 'prev_esg'
]

# One-hot encode sector
sector_dummies = pd.get_dummies(df_with_prev['sector_group'], prefix='sector')
print(f"  Sector one-hot columns: {list(sector_dummies.columns)}")

X_numeric = df_with_prev[NUMERIC_FEATURES].copy()
X = pd.concat([X_numeric, sector_dummies], axis=1)

# Fill any remaining NaN with 0
X = X.fillna(0)

feature_names = list(X.columns)
print(f"  Total features: {len(feature_names)}")
print(f"  Features: {feature_names}")


# ══════════════════════════════════════════════════════
#  3. MODEL DEFINITIONS
# ══════════════════════════════════════════════════════
def get_models():
    """Return dictionary of model name -> model instance"""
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
            ('svm', SVC(kernel='rbf', C=10, gamma='scale', random_state=42))
        ])),
        ('MLP', Pipeline([
            ('scaler', StandardScaler()),
            ('mlp', MLPClassifier(
                hidden_layer_sizes=(256, 128, 64), max_iter=500,
                early_stopping=True, random_state=42
            ))
        ])),
        ('LogisticRegression', Pipeline([
            ('scaler', StandardScaler()),
            ('lr', LogisticRegression(
                max_iter=1000,
                C=1.0, random_state=42
            ))
        ])),
    ])


# ══════════════════════════════════════════════════════
#  4. CROSS-VALIDATION EXPERIMENTS
# ══════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("3. 5-FOLD STRATIFIED CROSS-VALIDATION")
print("=" * 60)

def run_cv_experiment(X, y, class_labels, label_name, n_splits=5):
    """Run 5-fold stratified CV for all models"""
    results = {}
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    
    models = get_models()
    
    for name, model in models.items():
        print(f"  Running {name}...")
        
        accs, macro_f1s, weighted_f1s = [], [], []
        
        for fold, (train_idx, test_idx) in enumerate(skf.split(X, y)):
            X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
            y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
            
            model_clone = _clone_model(name)
            model_clone.fit(X_train, y_train)
            y_pred = model_clone.predict(X_test)
            
            accs.append(accuracy_score(y_test, y_pred))
            macro_f1s.append(f1_score(y_test, y_pred, average='macro', zero_division=0))
            weighted_f1s.append(f1_score(y_test, y_pred, average='weighted', zero_division=0))
        
        results[name] = {
            'accuracy': np.mean(accs),
            'accuracy_std': np.std(accs),
            'macro_f1': np.mean(macro_f1s),
            'macro_f1_std': np.std(macro_f1s),
            'weighted_f1': np.mean(weighted_f1s),
            'weighted_f1_std': np.std(weighted_f1s),
        }
        print(f"    Acc: {results[name]['accuracy']:.4f} ± {results[name]['accuracy_std']:.4f}  "
              f"Macro-F1: {results[name]['macro_f1']:.4f} ± {results[name]['macro_f1_std']:.4f}  "
              f"Weighted-F1: {results[name]['weighted_f1']:.4f} ± {results[name]['weighted_f1_std']:.4f}")
    
    return results


def _clone_model(name):
    """Create a fresh model instance"""
    return get_models()[name]


# ─── 7-class classification ──────────────────────────
print("\n--- 7-Class Classification (D/C/B/B+/A/A+/S) ---")
y_7 = df_with_prev['target_7']
results_7 = run_cv_experiment(X, y_7, GRADE_LABELS_7, '7-class')

# ─── 3-class classification ──────────────────────────
print("\n--- 3-Class Classification (Low/Medium/High) ---")
y_3 = df_with_prev['target_3']
results_3 = run_cv_experiment(X, y_3, CLASS3_LABELS, '3-class')


# ══════════════════════════════════════════════════════
#  5. BEST MODEL - FULL TRAINING + CONFUSION MATRIX
# ══════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("4. BEST MODEL ANALYSIS")
print("=" * 60)

# Find best model by weighted F1 on 7-class
best_7_name = max(results_7, key=lambda k: results_7[k]['weighted_f1'])
best_3_name = max(results_3, key=lambda k: results_3[k]['weighted_f1'])
print(f"  Best 7-class model: {best_7_name} (Weighted-F1: {results_7[best_7_name]['weighted_f1']:.4f})")
print(f"  Best 3-class model: {best_3_name} (Weighted-F1: {results_3[best_3_name]['weighted_f1']:.4f})")

# Train best model on full data for confusion matrix (using last fold's test set for illustration)
# Actually, let's use one specific split for the confusion matrix
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

# 7-class confusion matrix
best_7_model = _clone_model(best_7_name)
all_y_true_7, all_y_pred_7 = [], []
for train_idx, test_idx in skf.split(X, y_7):
    best_7_model_fold = _clone_model(best_7_name)
    best_7_model_fold.fit(X.iloc[train_idx], y_7.iloc[train_idx])
    preds = best_7_model_fold.predict(X.iloc[test_idx])
    all_y_true_7.extend(y_7.iloc[test_idx].tolist())
    all_y_pred_7.extend(preds.tolist())

cm_7 = confusion_matrix(all_y_true_7, all_y_pred_7)
print(f"\n  7-Class Confusion Matrix ({best_7_name}):")
print(f"  {cm_7}")

# Classification report
existing_classes_7 = sorted(set(all_y_true_7) | set(all_y_pred_7))
existing_labels_7 = [GRADE_LABELS_7[i] for i in existing_classes_7]
report_7 = classification_report(all_y_true_7, all_y_pred_7,
                                  labels=existing_classes_7,
                                  target_names=existing_labels_7)
print(f"\n  Classification Report (7-class):\n{report_7}")

# 3-class confusion matrix
all_y_true_3, all_y_pred_3 = [], []
for train_idx, test_idx in skf.split(X, y_3):
    best_3_model_fold = _clone_model(best_3_name)
    best_3_model_fold.fit(X.iloc[train_idx], y_3.iloc[train_idx])
    preds = best_3_model_fold.predict(X.iloc[test_idx])
    all_y_true_3.extend(y_3.iloc[test_idx].tolist())
    all_y_pred_3.extend(preds.tolist())

cm_3 = confusion_matrix(all_y_true_3, all_y_pred_3)
report_3 = classification_report(all_y_true_3, all_y_pred_3,
                                  target_names=CLASS3_LABELS)
print(f"\n  3-Class Confusion Matrix ({best_3_name}):")
print(f"  {cm_3}")
print(f"\n  Classification Report (3-class):\n{report_3}")


# ══════════════════════════════════════════════════════
#  6. SHAP ANALYSIS
# ══════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("5. SHAP ANALYSIS")
print("=" * 60)

import shap

# Train best tree-based model on full data for SHAP
# Use XGBoost or LightGBM for SHAP (tree-based is more efficient)
shap_model_name = best_7_name if best_7_name in ['XGBoost', 'LightGBM', 'RandomForest'] else 'XGBoost'
print(f"  SHAP model: {shap_model_name}")

shap_model = _clone_model(shap_model_name)
shap_model.fit(X, y_7)

if shap_model_name in ['XGBoost', 'LightGBM']:
    explainer = shap.TreeExplainer(shap_model)
    shap_values = explainer.shap_values(X)
elif shap_model_name == 'RandomForest':
    explainer = shap.TreeExplainer(shap_model)
    shap_values = explainer.shap_values(X)

# For multi-class, shap_values is a list of arrays (one per class)
# We'll compute mean absolute SHAP across all classes
if isinstance(shap_values, list):
    shap_mean = np.mean([np.abs(sv) for sv in shap_values], axis=0)
else:
    shap_mean = np.abs(shap_values)
    if shap_mean.ndim == 3:
        shap_mean = np.mean(shap_mean, axis=2)

feature_importance_shap = pd.DataFrame({
    'feature': feature_names,
    'mean_abs_shap': np.mean(shap_mean, axis=0)
}).sort_values('mean_abs_shap', ascending=False)

print(f"\n  Top 15 features by SHAP importance:")
print(feature_importance_shap.head(15).to_string(index=False))

# Save SHAP values
feature_importance_shap.to_csv(f'{RESULTS_DIR}/shap_feature_importance.csv', index=False)


# ══════════════════════════════════════════════════════
#  7. SUB-COMPONENT ANALYSIS (E, S, G)
# ══════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("6. SUB-COMPONENT ANALYSIS (E, S, G)")
print("=" * 60)

subcomp_results = {}
for comp, comp_label in [('kcgs_env', 'Environment'), ('kcgs_soc', 'Social'), ('kcgs_gov', 'Governance')]:
    print(f"\n  --- {comp_label} ({comp}) ---")
    
    # Build features with prev component rating
    X_comp = X.copy()
    X_comp['prev_component'] = df_with_prev[f'prev_{comp}'].fillna(0)
    y_comp = df_with_prev[f'target_{comp}']
    
    # Remove rows where target is NaN (shouldn't happen but safety check)
    valid = y_comp.notna()
    X_comp = X_comp[valid]
    y_comp = y_comp[valid].astype(int)
    
    # Run CV with best-performing model type
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    comp_model_results = {}
    
    for model_name in ['XGBoost', 'LightGBM', 'RandomForest']:
        accs, macro_f1s, weighted_f1s = [], [], []
        for train_idx, test_idx in skf.split(X_comp, y_comp):
            model = _clone_model(model_name)
            model.fit(X_comp.iloc[train_idx], y_comp.iloc[train_idx])
            y_pred = model.predict(X_comp.iloc[test_idx])
            accs.append(accuracy_score(y_comp.iloc[test_idx], y_pred))
            macro_f1s.append(f1_score(y_comp.iloc[test_idx], y_pred, average='macro', zero_division=0))
            weighted_f1s.append(f1_score(y_comp.iloc[test_idx], y_pred, average='weighted', zero_division=0))
        
        comp_model_results[model_name] = {
            'accuracy': np.mean(accs),
            'macro_f1': np.mean(macro_f1s),
            'weighted_f1': np.mean(weighted_f1s),
        }
        print(f"    {model_name}: Acc={np.mean(accs):.4f}, Macro-F1={np.mean(macro_f1s):.4f}, Weighted-F1={np.mean(weighted_f1s):.4f}")
    
    subcomp_results[comp_label] = comp_model_results


# ══════════════════════════════════════════════════════
#  8. TEMPORAL SPLIT (Train 2020-2023, Test 2024-2025)
# ══════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("7. TEMPORAL SPLIT (Train 2020-2023, Test 2024-2025)")
print("=" * 60)

# Note: We need prev_esg so first available training year is 2021
# (2020 data has no prev year). But we already dropped those.
train_mask = df_with_prev['year'].isin([2021, 2022, 2023])
test_mask = df_with_prev['year'].isin([2024, 2025])

X_train_t = X[train_mask].copy()
X_test_t = X[test_mask].copy()
y_train_7t = y_7[train_mask].copy()
y_test_7t = y_7[test_mask].copy()
y_train_3t = y_3[train_mask].copy()
y_test_3t = y_3[test_mask].copy()

print(f"  Train (2021-2023): {X_train_t.shape[0]} samples")
print(f"  Test  (2024-2025): {X_test_t.shape[0]} samples")
print(f"  Train 7-class dist: {y_train_7t.value_counts().sort_index().to_dict()}")
print(f"  Test  7-class dist: {y_test_7t.value_counts().sort_index().to_dict()}")

temporal_results = {'7-class': {}, '3-class': {}}

for name in get_models():
    model = _clone_model(name)
    
    # 7-class
    model.fit(X_train_t, y_train_7t)
    y_pred_7 = model.predict(X_test_t)
    acc_7 = accuracy_score(y_test_7t, y_pred_7)
    mf1_7 = f1_score(y_test_7t, y_pred_7, average='macro', zero_division=0)
    wf1_7 = f1_score(y_test_7t, y_pred_7, average='weighted', zero_division=0)
    
    temporal_results['7-class'][name] = {
        'accuracy': acc_7, 'macro_f1': mf1_7, 'weighted_f1': wf1_7
    }
    
    # 3-class
    model_3 = _clone_model(name)
    model_3.fit(X_train_t, y_train_3t)
    y_pred_3 = model_3.predict(X_test_t)
    acc_3 = accuracy_score(y_test_3t, y_pred_3)
    mf1_3 = f1_score(y_test_3t, y_pred_3, average='macro', zero_division=0)
    wf1_3 = f1_score(y_test_3t, y_pred_3, average='weighted', zero_division=0)
    
    temporal_results['3-class'][name] = {
        'accuracy': acc_3, 'macro_f1': mf1_3, 'weighted_f1': wf1_3
    }
    
    print(f"  {name}:")
    print(f"    7-class: Acc={acc_7:.4f}, Macro-F1={mf1_7:.4f}, Weighted-F1={wf1_7:.4f}")
    print(f"    3-class: Acc={acc_3:.4f}, Macro-F1={mf1_3:.4f}, Weighted-F1={wf1_3:.4f}")


# ══════════════════════════════════════════════════════
#  9. GENERATE FIGURES
# ══════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("8. GENERATING FIGURES")
print("=" * 60)

# ─── Figure 1: ESG Distribution ──────────────────────
print("  [1/6] ESG Distribution...")
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# 7-class distribution
grade_counts = df_with_prev['kcgs_esg'].value_counts()
grade_order = ['D', 'C', 'B', 'B+', 'A', 'A+', 'S']
grade_order_present = [g for g in grade_order if g in grade_counts.index]
colors_7 = sns.color_palette("RdYlGn", len(grade_order_present))
bars = axes[0].bar(range(len(grade_order_present)),
                   [grade_counts.get(g, 0) for g in grade_order_present],
                   color=colors_7, edgecolor='black', linewidth=0.5)
axes[0].set_xticks(range(len(grade_order_present)))
axes[0].set_xticklabels(grade_order_present)
axes[0].set_xlabel('ESG Grade')
axes[0].set_ylabel('Count')
axes[0].set_title('7-Class ESG Grade Distribution')
for bar, g in zip(bars, grade_order_present):
    axes[0].text(bar.get_x() + bar.get_width()/2., bar.get_height() + 5,
                 str(grade_counts.get(g, 0)), ha='center', va='bottom', fontsize=9)

# 3-class distribution
class3_counts = df_with_prev['esg_3class'].value_counts()
colors_3 = ['#d73027', '#fee08b', '#1a9850']
c3_order = ['Low', 'Medium', 'High']
bars3 = axes[1].bar(c3_order, [class3_counts.get(c, 0) for c in c3_order],
                    color=colors_3, edgecolor='black', linewidth=0.5)
axes[1].set_xlabel('ESG Class')
axes[1].set_ylabel('Count')
axes[1].set_title('3-Class ESG Grade Distribution')
for bar, c in zip(bars3, c3_order):
    axes[1].text(bar.get_x() + bar.get_width()/2., bar.get_height() + 5,
                 str(class3_counts.get(c, 0)), ha='center', va='bottom', fontsize=9)

plt.tight_layout()
plt.savefig(f'{FIG_DIR}/esg_distribution.png', dpi=300, bbox_inches='tight')
plt.close()

# ─── Figure 2: Model Comparison Bar Chart ────────────
print("  [2/6] Model Comparison Bar Chart...")
fig, axes = plt.subplots(1, 2, figsize=(16, 6))

# 7-class
model_names = list(results_7.keys())
x = np.arange(len(model_names))
width = 0.25

acc_vals = [results_7[m]['accuracy'] for m in model_names]
mf1_vals = [results_7[m]['macro_f1'] for m in model_names]
wf1_vals = [results_7[m]['weighted_f1'] for m in model_names]

axes[0].bar(x - width, acc_vals, width, label='Accuracy', color='#4e79a7', edgecolor='black', linewidth=0.5)
axes[0].bar(x, mf1_vals, width, label='Macro-F1', color='#f28e2b', edgecolor='black', linewidth=0.5)
axes[0].bar(x + width, wf1_vals, width, label='Weighted-F1', color='#59a14f', edgecolor='black', linewidth=0.5)
axes[0].set_xlabel('Model')
axes[0].set_ylabel('Score')
axes[0].set_title('7-Class CV Performance')
axes[0].set_xticks(x)
axes[0].set_xticklabels(model_names, rotation=30, ha='right')
axes[0].legend(loc='lower right')
axes[0].set_ylim(0, 1.0)
axes[0].grid(axis='y', alpha=0.3)

# 3-class
acc_vals_3 = [results_3[m]['accuracy'] for m in model_names]
mf1_vals_3 = [results_3[m]['macro_f1'] for m in model_names]
wf1_vals_3 = [results_3[m]['weighted_f1'] for m in model_names]

axes[1].bar(x - width, acc_vals_3, width, label='Accuracy', color='#4e79a7', edgecolor='black', linewidth=0.5)
axes[1].bar(x, mf1_vals_3, width, label='Macro-F1', color='#f28e2b', edgecolor='black', linewidth=0.5)
axes[1].bar(x + width, wf1_vals_3, width, label='Weighted-F1', color='#59a14f', edgecolor='black', linewidth=0.5)
axes[1].set_xlabel('Model')
axes[1].set_ylabel('Score')
axes[1].set_title('3-Class CV Performance')
axes[1].set_xticks(x)
axes[1].set_xticklabels(model_names, rotation=30, ha='right')
axes[1].legend(loc='lower right')
axes[1].set_ylim(0, 1.0)
axes[1].grid(axis='y', alpha=0.3)

plt.tight_layout()
plt.savefig(f'{FIG_DIR}/model_comparison.png', dpi=300, bbox_inches='tight')
plt.close()

# ─── Figure 3: Confusion Matrices ────────────────────
print("  [3/6] Confusion Matrices...")
fig, axes = plt.subplots(1, 2, figsize=(16, 6))

# 7-class CM
sns.heatmap(cm_7, annot=True, fmt='d', cmap='Blues',
            xticklabels=existing_labels_7, yticklabels=existing_labels_7,
            ax=axes[0])
axes[0].set_xlabel('Predicted')
axes[0].set_ylabel('True')
axes[0].set_title(f'7-Class Confusion Matrix ({best_7_name})')

# 3-class CM
sns.heatmap(cm_3, annot=True, fmt='d', cmap='Greens',
            xticklabels=CLASS3_LABELS, yticklabels=CLASS3_LABELS,
            ax=axes[1])
axes[1].set_xlabel('Predicted')
axes[1].set_ylabel('True')
axes[1].set_title(f'3-Class Confusion Matrix ({best_3_name})')

plt.tight_layout()
plt.savefig(f'{FIG_DIR}/confusion_matrices.png', dpi=300, bbox_inches='tight')
plt.close()

# ─── Figure 4: SHAP Summary ──────────────────────────
print("  [4/6] SHAP Summary Plot...")
fig, ax = plt.subplots(figsize=(10, 8))

top_n = 15
top_features = feature_importance_shap.head(top_n)
colors = sns.color_palette("viridis", top_n)
bars = ax.barh(range(top_n), top_features['mean_abs_shap'].values[::-1],
               color=colors[::-1], edgecolor='black', linewidth=0.5)
ax.set_yticks(range(top_n))
ax.set_yticklabels(top_features['feature'].values[::-1])
ax.set_xlabel('Mean |SHAP value|')
ax.set_title(f'SHAP Feature Importance ({shap_model_name})')
ax.grid(axis='x', alpha=0.3)

plt.tight_layout()
plt.savefig(f'{FIG_DIR}/shap_summary.png', dpi=300, bbox_inches='tight')
plt.close()

# Also generate SHAP beeswarm for the best tree model
try:
    fig, ax = plt.subplots(figsize=(12, 8))
    # For multi-class, use the mean absolute values
    if isinstance(shap_values, list):
        # Average across classes for beeswarm
        shap_vals_avg = np.mean(np.abs(np.array(shap_values)), axis=0)
    elif shap_values.ndim == 3:
        shap_vals_avg = np.mean(np.abs(shap_values), axis=2)
    else:
        shap_vals_avg = shap_values
    
    shap_explanation = shap.Explanation(
        values=shap_vals_avg,
        data=X.values,
        feature_names=feature_names
    )
    shap.plots.beeswarm(shap_explanation, max_display=15, show=False)
    plt.tight_layout()
    plt.savefig(f'{FIG_DIR}/shap_beeswarm.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("    SHAP beeswarm saved.")
except Exception as e:
    print(f"    SHAP beeswarm failed: {e}")

# ─── Figure 5: Sub-component Comparison ──────────────
print("  [5/6] Sub-component Comparison...")
fig, ax = plt.subplots(figsize=(10, 6))

comp_labels = list(subcomp_results.keys())
x = np.arange(len(comp_labels))
width = 0.25

# Use the best-performing model for each component
for i, metric in enumerate(['accuracy', 'macro_f1', 'weighted_f1']):
    vals = []
    for comp in comp_labels:
        # Get best model's score
        best_val = max(subcomp_results[comp][m][metric] for m in subcomp_results[comp])
        vals.append(best_val)
    
    colors = ['#4e79a7', '#f28e2b', '#59a14f']
    labels = ['Accuracy', 'Macro-F1', 'Weighted-F1']
    ax.bar(x + (i - 1) * width, vals, width, label=labels[i],
           color=colors[i], edgecolor='black', linewidth=0.5)

# Add overall ESG performance
overall_best = max(results_7[m]['weighted_f1'] for m in results_7)

ax.set_xlabel('Component')
ax.set_ylabel('Score')
ax.set_title('Sub-component Prediction Performance (Best Model per Component)')
ax.set_xticks(x)
ax.set_xticklabels(comp_labels)
ax.legend()
ax.set_ylim(0, 1.0)
ax.grid(axis='y', alpha=0.3)

plt.tight_layout()
plt.savefig(f'{FIG_DIR}/subcomponent_comparison.png', dpi=300, bbox_inches='tight')
plt.close()

# ─── Figure 6: Temporal Performance ──────────────────
print("  [6/6] Temporal Performance...")
fig, axes = plt.subplots(1, 2, figsize=(16, 6))

for idx, (cls_label, cls_results) in enumerate(temporal_results.items()):
    ax = axes[idx]
    model_names_t = list(cls_results.keys())
    x = np.arange(len(model_names_t))
    width = 0.25
    
    acc_vals = [cls_results[m]['accuracy'] for m in model_names_t]
    mf1_vals = [cls_results[m]['macro_f1'] for m in model_names_t]
    wf1_vals = [cls_results[m]['weighted_f1'] for m in model_names_t]
    
    ax.bar(x - width, acc_vals, width, label='Accuracy', color='#4e79a7', edgecolor='black', linewidth=0.5)
    ax.bar(x, mf1_vals, width, label='Macro-F1', color='#f28e2b', edgecolor='black', linewidth=0.5)
    ax.bar(x + width, wf1_vals, width, label='Weighted-F1', color='#59a14f', edgecolor='black', linewidth=0.5)
    ax.set_xlabel('Model')
    ax.set_ylabel('Score')
    ax.set_title(f'{cls_label} Temporal Split (Train: 2021-2023 → Test: 2024-2025)')
    ax.set_xticks(x)
    ax.set_xticklabels(model_names_t, rotation=30, ha='right')
    ax.legend(loc='lower right')
    ax.set_ylim(0, 1.0)
    ax.grid(axis='y', alpha=0.3)

plt.tight_layout()
plt.savefig(f'{FIG_DIR}/temporal_performance.png', dpi=300, bbox_inches='tight')
plt.close()


# ══════════════════════════════════════════════════════
#  10. SAVE ALL RESULTS
# ══════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("9. SAVING RESULTS")
print("=" * 60)

# Save CV results
results_cv = pd.DataFrame({
    'model': list(results_7.keys()),
    'acc_7': [results_7[m]['accuracy'] for m in results_7],
    'acc_7_std': [results_7[m]['accuracy_std'] for m in results_7],
    'macro_f1_7': [results_7[m]['macro_f1'] for m in results_7],
    'macro_f1_7_std': [results_7[m]['macro_f1_std'] for m in results_7],
    'weighted_f1_7': [results_7[m]['weighted_f1'] for m in results_7],
    'weighted_f1_7_std': [results_7[m]['weighted_f1_std'] for m in results_7],
    'acc_3': [results_3[m]['accuracy'] for m in results_3],
    'acc_3_std': [results_3[m]['accuracy_std'] for m in results_3],
    'macro_f1_3': [results_3[m]['macro_f1'] for m in results_3],
    'macro_f1_3_std': [results_3[m]['macro_f1_std'] for m in results_3],
    'weighted_f1_3': [results_3[m]['weighted_f1'] for m in results_3],
    'weighted_f1_3_std': [results_3[m]['weighted_f1_std'] for m in results_3],
})
results_cv.to_csv(f'{RESULTS_DIR}/cv_results.csv', index=False)
print(f"  Saved: {RESULTS_DIR}/cv_results.csv")

# Save temporal results
temporal_df_7 = pd.DataFrame(temporal_results['7-class']).T
temporal_df_7.columns = ['acc_7', 'macro_f1_7', 'weighted_f1_7']
temporal_df_3 = pd.DataFrame(temporal_results['3-class']).T
temporal_df_3.columns = ['acc_3', 'macro_f1_3', 'weighted_f1_3']
temporal_df = pd.concat([temporal_df_7, temporal_df_3], axis=1)
temporal_df.to_csv(f'{RESULTS_DIR}/temporal_results.csv')
print(f"  Saved: {RESULTS_DIR}/temporal_results.csv")

# Save sub-component results
subcomp_rows = []
for comp, models in subcomp_results.items():
    for model_name, metrics in models.items():
        subcomp_rows.append({
            'component': comp, 'model': model_name, **metrics
        })
subcomp_df = pd.DataFrame(subcomp_rows)
subcomp_df.to_csv(f'{RESULTS_DIR}/subcomponent_results.csv', index=False)
print(f"  Saved: {RESULTS_DIR}/subcomponent_results.csv")

# Save classification reports
with open(f'{RESULTS_DIR}/classification_report_7class.txt', 'w') as f:
    f.write(f"Best model: {best_7_name}\n\n{report_7}")
with open(f'{RESULTS_DIR}/classification_report_3class.txt', 'w') as f:
    f.write(f"Best model: {best_3_name}\n\n{report_3}")
print(f"  Saved: classification reports")

# Save full summary
summary = {
    'dataset': {
        'total_samples': len(df_with_prev),
        'features': len(feature_names),
        'feature_names': feature_names,
        'years': sorted(df_with_prev['year'].unique().tolist()),
        'companies': int(df_with_prev['stock_code'].nunique()),
    },
    'cv_results_7class': results_7,
    'cv_results_3class': results_3,
    'best_model_7class': best_7_name,
    'best_model_3class': best_3_name,
    'temporal_results': temporal_results,
    'subcomponent_results': {comp: {m: {k: float(v) for k, v in metrics.items()}
                                     for m, metrics in models.items()}
                              for comp, models in subcomp_results.items()},
}
# Convert numpy types to python types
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

summary = convert_types(summary)
with open(f'{RESULTS_DIR}/experiment_summary.json', 'w') as f:
    json.dump(summary, f, indent=2, ensure_ascii=False)
print(f"  Saved: {RESULTS_DIR}/experiment_summary.json")

# ─── Final Summary ────────────────────────────────────
print("\n" + "=" * 60)
print("EXPERIMENT SUMMARY")
print("=" * 60)
print(f"\nDataset: {len(df_with_prev)} samples, {df_with_prev['stock_code'].nunique()} companies, {len(feature_names)} features")
print(f"Years: {sorted(df_with_prev['year'].unique().tolist())}")
print(f"\n{'Model':<20} {'7-Class Acc':>12} {'7-Class WF1':>12} {'3-Class Acc':>12} {'3-Class WF1':>12}")
print("-" * 70)
for m in results_7:
    print(f"{m:<20} {results_7[m]['accuracy']:>12.4f} {results_7[m]['weighted_f1']:>12.4f} "
          f"{results_3[m]['accuracy']:>12.4f} {results_3[m]['weighted_f1']:>12.4f}")

print(f"\nBest 7-class: {best_7_name} (Weighted-F1: {results_7[best_7_name]['weighted_f1']:.4f})")
print(f"Best 3-class: {best_3_name} (Weighted-F1: {results_3[best_3_name]['weighted_f1']:.4f})")

print(f"\nTemporal split (Train 2021-2023 → Test 2024-2025):")
for m in temporal_results['7-class']:
    t7 = temporal_results['7-class'][m]
    t3 = temporal_results['3-class'][m]
    print(f"  {m:<20} 7-class WF1={t7['weighted_f1']:.4f}  3-class WF1={t3['weighted_f1']:.4f}")

print(f"\nTop 5 SHAP features: {', '.join(feature_importance_shap['feature'].head(5).tolist())}")

print(f"\nSub-component best Weighted-F1:")
for comp in subcomp_results:
    best = max(subcomp_results[comp].items(), key=lambda x: x[1]['weighted_f1'])
    print(f"  {comp}: {best[0]} ({best[1]['weighted_f1']:.4f})")

print(f"\nFigures saved to: {FIG_DIR}/")
print(f"Results saved to: {RESULTS_DIR}/")
print("\n✅ ALL EXPERIMENTS COMPLETE!")
