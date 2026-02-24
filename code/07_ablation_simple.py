"""
Simple ablation: with vs without prev_esg + new company prediction
"""
import pandas as pd
import numpy as np
import json
import warnings
warnings.filterwarnings('ignore')

from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score, f1_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
import xgboost as xgb

# === Load data (same as 04) ===
DATA_DIR = '../data'
esg = pd.read_csv(f'{DATA_DIR}/kcgs_esg_ratings.csv')
fin = pd.read_csv(f'{DATA_DIR}/financial_features.csv')
sector_info = pd.read_csv(f'{DATA_DIR}/krx_sector_info.csv')

esg['stock_code'] = esg['stock_code'].astype(str).str.zfill(6)
fin['stock_code'] = fin['stock_code'].astype(str).str.zfill(6)
sector_info['Code'] = sector_info['Code'].astype(str).str.zfill(6)

esg = esg[esg['kcgs_esg'] != '-'].copy()

GRADE_MAP = {'S': 6, 'A+': 5, 'A': 4, 'B+': 3, 'B': 2, 'C': 1, 'D': 0}

def to_3class(grade):
    if grade in ['S', 'A+', 'A']: return 'High'
    elif grade in ['B+', 'B']: return 'Medium'
    else: return 'Low'

CLASS3_MAP = {'High': 2, 'Medium': 1, 'Low': 0}

SECTOR_GROUPS = {
    '제조': ['제조업', '제조'], '금융': ['금융', '보험', '은행', '증권', '캐피탈'],
    'IT': ['소프트웨어', '반도체', '전자부품', '컴퓨터', '통신', '정보'],
    '자동차': ['자동차'], '건설': ['건설', '건축'],
    '유통': ['도매', '소매', '유통', '편의점', '판매'],
    '에너지': ['에너지', '전기', '가스', '석유', '발전'],
    '철강': ['철강', '금속', '비철'], '기계': ['기계'],
    '운송': ['운송', '운수', '항공', '해운', '물류'],
    '서비스': ['서비스', '용역'], '미디어': ['방송', '영상', '출판', '게임', '엔터'],
}

def group_sector(s):
    if pd.isna(s): return 'Other'
    for g, kws in SECTOR_GROUPS.items():
        for kw in kws:
            if kw in str(s): return g
    return 'Other'

sector_info = sector_info.rename(columns={'Code': 'stock_code', 'Sector': 'sector_detail'})
sector_info['sector_group'] = sector_info['sector_detail'].apply(group_sector)

df = esg.merge(fin, on=['stock_code', 'year'], how='inner')
df = df.merge(sector_info[['stock_code', 'sector_group']].drop_duplicates('stock_code'), on='stock_code', how='left')
df['sector_group'] = df['sector_group'].fillna('Other')
df['log_market_cap'] = np.log1p(df['market_cap'])
df['sustainability_report'] = (df['sustainability_report'] == 'Y').astype(int)
df['governance_report'] = (df['governance_report'] == 'Y').astype(int)
df['kcgs_esg_num'] = df['kcgs_esg'].map(GRADE_MAP)
df = df.sort_values(['stock_code', 'year'])
df['prev_esg'] = df.groupby('stock_code')['kcgs_esg_num'].shift(1)

print(f"Total records: {len(df)}")

# === Features ===
NUMERIC_FEATURES = [
    'avg_close', 'avg_volume', 'price_std', 'price_return', 'volatility',
    'max_price', 'min_price', 'price_range', 'trading_days', 'avg_daily_amount',
    'market_cap', 'shares', 'log_market_cap',
    'sustainability_report', 'governance_report'
]

# WITH prev_esg
df_with = df.dropna(subset=['prev_esg']).copy()
df_with['target_3'] = df_with['kcgs_esg'].apply(to_3class).map(CLASS3_MAP).astype(int)
df_with['target_7'] = df_with['kcgs_esg_num'].astype(int)

sector_dummies_with = pd.get_dummies(df_with['sector_group'], prefix='sector')
X_with = pd.concat([df_with[NUMERIC_FEATURES + ['prev_esg']], sector_dummies_with], axis=1).fillna(0)

# WITHOUT prev_esg
X_without = pd.concat([df_with[NUMERIC_FEATURES], sector_dummies_with], axis=1).fillna(0)

print(f"With prev_esg: {X_with.shape}, Without: {X_without.shape}")

# === Run CV ===
def run_cv(X, y, n_splits=5):
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    model = xgb.XGBClassifier(n_estimators=300, max_depth=6, learning_rate=0.1,
                               subsample=0.8, colsample_bytree=0.8,
                               use_label_encoder=False, eval_metric='mlogloss',
                               random_state=42, n_jobs=-1, verbosity=0)
    accs, mf1s, wf1s = [], [], []
    for tr, te in skf.split(X, y):
        model.fit(X.iloc[tr], y.iloc[tr])
        pred = model.predict(X.iloc[te])
        accs.append(accuracy_score(y.iloc[te], pred))
        mf1s.append(f1_score(y.iloc[te], pred, average='macro', zero_division=0))
        wf1s.append(f1_score(y.iloc[te], pred, average='weighted', zero_division=0))
    return {
        'accuracy': round(np.mean(accs), 4),
        'accuracy_std': round(np.std(accs), 4),
        'macro_f1': round(np.mean(mf1s), 4),
        'macro_f1_std': round(np.std(mf1s), 4),
        'weighted_f1': round(np.mean(wf1s), 4),
        'weighted_f1_std': round(np.std(wf1s), 4),
    }

# === Experiment 1: With vs Without prev_esg ===
print("\n=== ABLATION: With vs Without prev_esg ===")
results = {}

print("  3-class WITH prev_esg...")
results['3class_with'] = run_cv(X_with, df_with['target_3'])
print(f"    {results['3class_with']}")

print("  3-class WITHOUT prev_esg...")
results['3class_without'] = run_cv(X_without, df_with['target_3'])
print(f"    {results['3class_without']}")

print("  7-class WITH prev_esg...")
results['7class_with'] = run_cv(X_with, df_with['target_7'])
print(f"    {results['7class_with']}")

print("  7-class WITHOUT prev_esg...")
results['7class_without'] = run_cv(X_without, df_with['target_7'])
print(f"    {results['7class_without']}")

# === Experiment 2: New Company Prediction ===
print("\n=== NEW COMPANY PREDICTION ===")
# Companies that appear for the first time (no prev_esg)
df_new = df[df['prev_esg'].isna()].copy()
df_new['target_3'] = df_new['kcgs_esg'].apply(to_3class).map(CLASS3_MAP).astype(int)
df_new['target_7'] = df_new['kcgs_esg_num'].astype(int)

print(f"  New companies (no prev_esg): {len(df_new)} samples")

# Train on companies WITH prev_esg (without using prev_esg feature), test on new companies
sector_dummies_new = pd.get_dummies(df_new['sector_group'], prefix='sector')
X_new = pd.concat([df_new[NUMERIC_FEATURES], sector_dummies_new], axis=1).fillna(0)

# Align columns
for col in X_without.columns:
    if col not in X_new.columns:
        X_new[col] = 0
X_new = X_new[X_without.columns]

model_3 = xgb.XGBClassifier(n_estimators=300, max_depth=6, learning_rate=0.1,
                              subsample=0.8, colsample_bytree=0.8,
                              use_label_encoder=False, eval_metric='mlogloss',
                              random_state=42, n_jobs=-1, verbosity=0)
model_3.fit(X_without, df_with['target_3'])
pred_3 = model_3.predict(X_new)

model_7 = xgb.XGBClassifier(n_estimators=300, max_depth=6, learning_rate=0.1,
                              subsample=0.8, colsample_bytree=0.8,
                              use_label_encoder=False, eval_metric='mlogloss',
                              random_state=42, n_jobs=-1, verbosity=0)
model_7.fit(X_without, df_with['target_7'])
pred_7 = model_7.predict(X_new)

new_results = {
    '3class': {
        'accuracy': round(accuracy_score(df_new['target_3'], pred_3), 4),
        'macro_f1': round(f1_score(df_new['target_3'], pred_3, average='macro', zero_division=0), 4),
        'weighted_f1': round(f1_score(df_new['target_3'], pred_3, average='weighted', zero_division=0), 4),
        'n_samples': len(df_new),
    },
    '7class': {
        'accuracy': round(accuracy_score(df_new['target_7'], pred_7), 4),
        'macro_f1': round(f1_score(df_new['target_7'], pred_7, average='macro', zero_division=0), 4),
        'weighted_f1': round(f1_score(df_new['target_7'], pred_7, average='weighted', zero_division=0), 4),
        'n_samples': len(df_new),
    }
}
print(f"  3-class: {new_results['3class']}")
print(f"  7-class: {new_results['7class']}")

# === Save ===
all_results = {'ablation': results, 'new_company': new_results}
with open('../data/results/ablation_results.json', 'w') as f:
    json.dump(all_results, f, indent=2)

print("\n✅ Saved to ../data/results/ablation_results.json")

# === Summary ===
print("\n" + "="*60)
print("SUMMARY")
print("="*60)
print(f"\n3-class: WITH prev_esg {results['3class_with']['accuracy']:.1%} → WITHOUT {results['3class_without']['accuracy']:.1%} (Δ={results['3class_with']['accuracy']-results['3class_without']['accuracy']:.1%})")
print(f"7-class: WITH prev_esg {results['7class_with']['accuracy']:.1%} → WITHOUT {results['7class_without']['accuracy']:.1%} (Δ={results['7class_with']['accuracy']-results['7class_without']['accuracy']:.1%})")
print(f"\nNew company 3-class: {new_results['3class']['accuracy']:.1%}")
print(f"New company 7-class: {new_results['7class']['accuracy']:.1%}")
