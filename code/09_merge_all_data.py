"""
09_merge_all_data.py
Merge KCGS ESG ratings + financial features (stock price) + Naver financial statements
Output: data/merged_all.csv
"""
import pandas as pd
import numpy as np
import os
import json

DATA_DIR = '../data'
RESULTS_DIR = '../data/results'
os.makedirs(RESULTS_DIR, exist_ok=True)

# ─── Grade Mapping ────────────────────────────────────
GRADE_MAP = {'S': 6, 'A+': 5, 'A': 4, 'B+': 3, 'B': 2, 'C': 1, 'D': 0}

def to_3class(grade):
    if grade in ['S', 'A+', 'A']:
        return 'High'
    elif grade in ['B+', 'B']:
        return 'Medium'
    else:
        return 'Low'

CLASS3_MAP = {'High': 2, 'Medium': 1, 'Low': 0}

# ─── Sector Grouping ─────────────────────────────────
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


print("=" * 60)
print("STEP 1: LOADING DATA")
print("=" * 60)

esg = pd.read_csv(f'{DATA_DIR}/kcgs_esg_ratings.csv')
fin = pd.read_csv(f'{DATA_DIR}/financial_features.csv')
naver = pd.read_csv(f'{DATA_DIR}/naver_financial.csv')
sector_info = pd.read_csv(f'{DATA_DIR}/krx_sector_info.csv')

# Standardize stock_code to 6-digit zero-padded string
esg['stock_code'] = esg['stock_code'].astype(str).str.zfill(6)
fin['stock_code'] = fin['stock_code'].astype(str).str.zfill(6)
naver['stock_code'] = naver['stock_code'].astype(str).str.zfill(6)
sector_info['Code'] = sector_info['Code'].astype(str).str.zfill(6)

print(f"  ESG ratings: {esg.shape} (years: {sorted(esg['year'].unique())})")
print(f"  Financial features (stock price): {fin.shape} (years: {sorted(fin['year'].unique())})")
print(f"  Naver financial statements: {naver.shape} (years: {sorted(naver['year'].unique())})")
print(f"  Sector info: {sector_info.shape}")

# Remove ESG entries with '-' grade
esg = esg[esg['kcgs_esg'] != '-'].copy()
print(f"  ESG after removing '-': {esg.shape}")

# ─── Prepare Naver financial data ─────────────────────
print("\n" + "=" * 60)
print("STEP 2: PREPARE NAVER FINANCIAL DATA")
print("=" * 60)

# Select features to use (exclude dividend-related due to high missingness)
NAVER_FEATURES = [
    'revenue', 'operating_income', 'net_income',
    'operating_margin', 'net_margin', 'roe',
    'debt_ratio', 'quick_ratio',
    'eps', 'per', 'bps', 'pbr'
]

naver_clean = naver[['stock_code', 'year'] + NAVER_FEATURES].copy()

print(f"  Naver financial columns used: {NAVER_FEATURES}")
print(f"  Non-null counts before imputation:")
for col in NAVER_FEATURES:
    n = naver_clean[col].notna().sum()
    print(f"    {col}: {n}/{len(naver_clean)} ({n/len(naver_clean)*100:.1f}%)")

# ─── Merge all data ──────────────────────────────────
print("\n" + "=" * 60)
print("STEP 3: MERGE ALL DATA")
print("=" * 60)

# Step 1: ESG + Financial features (stock price)
df = esg.merge(fin, on=['stock_code', 'year'], how='inner')
print(f"  After ESG + Financial merge: {df.shape}")

# Step 2: + Naver financial statements
df = df.merge(naver_clean, on=['stock_code', 'year'], how='left')
print(f"  After + Naver financial merge: {df.shape}")

# Check how many rows have naver data
has_naver = df[NAVER_FEATURES[0]].notna().sum()
print(f"  Rows with Naver financial data: {has_naver}/{len(df)} ({has_naver/len(df)*100:.1f}%)")
print(f"  Rows without Naver data: {len(df) - has_naver}")

# Step 3: Add sector info
sector_info = sector_info.rename(columns={'Code': 'stock_code', 'Sector': 'sector_detail'})
sector_info['sector_group'] = sector_info['sector_detail'].apply(group_sector)
df = df.merge(sector_info[['stock_code', 'sector_group']].drop_duplicates('stock_code'),
              on='stock_code', how='left')
df['sector_group'] = df['sector_group'].fillna('Unknown')
print(f"  After adding sector: {df.shape}")

# ─── NaN Imputation for Naver features ───────────────
print("\n" + "=" * 60)
print("STEP 4: NaN IMPUTATION (MEDIAN)")
print("=" * 60)

for col in NAVER_FEATURES:
    n_missing = df[col].isna().sum()
    if n_missing > 0:
        median_val = df[col].median()
        df[col] = df[col].fillna(median_val)
        print(f"  {col}: filled {n_missing} NaN with median={median_val:.4f}")

# ─── Feature Engineering ─────────────────────────────
print("\n" + "=" * 60)
print("STEP 5: FEATURE ENGINEERING")
print("=" * 60)

# Log market cap
df['log_market_cap'] = np.log1p(df['market_cap'])

# Binary encode reports
df['sustainability_report'] = (df['sustainability_report'] == 'Y').astype(int)
df['governance_report'] = (df['governance_report'] == 'Y').astype(int)

# Numeric ESG grades
df['kcgs_esg_num'] = df['kcgs_esg'].map(GRADE_MAP)
for comp in ['kcgs_env', 'kcgs_soc', 'kcgs_gov']:
    df[f'{comp}_num'] = df[comp].map(GRADE_MAP)

# Previous year ESG rating
df = df.sort_values(['stock_code', 'year'])
df['prev_esg'] = df.groupby('stock_code')['kcgs_esg_num'].shift(1)
for comp in ['kcgs_env', 'kcgs_soc', 'kcgs_gov']:
    df[f'prev_{comp}'] = df.groupby('stock_code')[f'{comp}_num'].shift(1)

# 3-class target
df['esg_3class'] = df['kcgs_esg'].apply(to_3class)
df['target_3'] = df['esg_3class'].map(CLASS3_MAP)
df['target_7'] = df['kcgs_esg_num']

# Sub-component targets
for comp in ['kcgs_env', 'kcgs_soc', 'kcgs_gov']:
    df[f'target_{comp}'] = df[f'{comp}_num']

print(f"  Total rows: {df.shape[0]}")
print(f"  Unique companies: {df['stock_code'].nunique()}")
print(f"  Years: {sorted(df['year'].unique())}")
print(f"  Has prev_esg: {df['prev_esg'].notna().sum()}")
print(f"  Missing prev_esg: {df['prev_esg'].isna().sum()}")

# ─── Save merged data ────────────────────────────────
print("\n" + "=" * 60)
print("STEP 6: SAVE MERGED DATA")
print("=" * 60)

output_path = f'{DATA_DIR}/merged_all.csv'
df.to_csv(output_path, index=False)
print(f"  Saved: {output_path}")
print(f"  Shape: {df.shape}")

# Print summary statistics
print("\n" + "=" * 60)
print("SUMMARY STATISTICS")
print("=" * 60)

# Year distribution
print(f"\n  Samples per year:")
for year in sorted(df['year'].unique()):
    n = (df['year'] == year).sum()
    n_prev = df[df['year'] == year]['prev_esg'].notna().sum()
    print(f"    {year}: {n} total, {n_prev} with prev_esg")

# With prev_esg subset (main experiment data)
df_with_prev = df.dropna(subset=['prev_esg']).copy()
print(f"\n  Main experiment dataset (with prev_esg): {df_with_prev.shape[0]} samples")
print(f"  7-class distribution: {df_with_prev['target_7'].value_counts().sort_index().to_dict()}")
print(f"  3-class distribution: {df_with_prev['esg_3class'].value_counts().to_dict()}")

# Naver feature summary for the main dataset
print(f"\n  Naver financial features in main dataset:")
for col in NAVER_FEATURES:
    print(f"    {col}: mean={df_with_prev[col].mean():.2f}, std={df_with_prev[col].std():.2f}, "
          f"min={df_with_prev[col].min():.2f}, max={df_with_prev[col].max():.2f}")

# Save merge stats
merge_stats = {
    'total_rows': int(df.shape[0]),
    'total_companies': int(df['stock_code'].nunique()),
    'rows_with_prev_esg': int(df['prev_esg'].notna().sum()),
    'rows_without_prev_esg': int(df['prev_esg'].isna().sum()),
    'years': sorted([int(y) for y in df['year'].unique()]),
    'naver_features': NAVER_FEATURES,
    'naver_features_count': len(NAVER_FEATURES),
    'total_features_before_encoding': len(NAVER_FEATURES) + 16,  # stock price + reports + prev_esg + log_market_cap
}
with open(f'{RESULTS_DIR}/merge_stats.json', 'w') as f:
    json.dump(merge_stats, f, indent=2, ensure_ascii=False)
print(f"\n  Saved merge stats: {RESULTS_DIR}/merge_stats.json")

print("\n✅ DATA MERGE COMPLETE!")
