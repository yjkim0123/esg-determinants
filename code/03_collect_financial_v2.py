"""
Collect financial data using FinanceDataReader + compute features
"""
import pandas as pd
import numpy as np
import FinanceDataReader as fdr
import time
import warnings
warnings.filterwarnings('ignore')


def get_stock_features(code, year):
    """Get stock price-based features for a company in a given year"""
    try:
        start = f"{year}-01-01"
        end = f"{year}-12-31"
        
        df = fdr.DataReader(str(code).zfill(6), start, end)
        if df.empty or len(df) < 20:
            return None
        
        result = {
            'stock_code': str(code).zfill(6),
            'year': year,
            'avg_close': df['Close'].mean(),
            'avg_volume': df['Volume'].mean(),
            'price_std': df['Close'].std(),
            'price_return': (df['Close'].iloc[-1] - df['Close'].iloc[0]) / df['Close'].iloc[0] if df['Close'].iloc[0] > 0 else 0,
            'volatility': df['Change'].std() if 'Change' in df.columns else df['Close'].pct_change().std(),
            'max_price': df['High'].max(),
            'min_price': df['Low'].min(),
            'price_range': (df['High'].max() - df['Low'].min()) / df['Close'].mean() if df['Close'].mean() > 0 else 0,
            'trading_days': len(df),
            'avg_daily_amount': (df['Close'] * df['Volume']).mean(),
        }
        return result
    except:
        return None


def main():
    # Load ESG data
    esg = pd.read_csv('../data/kcgs_esg_ratings.csv')
    
    # Get KOSPI listing for market cap and sector
    print("Loading KOSPI listing...")
    kospi = fdr.StockListing('KOSPI')
    kospi_info = kospi[['Code', 'Name', 'Dept', 'Marcap', 'Stocks']].copy()
    kospi_info.columns = ['stock_code', 'name', 'sector', 'market_cap', 'shares']
    print(f"  KOSPI companies: {len(kospi_info)}")
    
    # Get unique stock codes from ESG data
    codes = esg['stock_code'].unique()
    print(f"  ESG-rated companies: {len(codes)}")
    
    # Collect price-based features
    all_features = []
    years = [2020, 2021, 2022, 2023, 2024, 2025]
    
    for year in years:
        print(f"\n=== {year} ===")
        success = 0
        
        for i, code in enumerate(codes):
            code_str = str(code).zfill(6)
            features = get_stock_features(code_str, year)
            
            if features:
                all_features.append(features)
                success += 1
            
            if (i + 1) % 100 == 0:
                print(f"  {i+1}/{len(codes)} ({success} ok)")
            
            time.sleep(0.02)
        
        print(f"  → {success}/{len(codes)} companies")
    
    # Save
    df_features = pd.DataFrame(all_features)
    
    # Merge with KOSPI info (market cap, sector)
    df_features['stock_code'] = df_features['stock_code'].astype(str).str.zfill(6)
    kospi_info['stock_code'] = kospi_info['stock_code'].astype(str).str.zfill(6)
    
    df_merged = df_features.merge(kospi_info[['stock_code', 'sector', 'market_cap', 'shares']], 
                                   on='stock_code', how='left')
    
    output = '../data/financial_features.csv'
    df_merged.to_csv(output, index=False, encoding='utf-8-sig')
    print(f"\n✅ Total: {len(df_merged)} records saved to {output}")
    print(f"Columns: {list(df_merged.columns)}")
    print(f"\nSample:\n{df_merged.head()}")
    print(f"\nMissing:\n{df_merged.isnull().sum()}")


if __name__ == '__main__':
    main()
