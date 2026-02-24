"""
Collect financial fundamentals (PER, PBR, EPS, BPS, DIV, DPS) using pykrx
+ ROA, ROE from market data approximation
"""
import pandas as pd
import numpy as np
import time
import warnings
warnings.filterwarnings('ignore')

import FinanceDataReader as fdr

def get_year_end_date(year):
    """Get last trading day of year (approximate)"""
    dates = [f"{year}1231", f"{year}1230", f"{year}1229", f"{year}1228", f"{year}1227"]
    return dates

def collect_fundamentals_fdr(codes, years):
    """Collect fundamental data using FinanceDataReader KOSPI/KOSDAQ listings"""
    all_data = []
    
    for year in years:
        print(f"\n=== {year} ===")
        
        # Get KOSPI and KOSDAQ listings (includes fundamental data)
        try:
            kospi = fdr.StockListing('KOSPI')
            kosdaq = fdr.StockListing('KOSDAQ')
            listing = pd.concat([kospi, kosdaq], ignore_index=True)
            listing['Code'] = listing['Code'].astype(str).str.zfill(6)
            
            # Available columns: Code, Name, Market, Dept, Close, ChangeCode, Changes, 
            # ChagesRatio, Open, High, Low, Volume, Amount, Marcap, Stocks, MarketId
            # Some versions have: PER, PBR, EPS, BPS, DIV, DPS
            
            print(f"  Listing columns: {listing.columns.tolist()}")
            print(f"  Total listings: {len(listing)}")
            
            # Check if fundamental columns exist
            fund_cols = ['PER', 'PBR', 'EPS', 'BPS', 'DIV', 'DPS']
            available_fund = [c for c in fund_cols if c in listing.columns]
            print(f"  Available fundamental cols: {available_fund}")
            
            if available_fund:
                for code in codes:
                    row = listing[listing['Code'] == code]
                    if len(row) > 0:
                        row = row.iloc[0]
                        record = {'stock_code': code, 'year': year}
                        for col in available_fund:
                            record[col.lower()] = row.get(col, np.nan)
                        # Add market cap  
                        record['marcap'] = row.get('Marcap', np.nan)
                        record['stocks'] = row.get('Stocks', np.nan)
                        all_data.append(record)
                
                matched = len([r for r in all_data if r['year'] == year])
                print(f"  Matched: {matched}/{len(codes)}")
            else:
                print("  No fundamental columns in listing - trying alternative method")
                
        except Exception as e:
            print(f"  Error: {e}")
    
    return pd.DataFrame(all_data)


def collect_fundamentals_pykrx(codes, years):
    """Collect using pykrx as alternative"""
    try:
        from pykrx import stock as pykrx_stock
    except ImportError:
        print("pykrx not available")
        return pd.DataFrame()
    
    all_data = []
    
    for year in years:
        print(f"\n=== pykrx {year} ===")
        
        # Try to get fundamental by date
        for date_str in get_year_end_date(year):
            try:
                df = pykrx_stock.get_market_fundamental(date_str)
                if len(df) > 0:
                    print(f"  Date {date_str}: {len(df)} rows, cols: {df.columns.tolist()}")
                    df = df.reset_index()
                    df.columns = [c.lower() if c != '티커' else 'stock_code' for c in df.columns]
                    if '티커' in df.columns:
                        df = df.rename(columns={'티커': 'stock_code'})
                    # First column is usually ticker
                    if df.columns[0] != 'stock_code':
                        df = df.rename(columns={df.columns[0]: 'stock_code'})
                    
                    df['stock_code'] = df['stock_code'].astype(str).str.zfill(6)
                    df['year'] = year
                    
                    # Filter to our codes
                    df_filtered = df[df['stock_code'].isin(codes)]
                    all_data.append(df_filtered)
                    print(f"  Matched: {len(df_filtered)}/{len(codes)}")
                    break
            except Exception as e:
                print(f"  {date_str} failed: {e}")
                continue
    
    if all_data:
        return pd.concat(all_data, ignore_index=True)
    return pd.DataFrame()


def collect_via_individual_api(codes, years):
    """Collect PER/PBR/EPS per company via individual API calls"""
    from pykrx import stock as pykrx_stock
    
    all_data = []
    
    for year in years:
        print(f"\n=== Individual API {year} ===")
        success = 0
        
        for i, code in enumerate(codes):
            try:
                # Get year-end fundamental for individual stock
                start = f"{year}1201"
                end = f"{year}1231"
                df = pykrx_stock.get_market_fundamental_by_date(start, end, code)
                
                if len(df) > 0:
                    last_row = df.iloc[-1]
                    record = {
                        'stock_code': code,
                        'year': year,
                    }
                    for col in df.columns:
                        record[col.lower()] = last_row[col]
                    all_data.append(record)
                    success += 1
            except Exception as e:
                pass
            
            if (i + 1) % 100 == 0:
                print(f"  {i+1}/{len(codes)} ({success} ok)")
            
            time.sleep(0.05)  # Rate limit
        
        print(f"  → {success}/{len(codes)} companies")
    
    return pd.DataFrame(all_data)


def main():
    # Load ESG data to get stock codes
    esg = pd.read_csv('../data/kcgs_esg_ratings.csv')
    esg['stock_code'] = esg['stock_code'].astype(str).str.zfill(6)
    codes = sorted(esg['stock_code'].unique().tolist())
    years = [2020, 2021, 2022, 2023, 2024, 2025]
    
    print(f"Target: {len(codes)} companies, years {years}")
    
    # Method 1: Try FDR listing (fastest, current year only)
    print("\n" + "="*60)
    print("METHOD 1: FinanceDataReader Listing")
    print("="*60)
    df_fdr = collect_fundamentals_fdr(codes, [2025])  # Current listing only
    print(f"\nFDR result: {df_fdr.shape}")
    if len(df_fdr) > 0:
        print(df_fdr.head())
    
    # Method 2: Try pykrx bulk
    print("\n" + "="*60)
    print("METHOD 2: pykrx bulk fundamental")
    print("="*60)
    df_pykrx = collect_fundamentals_pykrx(codes, years)
    print(f"\npykrx result: {df_pykrx.shape}")
    if len(df_pykrx) > 0:
        print(df_pykrx.head())
    
    # Method 3: Individual API calls (slower but reliable)
    if len(df_pykrx) == 0:
        print("\n" + "="*60)
        print("METHOD 3: Individual pykrx API calls")
        print("="*60)
        df_individual = collect_via_individual_api(codes, years)
        print(f"\nIndividual result: {df_individual.shape}")
        if len(df_individual) > 0:
            print(df_individual.head())
            df_individual.to_csv('../data/fundamental_data.csv', index=False, encoding='utf-8-sig')
            print("Saved to ../data/fundamental_data.csv")
    else:
        df_pykrx.to_csv('../data/fundamental_data.csv', index=False, encoding='utf-8-sig')
        print("Saved to ../data/fundamental_data.csv")
    
    # If FDR had fundamental columns, save that too
    if len(df_fdr) > 0 and 'per' in df_fdr.columns:
        df_fdr.to_csv('../data/fundamental_fdr.csv', index=False, encoding='utf-8-sig')
        print("Saved FDR fundamentals to ../data/fundamental_fdr.csv")
    
    print("\n✅ DONE!")


if __name__ == '__main__':
    main()
