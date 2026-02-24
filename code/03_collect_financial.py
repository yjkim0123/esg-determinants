"""
Collect financial data for ESG-rated companies using pykrx and FinanceDataReader
"""
import pandas as pd
import numpy as np
from pykrx import stock
import time
import warnings
warnings.filterwarnings('ignore')

def get_financial_data_pykrx(stock_code, year):
    """Get financial data from pykrx for a given stock code and year"""
    try:
        # Get fundamental data
        date_end = f"{year}1231"
        date_start = f"{year}0101"
        
        # Try to get financial ratios
        fund = stock.get_market_fundamental(date_start, date_end, stock_code, freq='y')
        if fund.empty:
            return None
        
        row = fund.iloc[-1] if len(fund) > 0 else None
        if row is None:
            return None
        
        result = {
            'stock_code': stock_code,
            'year': year,
            'bps': row.get('BPS', np.nan),  # Book value per share
            'per': row.get('PER', np.nan),   # Price-Earnings Ratio
            'pbr': row.get('PBR', np.nan),   # Price-Book Ratio
            'eps': row.get('EPS', np.nan),   # Earnings per share
            'div': row.get('DIV', np.nan),   # Dividend yield
            'dps': row.get('DPS', np.nan),   # Dividend per share
        }
        
        # Get market cap
        cap = stock.get_market_cap(date_start, date_end, stock_code, freq='y')
        if not cap.empty:
            cap_row = cap.iloc[-1]
            result['market_cap'] = cap_row.get('시가총액', np.nan)
            result['shares'] = cap_row.get('상장주식수', np.nan)
            result['volume'] = cap_row.get('거래량', np.nan)
        
        return result
    except Exception as e:
        return None


def main():
    # Load ESG data to get stock codes
    esg = pd.read_csv('../data/kcgs_esg_ratings.csv')
    
    # Get unique stock codes
    codes = esg['stock_code'].unique()
    print(f"Total unique companies: {len(codes)}")
    
    # Collect financial data for 2020-2025
    all_financial = []
    years = [2020, 2021, 2022, 2023, 2024, 2025]
    
    for yi, year in enumerate(years):
        print(f"\n=== {year} ({yi+1}/{len(years)}) ===")
        success = 0
        
        for i, code in enumerate(codes):
            code_str = str(code).zfill(6)
            data = get_financial_data_pykrx(code_str, year)
            
            if data:
                all_financial.append(data)
                success += 1
            
            if (i + 1) % 100 == 0:
                print(f"  {i+1}/{len(codes)} processed ({success} success)")
            
            time.sleep(0.05)  # Rate limiting
        
        print(f"  → {success}/{len(codes)} companies with data for {year}")
    
    if all_financial:
        df = pd.DataFrame(all_financial)
        output = '../data/financial_data.csv'
        df.to_csv(output, index=False, encoding='utf-8-sig')
        print(f"\n✅ Total: {len(df)} records saved to {output}")
        print(f"\nColumns: {list(df.columns)}")
        print(f"\nSample:\n{df.head()}")
        print(f"\nMissing values:\n{df.isnull().sum()}")
    else:
        print("❌ No financial data collected")


if __name__ == '__main__':
    main()
