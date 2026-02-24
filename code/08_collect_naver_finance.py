"""
Collect financial statement data from Naver Finance for ESG companies
No API key needed!
"""
import pandas as pd
import numpy as np
import requests
from bs4 import BeautifulSoup
import time
import re
import warnings
warnings.filterwarnings('ignore')


def parse_number(text):
    """Parse Korean number format (e.g., '2,589,355' or '-5.2')"""
    if not text or text.strip() in ['', '-', 'N/A']:
        return np.nan
    text = text.strip().replace(',', '')
    try:
        return float(text)
    except:
        return np.nan


def get_financial_data(code):
    """Get financial data from Naver Finance for a single company"""
    url = f'https://finance.naver.com/item/main.naver?code={code}'
    headers = {'User-Agent': 'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7)'}
    
    try:
        r = requests.get(url, headers=headers, timeout=10)
        if r.status_code != 200:
            return None
        
        soup = BeautifulSoup(r.text, 'html.parser')
        tables = soup.select('table.tb_type1')
        
        if len(tables) < 3:
            return None
        
        # Table index 2 = 주요재무정보
        table = tables[2]
        rows = table.select('tr')
        
        if len(rows) < 3:
            return None
        
        # Parse year headers
        year_row = rows[1]
        year_cols = [td.text.strip() for td in year_row.select('th, td')]
        
        # Find annual columns (format: YYYY.12)
        annual_years = {}
        for i, col in enumerate(year_cols):
            match = re.match(r'(\d{4})\.12', col)
            if match and '(E)' not in col:
                annual_years[int(match.group(1))] = i
        
        if not annual_years:
            return None
        
        # Parse financial metrics
        metrics = {}
        metric_names = {
            '매출액': 'revenue',
            '영업이익': 'operating_income',
            '당기순이익': 'net_income',
            '영업이익률': 'operating_margin',
            '순이익률': 'net_margin',
            'ROE(지배주주)': 'roe',
            '부채비율': 'debt_ratio',
            '당좌비율': 'quick_ratio',
            '유보율': 'retention_ratio',
            'EPS(원)': 'eps',
            'PER(배)': 'per',
            'BPS(원)': 'bps',
            'PBR(배)': 'pbr',
            '주당배당금(원)': 'dividend_per_share',
            '시가배당률(%)': 'dividend_yield',
            '배당성향(%)': 'payout_ratio',
        }
        
        for row in rows[3:]:  # Skip header rows
            cols = [td.text.strip() for td in row.select('th, td')]
            if not cols:
                continue
            
            metric_kr = cols[0].strip()
            if metric_kr in metric_names:
                metric_en = metric_names[metric_kr]
                for year, col_idx in annual_years.items():
                    if col_idx < len(cols):
                        val = parse_number(cols[col_idx])
                        if year not in metrics:
                            metrics[year] = {}
                        metrics[year][metric_en] = val
        
        # Convert to list of records
        records = []
        for year, data in metrics.items():
            record = {'stock_code': code, 'year': year}
            record.update(data)
            records.append(record)
        
        return records
    
    except Exception as e:
        return None


def main():
    # Load ESG data
    esg = pd.read_csv('../data/kcgs_esg_ratings.csv')
    esg['stock_code'] = esg['stock_code'].astype(str).str.zfill(6)
    codes = sorted(esg['stock_code'].unique().tolist())
    
    print(f"Target: {len(codes)} companies")
    
    all_records = []
    success = 0
    fail = 0
    
    for i, code in enumerate(codes):
        records = get_financial_data(code)
        
        if records:
            all_records.extend(records)
            success += 1
        else:
            fail += 1
        
        if (i + 1) % 50 == 0:
            print(f"  {i+1}/{len(codes)} — success: {success}, fail: {fail}")
        
        time.sleep(0.3)  # Rate limit: ~3 requests/sec
    
    print(f"\nTotal: {success} companies, {fail} failed, {len(all_records)} records")
    
    df = pd.DataFrame(all_records)
    df['stock_code'] = df['stock_code'].astype(str).str.zfill(6)
    
    output = '../data/naver_financial.csv'
    df.to_csv(output, index=False, encoding='utf-8-sig')
    
    print(f"\nSaved to {output}")
    print(f"Shape: {df.shape}")
    print(f"Years: {sorted(df['year'].unique())}")
    print(f"Columns: {df.columns.tolist()}")
    print(f"\nSample:\n{df.head()}")
    print(f"\nMissing:\n{df.isnull().sum()}")


if __name__ == '__main__':
    main()
