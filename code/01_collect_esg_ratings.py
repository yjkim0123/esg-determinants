"""
Collect KCGS ESG ratings from KRX ESG Portal API
API: https://esg.krx.co.kr/contents/99/ESG99000001.jspx
"""
import requests
import json
import pandas as pd
import time

def fetch_kcgs_ratings(year):
    """Fetch all KCGS ESG ratings for a given year"""
    url = 'https://esg.krx.co.kr/contents/99/ESG99000001.jspx'
    headers = {
        'User-Agent': 'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7)',
        'Referer': 'https://esg.krx.co.kr/contents/02/02020000/ESG02020000.jsp',
        'Content-Type': 'application/x-www-form-urlencoded',
        'X-Requested-With': 'XMLHttpRequest',
    }
    
    all_items = []
    page = 1
    
    while True:
        params = {
            'code': '02/02020000/esg02020000',
            'pagePath': '/contents/02/02020000/ESG02020000.jsp',
            'isu_cd': '',
            'sch_com_nm': '',
            'upjong': 'all',
            'sch_yy': str(year),
            'curPage': str(page),
            'pageSize': '100',
        }
        
        try:
            resp = requests.post(url, data=params, headers=headers, timeout=30)
            data = resp.json()
            items = data.get('result', [])
            
            if not items:
                break
            
            all_items.extend(items)
            total = int(items[0].get('totCnt', 0)) if items else 0
            print(f"  Page {page}: {len(items)} items (total so far: {len(all_items)}/{total})")
            
            if len(all_items) >= total:
                break
            
            page += 1
            time.sleep(0.3)
            
        except Exception as e:
            print(f"  Error page {page}: {e}")
            break
    
    return all_items


def main():
    all_data = []
    
    for year in range(2020, 2027):
        print(f"\n=== {year} ===")
        items = fetch_kcgs_ratings(year)
        
        if items:
            for item in items:
                all_data.append({
                    'year': year,
                    'stock_code': item.get('isu_cd', ''),
                    'company': item.get('com_abbrv', ''),
                    'kcgs_esg': item.get('kcgs_esg', ''),
                    'kcgs_env': item.get('kcgs_env', ''),
                    'kcgs_soc': item.get('kcgs_soc', ''),
                    'kcgs_gov': item.get('kcgs_gov', ''),
                    'kesg': item.get('kesg_esg', ''),
                    'msci': item.get('msci_esg', ''),
                    'sp': item.get('sp_esg', ''),
                    'sustinvest': item.get('sv_esg', ''),
                    'sustainability_report': item.get('rpt_yn1', ''),
                    'governance_report': item.get('rpt_yn2', ''),
                })
            print(f"  → {len(items)} companies")
        else:
            print(f"  → No data")
    
    df = pd.DataFrame(all_data)
    output = '../data/kcgs_esg_ratings.csv'
    df.to_csv(output, index=False, encoding='utf-8-sig')
    print(f"\n✅ Total: {len(df)} records saved to {output}")
    
    # Summary
    print("\n=== Summary ===")
    print(df.groupby('year').size())
    print("\n=== ESG Grade Distribution (latest year) ===")
    latest = df[df['year'] == df['year'].max()]
    print(latest['kcgs_esg'].value_counts())


if __name__ == '__main__':
    main()
