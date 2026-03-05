# Paper Outline

## Title
Machine Learning-Based ESG Rating Prediction for Korean Listed Companies Using Financial Indicators

## Abstract
- ESG ratings important for sustainable investment
- Current ratings by agencies (KCGS) are costly and lag behind
- Propose ML-based prediction of ESG ratings using publicly available financial data
- 5,408 company-year observations (2020-2026), 796 KOSPI companies
- 6 ML models compared: XGBoost, LightGBM, RF, SVM, MLP, Logistic
- SHAP interpretability analysis
- Key finding: [TBD based on results]

## 1. Introduction
- ESG importance in corporate governance and investment
- Problem: ESG ratings are slow, costly, opaque
- Gap: Can we predict ESG ratings from financial data alone?
- RQ1: How accurately can ML models predict KCGS ESG ratings from financial indicators?
- RQ2: Which financial indicators most influence ESG ratings?
- RQ3: How do prediction patterns differ across E, S, G sub-components?
- Contributions

## 2. Related Work
- 2.1 ESG Rating Systems (KCGS, MSCI, S&P, Sustainalytics)
- 2.2 ML for ESG (previous prediction studies)
- 2.3 Financial Indicators and ESG Performance

## 3. Data and Methodology
- 3.1 ESG Ratings Dataset (KCGS via KRX Portal, 2020-2026)
- 3.2 Financial Data (pykrx: PER, PBR, EPS, BPS, DIV, market cap, etc.)
- 3.3 Feature Engineering (financial ratios, YoY changes, sector dummies)
- 3.4 ML Models (6 models, hyperparameter tuning)
- 3.5 Evaluation Metrics (Accuracy, Macro-F1, confusion matrix)
- 3.6 SHAP Explainability

## 4. Results
- 4.1 Dataset Statistics & ESG Distribution
- 4.2 Classification Performance (7-class: S/A+/A/B+/B/C/D)
- 4.3 Simplified Classification (3-class: High/Medium/Low)
- 4.4 Sub-component Prediction (E, S, G separately)
- 4.5 Feature Importance (SHAP analysis)
- 4.6 Temporal Analysis (train on past, predict future)
- 4.7 Sector-wise Analysis

## 5. Discussion
- Key findings interpretation
- Accounting/financial implications (교수님 contribution)
- Practical applications for investors
- Limitations

## 6. Conclusion

## Figures (planned)
1. ESG rating distribution by year (bar chart)
2. Model comparison (bar chart)
3. Confusion matrix (best model)
4. SHAP summary plot (top 15 features)
5. SHAP dependence plots (key features)
6. Sub-component comparison (E vs S vs G)
7. Temporal prediction performance
