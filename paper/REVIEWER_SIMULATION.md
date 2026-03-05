# Comprehensive Adversarial Review Simulation

**Manuscript:** "Machine Learning Analysis of Financial Determinants of Corporate ESG Ratings Using Korean KCGS Data"
**Manuscript ID:** Access-2026-08407
**Target Journal:** IEEE Access (IF ~3.4)
**Submitted:** 2026-02-24
**Review Date:** 2026-02-26

---

## Numerical Verification Summary

All key numbers in the paper were verified against the raw data and code output. Below are the verification results:

| Claim | Paper Value | Verified Value | Status |
|-------|-------------|----------------|--------|
| Total observations (with prev_esg) | 3,760 | 3,760 | ✅ |
| Unique companies | 779 | 779 | ✅ |
| ESG raw observations | 5,408 | 5,408 | ✅ |
| Missing/placeholder entries removed | 64 | 64 | ✅ |
| Stock market observations | 4,713 | 4,713 | ✅ |
| Naver financial observations | 2,357 | 2,357 | ✅ |
| Naver coverage (revenue non-null) | 66.5% (1,568) | 66.5% (1,568) | ✅ |
| Merged total observations | 4,553 | 4,553 | ✅ |
| Rows with Naver data after merge | 33.5% (1,527) | 33.5% (1,527) | ✅ |
| Majority baseline 7-class | 25.1% | 25.08% | ✅ |
| Majority baseline 3-class | 48.0% | 48.01% | ✅ |
| Exp1 XGBoost 7c accuracy | 58.9% | 58.94% | ✅ |
| Exp1 LightGBM 3c accuracy | 79.3% | 79.31% | ✅ |
| Exp5 prev_esg only 3c (XGBoost) | 75.8% | 75.82% | ✅ |
| Exp2 stock+prev 3c (XGBoost) | 79.5% | 79.47% | ✅ |
| SHAP prev_esg | 1.688 | 1.6882 | ✅ |
| SHAP trading_days | 0.323 | 0.3230 | ✅ |
| SHAP ratio (5.2×) | 5.2× | 5.23× | ✅ |
| Temporal XGBoost 3c accuracy | 79.8% | 79.84% | ✅ |
| Temporal train/test sizes | 1,484/1,548 | 1,484/1,548 | ✅ |
| New company XGBoost 3c accuracy | 64.4% | 64.44% | ✅ |
| New company count | 793 | 793 | ✅ |
| E sub-component accuracy | 62.6% | 62.58% | ✅ |
| S sub-component accuracy | 55.8% | 55.80% | ✅ |
| G sub-component accuracy | 53.0% | 53.01% | ✅ |
| CM: D recall 72.0% (621/862) | 72.0% | 72.04% | ✅ |
| CM: A recall 78.3% (634/810) | 78.3% | 78.27% | ✅ |
| CM: B recall 26.8% (119/444) | 26.8% | 26.80% | ✅ |
| CM: A+ recall 22.2% (16/72) | 22.2% | 22.22% | ✅ |
| 3c Low precision 88.3% | 88.3% | 88.31% | ✅ |
| 3c Low recall 90.0% | 90.0% | 89.97% | ✅ |
| Total features (Exp1) | 41 | 41 | ✅ |
| Reference count | 30 | 30 | ✅ |
| "~800 unique companies per year" | ~800 | 732–791 | ⚠️ Stretch |

### Minor Discrepancies Found:

1. **"~800 unique companies per year"** — Actual range is 732 (2020) to 791 (2025). The average is ~758. "Approximately 800" is slightly generous; "approximately 750–800" would be more accurate.

2. **"1,568 (66.5%) had complete financial data"** — 1,568 have non-null *revenue*, but only 1,440 (61.1%) have *all 12* financial features non-null. The word "complete" is misleading.

3. **"correlation coefficients as low as 0.54"** (citing Berg et al. 2022) — Berg et al. report an *average* correlation of ~0.54 across providers; specific pairs go as low as 0.38. The paper incorrectly states 0.54 is the lower bound when it's approximately the mean. **This is a factual error.**

---

## Reference Verification

### BibTeX Key Mismatches (Internal Only — Not Visible in Compiled PDF)

Several citation keys do not match the actual author names, suggesting copy-paste or renaming during manuscript preparation:

| Cite Key | Actual Authors | Year |
|----------|---------------|------|
| `oh2021kcgs` | Yoon, Lee & Byun | 2018 |
| `park2022corporate` | Do & Kim | 2020 |
| `kim2023esg` | Son & Kim | 2022 |
| `shin2023esg` | Crespi & Migliavacca | 2020 |
| `chen2023esg` | Del Vitto, Marazzina & Stocco | 2023 |
| `lee2023predicting` | D'Amato, D'Ecclesia & Levantesi | 2021 |
| `duan2023esg` | Lin & Hsu | 2023 |
| `huhn2023esg` | Schimanski et al. | 2024 |
| `jang2022finmarket` | Gu, Kelly & Xiu | 2020 |

The in-text author names are correct (e.g., the text correctly says "Del Vitto et al." when citing `chen2023esg`), so the compiled output is fine. However, this level of key inconsistency suggests hasty preparation.

### Citation Content Accuracy

| Citation | Claim in Paper | Verification | Status |
|----------|---------------|--------------|--------|
| Berg et al. 2022 | Measurement > scope > weight in divergence | Confirmed (56%, 38%, 6%) | ✅ |
| Berg et al. 2022 | Correlations "as low as 0.54" | Average ~0.54; minimum ~0.38 | ❌ Error |
| Friede et al. 2015 | "over 2,000 empirical studies" | Confirmed ("more than 2,200") | ✅ |
| Battiston et al. 2017 | Climate stress-test framework | Confirmed | ✅ but misplaced in XAI section |
| Gu et al. 2020 | ML for stock return prediction | Confirmed | ✅ but misplaced in XAI section |
| Bloomberg $30T ESG assets | No formal citation provided | Common claim | ⚠️ Needs citation |

### References Not Cited in Paper (in .bib but unused)

- `hong2012financial`, `khan2016corporate`, `signori2021stakeholder`, `avramov2022esg`, `dorfleitner2015esg`

These appear in the .bib file but are not compiled into the bibliography. No issue, but indicates cleanup needed.

---

## Code-to-Paper Consistency

The code (`10_full_experiments.py`) faithfully implements all 9 experiments described in the paper. Key observations:

1. **All reported numbers match code output** — the `full_experiment_results.json` contains the raw values, and all paper tables round correctly from these. ✅
2. **Random seed = 42** used consistently across all experiments. ✅
3. **Hyperparameters match paper description** (XGBoost: n_estimators=300, max_depth=6, lr=0.1, subsample=0.8). ✅
4. **StandardScaler applied within Pipeline** for SVM, MLP, LogReg — but see data leakage note below. ⚠️
5. **Median imputation in `09_merge_all_data.py`** is done globally before any train/test split — confirmed data leakage. 🔴

---

# REVIEWER 1 (R1): ESG / Corporate Governance Expert

## Summary

This paper applies six ML classification models to predict KCGS ESG ratings for Korean KOSPI-listed firms using stock market features, financial statement variables, and prior-year ratings. The main finding is that ESG ratings are highly persistent (prior year explains most variance) and that market-based features (market cap, trading activity) outperform accounting metrics. SHAP analysis reveals differential determinant structures across E, S, and G sub-components. The study covers 3,760 company-year observations from 779 firms (2021–2025).

## Strengths

1. **Valuable Korean market focus.** The KCGS system is understudied relative to MSCI or Sustainalytics, and this paper provides systematic ML-based analysis of its determinants. The Korean market has distinct features (chaebol structures, strong retail investor participation) that make it an interesting context.

2. **Comprehensive experimental design.** Nine experiments with systematic ablation, temporal validation, new-company prediction, and sub-component analysis provide a thorough examination. This is more rigorous than most ESG prediction papers.

3. **Honest treatment of persistence effect.** Rather than burying the finding that prev_esg dominates, the paper foregrounds it and discusses implications for rating agency behavior. This intellectual honesty is commendable.

4. **Sub-component analysis.** The differential predictability across E, S, and G (E most predictable, G least) is an interesting contribution that reveals structural differences in how these dimensions relate to financial characteristics.

5. **Practical new-company application.** Demonstrating that ESG can be estimated for IPO/newly-listed firms (64.4% 3-class accuracy) has genuine practical value.

## Weaknesses

🔴 **W1.1 (Major): No engagement with KCGS methodology evolution.** The paper treats KCGS ratings as a black box without discussing how the KCGS methodology has evolved during the study period (2020–2025). KCGS significantly revised its evaluation framework in 2021 (expanding from ~200 to ~300+ indicators) and again in 2023 (incorporating ISSB-aligned climate disclosure requirements). These methodological changes could explain temporal patterns in the data but are never discussed. How do you ensure that the determinants identified are not artifacts of methodology changes?

🔴 **W1.2 (Major): Superficial comparison with international ESG frameworks.** The Related Work mentions MSCI, Sustainalytics, and others but never substantively compares KCGS's methodology or scope with these systems. KCGS is desk-based and uses only public information, while MSCI uses corporate engagement. This fundamental difference affects which financial variables would be predictive and limits the generalizability of findings. The paper should explicitly discuss how KCGS's methodology shapes the observed feature importance hierarchy.

🟡 **W1.3 (Moderate): ESG rating scale not discussed critically.** The 7-point scale (S to D) is presented as given, but the paper doesn't discuss the empirical distribution of rating changes, the criteria for each grade level, or the frequency of upgrades/downgrades. Understanding these dynamics is essential for interpreting the persistence finding. Is the persistence due to inertia in the rating agency or genuine stability in corporate ESG performance?

🟡 **W1.4 (Moderate): Korean corporate governance context underexplored.** The paper doesn't discuss chaebol structures, cross-shareholding patterns, or the role of controlling shareholders — all of which are central to Korean corporate governance and could influence KCGS ratings. The governance_report binary feature is a poor proxy for governance quality in a market dominated by family-controlled conglomerates.

🟡 **W1.5 (Moderate): Missing discussion of ESG regulatory context.** Korea has undergone significant ESG-related regulatory changes during the study period, including mandatory ESG disclosure requirements for large listed companies (2025), the Korean Green Taxonomy (2022), and the "K-ESG Guidelines" (2021). These could influence both ESG ratings and the relationship between financial variables and ratings.

🟡 **W1.6 (Moderate): "Approximately 800 unique companies per year" is imprecise.** Actual count ranges from 732 (2020) to 791 (2025). The phrasing creates a misleading impression of stability in the sample composition.

## Questions

Q1.1: How does the KCGS evaluation methodology weight the E, S, and G sub-components, and does this weighting vary by industry? If so, how does industry-varying weights affect your sub-component analysis?

Q1.2: Can you provide statistics on ESG rating changes (upgrades/downgrades) in your sample? What percentage of companies change their ESG grade year-over-year?

Q1.3: The paper mentions KCGS places "increasing emphasis on climate-related disclosures" since 2021. How do you account for this evolving methodology when interpreting temporal patterns?

Q1.4: For the new-company prediction (Exp7), what proportion of these 793 first-year observations are truly IPO companies versus companies that KCGS began covering for the first time?

Q1.5: The sustainability_report and governance_report binary features rank highly in SHAP. Is this because KCGS directly uses these reports as inputs? If so, the finding is circular — you're predicting an output using one of its inputs.

## Verdict

**Minor Revision.** The paper provides useful empirical evidence on KCGS ESG determinants, but requires deeper engagement with the institutional context and methodology of the KCGS system. The findings are solid but their interpretation needs substantial strengthening.

**Confidence:** 4/5 (high — familiar with KCGS system and Korean ESG landscape)

---

# REVIEWER 2 (R2): Machine Learning Expert

## Summary

The paper evaluates six classification models (XGBoost, LightGBM, Random Forest, SVM, MLP, Logistic Regression) on a KCGS ESG rating prediction task with 41 features. The best model achieves 59% accuracy (7-class) and 79% accuracy (3-class). SHAP (TreeSHAP) is used for interpretability. The experimental design includes ablation studies, temporal validation, and sub-component analysis.

## Strengths

1. **Systematic ablation design.** Experiments 1–5 systematically isolate feature group contributions. This is more rigorous than typical "train best model, report SHAP" approaches.

2. **Multiple evaluation protocols.** Cross-validation (Exp1-5), temporal validation (Exp6), and out-of-distribution prediction (Exp7) provide complementary perspectives on model generalization.

3. **Appropriate baseline comparisons.** The majority-class baseline and the prev_esg-only baseline (Exp5) provide meaningful reference points for evaluating model performance.

4. **Honest acknowledgment of limitations.** The paper notes the lack of hyperparameter tuning, missing statistical tests, and data imputation leakage.

## Weaknesses

🔴 **W2.1 (Critical): Company-level data leakage in cross-validation.** The paper uses StratifiedKFold on company-year observations, meaning the SAME company routinely appears in both training and test folds (verified: 501 of 502 test companies also appear in training in Fold 0). With the prev_esg feature encoding a company's lagged rating, the model effectively memorizes company-level trajectories. This violates the fundamental assumption of independent test observations and inflates all CV performance metrics.

**Fix:** Use `GroupKFold(groups=stock_code)` to ensure all observations from a company are in either training OR testing, never both. This will likely reduce reported accuracies substantially.

🔴 **W2.2 (Critical): Data leakage through pre-split imputation.** The `09_merge_all_data.py` script imputes missing financial features with global medians computed over ALL data (including future years) BEFORE any train/test split. For the temporal validation (Exp6), this means:
- The scaler for financial features is computed using 2024–2025 test data
- Imputed values for 2022–2023 training observations are influenced by 2024–2025 data

This compromises the temporal validation, which is one of the paper's key claims. The temporal accuracy (79.8%) may be artificially inflated.

**Fix:** Impute within the training fold only, then apply the same imputation parameters to the test fold.

🔴 **W2.3 (Major): Class imbalance not addressed.** The A+ class has only 72 observations (1.9% of data). The 7-class distribution is highly imbalanced with a bimodal pattern. Yet no class imbalance techniques are employed:
- No class weights (e.g., `class_weight='balanced'`)
- No oversampling (SMOTE) or undersampling
- No cost-sensitive learning
- No separate per-class threshold optimization

The model achieves only 22% recall for A+ and 27% for B, meaning these classes are effectively unpredictable. The macro-F1 score partially captures this, but the paper underemphasizes the severity of the class imbalance problem.

🟡 **W2.4 (Moderate): Ordinal nature of target ignored.** ESG grades have a natural ordering (D < C < B < B+ < A < A+ < S). Standard classification models treat these as unordered categories, losing ordinal information. Ordinal regression, rank-based methods, or ordinal loss functions would be more appropriate. The 3-class simplification partially addresses this but at the cost of granularity.

🟡 **W2.5 (Moderate): No hyperparameter tuning, even basic.** While the authors justify this choice (determinant analysis > accuracy optimization), fixed hyperparameters weaken comparative conclusions. The relative ranking of models (e.g., XGBoost vs. LightGBM) may change under tuned settings. At minimum, a sensitivity analysis of key hyperparameters (max_depth, n_estimators) should be provided.

🟡 **W2.6 (Moderate): Multicollinearity inflates feature count and confuses SHAP.** Including both `market_cap` and `log_market_cap` is redundant. Similarly, `avg_close`, `max_price`, `min_price`, and `price_std` are highly correlated. With tree-based models, correlated features split SHAP importance among them, so the true importance of "firm size" is likely MUCH higher than any individual feature's SHAP value suggests. The paper acknowledges this in limitations but doesn't quantify it (e.g., by computing SHAP for a reduced, decorrelated feature set).

🟡 **W2.7 (Moderate): SHAP computed on full training data (Exp9).** Computing SHAP on the same data used for training risks reflecting overfitting patterns rather than true feature importance. A more rigorous approach would compute SHAP on held-out test folds.

🟡 **W2.8 (Moderate): SVM/MLP/LogReg temporal degradation is extreme and unexplained.** LogReg drops to 23.5% accuracy (below random guessing for 7 classes) in the temporal split. This extreme degradation is attributed to "scaler issues" but suggests a deeper problem — perhaps the StandardScaler fitted on 2022–2023 data produces catastrophically wrong transformations for 2024–2025 data due to market regime shifts. This should be diagnosed (e.g., compare feature distributions between periods).

## Questions

Q2.1: What is the cross-validation performance when using `GroupKFold(groups=stock_code)` instead of `StratifiedKFold`? I expect the prev_esg-only baseline to drop substantially.

Q2.2: Have you computed the Pearson or Spearman correlation between `market_cap` and `log_market_cap`? Between `market_cap` and `avg_daily_amount`? What is the effective dimensionality of your 41-feature space?

Q2.3: For the temporal experiment, can you verify that imputation medians computed only on the training period (2022–2023) produce different results than the global medians used?

Q2.4: Why is 2021 data excluded from the temporal split? The main dataset includes 2021–2025, but the temporal experiment only uses 2022–2025.

Q2.5: What is the within-company autocorrelation of ESG ratings? If most companies never change their rating, the high CV accuracy could largely reflect memorizing company-level fixed effects.

## Verdict

**Major Revision.** The company-level data leakage in cross-validation (W2.1) and the pre-split imputation leakage (W2.2) are critical issues that undermine the validity of reported results. These must be addressed before the paper can be considered for publication.

**Confidence:** 5/5 (very high — verified all claims against code and data)

---

# REVIEWER 3 (R3): Accounting / Finance Scholar

## Summary

This study examines the association between publicly available financial characteristics and KCGS ESG ratings for Korean listed firms. The paper finds that prior-year ESG rating is the dominant predictor, followed by market-based variables (market cap, trading activity), with financial statement variables contributing modestly. The study uses 12 accounting variables from Naver Finance and 13 stock market features.

## Strengths

1. **Practical relevance.** Understanding what financial characteristics predict ESG ratings has clear implications for investors, corporate managers, and regulators. The new-company prediction application (Exp7) addresses a genuine market need.

2. **Transparent data sourcing.** The paper clearly describes its data sources (KCGS, pykrx, Naver Finance) and provides the code on GitHub, enabling replication.

3. **Finding that market variables outperform accounting variables** is consistent with the "size bias" literature (Drempetic et al. 2020) and adds empirical support from the Korean context.

## Weaknesses

🔴 **W3.1 (Major): Naver Finance as a financial data source is problematic.** Academic finance research in Korea typically uses FnGuide, KIS-VALUE, or TS2000 — established databases with quality controls, audited data, and consistent coverage. Naver Finance is a consumer-facing web portal that scrapes and displays data without guarantees of accuracy, completeness, or temporal consistency. Using it as the primary source for financial statement variables undermines the paper's credibility in the finance community.

Moreover, only 33.5% of observations have actual Naver financial data (1,527 of 4,553). The remaining 66.5% use median-imputed values — meaning for most observations, "financial statement features" are just population medians. The finding that "financial statement variables contribute modestly" may simply reflect that most financial data is fake (imputed).

🔴 **W3.2 (Major): Variable selection lacks theoretical grounding.** The 12 financial variables appear to be chosen based on availability from Naver Finance rather than financial theory. Key variables from the ESG-financial performance literature are missing:
- **R&D expenditure** (innovation investment, strongly associated with ESG)
- **Capital expenditure** (capacity investment)
- **Cash flow from operations** (sustainability of earnings)
- **Tobin's Q** (market valuation of assets)
- **Board characteristics** (independence ratio, size — directly relevant to G component)
- **Foreign ownership ratio** (institutional investor pressure for ESG)
- **Firm age** (organizational maturity)
- **Dividend policy** variables (excluded due to "excessive missing values" but dividends are a key corporate governance signal)

The omission of these theoretically important variables weakens the claim that the paper identifies "financial determinants" of ESG ratings.

🔴 **W3.3 (Major): Endogeneity not addressed.** The paper identifies associations between financial variables and ESG ratings but cannot determine the direction of causation:
- Does high market cap **cause** high ESG ratings (resource availability)?
- Do high ESG ratings **cause** high market cap (investor preference)?
- Does a third variable (e.g., management quality) drive both?

The paper acknowledges this in limitations but doesn't employ any causal inference techniques (instrumental variables, difference-in-differences, regression discontinuity) or even discuss potential instruments. For a paper claiming to identify "determinants," this is a significant gap.

🟡 **W3.4 (Moderate): No industry-level analysis.** ESG ratings are inherently industry-relative — a chemical company faces different environmental standards than a software company. The paper includes sector dummies as features but doesn't analyze whether the determinant structure varies by industry. A finance scholar would expect industry-specific regressions or interaction effects.

🟡 **W3.5 (Moderate): Prior-year rating as a "feature" is tautological.** Using the prior-year ESG rating to predict the current-year ESG rating is essentially measuring the autocorrelation of the rating process. While informative, it's not a "financial determinant" — it's a property of the rating system itself. The paper's key contributions would be better served by focusing on Exp4 (no prev_esg) and exploring what financial variables predict rating *changes*.

🟡 **W3.6 (Moderate): Financial theory in the Literature Review is thin.** The paper cites meta-analyses (Friede et al., 2015) and crisis-period studies (Broadstock, Lins) but doesn't engage with deeper theoretical frameworks:
- Stakeholder theory (Freeman, 1984)
- Legitimacy theory (Suchman, 1995)
- Signaling theory (Spence, 1973) — particularly relevant for disclosure features
- Resource-based view (Barney, 1991) — firm resources enabling ESG

These frameworks would provide interpretive structure for the SHAP findings.

## Questions

Q3.1: Can you obtain complete financial data from FnGuide or DART for your full sample period (2020–2025) and re-run the experiments? This would address both the data quality concern and the high imputation rate.

Q3.2: What is the correlation between market_cap and revenue in your sample? If high (>0.8), the finding that "market variables outperform accounting variables" may partly reflect that market variables are simply better-measured versions of the same underlying construct (firm size).

Q3.3: Have you considered using ROE, debt_ratio, or quick_ratio as the key financial variables rather than absolute values like revenue and operating_income? Ratio variables are more comparable across firms of different sizes.

Q3.4: The paper excludes dividend variables due to "missing values exceeding 75%." But non-dividend-paying firms are a meaningful category. Could you encode dividend_per_share as a binary (pays/doesn't pay) variable instead?

## Verdict

**Major Revision.** The data quality issues (Naver Finance, 66.5% imputation) and lack of theoretical grounding in variable selection are fundamental weaknesses. The paper needs either (a) complete financial data from a standard database or (b) a much more careful discussion of why imputed data affects the conclusions.

**Confidence:** 4/5 (high — familiar with Korean financial data landscape)

---

# REVIEWER 4 (R4): Statistician

## Summary

The paper treats ESG rating prediction as a supervised classification problem and evaluates six models on a panel dataset of 3,760 company-year observations. The experimental design includes cross-validation, temporal validation, ablation studies, and feature importance analysis via SHAP.

## Strengths

1. **Multiple evaluation metrics.** Reporting accuracy, macro-F1, and weighted-F1 provides a nuanced view of performance, particularly for the imbalanced 7-class task.

2. **Ablation methodology.** The systematic addition/removal of feature groups (Exp1–5) is a well-designed approach to understanding marginal contributions.

3. **Temporal validation.** Testing future generalization (Exp6) is more realistic than pure CV and should be standard in financial ML papers.

## Weaknesses

🔴 **W4.1 (Critical): Cross-validation design ignores panel structure.** The data has a clear panel structure: 779 companies observed over 5 years. Using StratifiedKFold randomly assigns company-year observations to folds, allowing the same company to appear in both train and test. I verified that in Fold 0, 501 of 502 test-set companies also appear in training — a 99.8% overlap rate.

This means:
- The model can learn company-specific fixed effects (company X is always rated A)
- The prev_esg feature creates a direct channel for this leakage (the model sees company X's 2022 rating in training and predicts X's 2024 rating in testing)
- The reported CV accuracy is an optimistic estimate of true generalization

**The correct approach is GroupKFold by stock_code or, better, a nested temporal CV (train on years t−2 to t−1, test on year t).**

🔴 **W4.2 (Critical): No statistical significance testing.** The paper makes numerous comparative claims without statistical support:
- "XGBoost and RandomForest achieve the highest accuracies (58.9% and 59.1%)" — a 0.2 pp difference with std ~2.1% is not significant
- "LightGBM achieving the best accuracy (79.3%)" vs. XGBoost at 79.0% — within 1 std
- "Financial statement features may introduce noise" (Exp2 > Exp1) — unsupported claim

**At minimum, paired t-tests, Wilcoxon signed-rank tests, or McNemar's test should be applied to all model comparisons.** Given the small differences and wide standard deviations, many "findings" may be statistically indistinguishable from noise.

🔴 **W4.3 (Major): Pre-split imputation introduces information leakage.** Global median imputation computed before train/test splitting means:
- Test-fold data contributes to the imputation values used for training
- For temporal validation, future data (2024–2025) influences imputed values in the training period (2022–2023)
- This violates the temporal ordering assumption that is the entire point of Exp6

🟡 **W4.4 (Moderate): Multiple comparisons not corrected.** The paper reports results for 6 models × 9 experiments × 2 classification schemes = 108 comparisons. No correction for multiple testing (Bonferroni, Holm, FDR) is applied. With this many comparisons, some apparent patterns may be spurious.

🟡 **W4.5 (Moderate): Selection bias in sample construction.** The sample is restricted to KOSPI-listed firms. KOSDAQ firms (typically smaller, younger, more tech-oriented) are excluded. This limits generalizability and creates a truncation on firm size — the smallest public companies are excluded. Since firm size is the key ESG predictor, this truncation may attenuate the observed size effect.

🟡 **W4.6 (Moderate): No causal identification strategy.** The paper uses the word "determinants" in the title, implying causal factors. However, the analysis is purely predictive. "Predictors" or "correlates" would be more accurate terminology. True determinant identification would require:
- Panel regression with firm fixed effects
- Instrumental variable estimation
- Natural experiments (e.g., policy changes affecting specific firms)

🟡 **W4.7 (Moderate): Temporal validation design excludes 2021.** The main dataset spans 2021–2025, but the temporal split uses only 2022–2023 → 2024–2025. This means 728 observations from 2021 are excluded from the temporal experiment without justification.

🟡 **W4.8 (Minor): Standard deviations not reported for temporal/new-company experiments.** Exp6 and Exp7 report single-split results without confidence intervals. Bootstrap confidence intervals would strengthen these results.

## Questions

Q4.1: What is the company-level ICC (intraclass correlation coefficient) for ESG ratings in your panel? If ICC > 0.7, most variation is between companies, and the CV results are primarily capturing this between-company variation rather than within-company dynamics.

Q4.2: Can you re-run Exp1 with `GroupKFold(groups=stock_code)` and report the difference? This directly quantifies the inflation from panel-level leakage.

Q4.3: For the temporal experiment, what is the year-over-year ESG rating transition matrix? (i.e., what fraction of companies rated B in 2023 are rated B in 2024?)

Q4.4: Have you considered a mixed-effects model (random intercepts by company) as a baseline? This would naturally handle the panel structure and provide a more appropriate comparison for the ML models.

## Verdict

**Major Revision.** The cross-validation design (W4.1) is a critical flaw that invalidates the reported CV results. The paper must demonstrate results under GroupKFold or temporal CV. Additionally, the lack of statistical testing (W4.2) makes it impossible to determine which comparative findings are genuine.

**Confidence:** 5/5 (very high — the panel-data leakage was verified empirically)

---

# REVIEWER 5 (R5): Associate Editor (IEEE Access)

## Summary

This submission applies ML and SHAP to analyze the financial determinants of Korean KCGS ESG ratings. The paper is 15 pages with 10 figures, 30 references, and comprehensive appendices. It reports results from 9 experiments using 6 ML models on 3,760 observations.

## Strengths

1. **Well-structured manuscript.** The paper follows IEEE Access formatting conventions. Sections flow logically from introduction through methodology, results, discussion, limitations, and conclusion.

2. **Reproducibility.** Code is available on GitHub, data sources are publicly accessible, and the methodology is described in sufficient detail for replication.

3. **Comprehensive experimental coverage.** Nine experiments provide a thorough analysis from multiple angles. The temporal and new-company experiments add practical relevance beyond standard CV.

4. **Honest limitations section.** The paper acknowledges 10 specific limitations, including data quality issues, lack of causal inference, and data leakage. This candor is appreciated.

5. **Clear figures and tables.** The 10 figures and numerous tables are well-designed and informative. The confusion matrix visualization and SHAP summary plots are particularly effective.

## Weaknesses

🔴 **W5.1 (Major): Novelty is incremental.** The core approach — ML + SHAP for ESG prediction using financial data — has been demonstrated in multiple prior publications:
- Del Vitto et al. (2023): ML + SHAP for Refinitiv ESG
- D'Amato et al. (2021): Random Forest with financial ratios for ESG
- Lin & Hsu (2023): XGBoost + SVM for Taiwan ESG
- Sokolov et al. (2021): Automated ESG scoring with ML

The paper's novelty rests primarily on: (a) the Korean KCGS context, (b) the systematic ablation design, and (c) the sub-component analysis. While these are valid contributions, the methodological approach is not novel. The paper applies existing tools to a new dataset, which is characteristic of incremental work.

🔴 **W5.2 (Major): The main finding undermines the contribution.** The paper's title promises "financial determinants of ESG ratings," but the overwhelming finding is that ESG ratings are determined by *prior ESG ratings* (5.2× more important than the next feature). The financial determinants that the paper seeks to identify are dwarfed by this persistence effect. This creates a tension: the paper's most robust finding (persistence) is well-known in the rating literature, while its novel findings (financial determinant hierarchy) are statistically fragile and potentially inflated by methodological issues (W2.1, W4.1).

🟡 **W5.3 (Moderate): IEEE Access scope fit.** While IEEE Access has a broad scope including "computer science, electrical engineering, and related areas," this paper is primarily a finance/business application with standard ML tools. The engineering/CS contribution is limited — no new algorithms, architectures, or computational methods are proposed. The paper would be a better fit for journals like *Sustainability*, *Finance Research Letters*, or *Journal of Cleaner Production*.

🟡 **W5.4 (Moderate): Writing quality issues.**
- Several citation keys are internally inconsistent (different from actual authors), suggesting hasty preparation
- The Bloomberg ESG asset figure ($30T) lacks a formal citation
- Section V Discussion repeats information from Section IV Results; these could be tightened
- The phrase "financial determinants" is used throughout, but the analysis identifies "correlates" or "predictors" — the causal language is misleading
- The Battiston et al. and Gu et al. citations in the "Explainable AI" section are tangentially related and seem like padding

🟡 **W5.5 (Moderate): Over-reliance on XGBoost-centric narrative.** While the paper reports all 6 models, the narrative focuses heavily on XGBoost as "the best model." Yet RandomForest achieves higher 7-class accuracy (59.1% vs 58.9%) and LightGBM achieves higher 3-class accuracy (79.3% vs 79.0%). Without statistical testing, the XGBoost-centric framing is arbitrary.

🟡 **W5.6 (Minor): Generative AI disclosure.** The paper discloses use of "Claude, Anthropic" for "code development, data analysis pipeline construction, and manuscript drafting." While disclosure is appropriate, the extent of AI involvement in drafting raises questions about the depth of domain expertise reflected in the text. Some passages read as competent-but-generic summaries (e.g., the stakeholder theory discussion is absent despite being central to ESG research).

## Questions

Q5.1: What specific methodological contribution does this paper make beyond applying existing ML + SHAP tools to a new dataset?

Q5.2: Given that the main finding (rating persistence) is well-established in the credit rating and ESG literature, how does this paper advance the state of knowledge?

Q5.3: Would you consider reframing the paper around "ESG rating change prediction" rather than "ESG rating level prediction"? This would leverage the persistence finding constructively and provide a more novel contribution.

Q5.4: Can you provide evidence that the paper is a better fit for IEEE Access than for journals like Sustainability, Expert Systems with Applications, or Journal of Cleaner Production?

## Verdict

**Minor Revision (borderline).** The paper is competently executed and well-written, but the novelty is incremental and the main finding (persistence) paradoxically undermines the paper's stated contribution (financial determinants). If the methodological issues raised by R2 and R4 are addressed and the paper is reframed to better highlight its unique contributions (sub-component analysis, Korean context, ablation design), it could meet IEEE Access standards.

**Confidence:** 4/5 (familiar with IEEE Access standards and the ESG-ML literature)

---

# META-REVIEW

## Cross-Reviewer Consensus

### Issues Raised by Multiple Reviewers:

1. **Company-level data leakage in CV** (R2, R4) — Both reviewers independently identified this as a critical flaw. The 99.8% company overlap between train/test folds means CV results are inflated. **CRITICAL.**

2. **Pre-split imputation leakage** (R2, R4) — Global median imputation before any split compromises both CV and temporal validation. **MAJOR.**

3. **Causal language ("determinants") vs. observational evidence** (R3, R4, R5) — Multiple reviewers note the gap between the paper's causal framing and its purely predictive methodology. **MODERATE but pervasive.**

4. **Financial data quality** (R1, R3) — Naver Finance as an academic data source and the 66.5% imputation rate undermine the analysis of financial statement contributions. **MAJOR.**

5. **Incremental novelty** (R5, partially R2) — The ML + SHAP approach is well-established; the contribution is primarily a new dataset application. **MODERATE.**

### Unique Issues by Reviewer:

- **R1:** KCGS methodology evolution, Korean governance context, regulatory changes
- **R2:** Class imbalance handling, ordinal target treatment, multicollinearity
- **R3:** Theoretical grounding, missing key variables (R&D, board characteristics), endogeneity
- **R4:** Statistical testing, multiple comparisons, selection bias
- **R5:** Journal fit, contribution clarity, writing tightening

## Severity Classification

### 🔴 Critical (Must Fix Before Publication):
1. **Company-level CV leakage** — Re-run all CV experiments with GroupKFold(groups=stock_code)
2. **Pre-split imputation leakage** — Implement imputation within CV/temporal split
3. **No statistical significance tests** — Add paired tests for all model comparisons

### 🔴 Major (Strongly Recommended):
4. **Financial data quality** — Either obtain FnGuide/DART data or extensively discuss implications of 66.5% imputation
5. **Class imbalance** — Address A+/B class performance (class weights, SMOTE, or cost-sensitive learning)
6. **Variable selection justification** — Ground in financial theory; discuss missing variables (R&D, board structure, ownership)
7. **Causal language** — Replace "determinants" with "predictors" or "correlates" throughout

### 🟡 Moderate (Should Address):
8. **KCGS methodology discussion** — Discuss how KCGS methodology shapes observed feature importance
9. **Ordinal regression baseline** — Add at least one ordinal method as comparison
10. **Multicollinearity analysis** — Compute VIF or correlation matrix; consider reduced feature set
11. **Statistical testing for model comparisons** — Bonferroni-corrected paired tests
12. **Reframe contribution** — Consider rating *change* prediction as a more novel contribution
13. **Literature gaps** — Add stakeholder theory, signaling theory frameworks

### ⚪ Minor (Nice to Have):
14. **Fix "~800 companies per year"** → "732–791 companies per year"
15. **Fix Berg et al. correlation claim** (0.54 is mean, not minimum)
16. **Add Bloomberg ESG citation**
17. **Remove tangential citations** (Battiston, Gu) from XAI section or move to appropriate section
18. **Tighten Discussion** (reduce overlap with Results)

---

## Prioritized Action Items

### Priority 1: Before Resubmission (Required)

- [ ] **A1.** Re-implement cross-validation using `GroupKFold(groups=stock_code)`. Report new results for ALL CV experiments (Exp1–5, 8). Compare with current results to quantify inflation.
- [ ] **A2.** Move imputation INSIDE the CV loop and temporal split. Compute medians only on training data; apply to test data. Re-run Exp1–9.
- [ ] **A3.** Add paired statistical tests (Wilcoxon signed-rank or paired t-test) for all model comparisons within each experiment. Report p-values.
- [ ] **A4.** Replace "determinants" with "predictors" or "correlates" in title and throughout (unless causal methods are added).

### Priority 2: Strongly Recommended

- [ ] **A5.** Obtain financial data from FnGuide or DART for the full 2020–2025 period. If not feasible, conduct sensitivity analysis: (a) run experiments on the 33.5% subset with actual financial data; (b) compare results with vs. without imputed observations.
- [ ] **A6.** Address class imbalance for 7-class: add `class_weight='balanced'` to at least one model configuration and compare.
- [ ] **A7.** Compute and report: (a) feature correlation matrix for top 15 features; (b) VIF for linear model; (c) SHAP with decorrelated feature set (drop log_market_cap, merge correlated price features).
- [ ] **A8.** Add 2–3 paragraphs on KCGS methodology details: indicator count, weighting scheme, assessment process, recent changes. Discuss how methodology shapes the observed feature importance.
- [ ] **A9.** Add ordinal regression (proportional odds model) as a baseline in the model comparison.
- [ ] **A10.** Provide rating change statistics: % of companies changing grade per year, upgrade/downgrade rates, and transition matrix.

### Priority 3: Moderate Improvements

- [ ] **A11.** Add discussion of Korean corporate governance features (chaebol, cross-shareholding, National Pension Fund activism).
- [ ] **A12.** Discuss ESG regulatory changes in Korea (K-ESG Guidelines, mandatory disclosure 2025) and their potential impact on the analysis.
- [ ] **A13.** Justify the exclusion of 2021 data from Exp6 temporal validation, or include it.
- [ ] **A14.** Add bootstrap confidence intervals for Exp6 and Exp7 (single-split experiments).
- [ ] **A15.** Consider adding key missing variables if data is available: R&D expenditure, foreign ownership ratio, firm age.

### Priority 4: Minor Fixes

- [ ] **A16.** Fix "approximately 800 unique companies per year" → more precise language.
- [ ] **A17.** Fix Berg et al. citation: "average correlation of 0.54" not "as low as 0.54."
- [ ] **A18.** Add formal citation for Bloomberg $30T ESG assets claim.
- [ ] **A19.** Clean up .bib file: remove unused entries, fix misleading cite keys.
- [ ] **A20.** Tighten Discussion section to reduce repetition with Results.

---

## Overall Recommendation

### Score: **Major Revision**

The paper addresses a relevant research question with a systematic experimental design. The data verification confirms that all reported numbers are accurate and reproducible — a significant strength. However, three critical methodological issues (company-level CV leakage, pre-split imputation leakage, and absent statistical testing) undermine the reliability of the main results.

The paper's core tension — that its most robust finding (ESG persistence) undermines its stated contribution (financial determinants) — needs to be resolved through reframing. The authors should consider:

1. **Reframing as "ESG rating change prediction"** to leverage the persistence finding
2. **Focusing on Exp4/Exp7 (no prev_esg)** where financial variables must carry the full predictive load
3. **Deepening the Korean institutional context** to differentiate from generic ESG-ML papers

If the methodological fixes are implemented, the paper would be a solid contribution to the ESG literature through the IEEE Access venue, though the novelty remains incremental. The comprehensive experimental design, honest limitations disclosure, and full code availability are notable positives that should be preserved.

### Probability of Acceptance:
- **As-is:** 15–25% (methodological issues likely fatal at any ML-aware venue)
- **After Priority 1 fixes:** 50–65% (competitive for IEEE Access if framing improves)
- **After Priority 1 + 2 fixes:** 75–85% (strong candidate for IEEE Access)

---

*Review generated 2026-02-26. All numerical claims verified against source code (`10_full_experiments.py`, `09_merge_all_data.py`), data files (`merged_all.csv`, `full_experiment_results.json`, SHAP CSVs, classification reports), and the compiled bibliography (`.bbl`).*
