# REVIEW REPORT: ESG Determinants Paper

**Paper:** Machine Learning Analysis of Financial Determinants of Corporate ESG Ratings Using Korean KCGS Data  
**Target Journal:** IEEE Access (single-blind, no page limit, APC $1,995)  
**Review Date:** 2026-02-24  
**Checklist Version:** PAPER_CHECKLIST.md (17 sections)

---

## Executive Summary

| Status | Count |
|--------|-------|
| 🟢 OK | 68 |
| 🟡 Minor Issue | 22 |
| 🔴 Major Issue | 1 |

**Reviewer Simulation Verdict: Minor Revision**

The paper is well-structured, methodologically sound, and honest about limitations. The single major issue is a misleading bold-marking in a table. Minor issues are mainly rounding inconsistencies, a couple of AI-language tells, missing reproducibility details, and one reference author name error.

---

## 🔴 MAJOR ISSUES (1)

### 🔴 M1. Bold Marking in Ablation Table Misrepresents Best 3-Class Results

**Section:** 1 (숫자 일관성) — Bold verification  
**Location:** Table 4 (tab:ablation)

In the ablation table, the row `\textbf{All (Exp1)}` has ALL values bolded including the 3-class columns (.790, .788). However, **Exp2 (Stock+prev) achieves higher 3-class accuracy (.795) and W-F1 (.793)**. Bold in ML tables universally means "best result in column," so this is misleading.

The paper even acknowledges this in the text: *"In fact, the stock-price-only model slightly outperforms the all-features model for 3-class accuracy"* — which directly contradicts the bolding.

**Fix instruction:**

Option A — Bold the actual best per column:
```latex
% OLD
Stock+prev (Exp2) & .585 & .575 & .795 & .793 \\
\textbf{All (Exp1)} & \textbf{.589} & \textbf{.579} & \textbf{.790} & \textbf{.788} \\

% NEW — Bold actual best in each column
Stock+prev (Exp2) & .585 & .575 & \textbf{.795} & \textbf{.793} \\
All (Exp1) & \textbf{.589} & \textbf{.579} & .790 & .788 \\
```

Option B — Remove all bolding from this table (since it's an ablation comparison, not a "best model" table) and let the text explain the key takeaways.

---

## 🟡 MINOR ISSUES (22)

### Category: Number Consistency (Section 1)

#### 🟡 N1. MLP Temporal W-F1 (7-class) Off by 0.001
**Location:** Table 6 (tab:temporal), MLP row, 7-class W-F1  
**Paper:** `.273`  
**JSON source:** `0.272475190019626` → rounds to `.272` (4th decimal = 4 < 5, no round-up)  
**Fix:** Change `.273` → `.272`

#### 🟡 N2. MLP Temporal W-F1 (3-class) Off by 0.001
**Location:** Table 6 (tab:temporal), MLP row, 3-class W-F1  
**Paper:** `.452`  
**JSON source:** `0.4514571648622216` → rounds to `.451`  
**Fix:** Change `.452` → `.451`

#### 🟡 N3. D-class Recall Percentage in Confusion Matrix Text
**Location:** Section IV-C, first paragraph  
**Paper:** `D (72.1\%, 621/862)`  
**Calculation:** 621/862 = 72.04% → rounds to 72.0%, not 72.1%  
**Fix:**
```latex
% OLD
D (72.1\%, 621/862)
% NEW
D (72.0\%, 621/862)
```

#### 🟡 N4. Low-class Precision in Text
**Location:** Section IV-C, second paragraph  
**Paper:** `The Low class achieves the highest precision (88.2%)`  
**Calculation:** 1624/1839 = 88.31% → rounds to 88.3%  
**Fix:** Change `88.2%` → `88.3%`

#### 🟡 N5. Low-class Recall Inconsistency Between Text and Table
**Location:** Section IV-C, second paragraph  
**Paper text:** `recall (89.9%)`  
**Per-class table:** `.90` (i.e., 90.0%)  
**Calculation:** 1624/1805 = 89.97% → rounds to 90.0%  
**Fix:** Change `89.9%` → `90.0%` in text (consistent with table's .90)

#### 🟡 N6. High-class Precision in Text
**Location:** Section IV-C, second paragraph  
**Paper:** `76.7\% precision`  
**Calculation:** 690/899 = 76.75% → more accurately 76.8%  
**Fix:** Change `76.7\%` → `76.8\%` (or leave as-is; truncation vs rounding difference)

#### 🟡 N7. Confusion Matrix Caption D-class Recall
**Location:** Figure 2 caption  
**Paper:** `D: 72\%`  
**Actual:** 72.0% — This is fine as a rounded integer.  
**Status:** Acceptable (integer rounding), but inconsistent with text's "72.1%". If N3 is fixed, this becomes consistent.

---

### Category: Reference Verification (Section 6)

#### 🟡 R1. Sokolov et al. — Author First Name Error
**Location:** refs.bib, entry `sokolov2021building`  
**BibTeX:** `Ding, Jeremy`  
**Actual author:** Jack Ding (RiskLab Toronto, University of Toronto)  
**Verified via:** The Journal of Impact and ESG Investing, Vol. 1, No. 3, pp. 39-50  
**Fix:**
```bibtex
% OLD
author={Sokolov, Alexei and Mostovoy, Jonathan and Ding, Jeremy and Seco, Luis},
% NEW
author={Sokolov, Alexei and Mostovoy, Jonathan and Ding, Jack and Seco, Luis},
```

#### 🟡 R2. Battiston et al. — Mischaracterization in Text
**Location:** Section II-D (Related Work), last paragraph  
**Paper says:** "Battiston et al. used interpretable models to assess climate-related financial risks"  
**Actual paper:** "A climate stress-test of the financial system" — uses financial network analysis and climate policy scenario modeling, NOT "interpretable ML models" in the XAI sense  
**Fix:**
```latex
% OLD
Battiston \etal~\cite{battiston2017climate} used interpretable models to assess climate-related financial risks
% NEW
Battiston \etal~\cite{battiston2017climate} developed a climate stress-test framework to assess climate-related financial risks in banking networks
```

#### 🟡 R3. Mismatched BibTeX Keys (Cosmetic)
Multiple BibTeX keys don't match their content (e.g., `oh2021kcgs` → year 2018, `park2022corporate` → year 2020, `kim2023esg` → year 2022, `shin2023esg` → year 2020, `hong2012financial` → year 2009). These don't affect the compiled paper (LaTeX uses the bib entry data, not the key name), but messy for maintenance. Low priority.

#### 🟡 R4. Reference Count on Lower End
**Count:** 30 unique cited references  
**IEEE Access typical:** 30–60 references  
**Status:** Acceptable but on the lean side. Consider adding 2–3 recent (2024–2025) ESG-ML papers to strengthen currency of literature review.

---

### Category: Methodology (Section 5)

#### 🟡 M2. Global Median Imputation May Introduce Minor Data Leakage
**Location:** Section III-B  
Financial features imputed using "the global median across all available observations" — if computed on the full dataset before CV/temporal splits, test set information leaks into training. For tree-based models with the prior-ESG feature dominating, the impact is likely negligible, but should be acknowledged.  
**Fix:** Add one sentence to Limitations: *"Additionally, the global median imputation was applied before cross-validation splits, introducing a minor form of data leakage for financial features; however, given the dominance of the prior-year ESG rating and the relatively low importance of imputed features, the practical impact is expected to be minimal."*

#### 🟡 M3. Multicollinearity Not Discussed (Affects SHAP Interpretation)
**Location:** Section III / Section IV-D  
`market_cap` and `log_market_cap` are both features (rank 3 and 17 in SHAP), along with other correlated features (market_cap ↔ avg_daily_amount ↔ shares). For tree-based models, this doesn't affect predictions but SHAP values are distributed across correlated features, potentially underestimating the true importance of "firm size" as a concept.  
**Fix:** Add a sentence in Section V or Limitations: *"We note that several features capture overlapping information (e.g., market\_cap and log\_market\_cap, or market\_cap and avg\_daily\_amount). For tree-based models, this multicollinearity does not affect prediction accuracy but may distribute SHAP values across correlated features, meaning the collective importance of firm size is likely higher than any individual feature's SHAP value suggests."*

#### 🟡 M4. No Statistical Significance Tests
**Location:** Acknowledged in Limitations Section VI  
Differences between top models are within 1 percentage point. Without paired t-tests or Wilcoxon signed-rank tests, claims like "XGBoost leads" or "tree-based models outperform" are soft. The paper's Limitations section acknowledges this. **No fix required** beyond what's already there, but a reviewer will likely request this.

---

### Category: AI Language (Section 8)

#### 🟡 L1. "remarkable" in Conclusion
**Location:** Line 758, Section VII (Conclusion)  
```
ESG ratings exhibit remarkable temporal persistence
```
"Remarkable" is a known AI-language tell.  
**Fix:**
```latex
% OLD
ESG ratings exhibit remarkable temporal persistence
% NEW
ESG ratings exhibit strong temporal persistence
```
(Note: the Abstract already uses "strong temporal persistence" — this also fixes an internal inconsistency.)

#### 🟡 L2. "the most comprehensive meta-analysis to date" (Borderline)
**Location:** Line 113, Section II-B  
This describes Friede et al.'s work (genuinely one of the largest ESG meta-analyses), so it's factually defensible. However, it's an evaluative claim — consider softening.  
**Fix (optional):**
```latex
% OLD
conducted the most comprehensive meta-analysis to date
% NEW
conducted a large-scale meta-analysis
```

---

### Category: Journal Specifications (Section 13)

#### 🟡 J1. Missing Experiment Environment Details
**Location:** Section III (Methodology)  
Python version, scikit-learn/XGBoost/LightGBM library versions, and hardware (CPU/GPU, RAM) are not specified. IEEE Access reviewers may request these for reproducibility.  
**Fix:** Add a sentence like: *"All experiments were implemented in Python 3.x using scikit-learn 1.x, XGBoost 2.x, LightGBM 4.x, and SHAP 0.x on a machine with [CPU/RAM specs]. Complete version details are available in the code repository."*

#### 🟡 J2. Code/Data Availability Weak
**Location:** Data Availability section  
Current text: *"available from the corresponding author upon reasonable request"*  
This is increasingly frowned upon. IEEE Access encourages public repositories.  
**Fix:** Consider setting up a GitHub/Zenodo repository before submission, or at minimum: *"The processed dataset and analysis code will be made publicly available upon acceptance at [URL]."*

---

### Category: Submission Format (Section 16)

#### 🟡 S1. No Cover Letter Mentioned
IEEE Access requires a cover letter for submission. Not in the paper (expected), but ensure one is prepared addressing: (1) novelty/contribution, (2) relevance to IEEE Access scope, (3) no simultaneous submission elsewhere.

---

### Category: Reviewer Concerns (Section 17)

#### 🟡 V1. "Substantially Outperforms" Claim
**Location:** Section V-A (Discussion)  
*"Our best model (79.5%, Exp2) exceeds this baseline by 3.7 percentage points"*  
The word "exceeds" is fine, but elsewhere the paper uses "substantially outperforms" for ML models vs. majority baseline (25.1% → 79%). Ensure "substantially" is not used for the 3.7pp improvement over the persistence baseline.  
**Status:** Checked — the 3.7pp improvement is described as "exceeds" not "substantially outperforms." ✅ But watch for this in any future revision.

#### 🟡 V2. Incremental Contribution Concern
The contribution is primarily applying standard ML methods (XGBoost, SHAP) to a new dataset (Korean KCGS). While the findings are informative and well-executed, a reviewer may challenge novelty. The paper mitigates this by: (1) systematic 9-experiment ablation, (2) sub-component SHAP analysis, (3) new-company prediction scenario. For IEEE Access's broad scope, this should be sufficient, but strengthen the contribution statement if challenged.

#### 🟡 V3. Causality Limitation Could Be Strengthened
The paper disclaims causality in Limitations, but the Discussion section occasionally uses language that could be read as causal:  
- *"ESG ratings partly capture firm size and visibility effects"* (could imply ESG agencies *use* these as inputs)  
- *"firm visibility plays a particularly important role in social assessments"*  
These are borderline; a careful reviewer may push back. Consider adding "as reflected in" or "as indicated by the association with" to be safer.

---

## 🟢 PASSED ITEMS (68)

### Section 1: Number Consistency
- 🟢 Abstract numbers all cross-verified against JSON (3,760 observations, 779 firms, 75.8%, 62.6%, 53.0%, 79.8%, 64.4%)
- 🟢 Conclusion numbers all consistent with Abstract and JSON
- 🟢 Table 3 (Exp1) — all 36 cells verified against JSON
- 🟢 Table 4 (Ablation) — 20 XGBoost values verified against JSON
- 🟢 Table 6 (Temporal) — 22 of 24 cells verified (2 minor issues flagged above)
- 🟢 Table 7 (New Company) — all 24 cells verified against JSON
- 🟢 Table 5 (Subcomponents) — all 12 cells verified against JSON
- 🟢 Summary Table 9 — all 22 values verified against JSON
- 🟢 SHAP values in text all verified (1.688, 0.323, 0.268, 0.198, 0.196, 0.181, 0.179, 0.109, 0.065, 0.057)
- 🟢 Sub-component SHAP values verified (E: 1.620, S: 1.616, G: 1.395, G trading_days: 0.430)
- 🟢 Percentage calculations correct (5.2× ratio: 1.688/0.323=5.226≈5.2; 3.7pp: 79.5-75.8)
- 🟢 Per-class precision/recall/F1 all verified against confusion matrix
- 🟢 Figure captions consistent with table values (integer rounding)

### Section 2: Comparison Fairness
- 🟢 Same metrics (accuracy, macro-F1, weighted-F1) across all experiments
- 🟢 Same dataset used across experiments
- 🟢 Same experimental conditions within each experiment
- 🟢 Hyperparameters fixed and identical across experiments (explicitly justified)
- 🟢 No missing entries ("--") in tables
- 🟢 Baseline models not unfairly disadvantaged (same hyperparameter philosophy)

### Section 3: Claims-Evidence
- 🟢 All three main findings supported by experimental evidence
- 🟢 No single-observation generalizations
- 🟢 Confounding variables acknowledged (Limitations: "confounding by unobserved variables")
- 🟢 Ablation shows each component's contribution honestly
- 🟢 Negative results reported (Exp2 > Exp1 for 3-class; financial features add noise)
- 🟢 "Significantly" not used without statistical backing

### Section 4: Fact Checking
- 🟢 Bloomberg Intelligence $30T/2022, $40T/2030 claim — verified via Bloomberg press release (Jan 2024)
- 🟢 Friede et al. "over 2,000 studies, ~90% non-negative" — verified
- 🟢 Berg et al. "correlation as low as 0.54" — consistent with their findings
- 🟢 KCGS 7-point scale (S through D) — consistent with public KCGS documentation
- 🟢 Dataset statistics internally consistent (5,408 - 64 = 5,344; 1,568/2,357 = 66.5%)
- 🟢 Lins et al. description verified against actual paper findings

### Section 5: Methodology
- 🟢 No temporal data leakage in temporal validation (train 2022-2023, test 2024-2025)
- 🟢 Standardization within CV loop (explicitly stated)
- 🟢 Prior-year ESG rating properly lagged (within-company shift)
- 🟢 Class imbalance handled (majority baseline reported, macro-F1 used)
- 🟢 Fixed random seed (42) for reproducibility
- 🟢 5-fold stratified CV appropriate for dataset size
- 🟢 Hyperparameter choice justified (consistency > tuning, given SHAP focus)

### Section 6: Reference Verification (Web-Searched)
- 🟢 Berg, Kölbel, Rigobon (2022) — Review of Finance 26(6), 1315-1344 ✓
- 🟢 Friede, Busch, Bassen (2015) — J. Sustainable Finance & Investment 5(4), 210-233 ✓
- 🟢 Chatterji et al. (2016) — Strategic Management Journal 37(8), 1597-1614 ✓
- 🟢 Lins, Servaes, Tamayo (2017) — Journal of Finance 72(4), 1785-1824 ✓
- 🟢 Del Vitto, Marazzina, Stocco (2023) — Annals of Operations Research, DOI confirmed ✓
- 🟢 D'Amato, D'Ecclesia, Levantesi (2021) — Decisions in Economics and Finance 44(2), 1087-1110 ✓
- 🟢 Lin, Hsu (2023) — Sustainability 15(19), 14106 ✓
- 🟢 Yoon, Lee, Byun (2018) — Sustainability 10(10), 3635 ✓
- 🟢 Do, Kim (2020) — Sustainability 12(7), 2664 ✓
- 🟢 Son, Kim (2022) — Frontiers in Psychology 13, 893535 ✓
- 🟢 Crespi, Migliavacca (2020) — Sustainability 12(16), 6398 ✓
- 🟢 Schimanski et al. (2024) — Finance Research Letters 61, 104979 ✓
- 🟢 Dimson, Marsh, Staunton (2020) — J. Portfolio Management 47(1), 75-87 ✓
- 🟢 Gu, Kelly, Xiu (2020) — Review of Financial Studies 33(5), 2223-2273 ✓
- 🟢 Battiston et al. (2017) — Nature Climate Change 7(4), 283-288 ✓ (bibliographically; description flagged)
- 🟢 Sokolov et al. (2021) — J. Impact and ESG Investing 1(3), 39-50 ✓ (first name error flagged)
- 🟢 Chen & Guestrin (2016) XGBoost — KDD 2016, pp. 785-794 ✓
- 🟢 Ke et al. (2017) LightGBM — NeurIPS 2017 ✓
- 🟢 Breiman (2001) Random Forests — Machine Learning 45(1), 5-32 ✓
- 🟢 Lundberg & Lee (2017) SHAP — NeurIPS 2017 ✓
- 🟢 Lundberg et al. (2020) TreeSHAP — Nature Machine Intelligence 2(1), 56-67 ✓
- 🟢 Molnar (2020) Interpretable ML book ✓
- 🟢 No fabricated references detected — all 30 cited references verified as real publications

### Section 7: Logic Consistency
- 🟢 Introduction RQs addressed in Results (RQ1→Exp1-5, RQ2→Exp8-9, RQ3→Exp7)
- 🟢 No story contradictions (persistence finding consistent throughout)
- 🟢 Limitations don't contradict Conclusion
- 🟢 SHAP formula mathematically correct
- 🟢 All proposed experiments actually conducted

### Section 8: AI Language
- 🟢 No "delves into", "it is worth noting", "novel framework", "leveraging", "emerged as"
- 🟢 No "underscores", "notably", "intriguingly", "dramatically", "striking", "sobering"
- 🟢 No "To the best of our knowledge" claims
- 🟢 Consistent use of "we" throughout (no "I" / passive inconsistency)
- 🟢 No empty sections

### Section 9-12: Additional Checks
- 🟢 "So what" test passed (practical value for investors, corporate managers)
- 🟢 Results non-trivial (persistence finding, market > financial, sub-component differences)
- 🟢 Subject is active (ESG-ML is current topic with 2023-2024 publications)
- 🟢 No invented round numbers detected
- 🟢 Causal vs correlation distinction maintained (Discussion uses "associated with")
- 🟢 No double standards in model evaluation

### Section 13: Journal Specifications
- 🟢 IEEE Access template used (`\documentclass[journal]{IEEEtran}`)
- 🟢 Abstract within limit (~170 words, limit 250)
- 🟢 Keywords: 8 (IEEE Access recommends 3-10)
- 🟢 Two-column format correct
- 🟢 booktabs style tables
- 🟢 Figure captions self-contained
- 🟢 Paper length appropriate (no page limit for IEEE Access)

### Section 14: Author Information
- 🟢 Department: "Department of Software, Ajou University" — correct
- 🟢 Email: yjkim0123@ajou.ac.kr — correct
- 🟢 ORCID: 0000-0003-4234-4883 — correct
- 🟢 Address: Suwon 16499, Republic of Korea — correct
- 🟢 Co-author: Department of Accounting, Hannam University, Daejeon 34430 — correct
- 🟢 Author biographies present with photos

### Section 15: Review Type & Blinding
- 🟢 IEEE Access is single-blind — author information correctly included
- 🟢 No need for anonymization
- 🟢 All author details present (names, affiliations, ORCID, emails)

### Section 16: Submission Format
- 🟢 IEEE Access LaTeX template
- 🟢 CRediT Author Statement present
- 🟢 Declaration of Interest present
- 🟢 Data Availability Statement present
- 🟢 AI Use Declaration present
- 🟢 Author biographies with photos

---

## REVIEWER SIMULATION (Section 17)

### A. Motivation & Novelty

| Item | Status | Notes |
|------|--------|-------|
| Gap clearly defined | 🟢 | Korean KCGS understudied; systematic ablation rare |
| Differentiation specific | 🟢 | Korean market + 9-experiment ablation + sub-component SHAP |
| No duplicate publication | 🟢 | No identical Korean ESG-ML paper found |
| Contribution type | 🟡 | Primarily findings (what drives KCGS ratings) using standard methods; novel for this data |

### B. Experimental Design

| Item | Status | Notes |
|------|--------|-------|
| Cherry-picking | 🟢 | All 9 experiments reported with consistent results |
| Hyperparameter justification | 🟢 | Defaults justified; fair cross-experiment comparison |
| Data quantity | 🟢 | 3,760 obs / 41 features: adequate |
| CV fold count | 🟢 | 5-fold stratified; standard choice |
| Class imbalance | 🟢 | Majority baseline + macro-F1 |
| Temporal leakage | 🟢 | Proper lag construction |
| Feature engineering bias | 🟢 | Standard financial/market indicators |

### C. Results Interpretation

| Item | Status | Notes |
|------|--------|-------|
| Overstatement | 🟢 | Claims proportionate to evidence |
| Fair baselines | 🟢 | Majority baseline + 6 diverse models |
| Negative results reported | 🟢 | Financial data limited value; Exp2 > Exp1 |
| Causation vs correlation | 🟢 | Explicitly disclaimed in Limitations |
| Generalization claims | 🟢 | Limited to Korean KOSPI; acknowledged |
| p-hacking | 🟡 | No formal significance tests (acknowledged) |

### D. Writing Quality

| Item | Status | Notes |
|------|--------|-------|
| Abstract accuracy | 🟢 | All numbers verified against source |
| Figures self-explanatory | N/A | Cannot verify image quality from .tex |
| Related work fairness | 🟡 | Could add 2-3 more recent (2024-2025) papers |
| Limitations honest | 🟢 | Thorough: 8 limitations covering causality, data coverage, single system, etc. |
| Paper length | 🟢 | Appropriate for IEEE Access |
| English quality | 🟢 | Clean writing; minimal AI-tells |

### E. Reproducibility & Ethics

| Item | Status | Notes |
|------|--------|-------|
| Code/data | 🟡 | "Upon request" — should target public repo |
| Experiment environment | 🟡 | Python/library versions and hardware not specified |
| AI use declared | 🟢 | Explicitly declared (Claude, Anthropic) |
| Research ethics | 🟢 | Public data only; no IRB needed |
| Data licenses | 🟢 | Public sources (KRX portal, Naver Finance, pykrx MIT license) |

### Final Verdict: **Minor Revision**

**Reasoning:** The paper is solid work with a clearly defined research question, honest reporting, and thorough experimental design (9 experiments with systematic ablation is commendable). The single major issue (bold marking) is easy to fix. No methodological flaws, no fabricated data, no fake references. The contribution is somewhat incremental (standard ML on new data) but appropriate for IEEE Access's broad scope. A careful R1 review would likely result in "Minor Revision" with requests for: (1) statistical significance tests, (2) code availability, (3) experiment environment details.

**Risk Factors for Desk Reject:** Low. The paper is within IEEE Access scope (interdisciplinary, ML + finance), uses proper template, and addresses a topic of current interest.

---

## PRIORITY FIX LIST

### Must Fix Before Submission (🔴)
1. Fix bold marking in ablation table (M1)

### Should Fix (🟡, High Priority)
2. Fix 6 rounding inconsistencies (N1-N6)
3. Fix "remarkable" → "strong" in Conclusion (L1)
4. Fix Sokolov et al. author name: Jeremy → Jack (R1)
5. Fix Battiston et al. description in text (R2)
6. Add multicollinearity note to Discussion/Limitations (M3)
7. Add experiment environment details (J1)

### Nice to Fix (🟡, Lower Priority)
8. Add imputation leakage note to Limitations (M2)
9. Soften "most comprehensive" → "large-scale" for Friede et al. (L2)
10. Strengthen code availability statement (J2)
11. Add 2-3 recent references (R4)
12. Prepare cover letter (S1)

---

*Report generated by adversarial review subagent, 2026-02-24.*
*All numbers cross-referenced against `full_experiment_results.json`.*
*30/30 cited references web-searched and verified.*
