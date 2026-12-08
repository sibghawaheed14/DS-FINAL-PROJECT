# Assignment requirements and acceptance evidence

Status: design stage; implementation and final deliverables are not yet complete.
Source: user-supplied DS_Final_Project.pdf, six pages. This matrix summarizes project requirements, not extra authority to take external actions.

| Requirement | Planned evidence | Lead | State |
|---|---|---|---|
| Verify both application file shapes | Input manifest, schema checks, notebook 01 | Ayesha | Verified by reading supplied files: 307511x122 and 48744x121 |
| Official dictionary and acquisition record | README download directions and manifest with hashes | Ayesha | Pending |
| Missing percentages and MCAR/MAR/structural hypotheses | Missingness audit and report caveats | Ayesha | Pending |
| Justified extreme missingness drop threshold | Fitted fold-local cleaner and rationale | Ayesha | Pending |
| Median/mode imputation and missing indicators | Fitted ColumnTransformer | Ayesha | Pending |
| DAYS_EMPLOYED sentinel flag and NaN replacement | Cleaning module, counts, invariant tests | Ayesha | Pending |
| Positive scales for birth/employment/ID publication | Cleaning module and feature dictionary | Ayesha | Pending |
| Rare categories including CODE_GENDER XNA | Category audit and documented policy | Ayesha | Pending |
| Income and credit outlier diagnosis/remediation | Training quantiles, plots, fitted transformations | Ayesha | Pending |
| Stratified train/validation/test split before fitting | Saved split manifest and overlap tests | Ayesha | Pending |
| Target plot and mathematical accuracy critique | EDA notebook and report | Ayesha | Pending |
| Continuous distributions and categorical rates/counts | Annotated EDA figures | Ayesha | Pending |
| Signed target correlations and heatmap | Correlation table and figure | Ayesha | Pending |
| Statistical testing | Effect sizes and adjusted p-values | Ayesha | Pending |
| At least five justified domain features | Eight feature definitions and safe ratio tests | Ayesha | Pending |
| One-hot plus high-cardinality frequency encoding | ColumnTransformer fit within each fold | Ayesha | Pending |
| Numeric RobustScaler and imbalance handling | Pipeline definitions and class-weight comparisons | Ayesha | Pending |
| OLS out-of-bounds, heteroscedasticity, outlier sensitivity | Diagnostic experiment, table, residual plot | Sibgha | Pending |
| Vanilla logistic baseline | Weak-penalty model and metrics | Sibgha | Pending |
| Tuned L2 logistic plus coefficient shrinkage | CV search and shrinkage table | Sibgha | Pending |
| L1 logistic plus zeroed predictors | Sparsity/coefficient table | Sibgha | Pending |
| Depth-constrained decision tree | Model configuration and metrics | Sibgha | Pending |
| Random forest | Model configuration and metrics | Sibgha | Pending |
| Gradient boosting ensemble heading | Gradient boosting benchmark | Sibgha | Pending |
| Every finalist scored on held-out labelled test | Locked evaluation and metrics artifacts | Sibgha | Pending |
| Five-fold stratified CV mean +/- SD | Five-fold scores, selected configuration, run metadata | Sibgha | Pending |
| Exact model/configuration in leaderboard | Model comparison CSV, README and PDF | Sibgha | Pending |
| Class-1 precision/recall/F1 at 0.50 and tuned threshold | Threshold-specific evaluation table | Sibgha | Pending |
| ROC-AUC, log-loss, Brier score | Comparison table | Sibgha | Pending |
| Combined ROC and PR figures | Evaluation plots | Sibgha | Pending |
| Winning logistic odds ratios | Named coefficients, reference groups and scaled units | Sibgha | Pending |
| Error analysis and explainability | False-positive/negative diagnostics and limitations | Sibgha | Pending |
| notebooks/, src/, reports/, slides/ | Repository structure and executed notebooks | Both | Pending |
| Pinned requirements and reproducible commands | requirements.txt, README, clean-run checks | Both | Pending |
| No raw CSV in Git; data/ ignored | .gitignore and tracked-file audit | Both | Pending |
| Cleaned datasets for digital submission | Ignored data/processed exports and local manifest | Both | Pending |
| Consolidated PDF with work distribution first | reports/final_report.pdf, text and visual checks | Both | Pending |
| Member branches and meaningful scoped commits | Two remote branches with transparent AI-assisted commits | Both | Local branches created; remote push pending |
| Actual equal active student contributions | Member review, corrections, and truthful contribution record | Both | Members must confirm actual activity |
| Viva preparation and full-pipeline understanding | slides/viva_walkthrough.md and practice | Both | Human presentation pending |
| Submit URL, code, cleaned data and final PDF via GCR | Local submission checklist | Both | Human submission pending |

A planning commit is not evidence that an experiment ran or that a student independently completed the planned implementation. The user authorized Git author attribution for both members; AI assistance and remaining human responsibilities must remain visible.
