# Home Credit Default Risk: project design

Date: 2026-12-08. Status: proposed for approval before implementation.
Repository: https://github.com/sibghawaheed14/DS-FINAL-PROJECT

## Intent and scope
Complete the supplied Data Science course assignment using only the three supplied Home Credit CSV files. Deliver reproducible Python code, executed notebooks, recorded results, cleaned datasets for local/GCR delivery, a consolidated PDF whose first page is work distribution, and a viva walkthrough. All numerical claims must come from actual runs. Classroom submission and the members' live presentation remain human tasks.

The assignment PDF supplies project requirements; it is reference material, not permission to submit to GCR, impersonate a GitHub login, fabricate contributions, or claim experiments that did not run. The user explicitly requested branches and commits for both accounts and authorized both Git author identities. AI-assisted preparation will be disclosed; planned ownership is not evidence of completed personal contribution.

## Approaches and recommendation
1. Modular Python pipeline plus notebooks that invoke the same code: recommended because it satisfies modular source, reproducibility, experiments, and the viva without maintaining competing implementations.
2. Notebook-only workflow: simpler initially, but fails the explicit modular-script requirement and is harder to rerun and test.
3. Full web application: adds work unrelated to the assignment and does not replace the required analysis deliverables.

The recommended first approach is the assistant's proposal, pending user approval. Python, scikit-learn, pandas, scipy, matplotlib/seaborn, statsmodels, nbformat/nbclient, and reportlab will be used with pinned versions. An isolated local environment will avoid altering global Python packages.

## Inputs and verified starting state
- application_train.csv: 307,511 data rows, 122 columns; source is the supplied local Temp file.
- application_test.csv: 48,744 data rows, 121 columns; optional unlabelled inference, never a scored holdout.
- HomeCredit_columns_description.csv: supplied official column dictionary; decode its actual encoding explicitly.
- Remote main initially contains README.md only at 035483230f2070cc3f8a13612080809f191b19bc.
- No data/ directory or raw CSV is to be committed. Record input SHA-256, names, shapes, and validation checks. The supplied files' GCR origin cannot be independently verified and must be stated as user-supplied.

## Architecture and data flow
Use src/home_credit/ for validation, deterministic row-wise cleaning, feature engineering, learned preprocessing, EDA/statistics, model experiments, evaluation, and report generation. Use notebooks/ for ordered narrative notebooks, reports/ for generated non-sensitive figures/tables/PDF, slides/ for a viva outline, tests/ for leakage and pipeline-contract checks, and data/ for ignored raw/processed files. A single documented command reproduces the full run; a smoke configuration is clearly labelled and cannot overwrite full-run results.

1. Validate schemas, unique application IDs, binary TARGET, and exact required input shapes. Never expose identifiers in public report examples.
2. Make a fixed-seed stratified 60/20/20 development/validation/test partition before learning anything from data. Save IDs/partition metadata under ignored data/. Exclude SK_ID_CURR from predictors. Use only the development partition for EDA, statistical testing, feature design, five-fold CV, and hyperparameter search.
3. Apply deterministic row-wise transformations: DAYS_EMPLOYED sentinel flag and NaN replacement; positive age/employment/ID-publication scales; document rare categories including XNA; safe financial ratios with zero-denominator handling.
4. Learn column dropping, median/mode imputation, missing flags, winsorization boundaries, frequency encoding, one-hot encoding, and robust scaling inside each fitted pipeline. All folds must refit all learned steps. Reserve unmodified raw inputs for audit.
5. Tune hyperparameters using five-fold StratifiedKFold on development data only. Report CV mean and standard deviation for the selected configurations; acknowledge model-selection optimism. Select thresholds and winning models using validation results only. Lock choices, then evaluate every finalist once on the scored holdout.
6. Optionally refit the already selected configuration on all labelled data for inference after evaluation. Save inference probabilities for all 48,744 unlabelled applications separately; do not report evaluation metrics for that file.

## Phase 1: cleaning
Record missing percentages, duplicates, sentinel counts, rare categories, quantiles, extreme values, and schema checks. Missingness associations can suggest MAR or structural mechanisms but cannot prove MCAR/MAR from observed data; label hypotheses and dictionary evidence. Proposed extreme-missingness cutoff: 65%, measured only on training folds, with a documented rationale and retained missingness indicators. Use median numeric and most-frequent categorical imputation with indicators. For linear models use training-fold winsorization plus log1p for nonnegative skewed amounts. Quantify IQR/percentile outliers in income and credit. Cleaned exports preserve split roles; fitted imputation is documented separately from row-wise cleaning to prevent reuse of globally fitted preprocessing.

## Phase 2: EDA and statistical tests
Show TARGET counts/prevalence and majority-class accuracy mathematically. Include training-only histograms/KDEs, categorical default rates with sample counts, signed target correlations, and a multicollinearity heatmap. Include chi-square tests with Cramer's V for categorical associations, Mann-Whitney U tests with a rank-based effect size for continuous comparisons, and Benjamini-Hochberg multiple-testing adjustment. Separate association from causation and explain sample-size sensitivity. Annotate plots with evidence rather than generic risk claims.

## Phase 3: features and imbalance
Implement at least eight justified features: credit/income, annuity/income, credit/annuity, employment/age, income/person, children/family, mean external score, and external-score count. Guard zero denominators and all-missing score rows. Use a scikit-learn ColumnTransformer with low-cardinality one-hot encoding, training-only frequency encoding for high-cardinality categoricals, numeric imputation/flags, and RobustScaler. Frequency encoding is unsupervised but must still fit within folds. Evaluate class_weight choices for logistic/tree/forest models. No resampling outside folds; prefer weighting so synthetic mixed-type applicants are unnecessary.

## Phase 4: experiments
Required finalists: OLS diagnostic, weak-penalty vanilla logistic regression, tuned L2 logistic regression, L1 logistic regression, depth-constrained decision tree, random forest, and a gradient boosting classifier to cover the ensemble heading. Use bounded, documented search spaces and fixed seeds; run on the full development split rather than labelling a small sample as full data.

For OLS retain raw predictions to count values below zero/above one; plot residuals, run a heteroscedasticity diagnostic, and compare coefficient/prediction sensitivity under a controlled training-only outlier perturbation. OLS is a diagnostic, not a valid probability model: label any clipped probability metrics and do not make it eligible to win. Report L2 shrinkage on identical transformed columns and L1 zero coefficient counts. Capture convergence warnings honestly, address them where practical, and record unresolved limitations.

## Phase 5: evaluation and explanation
Leaderboard includes exact model/imbalance/regularization configuration, development five-fold ROC-AUC mean +/- SD, test ROC-AUC, precision/recall/F1 at 0.50 and a validation-selected threshold, log loss, Brier score, average precision, and tuned threshold. Include combined ROC and PR plots for logistic and ensemble models, confusion matrices, and calibration evidence. Optimize thresholds on validation F1 unless a real lending cost ratio is provided; do not invent a business cost. Report class-1 metrics with zero-division handling.

Extract coefficient names and odds ratios from the best validation-selected logistic pipeline. Explain scaled units, reference categories, zeroed features, and the associational nature of odds ratios. Analyze false positives/negatives and subgroup counts on the holdout without using those results to retune. State that this is a retrospective educational model with no production lending, fairness, or causal guarantee.

## Phase 6: deliverables and equal work allocation
Ayesha leads Phase 1 cleaning, Phase 2 EDA/statistical testing, Phase 3 features/preprocessing, and corresponding notebook/report sections. Sibgha leads Phase 4 experiments, Phase 5 evaluation/explanations, and Phase 6 report/reproducibility integration. Both review the other half, verify the complete pipeline, and prepare for viva. The work-distribution page must label this as planned until each member confirms actual work.

Branches: codex/ayeshasaddiqa12345 and codex/sibghawaheed14. Preserve remote history, make meaningful scoped commits using user-authorized Git identities, disclose AI assistance in commit bodies and documentation, and integrate only tested work. Author metadata is not a signed login or proof of independent student activity. Do not backdate or fabricate historic commits. Do not force push main.

Deliver pinned requirements.txt, README with setup/GCR download directions and actual final leaderboard, executed notebooks, modular scripts, generated evidence, consolidated PDF, viva outline, and a local submission manifest with ignored cleaned-data paths. External classroom submission, confirmation of actual equal contributions, and live viva are explicitly outstanding human actions.

## Validation and acceptance
Require split disjointness and class-preservation checks; tests that held-out perturbations cannot alter learned preprocessing; deterministic sentinel/ratio checks; unseen-category inference; probability bounds for classifiers; actual five-fold coverage; notebook execution; full-run metadata and input hashes; no tracked raw data; and complete PDF text plus visual inspection. The report, README, and leaderboard must agree numerically. Preserve run logs and a requirement-to-evidence matrix. Every incomplete item remains visibly incomplete.

## Risks and decisions left to implementation
Full 307,511-row cross-validation can take substantial CPU time and memory. Use sparse features and bounded forest/search sizes; report actual compute limits instead of inventing results. Install only needed dependencies. Pending decisions: user approval of this architecture; member confirmation of actual contribution; authenticated GitHub write access. No code implementation or dependency installation begins before the design is approved.
