# Home Credit Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox syntax for tracking.

**Goal:** Reproduce every computational assignment requirement and deliver the consolidated PDF.
**Architecture:** Modular fold-local sklearn pipelines; full development-set five-fold experiments; validation-only selection; locked holdout evaluation. Notebooks reuse the modules and retained experiment artifacts.
**Tech Stack:** Python 3.13, pinned pandas/sklearn/scipy/statsmodels, matplotlib, nbclient, reportlab.
**Spec:** docs/superpowers/specs/2026-12-08-home-credit-design.md (approved 2026-12-08).

## Global Constraints
- Stratified 60/20/20 split, seed 42; five CV folds on development only.
- No raw CSV committed; ignored data/ contains all applicant-level exports.
- No invented metrics or student contributions. Commits explicitly disclose AI assistance.
- Member branch prefix DS-Proj/ per latest user instruction.
- External classroom submission and viva remain human tasks.

## Review Focus
- Zero denominators and all-missing external scores must produce finite model inputs.
- Unseen categories and all-missing columns must work at inference.
- Held-out perturbations must not change learned preprocessing statistics.
- Threshold ties/degenerate probability vectors must select a valid validation-only threshold.
- Resume caches must reject a different input hash/configuration, preserving reproducibility.

### Task 1: data validation, cleaning and fold-local features (Ayesha)
**Files:** src/home_credit/data.py, preprocessing.py; tests/test_data.py, test_preprocessing.py; requirements.txt, pyproject.toml.
**Interfaces:** validate_inputs(train, inference, strict=True)->dict; split_data(frame, seed=42)->dict[str,DataFrame]; build_pipeline(estimator)->Pipeline; RowFeatures.transform(DataFrame)->DataFrame.
- [ ] Write hand-checked schema, split, sentinel, ratio, unseen-category and train-only-statistic tests; run pytest and confirm missing implementation failures.
- [ ] Implement the interfaces; retain 65% missingness-drop decisions and missing flags within fit; numeric 0.5/99.5 percentile caps, log1p amounts, RobustScaler; mode/OHE and frequency categoricals.
- [ ] Run the complete suite and commit scoped preparation work.

### Task 2: training-only audit, plots and statistical evidence (Ayesha)
**Files:** src/home_credit/eda.py; tests/test_eda.py; reports/tables and figures.
**Interfaces:** audit_data(raw, development, output)->dict; save audit JSON, missingness/category/outlier/correlation/statistical-test CSV and annotated figures.
- [ ] Test exact class denominators and hand-checked risk-rate aggregation; confirm failure before implementation.
- [ ] Implement missingness hypotheses, chi-square/Cramer's V, Mann-Whitney/effect sizes, BH adjustment, and annotated training-only plots.
- [ ] Run the full suite and real-data preparation; commit the evidence and modules.

### Task 3: full CV, diagnostics and locked evaluation (Sibgha)
**Files:** src/home_credit/modeling.py, evaluation.py, run.py; tests/test_evaluation.py, test_integration.py.
**Interfaces:** select_threshold(y,p)->float; score_predictions(y,p,t)->dict; run_project(data_dir, output_dir, smoke=False)->dict.
- [ ] Test threshold bounds/ties and a small real end-to-end fit with unseen categories; confirm missing implementation failure.
- [ ] Evaluate OLS, weak logistic, tuned L2, L1, tree, RF and histogram boosting with five full folds; store all candidate/fold records and warnings.
- [ ] Lock validation-selected model/config/thresholds before all test metrics, ROC/PR/calibration/confusion, named logistic odds ratios, OLS diagnostics and error analysis.
- [ ] Run the full suite and full-data experiments; commit scoped modeling work.

### Task 4: notebooks, PDF, README and submission bundle (Sibgha; both review)
**Files:** src/home_credit/deliverables.py; notebooks/*.ipynb; reports/final_report.pdf; slides/viva_walkthrough.md; README.md; docs/project/requirements-matrix.md.
**Interfaces:** build_deliverables(root)->None, consuming only actual saved result artifacts.
- [ ] Verify result keys, fold counts and artifact manifest through the integration checks.
- [ ] Generate and execute narrative notebooks with rendered plots, consolidated PDF with work distribution first, viva outline and actual README leaderboard.
- [ ] Inspect PDF renders and notebook presentation; independently reconcile key scores and dataset/split counts.
- [ ] Run all checks, obtain one fresh whole-project review, fix material findings, and push both member branches with their complete work.
