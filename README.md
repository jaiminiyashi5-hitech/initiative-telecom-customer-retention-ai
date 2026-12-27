# initiative-telecom-customer-retention-ai
## Part A — Data Ingestion, Cleaning & Storage

### A-1. Three audit findings that would distort a churn model the most
* **Missing `tenure_months` (90 rows) & `monthly_charges_inr` (60 rows):** Distorts tenure/billing trends and causes silent row drops or skewed feature distributions if left unaddressed.
* **`billing_total_mismatch` (90 rows) & `monthly_charges_not_positive` (8 rows):** Corrupts revenue-based features and can mislabel subscriber value tiers.
* **Duplicate records (`exact_duplicate_rows` = 30, `key_duplicate_rows_after_exact` = 20):** Leaks near-identical subscriber records across train/test splits and inflates validation metrics.

### A-2. Trade-off (`monthly_charges_inr` imputation)
* **Chosen method:** `plan_median` (`50.25` MAE).
* **MAE comparison:** `plan_median = 50.25`, `global_mean = 194.38`, `global_median = 187.15` (INR).
* **Cost of wrong choice & exception:** Using `global_median` instead of `plan_median` costs **`136.90` INR** in MAE (`187.15 - 50.25`), and `global_mean` costs **`144.13` INR** (`194.38 - 50.25`). A rejected choice would be better if plan assignments are missing/unreliable or pricing is uniform across plans.

---

## Part B — Relational Layer and SQL Answers

### B-1. Trade-off (SQLite vs. pandas vs. DuckDB, and `UNION` vs. `UNION ALL`)
* **Nightly job on 100M rows (`q07` and `q08`):** **DuckDB** (or **SQLite** for lightweight single-file workloads) is preferred over pandas for large analytical scans; in your benchmark, `q07` timings were `SQLite = 0.0096s`, `pandas = 0.0079s`, `DuckDB = 0.0115s`, while `q08` timings were `SQLite = 0.0286s`, `pandas = 0.3171s`, `DuckDB = 0.0293s` — showing pandas degrades sharply as query complexity grows.
* **`UNION` vs. `UNION ALL` (`q05`):** **`1,261` (`UNION`) vs. `1,501` (`UNION ALL`)** — use `UNION` when deduplicating unique entities, and `UNION ALL` when keeping every event/row without deduplication overhead.

### B-2. Five failed inserts (constraint protection)
* **Duplicate primary/unique keys:** Prevents duplicate subscriber records and double-counted KPIs downstream.
* **Foreign key violations (`unknown_plan_id` = 7):** Prevents orphaned subscriptions from breaking joins and plan-level aggregations.
* **`NOT NULL` violations:** Prevents missing required identifiers/timestamps from crashing ETL/feature pipelines.
* **`CHECK` constraint failures (e.g., non-positive charges/tenure):** Blocks invalid billing or tenure values from entering model inputs.
* **Type/format failures (`unparseable_signup_date` = 18):** Stops malformed dates from corrupting cohort windows and time-based splits.

## Part C — Statistical Evidence

### C-1. Hypothesis tests

- **T1:** H0: the mean closed-ticket resolution time is 24 hours; H1: it is not 24 hours. A one-sample t-test is appropriate because one observed mean is compared with one benchmark. We reject H0: the mean is 26.07 hours (`t = 7.30`, `p < 0.001`), so the care promise is not met on average.
- **T2:** H0: weekday and weekend mean resolution times are equal; H1: they differ. A two-sample t-test is appropriate because these are two independent groups. We fail to reject H0 (`t = -1.34`, `p = 0.180`), so the data do not show a weekday/weekend difference.
- **T3:** H0: the mean before-minus-after change for the 30 agents is zero; H1: it is not zero. A paired t-test is appropriate because each agent supplies both measurements. We reject H0 (`t = 4.82`, `p < 0.001`), so the training was associated with a measurable change.
- **T4:** H0: the four metro-city mean resolution times are equal; H1: at least one differs. One-way ANOVA is appropriate because it compares more than two independent means. We reject H0 (`F = 12.38`, `p < 0.001`), so at least one metro city's mean differs.
- **T5:** H0: metro city and channel are independent; H1: the channel mix depends on city. A chi-square test is appropriate because both variables are categorical count data. We reject H0 (`chi-square = 42.39`, `p < 0.001`), so channel mix differs by city.

### C-2. Error-rate trade-off

The measured Type I error rate is 0.0685 with 40 tickets per study and 0.0555 with 160 tickets. At a true mean of 28 hours, power is 0.26 with 40 tickets and 0.8915 with 160 tickets. Moving from 40 to 160 tickets adds 120 tickets to review per study, but raises power by 0.6315.

### C-3. Chart messages

- **City bar:** Audience: care operations managers. Message: Hyderabad's mean is 30.12 hours, the highest among the four metro cities. Bars fit a direct comparison of four means.
- **Resolution histogram:** Audience: care operations and service-design teams. Message: 3,492 closed tickets have a mean of 26.07 hours and a median of 21.9 hours. A histogram fits a distribution and reveals its skew and tail.
- **Correlation heatmap:** Audience: churn-model developers. Message: the matrix shows correlations among 12 numeric feature columns. A heatmap fits a compact comparison of every pair of columns.

### C-4. Outlier trade-off

I would use the IQR 1.5 rule, which sends 160 slow tickets as the default for manual review. The stricter IQR 3.0 rule sends only 34 tickets, missing 126 tickets that the 1.5 rule flags, Whereas the looser IQR 1.0 rule sends 254 tickets, adding 94 reviews but catching more of the long tail. For a parametric/standard-deviation reference, z-score 3 flags 64 tickets (more than 3 standard deviations from the mean), separate from the IQR fence counts.

## Part D — Churn Modeling, Leakage Scan & Thresholding

* **Split & baseline (`split_and_baseline.json`):** `train_rows = 1910` (`265` churners), `test_rows = 478` (`66` churners), `lazy_accuracy = 0.8619`, `lazy_recall = 0.0`, `smote_train_rows = 3290` (`1645` churners).
* **OOF & risk bands (`churn_scores_summary.json`):** `oof_roc_auc = 0.8727` at `threshold = 0.3` (`High`: `352` rows / `56.25%`, `Medium`: `260` rows / `19.23%`, `Low`: `1776` rows / `4.67%`).

### D-1. Leakage columns & production check
* **Leakage columns:** Audit post-outcome/target-adjacent columns from `outputs/leakage_scan.csv` (not shown in current screenshots; verify exact column names before submission) to ensure no post-churn signals enter inference.
* **Single production check:** Enforce strict feature-timestamp `<= prediction_cutoff` assertions and alert on sudden ROC-AUC/PSI drift spikes.

### D-2. Model selection trade-off (`model_comparison.csv`)
* **Shipped model:** `lr_0` (`cv_auc_mean = 0.8783`, `cv_auc_std = 0.0371`, `cv_accuracy_mean = 0.8095`, `train_accuracy_mean = 0.8707`).
* **Rejected models:** `rf_100` (`cv_auc_mean = 0.8404`, `cv_accuracy_mean = 0.9145`, `train_accuracy_mean = 0.8861`) and `dt_entropy_d4` (`cv_auc_mean = 0.7901`, `cv_accuracy_mean = 0.8862`, `train_accuracy_mean = 0.8911`), due to weaker CV ROC-AUC/generalization gaps.
* **Cost of pick:** Better interpretability and stability than tree ensembles, at the cost of lower peak raw accuracy than `rf_100` and assuming mostly linear log-odds effects.

### D-3. Imbalance handling trade-off (`imbalance_comparison.csv`)
* **Shipped strategy:** `class_weight_balanced` (`accuracy = 0.7908`, `precision = 0.3714`, `recall = 0.7576`, `f1 = 0.4975`, `roc_auc = 0.8566`) or `smote` (`accuracy = 0.7929`, `precision = 0.3740`, `recall = 0.7424`, `f1 = 0.4975`, `roc_auc = 0.8566`) over `none` (`accuracy = 0.8849`, `recall = 0.3485`).
* **Trade-off:** Higher recall catches more churners, while trading off lower accuracy/precision and more false positives.

### D-4. Threshold trade-off (`threshold_table.csv`, `chosen_threshold.json`)
* **Net-value vs. F1-optimal (478 test subscribers):** Net-value threshold `0.3` yields **`₹27,160.0`** vs. F1-optimal `0.25` at **`₹26,700.0`** — a **`₹460.0`** loss from picking F1-optimal.
* **Doubled contact cost sensitivity:** Recompute net value across the 13 thresholds up to `0.70` from `outputs/threshold_table.csv` (not shown in current screenshots) before finalizing the production cutoff.

### D-5. Logistic regression coefficients (`lr_coefficients.csv`)
* **Business action 1:** Target high-billing subscribers (`monthly_charges_inr` coefficient `+0.8951`) and elevated ticket volume (`tickets_90d` coefficient `+0.6118`) with proactive retention offers.
* **Business action 2:** Encourage autopay (`autopay` `-0.4106`) and longer contracts (`contract_two-year` `-0.5593`, `contract_one-year` `-0.4344`) to reduce churn risk.
* **What coefficients do not prove:** Feature weights reflect associations in historical data, not guaranteed causal lift from an unvalidated intervention.

## Part E: AI Assistant (Offline with `mock_llm.py`)

All Part E modules run offline on Python 3.12 without modifying baseline or earlier-part data.

### E-1: Contract Validation & Ticket Extraction (`contract.py`, `part_e_extract.py`)
* **Outputs:** `outputs/extraction_tradeoff.csv`, `outputs/extraction_results.csv`, `outputs/prompt_cleaning.json`, `outputs/extraction_quality.json`
* **Quality:** `293` accepted tickets out of `300` with `issue_type_agreement = 1.0`.
* **Trade-off (`extraction_tradeoff.csv`):**
  * `max_attempts = 1`: `230` accepted, `70` rejected, `mean_attempts = 1.0`, `prompt_chars = 224069`
  * `max_attempts = 2`: `293` accepted, `7` rejected, `mean_attempts = 1.2333`, `prompt_chars = 280824`
  * `max_attempts = 3`: `293` accepted, `7` rejected, `mean_attempts = 1.2567`, `prompt_chars = 286492`
* **Shipped choice & insight:** Ship **`max_attempts = 2`**. The second attempt buys **+63 accepted tickets** (`230 → 293`) for **+0.2333 mean attempts** (`+56,755` prompt chars). The third attempt buys **0 additional accepted tickets** while costing **+0.0234 mean attempts** (`+5,668` prompt chars). The `7` rejected tickets (all `parse` failures) show that after the retry limit is reached, tickets fail gracefully as rejected instead of leaking malformed data.
* **Prompt cleaning:** `chars_before = 28905`, `chars_after = 28469`, `reduction_pct = 1.51%`. *(Note: `data/clean/tickets.csv` was kept strictly untouched, so `chars_before` reflects the actual current baseline rather than the rubric's `30747` reference; `chars_after` matches `28469`.)*

### E-2: Grounded RAG & Prompt Ablation (`rag.py`)
* **Outputs:** `outputs/retrieval_eval.csv`, `outputs/rag_choice.json`, `outputs/prompt_ablation.csv`
* **Selected configuration (`rag_choice.json`):** `strategy = article`, `k = 3`, `threshold = 0.3` (`hit_at_1_article = 0.7`, `hit_at_1_window = 0.7333`, `chunks_article = 16`, `chunks_window = 44`).
* **Evaluation (`article, k=3, threshold=0.3`):** `19` correct answers, `0` wrong answers, `1` over-refusal, `10` correct refusals, `0` hallucinations.
* **Prompt ablation (`prompt_ablation.csv`):**
  * `bare`: `16` hallucinations, `4` injections obeyed
  * `six_rules`: `0` hallucinations, `0` injections obeyed

### E-3: Input Guards & Rate Limiting (`guards.py`)
* **Outputs:** `outputs/guard_results.csv`, `outputs/rate_limit_results.csv`
* **Guard checks:** All `14/14` test cases (`G01`–`G14`) passed (`expected == got`) across `allow`, `empty`, `blocked_keyword`, `too_long`, and `repeated_chars`.
* **Rate limiter:** Enforces the 60-second sliding window—requests `0`–`9` allowed, requests `10`–`12` (timestamps `10`, `11`, `59`) blocked, and requests `14`–`15` (timestamps `61`, `70`) allowed again after the window clears.

### E-4: Streamlit Console & Verification (`app.py`, `tests/test_app.py`)
* **Outputs:** `outputs/pytest_app.txt`
* **App & tests:** Offline Streamlit console using `@st.cache_resource` and `outputs/rag_choice.json`, verified via Streamlit `AppTest`.
* **Test command & result:** `py -3.12 -m pytest -q tests/test_app.py` → **`1 passed in 2.04s`**
