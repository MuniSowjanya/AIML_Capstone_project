# Tata Play Subscriber Retention & Support Copilot

## Overview

An end-to-end capstone project using synthetic, fictional subscriber data to build a data foundation, churn and revenue-risk models, and a support copilot.

## Reproduce

Use Python 3.11 or 3.12. From PowerShell, run these commands from the repository root in order:

1. Create the virtual environment: `py -3.11 -m venv .venv`
2. Install pinned dependencies: `.\.venv\Scripts\python.exe -m pip install -r requirements.txt`
3. Generate raw data: `.\.venv\Scripts\python.exe .\generate_data.py`
4. Audit, clean, and store Part A: `.\.venv\Scripts\python.exe .\part_a.py`
5. Build and evaluate Part B: `.\.venv\Scripts\python.exe .\part_b.py`
6. Build Part C segments and spend model: `.\.venv\Scripts\python.exe .\part_c.py`
7. Verify that the assignment-supplied, unmodified `mock_llm.py` is present in the repository root.
8. Run Part D ticket and retrieval evaluations: `.\.venv\Scripts\python.exe .\part_d.py`
9. Generate retention briefs: `.\.venv\Scripts\python.exe .\copilot.py`

`generate_data.py` is the supplied, unmodified deterministic generator. `part_a.py` audits and cleans the generated CSVs, writes clean CSVs and `data/tataplay.db`, then runs the four queries in `sql/queries.sql`. Raw CSVs are not modified.

## Part A

### Raw-data audit

Shapes: `subscribers.csv` has 2,415 rows and 17 columns; `recharges.csv` has 13,055 rows and 6 columns.

The audit reports pandas-inferred dtypes and missing-value counts and percentages before cleaning. A blank CSV field is read as a missing value.

| Subscribers column | dtype | Missing | Missing % |
|---|---:|---:|---:|
| subscriber_id | str | 0 | 0.00 |
| city | str | 0 | 0.00 |
| plan_id | str | 0 | 0.00 |
| tenure_months | int64 | 0 | 0.00 |
| age | float64 | 99 | 4.10 |
| payment_mode | str | 116 | 4.80 |
| auto_renew | str | 0 | 0.00 |
| add_on_count | int64 | 0 | 0.00 |
| monthly_recharge_inr | int64 | 0 | 0.00 |
| hours_watched_per_week | float64 | 0 | 0.00 |
| hd_hours_per_week | float64 | 0 | 0.00 |
| sports_hours_per_week | float64 | 0 | 0.00 |
| channels_watched | int64 | 0 | 0.00 |
| support_calls_90d | int64 | 0 | 0.00 |
| closure_request_logged | str | 0 | 0.00 |
| next_cycle_recharge_inr | float64 | 516 | 21.37 |
| churned | int64 | 0 | 0.00 |

| Recharges column | dtype | Missing | Missing % |
|---|---:|---:|---:|
| recharge_id | str | 0 | 0.00 |
| subscriber_id | str | 0 | 0.00 |
| recharge_date | str | 0 | 0.00 |
| amount_inr | str | 0 | 0.00 |
| status | str | 0 | 0.00 |
| channel | str | 0 | 0.00 |

| Raw audit measure | Subscribers | Recharges |
|---|---:|---:|
| Rows | 2,415 | 13,055 |
| Exact duplicate rows | 15 | 60 |
| Distinct IDs | 2,400 subscriber IDs | 12,995 recharge IDs |
| Blank age | 99 | — |
| Age outside 10–100 | 6 | — |
| Blank payment mode | 116 | — |
| Distinct raw city spellings | 22 | — |
| Distinct raw auto-renew spellings | 6 | — |
| Blank next-cycle recharge | 516 | — |
| Amounts not written as plain numbers | — | 366 |
| Distinct raw status spellings | — | 6 |
| Rows with unknown subscriber ID | — | 10 |

### Cleaning rules and results

- Subscribers: removed 15 exact duplicate rows, leaving 2,400. Trimmed city values, ignored case, and mapped aliases to the seven canonical city names (including Bangalore → Bengaluru, Bombay → Mumbai, Madras → Chennai, Calcutta → Kolkata, New Delhi → Delhi, and Hyd → Hyderabad).
- Subscribers: mapped `Yes`/`yes`/`Y` to `Yes` and `No`/`no`/`N` to `No`. Results: No 1,355; Yes 1,045.
- Subscribers: converted age to numeric and set the six ages outside 10–100 to missing. The 98 existing missing ages were retained, resulting in 104 missing ages. Payment mode was not imputed; 114 missing values remain after deduplication.
- Subscribers: retained the churn label unchanged: 514 of 2,400 subscribers churned (21.42%).
- Recharges: removed 60 exact duplicate rows and 10 rows whose subscriber ID is absent from the cleaned subscriber table; 12,985 remain.
- Recharges: converted numeric amounts to numbers and rebuilt 364 unparseable amounts from that subscriber’s `monthly_recharge_inr`. Lowercased status and parsed recharge dates as dates. Final status counts: success 11,442; failed 1,422; pending 121. Successful recharge amount totals INR 6,457,573.
- Plans: copied the supplied `plans.csv` unchanged.
- Saved the three clean tables to `data/clean/` and wrote them to `data/tataplay.db` using pandas `DataFrame.to_sql`.

No missing values were filled in Part A. In particular, age and payment-mode missingness is preserved; any model imputation belongs inside the Part B training pipeline after splitting, so test data cannot influence training-time preprocessing.

### SQL results

All four queries are in [sql/queries.sql](./sql/queries.sql) and are executed by `part_a.py`. Only successful recharges are counted unless a query says otherwise.

**Q1 — successful recharge revenue by plan**

| Plan | Revenue (INR) | Average recharge (INR) | Distinct subscribers |
|---|---:|---:|---:|
| Premium | 1,471,199 | 860.35 | 339 |
| Standard | 1,323,622 | 492.60 | 559 |
| Standard HD | 1,283,471 | 645.61 | 407 |
| Premium Plus | 1,262,398 | 1,075.30 | 228 |
| Basic | 782,554 | 326.61 | 493 |
| Basic Lite | 334,329 | 224.83 | 298 |

The Premium revenue total was independently checked with a pandas `groupby`; it also equals INR 1,471,199.

**Q2 — subscribers who never successfully recharged**

There are 76 subscribers, of whom 68 have `tenure_months = 0`. An INNER JOIN would silently hide these subscribers because it only retains rows with a matching successful recharge; the LEFT JOIN preserves non-matches so they can be selected where the recharge key is NULL.

**Q3 — subscriber spend ranks within city**

| City | Subscribers with RANK() = 1 | Subscribers with ROW_NUMBER() = 1 |
|---|---:|---:|
| Bengaluru | 10 | 1 |
| Chennai | 10 | 1 |
| Delhi | 5 | 1 |
| Hyderabad | 5 | 1 |
| Kolkata | 2 | 1 |
| Mumbai | 6 | 1 |
| Pune | 4 | 1 |

Kolkata’s first four rows:

| Subscriber | Total (INR) | RANK | DENSE_RANK | ROW_NUMBER |
|---|---:|---:|---:|---:|
| TP00074 | 6,876 | 1 | 1 | 1 |
| TP00917 | 6,876 | 1 | 1 | 2 |
| TP00143 | 6,582 | 3 | 2 | 3 |
| TP01355 | 6,582 | 3 | 2 | 4 |

For a single “top spender per city” row, use `ROW_NUMBER()` ordered by total spend and then subscriber ID: it selects exactly one deterministic row, while `RANK()` and `DENSE_RANK()` include every tied top spender.

**Q4 — TP00010 successful recharge running total**

| Date | Recharge ID | Amount (INR) | Running total (INR) |
|---|---|---:|---:|
| 2025-10-15 | R000053 | 498 | 498 |
| 2025-12-15 | R000055 | 498 | 996 |
| 2026-01-15 | R000056 | 498 | 1,494 |
| 2026-02-15 | R000057 | 498 | 1,992 |
| 2026-03-13 | R000058 | 498 | 2,490 |

## Part B

### Frame the prediction problem

| Question | Answer |
|---|---|
| What decision does the prediction drive? | Which subscribers the retention desk should prioritize for a retention offer before the next cycle. |
| Who acts, and what changes? | The retention desk reviews high-risk subscribers and contacts them with an appropriate retention offer rather than treating every subscriber the same. |
| What is the target? | `churned` |
| Is the target numeric, categorical, or absent? | Categorical binary outcome: `1` means churned and `0` means stayed. This is a classification problem. |
| What do wrong predictions cost? | A false negative (missed churner) costs INR 1,200 in lost revenue. A false positive (unneeded offer to someone who would have stayed) costs INR 300. |

The class balance is 514 churners out of 2,400 subscribers (21.42%); 1,886 subscribers stayed (78.58%).

`closure_request_logged` and `next_cycle_recharge_inr` are excluded from model features because they are not available at the March 31, 2026 prediction point. Using future information would create target leakage and make validation scores misleadingly high.

### Historical features and leakage control

`part_b.py` creates `data/modeling/churn_features.csv` from the cleaned Part A tables. It counts successful and failed recharges in the six-month window ending March 31, 2026, and computes recency from that cutoff to each subscriber’s last successful recharge. Counts are zero for subscribers without matching recharge events; recency stays missing when no successful recharge exists.

The modelling table has 2,400 rows, 12 numeric features, 4 categorical features, and the `churned` target. Recency is missing for 76 subscribers. The columns `closure_request_logged` and `next_cycle_recharge_inr` are not included because they are unavailable at prediction time. No imputation has been applied.

`part_b.py` then creates stratified train, validation, and test splits using the assignment’s fixed random seed:

| Split | Rows | Churners | Purpose |
|---|---:|---:|---|
| Train | 1,440 | 308 | Fit preprocessing and model parameters. |
| Validation | 480 | 103 | Compare models and choose hyperparameters and the alert threshold. |
| Test | 480 | 103 | Final, one-time evaluation after model and threshold selection. |

The test set is not used to fit, tune, or select the model or threshold. It is reserved until the end for an unbiased final evaluation.

### Preprocessing without leakage

The preprocessing `ColumnTransformer` is fitted on training rows only. Numeric columns use median imputation followed by `StandardScaler`; categorical columns use most-frequent imputation followed by `OneHotEncoder(handle_unknown="ignore")`. The same fitted transformer is then applied to validation and test rows.

| Check | Result |
|---|---:|
| Transformed feature columns | 31 |
| Median age learned from training data | 38.0 |
| Scaler mean of `tenure_months` on training data | 22.65 |
| Full-data `tenure_months` mean (comparison only) | 22.46 |

The training mean differs from the full-data mean because the training split is only a stratified sample of the subscribers; the scaler must learn from training data alone so held-out rows cannot influence preprocessing. The code checks that the transformed train, validation, and test matrices contain no non-finite values.

### Baseline, models, and overfitting

Validation results (positive class is `churned = 1`):

| Model | Train accuracy | Validation accuracy | Validation precision | Validation recall | Validation churn F1 |
|---|---:|---:|---:|---:|---:|
| Majority baseline (always stays) | — | 0.785 | — | — | 0.000 |
| Logistic regression | — | 0.833 | 0.646 | 0.495 | 0.560 |
| Unrestricted decision tree | 1.000 | 0.750 | — | — | 0.459 |
| Default random forest (100 trees) | 1.000 | 0.835 | — | — | 0.543 |

| Decision-tree max depth | Train accuracy | Validation churn F1 |
|---:|---:|---:|
| 1 | 0.815 | 0.434 |
| 2 | 0.832 | 0.413 |
| 3 | 0.839 | 0.408 |
| 4 | 0.844 | 0.422 |
| 5 | 0.863 | 0.529 |
| 6 | 0.883 | 0.545 |
| 7 | 0.908 | 0.488 |
| 8 | 0.924 | 0.489 |
| 9 | 0.944 | 0.468 |
| 10 | 0.957 | 0.440 |

The widening gap at greater depth shows the tree is fitting training-specific patterns that do not generalize to unseen subscribers. A greedy tree repeatedly selects locally useful splits and can keep splitting until it memorizes noise or rare combinations, so a perfect training score is not evidence of good future performance.

### Leakage demonstration

The random-forest experiment compared the permitted features with an intentionally leaky version that additionally used `closure_request_logged` (categorical) and `next_cycle_recharge_inr` (numeric, with missing values handled by the pipeline’s median imputer):

| Random-forest feature set | Accuracy | Churn F1 |
|---|---:|---:|
| Includes future/leaking columns (demonstration only) | 0.983 | 0.961 |
| Excludes future/leaking columns (permitted features) | 0.835 | 0.543 |

The leaky score is not shippable because those fields are not known when the retention desk must make its decision. It measures access to future information rather than the model’s ability to predict churn from information available on March 31, 2026.

### Cross-validation and cost-sensitive alerts

Both searches use `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` and `scoring="f1"` on the 1,440 training rows only. Logistic regression tested 5 values of `C` (25 total fits). The random-forest grid tested 45 parameter combinations (225 total fits).

| Model | Best parameters | Best mean CV F1 | CV F1 standard deviation |
|---|---|---:|---:|
| Logistic regression | `C=10` | 0.502 | 0.044 |
| Random forest | `max_depth=8`, `max_features=5`, `n_estimators=50` | 0.472 | 0.055 |

Logistic regression was slightly more consistent across folds because its F1 varied less (standard deviation 0.044 versus 0.055). Lower fold-to-fold variation suggests a more stable estimate across different training subsets, although it does not by itself determine which model has the lower business cost.

Threshold selection used validation probabilities only and searched thresholds 0.10–0.90 in 0.05 increments. At each threshold, cost was INR 1,200 per missed churner plus INR 300 per unnecessary offer.

| Model | Validation threshold | Validation cost (INR) |
|---|---:|---:|
| Logistic regression | 0.20 | 56,400 |
| Random forest | 0.20 | 55,200 |

The random forest was selected because it had the lower validation cost. It is less directly interpretable than logistic regression, so its predictions should support—not replace—the retention desk’s judgment; the ranking and feature-importance information provide a starting point for explanation.

### One-time test evaluation

Only after choosing the model and thresholds using training and validation data were the models evaluated on the test set.

| Policy/model | TN | FP | FN | TP | Precision | Recall | Churn F1 | Cost (INR) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| No action | — | — | 103 | 0 | — | 0.000 | 0.000 | 123,600 |
| Offer everybody | 0 | 377 | 0 | 103 | 0.214 | 1.000 | 0.353 | 113,100 |
| Logistic regression (threshold 0.20) | 274 | 103 | 17 | 86 | 0.455 | 0.835 | 0.589 | 51,300 |
| Random forest (threshold 0.20; selected) | 264 | 113 | 16 | 87 | 0.435 | 0.845 | 0.574 | 53,100 |

The selected model’s test cost is 43.0% of the no-action cost, below the 60% limit; its recall is 0.845 and its churn F1 is 0.574, meeting both minimum bars. Test results are reported for final evaluation only and did not influence selection.

### Model interpretation and saved artifacts

Top five random-forest importances from the tuned model:

| Feature (pipeline output name) | Importance | Business reading |
|---|---:|---|
| `numeric__support_calls_90d` | 0.209 | Recent support calls contribute the most to the forest’s predictive splits; investigate repeated service problems. |
| `numeric__recency_days` | 0.082 | A longer time since a successful recharge is associated with elevated risk. |
| `numeric__tenure_months` | 0.081 | Subscriber tenure is a strong discriminator of churn risk. |
| `numeric__hd_hours_per_week` | 0.079 | Viewing behavior helps distinguish retention patterns. |
| `numeric__n_success_6m` | 0.069 | Successful recharge activity helps the model recognize engagement. |

Selected logistic-regression coefficient directions: `numeric__support_calls_90d` is positive (+1.073), so more support calls push the model toward churn; `numeric__tenure_months` is negative (−0.510), so longer tenure pushes it toward staying; `numeric__n_failed_6m` is positive (+0.211), so more failed recharges push it toward churn. These are associations learned by the model, not proof that any one factor causes churn.

The selected full preprocessing/model pipeline is saved at `outputs/churn_model.joblib`; loading it reproduces the test probabilities exactly. `outputs/test_scores.csv` contains 480 test subscribers and the columns `subscriber_id`, `churn_probability`, and `churned`.

No imputer, scaler, or encoder was **fitted** on test rows, and no threshold was searched on test rows. The order was: fit and cross-validate candidate pipelines on training rows; compare models and choose thresholds on validation rows; then evaluate the chosen models once on test rows.

## Part C

### Subscriber segments

K-means used all 2,400 cleaned subscribers, with `tenure_months`, `hours_watched_per_week`, and `monthly_recharge_inr` standardized using `StandardScaler`. The churn label was not used to create the clusters. Evaluation used `KMeans(n_clusters=K, n_init=10, random_state=42)`:

| K | Inertia | Silhouette |
|---:|---:|---:|
| 2 | 3,728.22 | 0.420 |
| 3 | 2,812.96 | 0.346 |
| 4 | 2,193.93 | 0.340 |
| 5 | 1,781.09 | 0.343 |
| 6 | 1,502.48 | 0.344 |
| 7 | 1,292.83 | 0.364 |
| 8 | 1,191.42 | 0.336 |

K=4 was selected because it balances the elbow after four groups, silhouette similar to K=3 and K=5, and actionable business profiles. K=8 will have lower inertia than K=2 because adding clusters can only reduce or preserve within-cluster squared distance; that alone rewards complexity. K=2 has the best silhouette here because its broad groups are more separated on average, but it does not provide enough detail for distinct retention actions, so neither metric alone determines the business choice.

Cluster IDs are nominal labels, not an ordered score. The profile means below are computed across **all** subscribers in each segment; churn rate is reported only to describe the segments.

| Segment ID | Business name | Subscribers | Mean tenure (months) | Mean hours/week | Mean monthly recharge (INR) | Churn rate | Recommended action |
|---:|---|---:|---:|---:|---:|---:|---|
| 0 | Newer Subscribers | 593 | 23.58 | 7.08 | 301.33 | 22.4% | Use a low-commitment starter offer to build viewing and renewal habits. |
| 1 | Steady Viewers | 543 | 34.16 | 22.24 | 559.73 | 13.4% | Promote relevant content bundles to strengthen routine engagement. |
| 2 | Premium | 480 | 34.20 | 33.64 | 942.32 | 10.6% | Provide a loyalty upgrade or premium add-on to protect high-value spend. |
| 3 | At-Risk | 784 | 6.32 | 14.85 | 513.51 | 32.8% | Offer a targeted save plan and proactive support before the next renewal. |

The new subscriber `(tenure_months=4, hours_watched_per_week=15, monthly_recharge_inr=520)` was standardized with the fitted scaler and assigned by Euclidean distance to each standardized centroid:

| Segment ID | Distance |
|---:|---:|
| 0 | 1.7083 |
| 1 | 2.0937 |
| 2 | 3.1170 |
| 3 | 0.1529 |

The nearest centroid is segment 3 (At-Risk), and the hand calculation agrees with `KMeans.predict`. All 2,400 assignments are in `outputs/segments.csv`.

### Correlation and spend prediction

Correlation matrix for the viewing-behavior features:

|  | Hours watched | HD hours | Sports hours | Channels |
|---|---:|---:|---:|---:|
| Hours watched | 1.000 | 0.979 | 0.947 | 0.938 |
| HD hours | 0.979 | 1.000 | 0.927 | 0.921 |
| Sports hours | 0.947 | 0.927 | 1.000 | 0.891 |
| Channels | 0.938 | 0.921 | 0.891 | 1.000 |

Pairs with absolute correlation greater than 0.9 are hours–HD (0.979), hours–sports (0.947), hours–channels (0.938), HD–sports (0.927), and HD–channels (0.921). Sports–channels (0.891) is below the cutoff.

For subscribers who stayed (`churned=0`), next-cycle recharge was predicted using seven specified features. The split was 1,508 training and 378 test rows; each model scaled features, while Ridge and Lasso selected alpha using five-fold CV on training rows only.

| Model | Best alpha | CV R² | Test R² | Test MAE (INR) | Test RMSE (INR) |
|---|---:|---:|---:|---:|---:|
| Linear Regression | — | — | 0.9930 | 20.16 | 24.70 |
| Ridge | 0.01 | 0.9941 | 0.9930 | 20.16 | 24.70 |
| Lasso | 0.1 | 0.9941 | 0.9930 | 20.11 | 24.65 |

Lasso set the coefficients for `tenure_months`, `hours_watched_per_week`, and `channels_watched` exactly to zero. When predictors are highly correlated, Lasso can retain one useful signal while zeroing out redundant predictors; which feature is dropped need not mean it is intrinsically unimportant.

In five 80% training subsamples, the population standard deviation (`ddof=0`) of the standardized `hours_watched_per_week` coefficient was **1.945** for Linear Regression and **0.896** for Ridge(alpha=30). Ridge’s smaller variation shows that regularization stabilizes the coefficient under correlated predictors; individual linear-model coefficients should therefore be interpreted cautiously.

### Revenue at risk

For the Part B test subscribers, expected revenue at risk was calculated as churn probability multiplied by predicted next-cycle recharge. The highest-risk 15 subscribers sum to **INR 8,798.09** of estimated revenue at risk; **13 of the 15** actually churned. The total estimate for the 480-person holdout was INR 62,077.62.

This priority list is built from test-set subscribers whose outcomes are already known, so it illustrates the ranking method and is not a forward-looking evaluation. The 15-row list is saved in `outputs/retention_priority.csv`.

## Part D

The supplied, unmodified `mock_llm.py` provides deterministic, offline chat-completion responses. The client in `llm_client.py` uses its documented URL, request shape, and mock-safe Bearer header; no live API was used. The results below are from the recorded local evaluation run.

### Ticket classification and extraction

The raw ticket file has 150 rows; four contain only an unreadable placeholder, so the classification evaluation uses 146 readable tickets.

| Prompt | Valid labels | Accuracy |
|---|---:|---:|
| Weak instruction | 0/146 | 0.0000 |
| Zero-shot constrained label | 146/146 | 0.8425 |
| Few-shot constrained label | 146/146 | 0.9726 |

The weak prompt did not produce a parseable category, while the few-shot prompt improved accuracy over the constrained zero-shot prompt. Few-shot examples are placed in the system prompt as required by the supplied mock's interface.

Pydantic extraction produced 146 valid records and sent the four placeholder tickets to manual review. It used a mean of 1.24 attempts per ticket. The demonstration also confirms string-to-integer urgency coercion and reports validation errors for urgency outside 1–5 and unsupported categories. Results are saved in `outputs/ticket_classification.csv` and `outputs/ticket_extractions.jsonl`.

### Policy retrieval and grounded answers

For the 16-question evaluation (12 answerable and four unanswerable), the 400-character/60-character-overlap index ranked the expected policy first for **12/12** answerable questions and retrieved it in the top three for **12/12**. The keyword baseline ranked the expected policy first for 9/12. Answerable top-1 similarities ranged from 0.3340 to 0.6366; unanswerable similarities ranged from −0.0466 to 0.3037. A threshold of 0.3188 abstained on all four unanswerable questions and none of the answerable ones.

With 200-character chunks and 30-character overlap, the index contained 25 chunks. The expected fact appeared in the top-three retrieved context for 11/12 answerable questions and in the generated answer for 8/12. Without retrieval grounding, the mock returned the same unsupported answer for all 16 questions, illustrating why generated responses should be constrained to policy context. These results are in `outputs/rag_eval.csv`.

### Retention briefs

The copilot regenerated and checked risk scores for the top 15 rows in `outputs/retention_priority.csv`, then validated each response against the brief schema and policy filenames. It produced 14 High-risk and one Medium-risk brief. High-risk recommended actions were: auto-renew setup call and seven-day grace extension (4); 15% loyalty discount on the next three recharges (4); and free add-on pack for two months (6). The Medium-risk subscriber was told to keep monitoring, with no retention offer. The 15 validated records are in `outputs/retention_briefs.jsonl`.

The reported risk and offer counts describe this generated run. They should be read together with the corresponding subscriber-level probabilities and the rules in `data/policies/retention_offers_policy.txt`; counts can change if the model/library build or risk cutoffs change. The policy file, rather than the illustrative counts in this README, is the source of truth for each brief's permitted action.

## Limitations and Next Steps

- The generated subscriber and ticket data are synthetic. Model performance and policy answers do not establish expected performance on real Tata Play customers or production support tickets.
- Churn evaluation uses a stratified random holdout from this synthetic dataset, not a later time period or a prospective campaign. Real deployment should use time-based validation and monitor drift.
- The churn model's feature importance and regression coefficients describe associations, not causes. They should not be used to infer that changing a feature will change churn.
- The cost model uses fixed assumed costs (INR 1,200 per missed churner and INR 300 per unnecessary offer). Actual campaign costs and prevented-churn effects need to be measured before using the threshold operationally.
- The retention-priority demonstration ranks known test-set subscribers whose outcomes are already available; it is illustrative and not a live forecast.
- Part D uses the supplied deterministic mock model and synthetic policy/ticket cases. Its scores do not estimate the accuracy, groundedness, or reliability of a production language model; evaluate with representative human-reviewed cases before deployment.
- The RAG expected-fact score is not perfect: the expected fact was present in 11/12 retrieved contexts and reproduced in 8/12 generated answers with 200/30 chunking. Policy retrieval and answer citation/fact validation need further evaluation.
- The retrieval abstention threshold has only a narrow separation margin in this evaluation. The lowest answerable top-1 similarity was 0.3340 and the highest unanswerable similarity was 0.3037, around the selected 0.3188 threshold. This small gap may not hold for new questions or policy wording, so the threshold needs validation on a larger, independently reviewed evaluation set.
