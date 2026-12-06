# Tata Play Subscriber Retention & Support Copilot

## Overview

An end-to-end AI/ML project developed as part of the Vishlesan i-Hub, IIT Patna and Masai School programme.

This project combines data preparation, SQL analytics, machine learning, customer segmentation, ticket processing, policy retrieval and retention brief generation to support subscriber retention decisions.

The project contains four parts:

- **Part A:** Data preparation, cleaning and SQL analysis.
- **Part B:** Subscriber churn prediction and model evaluation.
- **Part C:** Customer segmentation, recharge prediction and revenue-risk analysis.
- **Part D:** LLM client, ticket classification, structured extraction, policy retrieval and retention brief generation.

### Technology Stack

Python, Pandas, NumPy, Scikit-learn, SQLite, SQL, Joblib, Pydantic, ChromaDB, Sentence Transformers and an offline mock LLM.

## Reproduce

The repository includes the cleaned datasets, SQLite database, trained model artifacts and evaluation outputs.

### 1. Clone the repository

```bash
git clone <YOUR_PUBLIC_REPOSITORY_URL>
cd TataPlay-Retention-Copilot
```

### 2. Create and activate a virtual environment

Windows PowerShell:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the retention copilot

```bash
python scripts/copilot.py
```

The copilot uses the committed project data and model artifacts to generate retention briefs. The default mock mode allows the workflow to run without a live LLM API key.

The supplied `generate_data.py` and `mock_llm.py` files are included in the repository.

## Part A

### Data Preparation and Cleaning

The supplied raw datasets were audited, cleaned and prepared for analysis.

**Subscriber dataset:**

- Raw records: 2,415
- Duplicate records: 15
- Distinct subscriber IDs after deduplication: 2,400
- Blank ages: 99
- Ages outside the valid range: 6
- Blank payment modes: 116
- City spelling variations: 22
- Auto-renew spelling variations: 6
- Blank next-cycle recharge values: 516

**Recharge dataset:**

- Raw records: 13,055
- Duplicate records: 60
- Distinct recharge IDs after deduplication: 12,995
- Non-plain recharge amount values: 366
- Status spelling variations: 6
- Recharge records with unknown subscriber IDs: 10

**Final cleaned datasets:**

| Dataset | Records |
|---|---:|
| Subscribers | 2,400 |
| Recharges | 12,985 |
| Plans | 6 |

The cleaned subscriber data contains 7 normalized city values and normalized Yes/No auto-renew values. A total of 364 text-based recharge amounts were reconstructed.

The cleaned data was stored in CSV files and a SQLite database.

### Subscriber and Recharge Analysis

- Churned subscribers: 514 (21.42%).
- Recharge statuses: 11,442 successful, 1,422 failed and 121 pending.
- Premium plan revenue: ₹1,471,199.
- Premium plan average revenue: ₹860.35 across 339 subscribers.
- Subscribers without a successful recharge: 76.
- Subscribers with zero tenure among them: 68.

### SQL Analysis

The SQL queries cover:

- Revenue by plan.
- Subscribers without successful recharges.
- City-level rankings using ranking functions.
- Running recharge totals.
- Subscriber-level recharge history.

City ranking results included Bengaluru (10), Chennai (10), Delhi (5), Hyderabad (5), Kolkata (2), Mumbai (6) and Pune (4).

Subscriber `TP00010` had 5 recharge records with a total recharge amount of ₹2,490.

## Part B

### Churn Prediction

The target variable was subscriber churn for the April 2026 cycle.

The workflow included feature engineering, preprocessing, leakage checks, model comparison, cross-validation, hyperparameter tuning and threshold selection.

The dataset was divided into:

| Split | Records |
|---|---:|
| Training | 1,440 |
| Validation | 480 |
| Test | 480 |

Churn cases were 308 in training, 103 in validation and 103 in testing.

Sixteen input features were used before preprocessing, producing 31 encoded model columns.

### Leakage and Model Comparison

The features `closure_request_logged` and `next_cycle_recharge_inr` were excluded because they introduced target leakage.

The leakage check showed validation accuracy of 0.9833 and churn F1-score of 0.9612 with leakage, compared with approximately 0.82 accuracy and 0.51 F1 without leakage.

The always-stay baseline achieved validation accuracy of 0.7854 and churn F1-score of 0.

Models evaluated included Logistic Regression, Decision Tree and Random Forest.

Selected validation results:

| Model | Accuracy | Precision | Recall | F1-score |
|---|---:|---:|---:|---:|
| Logistic Regression | 0.8333 | 0.6456 | 0.4951 | 0.5604 |
| Decision Tree | 0.7500 | — | — | 0.4595 |
| Random Forest | 0.8229 | — | — | 0.5143 |

A depth-6 Decision Tree achieved a validation F1-score of 0.5446.

Five-fold cross-validation and hyperparameter tuning were used for model selection. The Logistic Regression search selected C = 100, while the Random Forest search selected a model with depth 8, 5 features and 100 trees.

### Threshold Selection and Final Evaluation

The business cost assumptions were:

- False negative: ₹1,200.
- False positive: ₹300.

Thresholds from 0.10 to 0.90 were evaluated on validation data. The selected Random Forest threshold was 0.30.

The final Random Forest was trained using 1,920 training and validation records and evaluated on 480 held-out test records.

| Metric | Test result |
|---|---:|
| True negatives | 308 |
| False positives | 69 |
| False negatives | 28 |
| True positives | 75 |
| Accuracy | 79.79% |
| Precision | 52.08% |
| Recall | 72.82% |
| F1-score | 0.6073 |
| Business cost | ₹54,300 |

The final model passed all three acceptance conditions:

- Business cost ≤ ₹74,160.
- Recall ≥ 0.55.
- F1-score ≥ 0.50.

The saved model is `outputs/churn_model.joblib`. The 480-row test evaluation is saved in `outputs/test_scores.csv`.

The model was reloaded and its predictions were verified against the original predictions, with a maximum probability difference of approximately 4.44 × 10⁻¹⁶.

The strongest feature importances included support calls in the last 90 days (0.1959), successful recharges in the last 6 months (0.0899) and tenure (0.0857).

## Part C

### Customer Segmentation

K-Means clustering was applied using three scaled behavioural features:

- Tenure.
- Hours watched per week.
- Monthly recharge amount.

Cluster counts from K = 2 through K = 8 were evaluated using inertia and silhouette scores. K = 4 was selected for business interpretability, although K = 2 had the highest silhouette score (0.4199).

The four resulting segments were:

| Segment | Customers | Avg. tenure | Avg. weekly hours | Avg. monthly recharge | Churn rate |
|---|---:|---:|---:|---:|---:|
| 0 | 593 | 23.58 | 7.08 | ₹301.33 | 22.4% |
| 1 | 543 | 34.16 | 22.24 | ₹559.73 | 13.4% |
| 2 | 480 | 34.20 | 33.64 | ₹942.32 | 10.6% |
| 3 | 784 | 6.32 | 14.85 | ₹513.51 | 32.8% |

Segment 2 represents the highest-recharge group, while Segment 3 has the highest churn rate.

The final segmentation output is saved in `outputs/segments.csv`.

### Recharge Value Prediction

Recharge-value prediction was performed on non-churned subscribers using 7 features.

- Eligible records: 1,886.
- Training records: 1,508.
- Test records: 378.

Linear Regression, Ridge and Lasso were evaluated. Ridge was selected based on cross-validation performance and stability.

| Metric | Ridge result |
|---|---:|
| Cross-validation R² | 0.99411 |
| Test R² | 0.99300 |
| Test MAE | ₹20.16 |
| Test RMSE | ₹24.70 |

### Revenue-Risk Analysis

Revenue risk was estimated using churn probability multiplied by predicted next-cycle recharge value.

The top-15 retention-priority list was generated from the held-out test set:

- Top-15 estimated revenue risk: ₹8,793.43.
- Total estimated risk across the 480 test records: ₹60,092.49.
- Subscribers who actually churned among the top 15: 13.

This is a retrospective evaluation using held-out test data, not a live future-customer prediction list.

The priority output is saved in `outputs/retention_priority.csv`.

## Part D

### D1 — LLM Client

Implemented an LLM client in `llm_client.py` with:

- Offline mock mode.
- Optional live API mode.
- Environment-based configuration.
- Retry handling for rate-limit responses.
- Error handling for authentication and invalid requests.

The mock client was used for offline evaluation. In the retry demonstration, 30 logical calls resulted in 33 mock API posts, including 3 rate-limited attempts.

### D2 — Ticket Classification

Ticket classification was evaluated on 150 supplied tickets, of which 146 were readable.

Zero-shot and few-shot approaches were compared:

| Approach | Correct predictions | Accuracy |
|---|---:|---:|
| Zero-shot | 123/146 | 84.25% |
| Few-shot | 142/146 | 97.26% |

Both approaches produced valid classifications for all 146 readable tickets. Few-shot examples improved the measured accuracy in this evaluation.

### D3 — Structured Ticket Extraction

Pydantic was used to validate structured ticket information.

The validated fields included:

- Subscriber ID.
- Ticket category.
- Urgency from 1 to 5.
- Refund intent.

The extraction workflow processed 150 unique subscriber IDs.

| Extraction outcome | Records |
|---|---:|
| Valid on first attempt | 118 |
| Valid after retry | 28 |
| Sent for manual review | 4 |

There were 32 records that did not pass validation on the first attempt. Invalid urgency values and invalid categories were rejected. String urgency values such as `"3"` could be coerced to integers.

### D4 — Policy Retrieval (RAG)

A retrieval-augmented generation pipeline was built using ChromaDB and Sentence Transformers.

Configuration:

- Policy documents: 5.
- Retrieved text chunks: 13.
- Chunk size: 400 characters.
- Chunk overlap: 60 characters.
- Embedding model: MiniLM-L6-v2.
- Embedding dimensions: 384.
- Similarity threshold: 0.32.

The evaluation contained 16 questions: 12 answerable and 4 unanswerable.

| Evaluation | Result |
|---|---:|
| Expected source at top 1 | 12/12 |
| Expected source within top 3 | 12/12 |
| Keyword match at top 1 | 9/12 |
| Grounded facts supported | 12/12 |
| Correct fallback for unanswerable questions | 4/4 |

The similarity threshold was used to avoid answering questions when the retrieved policy context was insufficient.

### D5 — Retention Brief Generation

The retention copilot combined customer profiles, churn predictions, customer segments and retrieved policy information to generate retention briefs.

Final audit:

- Briefs generated: 15.
- Unique subscribers: 15.
- Duplicate subscriber IDs: 0.
- Briefs with a recommended action: 15.
- Briefs with valid policy sources: 15.
- High-risk briefs: 14.
- Medium-risk briefs: 1.

The generated briefs are saved in `outputs/retention_briefs.jsonl` and `outputs/retention_briefs.csv`.

## Limitations and Next Steps

### Limitations

- The project uses a supplied synthetic dataset and may not represent real-world subscriber behaviour.
- The dataset represents a limited observation window rather than continuous real-time customer activity.
- The mock LLM provides deterministic offline testing; live-provider responses may differ.
- Policy retrieval was evaluated on a small set of 16 questions. Retrieval quality can vary with different queries and policy documents.
- The similarity threshold is based on a small evaluation set, so borderline retrieval cases may require further testing.
- The retention-priority list uses held-out test labels retrospectively and should not be interpreted as a future live prediction list.
- The available data does not contain complete prior-offer history, so 180-day prior-offer eligibility cannot be fully verified.

### Next Steps

- Evaluate the models on additional time periods and real-world data when available.
- Monitor model performance and recalibrate churn thresholds as customer behaviour changes.
- Expand policy documents and retrieval evaluation questions.
- Improve handling of ambiguous and multi-intent support tickets.
- Integrate verified offer-eligibility information before generating customer-facing retention actions.
- Add monitoring and human review before applying automated retention recommendations.

