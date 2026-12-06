# Tata Play Subscriber Retention & Support Copilot

An end-to-end AI/ML project developed as part of the Vishlesan i-Hub, IIT Patna and Masai School programme.

This project explores how data analytics, machine learning and LLM-based tools can work together to understand customer churn, identify customer segments and support customer retention decisions.

## Project Overview

The project is divided into four main parts:

- **Part A – Data Preparation and SQL:** Auditing, cleaning and preparing subscriber, recharge and plan data.
- **Part B – Churn Prediction:** Building and evaluating machine learning models to identify subscribers at risk of churn.
- **Part C – Customer Segmentation and Revenue Risk:** Grouping subscribers based on their behaviour and estimating recharge value.
- **Part D – Retention and Support Copilot:** Ticket classification, structured information extraction, policy retrieval and retention brief generation.

## Part A – Data Preparation and SQL

The first step was to understand the supplied datasets and check their quality before using them for analysis and modelling.

The work included:
- Identifying duplicate subscriber and recharge records.
- Handling missing and invalid values.
- Cleaning recharge amounts.
- Normalising city and auto-renew fields.
- Checking recharge records against subscriber IDs.
- Preparing clean datasets.
- Creating a SQLite database and writing SQL queries.

### Cleaned Dataset Summary

| Dataset | Records |
|---|---:|
| Subscribers | 2,400 |
| Recharges | 12,985 |
| Plans | 6 |

The SQL analysis covers plan revenue, subscribers without successful recharges, city-level rankings and running totals.

## Part B – Churn Prediction

I experimented with different classification models and compared their performance instead of relying only on accuracy.

The workflow included:
- Feature engineering and data checks.
- Train, validation and test splitting.
- Data leakage checks.
- Baseline model comparison.
- Logistic Regression, Decision Tree and Random Forest experiments.
- Cross-validation and hyperparameter tuning.
- Threshold selection using business costs.
- Final evaluation on held-out test data.

### Final Model Performance

The selected Random Forest model was evaluated on 480 test records.

| Metric | Result |
|---|---:|
| Accuracy | 79.79% |
| Precision | 52.08% |
| Recall | 72.82% |
| F1-score | 0.6073 |
| Business cost | ₹54,300 |

The selected classification threshold was 0.30.

False negatives and false positives were assigned different business costs. This made threshold selection more meaningful from a business perspective.

The trained model and customer-level predictions are saved in the `outputs/` directory.

## Part C – Customer Segmentation and Revenue Risk

K-Means clustering was used to explore subscriber behaviour using:

- Tenure
- Hours watched per week
- Monthly recharge amount

Different cluster counts were tested, and four segments were selected to make the results easier to interpret.

The resulting segments show differences in customer tenure, viewing activity, recharge value and churn rate.

I also experimented with recharge-value prediction using Linear Regression, Ridge and Lasso.

### Recharge Prediction Results

The selected Ridge model achieved:

| Metric | Result |
|---|---:|
| R² | 0.9930 |
| MAE | ₹20.16 |
| RMSE | ₹24.70 |

A revenue-risk analysis was also prepared to identify subscribers who may need retention attention.

## Part D – Retention and Support Copilot

This part combines ticket processing, language-model integration and retrieval-augmented generation.

### D1 – LLM Client

Created an LLM client that supports mock and optional live modes, with retry handling and environment-based API configuration.

The mock client makes it possible to test the workflow without depending on a live API.

### D2 – Ticket Classification

Compared zero-shot and few-shot ticket classification on 146 readable tickets.

| Approach | Accuracy |
|---|---:|
| Zero-shot | 84.25% |
| Few-shot | 97.26% |

Few-shot examples improved classification performance in this experiment.

### D3 – Structured Ticket Extraction

Used Pydantic to validate extracted ticket information, including:

- Subscriber ID
- Ticket category
- Urgency
- Refund intent

The extraction workflow supports retries and manual-review routing when the output cannot be validated.

### D4 – Policy Retrieval (RAG)

Built a policy retrieval pipeline using ChromaDB and Sentence Transformers.

The system retrieves relevant information from five policy documents and uses a similarity threshold to handle questions that do not have sufficient policy support.

Evaluation results:

- 12/12 answerable questions retrieved the expected top source.
- 12/12 answerable questions had the expected source within the top three.
- 4/4 unanswerable questions triggered the fallback behaviour.

### D5 – Retention Brief Generation

Combined customer information, churn risk and retrieved policy information to generate retention briefs.

Final verification:

- 15 briefs generated.
- 15 unique subscribers.
- All briefs contained a recommended action.
- All briefs referenced a valid policy source.
- Risk distribution: 14 High and 1 Medium.

The generated briefs are available in JSONL and CSV formats under `outputs/`.

## Technology Stack

- Python
- Pandas and NumPy
- Scikit-learn
- SQLite and SQL
- Joblib
- Pydantic
- ChromaDB
- Sentence Transformers
- LLM API integration with mock mode

## Project Structure

```text
TataPlay-Retention-Copilot/
│
├── data/
│   ├── raw/
│   ├── clean/
│   ├── processed/
│   └── policies/
│
├── models/
├── outputs/
├── scripts/
├── sql/
│   └── queries.sql
│
├── generate_data.py
├── llm_client.py
├── mock_llm.py
└── README.md
```

## Important Outputs

| File | Purpose |
|---|---|
| `outputs/churn_model.joblib` | Final churn model |
| `outputs/customer_churn_predictions.csv` | Customer-level churn predictions |
| `outputs/customer_segments.csv` | Customer segmentation results |
| `outputs/retention_priority.csv` | Revenue-risk analysis |
| `outputs/ticket_classification.csv` | Ticket classification results |
| `outputs/ticket_extractions.jsonl` | Structured ticket extractions |
| `outputs/rag_eval.csv` | Policy retrieval evaluation |
| `outputs/retention_briefs.jsonl` | Generated retention briefs |

## Limitations and Considerations

- Model performance is based on the supplied project dataset and may not represent real-world customer behaviour.
- Churn predictions are estimates, not guarantees that a subscriber will leave.
- Revenue-risk analysis is based on the available project data and should not be treated as a live financial forecast.
- The mock LLM provides a controlled testing environment; results from a live model may differ.
- Policy retrieval depends on the quality and coverage of the available policy documents.
- Retention recommendations should be checked against the applicable policy and customer context.

## What I Learned

Working on this project helped me connect data preparation, SQL, machine learning, model evaluation and LLM-based workflows into one practical application.

It also helped me understand why data leakage, evaluation strategy, threshold selection, validation and reliable information retrieval matter when building an end-to-end AI/ML system.
