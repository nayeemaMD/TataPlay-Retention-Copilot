import pandas as pd
import joblib

from pathlib import Path
from sklearn.model_selection import train_test_split,GridSearchCV
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler,OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score
)

DATA_PATH=Path("data/processed/features.csv")
OUTPUT_DIR=Path("outputs")
OUTPUT_DIR.mkdir(exist_ok=True)

RANDOM_STATE=42

df=pd.read_csv(DATA_PATH)

target="churned"

numeric_features=[
    "tenure_months",
    "age",
    "add_on_count",
    "monthly_recharge_inr",
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched",
    "support_calls_90d",
    "plan_price_inr",
    "plan_channel_count",
    "total_recharges",
    "n_success_6m",
    "n_failed_6m",
    "recharge_success_rate",
    "average_recharge_amount",
    "recency_days"
]

categorical_features=[
    "city",
    "plan_id",
    "payment_mode",
    "auto_renew",
    "plan_name"
]

X=df[numeric_features + categorical_features]
y=df[target].astype(int)

X_train,X_temp,y_train,y_temp=train_test_split(
    X,
    y,
    test_size=0.40,
    random_state=RANDOM_STATE,
    stratify=y
)

X_val,X_test,y_val,y_test=train_test_split(
    X_temp,
    y_temp,
    test_size=0.50,
    random_state=RANDOM_STATE,
    stratify=y_temp
)

print("Dataset split completed")
print("Training:", len(X_train))
print("Validation:", len(X_val))
print("Testing:", len(X_test))

numeric_transformer=Pipeline(steps=[
    ("imputer",SimpleImputer(strategy="median")),
    ("scaler",StandardScaler())
])

categorical_transformer=Pipeline(steps=[
    ("imputer",SimpleImputer(strategy="most_frequent")),
    ("encoder",OneHotEncoder(handle_unknown="ignore"))
])

preprocessor=ColumnTransformer(transformers=[
    ("num",numeric_transformer,numeric_features),
    ("cat",categorical_transformer,categorical_features)
])

models={
    "Logistic Regression":(
        LogisticRegression(
            max_iter=2000,
            class_weight="balanced",
            random_state=RANDOM_STATE
        ),
        {
            "model__C": [0.1,1,10]
        }
    ),
    "Random Forest":(
        RandomForestClassifier(
            class_weight="balanced",
            random_state=RANDOM_STATE,
            n_jobs=-1
        ),
        {
            "model__n_estimators":[100,200],
            "model__max_depth": [None,10,20],
            "model__min_samples_split":[2,5]
        }
    )
}

results=[]
trained_models ={}

for model_name,(classifier, parameters) in models.items():

    pipeline=Pipeline(steps=[
        ("preprocessor",preprocessor),
        ("model",classifier)
    ])

    search=GridSearchCV(
        pipeline,
        parameters,
        cv=5,
        scoring="roc_auc",
        n_jobs=-1
    )

    print(f"\nTraining {model_name}...")

    search.fit(X_train, y_train)

    best_model=search.best_estimator_
    predictions=best_model.predict(X_val)
    probabilities=best_model.predict_proba(X_val)[:, 1]

    metrics={
        "model":model_name,
        "best_cv_auc":search.best_score_,
        "validation_accuracy":accuracy_score(y_val,predictions),
        "validation_precision":precision_score(
            y_val,predictions,zero_division=0
        ),
        "validation_recall":recall_score(
            y_val,predictions,zero_division=0
        ),
        "validation_f1":f1_score(
            y_val,predictions,zero_division=0
        ),
        "validation_roc_auc":roc_auc_score(y_val,probabilities)
    }

    results.append(metrics)
    trained_models[model_name]=best_model

    joblib.dump(
        best_model,
        OUTPUT_DIR/(
            "logistic_regression.joblib"
            if model_name=="Logistic Regression"
            else "random_forest.joblib"
        )
    )

    print("Best parameters:",search.best_params_)
    print("Validation ROC-AUC:",round(metrics["validation_roc_auc"],4))

results_df=pd.DataFrame(results)
results_df.to_csv(OUTPUT_DIR/"model_comparison.csv",index=False)

best_name=results_df.sort_values(
    "validation_roc_auc",
    ascending=False
).iloc[0]["model"]

best_model=trained_models[best_name]


# Final evaluation on unseen test data
test_predictions = best_model.predict(X_test)
test_probabilities = best_model.predict_proba(X_test)[:, 1]

test_metrics={
    "model":best_name,
    "test_accuracy":accuracy_score(y_test,test_predictions),
    "test_precision":precision_score(
        y_test,test_predictions,zero_division=0
    ),
    "test_recall":recall_score(
        y_test,test_predictions,zero_division=0
    ),
    "test_f1":f1_score(
        y_test,test_predictions,zero_division=0
    ),
    "test_roc_auc":roc_auc_score(y_test,test_probabilities)
}

pd.DataFrame([test_metrics]).to_csv(
    OUTPUT_DIR/"test_evaluation.csv",
    index=False
)

print("\nFINAL TEST EVALUATION")
for metric, value in test_metrics.items():
    print(f"{metric}:{value}")

joblib.dump(best_model,OUTPUT_DIR/"best_model.joblib")

split_summary=pd.DataFrame({
    "split":["train","validation","test"],
    "total_customers":[
        len(X_train),len(X_val),len(X_test)
    ],
    "churned_customers":[
        int(y_train.sum()),int(y_val.sum()),int(y_test.sum())
    ]
})

split_summary.to_csv(
    OUTPUT_DIR/"split_summary.csv",
    index=False
)

print("\nMODEL COMPARISON")
print(results_df.to_string(index=False))

print("\nSelected model:",best_name)
print("Saved model files in outputs/")
print("Model training completed!")
