"""Part D: churn modeling, leakage checks, imbalance handling and outreach."""

import json
import os
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.base import clone
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import (
    StratifiedKFold,
    cross_val_predict,
    cross_validate,
    train_test_split,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier


RANDOM_STATE = 42
OUTPUT_DIR = "outputs"
FEATURES_PATH = os.path.join(OUTPUT_DIR, "subscriber_features.csv")

NUMERIC_CANDIDATES = [
    "tenure_months",
    "monthly_charges_inr",
    "support_calls_30d",
    "autopay",
    "tickets_90d",
    "avg_resolution_hours",
    "high_priority_tickets",
    "usage_change_pct",
    "usage_3m_avg_gb",
]
CATEGORICAL_CANDIDATES = ["line", "contract"]
CANDIDATES = NUMERIC_CANDIDATES + CATEGORICAL_CANDIDATES


def write_json(path, payload):
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
        handle.write("\n")


def make_lr(class_weight=None):
    return LogisticRegression(
        max_iter=1000,
        random_state=RANDOM_STATE,
        class_weight=class_weight,
    )


def make_pipeline_for(model):
    return make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        model,
    )


def fit_and_score(model, X_train, y_train, X_test, y_test):
    pipeline = make_pipeline_for(model)
    pipeline.fit(X_train, y_train)
    probability = pipeline.predict_proba(X_test)[:, 1]
    predicted = probability >= 0.5
    return {
        "accuracy": accuracy_score(y_test, predicted),
        "precision": precision_score(y_test, predicted, zero_division=0),
        "recall": recall_score(y_test, predicted, zero_division=0),
        "f1": f1_score(y_test, predicted, zero_division=0),
        "roc_auc": roc_auc_score(y_test, probability),
    }


def coefficient_summary(coeficients):
    absolute = np.abs(coeficients)
    largest = float(absolute.max())
    other = np.delete(absolute, int(np.argmax(absolute)))
    return largest, float(np.median(other))


def task_1_split(df, X, y):
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=RANDOM_STATE,
        stratify=y,
    )
    lazy_prediction = np.zeros(len(y_test), dtype=int)
    baseline = {
        "train_rows": len(X_train),
        "test_rows": len(X_test),
        "train_churners": int(y_train.sum()),
        "test_churners": int(y_test.sum()),
        "lazy_accuracy": float(accuracy_score(y_test, lazy_prediction)),
        "lazy_recall": float(recall_score(y_test, lazy_prediction, zero_division=0)),
    }
    return X_train, X_test, y_train, y_test, baseline


def task_2_leakage(df, X, X_train, X_test, y_train, y_test):
    scan_rows = []
    for feature in NUMERIC_CANDIDATES:
        values = df[feature].copy()
        if feature == "avg_resolution_hours":
            values = values.fillna(values.median())
        auc = roc_auc_score(df["churned"], values)
        direction_free_auc = max(auc, 1 - auc)
        scan_rows.append(
            {
                "feature": feature,
                "single_feature_auc": direction_free_auc,
                "flagged": direction_free_auc >= 0.90,
            }
        )

    for feature in ["retention_offer_declined", "cancellation_reason"]:
        values = df[feature]
        if feature == "cancellation_reason":
            values = values.fillna("").astype(str).ne("").astype(int)
        auc = roc_auc_score(df["churned"], values)
        direction_free_auc = max(auc, 1 - auc)
        scan_rows.append(
            {
                "feature": feature,
                "single_feature_auc": direction_free_auc,
                "flagged": direction_free_auc >= 0.90,
            }
        )

    pd.DataFrame(scan_rows).to_csv(
        os.path.join(OUTPUT_DIR, "leakage_scan.csv"), index=False
    )

    leak_values = pd.DataFrame(
        {
            "retention_offer_declined": df["retention_offer_declined"].astype(float),
            "cancellation_reason_indicator": (
                df["cancellation_reason"].fillna("").astype(str).ne("").astype(float)
            ),
        },
        index=df.index,
    )
    X_with_leaks = pd.concat([X, leak_values], axis=1)
    X_train_with_leaks = X_with_leaks.loc[X_train.index]
    X_test_with_leaks = X_with_leaks.loc[X_test.index]

    comparison = []
    for variant, train_features, test_features in [
        ("clean", X_train, X_test),
        ("with_leaks", X_train_with_leaks, X_test_with_leaks),
    ]:
        pipeline = make_pipeline_for(make_lr())
        pipeline.fit(train_features, y_train)
        probability = pipeline.predict_proba(test_features)[:, 1]
        largest, median_other = coefficient_summary(pipeline[-1].coef_[0])
        comparison.append(
            {
                "variant": variant,
                "test_auc": roc_auc_score(y_test, probability),
                "largest_abs_coefficient": largest,
                "median_abs_other_coefficients": median_other,
            }
        )
    pd.DataFrame(comparison).to_csv(
        os.path.join(OUTPUT_DIR, "leakage_model_comparison.csv"), index=False
    )


def task_3_models(X_train, y_train):
    models = [
        ("lr", make_lr()),
        ("knn_k3", KNeighborsClassifier(n_neighbors=3)),
        ("knn_k5", KNeighborsClassifier(n_neighbors=5)),
        ("knn_k7", KNeighborsClassifier(n_neighbors=7)),
        ("knn_k9", KNeighborsClassifier(n_neighbors=9)),
        ("knn_k11", KNeighborsClassifier(n_neighbors=11)),
        ("knn_k7_manhattan", KNeighborsClassifier(n_neighbors=7, p=1)),
        (
            "dt_entropy",
            DecisionTreeClassifier(
                criterion="entropy", random_state=RANDOM_STATE
            ),
        ),
        (
            "dt_gini",
            DecisionTreeClassifier(criterion="gini", random_state=RANDOM_STATE),
        ),
        (
            "dt_entropy_d4",
            DecisionTreeClassifier(
                criterion="entropy", max_depth=4, random_state=RANDOM_STATE
            ),
        ),
        (
            "rf_10",
            RandomForestClassifier(n_estimators=10, random_state=RANDOM_STATE),
        ),
        (
            "rf_20",
            RandomForestClassifier(n_estimators=20, random_state=RANDOM_STATE),
        ),
        (
            "rf_50",
            RandomForestClassifier(n_estimators=50, random_state=RANDOM_STATE),
        ),
        (
            "rf_100",
            RandomForestClassifier(n_estimators=100, random_state=RANDOM_STATE),
        ),
        (
            "gb_lr0.1",
            GradientBoostingClassifier(
                learning_rate=0.1,
                max_depth=3,
                n_estimators=100,
                random_state=RANDOM_STATE,
            ),
        ),
        (
            "gb_lr0.5",
            GradientBoostingClassifier(
                learning_rate=0.5,
                max_depth=3,
                n_estimators=100,
                random_state=RANDOM_STATE,
            ),
        ),
    ]
    cv = StratifiedKFold(
        n_splits=5, shuffle=True, random_state=RANDOM_STATE
    )
    rows = []
    for name, model in models:
        pipeline = make_pipeline_for(clone(model))
        result = cross_validate(
            pipeline,
            X_train,
            y_train,
            cv=cv,
            scoring={
                "f1": "f1",
                "roc_auc": "roc_auc",
                "accuracy": "accuracy",
            },
            return_train_score=True,
        )
        f1_mean = result["test_f1"].mean()
        f1_std = result["test_f1"].std(ddof=1)
        auc_mean = result["test_roc_auc"].mean()
        auc_std = result["test_roc_auc"].std(ddof=1)
        rows.append(
            {
                "model": name,
                "cv_f1_mean": f1_mean,
                "cv_f1_std": f1_std,
                "cv_auc_mean": auc_mean,
                "cv_auc_std": auc_std,
                "cv_auc_low": auc_mean - 2 * auc_std,
                "cv_auc_high": auc_mean + 2 * auc_std,
                "cv_accuracy_mean": result["test_accuracy"].mean(),
                "train_accuracy_mean": result["train_accuracy"].mean(),
                "fit_seconds_mean": result["fit_time"].mean(),
            }
        )
    pd.DataFrame(rows).to_csv(
        os.path.join(OUTPUT_DIR, "model_comparison.csv"), index=False
    )


def task_4_imbalance(X_train, y_train, X_test, y_test, baseline):
    rows = []

    plain_pipeline = make_pipeline_for(make_lr())
    plain_pipeline.fit(X_train, y_train)
    rows.append(
        {"strategy": "none", **fit_and_score(make_lr(), X_train, y_train, X_test, y_test)}
    )

    balanced_pipeline = make_pipeline_for(make_lr(class_weight="balanced"))
    balanced_pipeline.fit(X_train, y_train)
    rows.append(
        {
            "strategy": "class_weight_balanced",
            **fit_and_score(
                make_lr(class_weight="balanced"),
                X_train,
                y_train,
                X_test,
                y_test,
            ),
        }
    )

    imputer = SimpleImputer(strategy="median")
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(imputer.fit_transform(X_train))
    X_train_smote, y_train_smote = SMOTE(random_state=RANDOM_STATE).fit_resample(
        X_train_scaled, y_train
    )
    baseline["smote_train_rows"] = len(X_train_smote)
    baseline["smote_train_churners"] = int(y_train_smote.sum())

    smote_model = make_lr()
    smote_model.fit(X_train_smote, y_train_smote)
    X_test_scaled = scaler.transform(imputer.transform(X_test))
    smote_probability = smote_model.predict_proba(X_test_scaled)[:, 1]
    smote_prediction = smote_probability >= 0.5
    rows.append(
        {
            "strategy": "smote",
            "accuracy": accuracy_score(y_test, smote_prediction),
            "precision": precision_score(y_test, smote_prediction, zero_division=0),
            "recall": recall_score(y_test, smote_prediction, zero_division=0),
            "f1": f1_score(y_test, smote_prediction, zero_division=0),
            "roc_auc": roc_auc_score(y_test, smote_probability),
        }
    )

    pd.DataFrame(rows).to_csv(
        os.path.join(OUTPUT_DIR, "imbalance_comparison.csv"), index=False
    )


def task_5_threshold(X_train, y_train, X_test, y_test):
    pipeline = make_pipeline_for(make_lr())
    pipeline.fit(X_train, y_train)
    probability = pipeline.predict_proba(X_test)[:, 1]

    rows = []
    thresholds = np.round(np.arange(0.10, 0.70 + 0.025, 0.05), 2)
    for threshold in thresholds:
        predicted = probability >= threshold
        tp = int(((predicted == 1) & (y_test == 1)).sum())
        fp = int(((predicted == 1) & (y_test == 0)).sum())
        fn = int(((predicted == 0) & (y_test == 1)).sum())
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        net_value = tp * 0.35 * 4800 - (tp + fp) * 500
        rows.append(
            {
                "threshold": float(threshold),
                "tp": tp,
                "fp": fp,
                "fn": fn,
                "precision": precision,
                "recall": recall,
                "f1": f1,
                "net_value_inr": net_value,
            }
        )
    table = pd.DataFrame(rows)
    table.to_csv(os.path.join(OUTPUT_DIR, "threshold_table.csv"), index=False)

    max_net = table["net_value_inr"].max()
    chosen_threshold = float(
        table.loc[np.isclose(table["net_value_inr"], max_net), "threshold"].min()
    )
    chosen_row = table.loc[np.isclose(table["threshold"], chosen_threshold)].iloc[0]

    max_f1 = table["f1"].max()
    f1_threshold = float(
        table.loc[np.isclose(table["f1"], max_f1), "threshold"].min()
    )
    f1_row = table.loc[np.isclose(table["threshold"], f1_threshold)].iloc[0]
    chosen = {
        "threshold": chosen_threshold,
        "net_value_inr": float(chosen_row["net_value_inr"]),
        "f1_optimal_threshold": f1_threshold,
        "net_value_at_f1_optimal_inr": float(f1_row["net_value_inr"]),
    }
    write_json(os.path.join(OUTPUT_DIR, "chosen_threshold.json"), chosen)
    return chosen


def task_6_scores(df, X, y, chosen):
    pipeline = make_pipeline_for(make_lr())
    X_train, _, y_train, _ = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=RANDOM_STATE,
        stratify=y,
    )
    pipeline.fit(X_train, y_train)
    coefficients = pipeline[-1].coef_[0]
    pd.DataFrame(
        {"feature": X.columns, "coefficient": coefficients}
    ).to_csv(os.path.join(OUTPUT_DIR, "lr_coefficients.csv"), index=False)

    cv = StratifiedKFold(
        n_splits=5, shuffle=True, random_state=RANDOM_STATE
    )
    probability = cross_val_predict(
        make_pipeline_for(make_lr()),
        X,
        y,
        cv=cv,
        method="predict_proba",
    )[:, 1]
    probability = np.round(probability, 4)
    threshold = chosen["threshold"]
    risk_band = np.where(
        probability >= threshold,
        "High",
        np.where(probability >= threshold / 2, "Medium", "Low"),
    )
    scores = pd.DataFrame(
        {
            "subscriber_id": df["subscriber_id"],
            "churn_probability": probability,
            "risk_band": risk_band,
        }
    )
    scores.to_csv(os.path.join(OUTPUT_DIR, "churn_scores.csv"), index=False)

    rows_per_band = scores["risk_band"].value_counts().to_dict()
    churn_rate_per_band = (
        scores.assign(churned=y.to_numpy())
        .groupby("risk_band")["churned"]
        .mean()
        .to_dict()
    )
    summary = {
        "oof_roc_auc": float(roc_auc_score(y, probability)),
        "threshold": threshold,
        "rows_per_band": {
            band: int(rows_per_band.get(band, 0))
            for band in ["High", "Medium", "Low"]
        },
        "churn_rate_per_band": {
            band: float(churn_rate_per_band.get(band, 0.0))
            for band in ["High", "Medium", "Low"]
        },
    }
    write_json(os.path.join(OUTPUT_DIR, "churn_scores_summary.json"), summary)


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    df = pd.read_csv(FEATURES_PATH)
    df["tickets_90d"] = df["tickets_90d"].fillna(0)
    df["high_priority_tickets"] = df["high_priority_tickets"].fillna(0)

    X = pd.get_dummies(
        df[CANDIDATES], columns=["line", "contract"], drop_first=True
    ).astype(float)
    y = df["churned"].astype(int)

    X_train, X_test, y_train, y_test, baseline = task_1_split(df, X, y)
    task_2_leakage(df, X, X_train, X_test, y_train, y_test)
    task_3_models(X_train, y_train)
    task_4_imbalance(X_train, y_train, X_test, y_test, baseline)
    write_json(os.path.join(OUTPUT_DIR, "split_and_baseline.json"), baseline)
    chosen = task_5_threshold(X_train, y_train, X_test, y_test)
    task_6_scores(df, X, y, chosen)


if __name__ == "__main__":
    main()
