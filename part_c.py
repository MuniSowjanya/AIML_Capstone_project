"""Run Part C subscriber segmentation, spend modelling, and retention prioritization."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, silhouette_score
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


ROOT = Path(__file__).resolve().parent
DATA_FILE = ROOT / "data" / "clean" / "subscribers.csv"
OUTPUT_DIR = ROOT / "outputs"
SCORES_FILE = OUTPUT_DIR / "test_scores.csv"
CHURN_MODEL_FILE = OUTPUT_DIR / "churn_model.joblib"
CHURN_METADATA_FILE = OUTPUT_DIR / "churn_model_metadata.json"

SEGMENT_FEATURES = [
    "tenure_months",
    "hours_watched_per_week",
    "monthly_recharge_inr",
]
CORRELATION_FEATURES = [
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched",
]
SPEND_FEATURES = [
    "monthly_recharge_inr",
    "tenure_months",
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched",
    "support_calls_90d",
]
TARGET = "next_cycle_recharge_inr"
ID_COLUMN = "subscriber_id"


def build_segments(subscribers: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, object]]:
    """Cluster all subscribers and profile the resulting groups."""
    features = subscribers[SEGMENT_FEATURES]
    scaler = StandardScaler()
    scaled_features = scaler.fit_transform(features)

    evaluations: list[dict[str, float | int]] = []
    for cluster_count in range(2, 9):
        model = KMeans(n_clusters=cluster_count, n_init=10, random_state=42)
        labels = model.fit_predict(scaled_features)
        evaluations.append(
            {
                "k": cluster_count,
                "inertia": float(model.inertia_),
                "silhouette": float(silhouette_score(scaled_features, labels)),
            }
        )

    final_model = KMeans(n_clusters=4, n_init=10, random_state=42)
    cluster_ids = final_model.fit_predict(scaled_features)
    segmented = subscribers[[ID_COLUMN, "churned"] + SEGMENT_FEATURES].copy()
    segmented["segment_id"] = cluster_ids

    profiles = segmented.groupby("segment_id").agg(
        subscriber_count=(ID_COLUMN, "size"),
        churn_rate=("churned", "mean"),
        mean_tenure_months=("tenure_months", "mean"),
        mean_hours_watched_per_week=("hours_watched_per_week", "mean"),
        mean_monthly_recharge_inr=("monthly_recharge_inr", "mean"),
    )

    at_risk_id = int(profiles["churn_rate"].idxmax())
    premium_id = int(profiles["mean_monthly_recharge_inr"].idxmax())
    if premium_id == at_risk_id:
        raise AssertionError("Premium and At-Risk must be distinct for actionable profiles.")

    other_ids = [int(value) for value in profiles.index if value not in {at_risk_id, premium_id}]
    other_ids.sort(key=lambda value: profiles.loc[value, "mean_tenure_months"])
    names = {
        at_risk_id: "At-Risk",
        premium_id: "Premium",
        other_ids[0]: "Newer Subscribers",
        other_ids[1]: "Steady Viewers",
    }
    actions = {
        at_risk_id: "Offer a targeted save plan and proactive support before the next renewal.",
        premium_id: "Provide a loyalty upgrade or premium add-on to protect high-value spend.",
        other_ids[0]: "Use a low-commitment starter offer to build viewing and renewal habits.",
        other_ids[1]: "Promote relevant content bundles to strengthen routine engagement.",
    }
    profiles["segment_name"] = pd.Series(names)
    profiles["recommended_action"] = pd.Series(actions)
    segmented["segment_name"] = segmented["segment_id"].map(names)

    new_subscriber = pd.DataFrame([[4.0, 15.0, 520.0]], columns=SEGMENT_FEATURES)
    standardized_new = scaler.transform(new_subscriber)
    distances = np.linalg.norm(
        final_model.cluster_centers_ - standardized_new, axis=1
    )
    hand_assigned_id = int(np.argmin(distances))
    predicted_id = int(final_model.predict(standardized_new)[0])
    if hand_assigned_id != predicted_id:
        raise AssertionError("Hand-calculated nearest centroid disagrees with KMeans.predict.")

    segment_file = segmented[[ID_COLUMN, "segment_id", "segment_name"]].copy()
    if len(segment_file) != 2400 or segment_file[ID_COLUMN].nunique() != 2400:
        raise AssertionError("Expected 2,400 unique subscribers in the segment output.")

    return segment_file, {
        "evaluations": evaluations,
        "profiles": profiles,
        "scaler": scaler,
        "model": final_model,
        "hand_assignment": {
            "features": dict(zip(SEGMENT_FEATURES, new_subscriber.iloc[0].tolist())),
            "distances_by_segment_id": {
                int(cluster_id): float(distance)
                for cluster_id, distance in enumerate(distances)
            },
            "segment_id": hand_assigned_id,
            "segment_name": names[hand_assigned_id],
        },
        "names": names,
    }


def evaluate_spend_model(
    subscribers: pd.DataFrame,
) -> tuple[dict[str, object], Pipeline]:
    """Tune spend regressors on non-churned subscribers and return best Ridge."""
    active = subscribers.loc[subscribers["churned"].eq(0)].dropna(subset=[TARGET]).copy()
    x_train, x_test, y_train, y_test = train_test_split(
        active[SPEND_FEATURES],
        active[TARGET],
        test_size=0.2,
        random_state=42,
    )
    if (len(x_train), len(x_test)) != (1508, 378):
        raise AssertionError(
            f"Expected spend train/test sizes 1508/378; got {len(x_train)}/{len(x_test)}."
        )

    linear_pipeline = Pipeline(
        [("scaler", StandardScaler()), ("model", LinearRegression())]
    )
    linear_pipeline.fit(x_train, y_train)

    alpha_values = [0.001, 0.01, 0.1, 0.5, 1, 2, 3, 10, 30, 100]
    searches: dict[str, GridSearchCV] = {}
    for model_name, estimator in (
        ("ridge", Ridge()),
        ("lasso", Lasso(max_iter=10000)),
    ):
        pipeline = Pipeline([("scaler", StandardScaler()), ("model", estimator)])
        search = GridSearchCV(
            pipeline,
            {"model__alpha": alpha_values},
            cv=5,
            scoring="r2",
        )
        search.fit(x_train, y_train)
        searches[model_name] = search

    def metrics(pipeline: Pipeline) -> dict[str, float]:
        predictions = pipeline.predict(x_test)
        return {
            "test_r2": float(r2_score(y_test, predictions)),
            "test_mae": float(mean_absolute_error(y_test, predictions)),
            "test_rmse": float(np.sqrt(mean_squared_error(y_test, predictions))),
        }

    model_results = {
        "linear_regression": {
            "test": metrics(linear_pipeline),
        }
    }
    for model_name, search in searches.items():
        model_results[model_name] = {
            "best_alpha": float(search.best_params_["model__alpha"]),
            "cv_r2": float(search.best_score_),
            "test": metrics(search.best_estimator_),
        }

    best_lasso = searches["lasso"].best_estimator_.named_steps["model"]
    zero_coefficients = [
        feature
        for feature, coefficient in zip(SPEND_FEATURES, best_lasso.coef_)
        if coefficient == 0
    ]

    stability: dict[str, float] = {}
    for model_name, estimator in (
        ("linear_regression", LinearRegression()),
        ("ridge_alpha_30", Ridge(alpha=30)),
    ):
        coefficients: list[float] = []
        for seed in range(5):
            sample_x = x_train.sample(frac=0.8, random_state=seed)
            sample_y = y_train.loc[sample_x.index]
            stability_pipeline = Pipeline(
                [("scaler", StandardScaler()), ("model", estimator.__class__(
                    **({"alpha": 30} if model_name == "ridge_alpha_30" else {})
                ))]
            )
            stability_pipeline.fit(sample_x, sample_y)
            coefficients.append(
                float(
                    stability_pipeline.named_steps["model"].coef_[
                        SPEND_FEATURES.index("hours_watched_per_week")
                    ]
                )
            )
        stability[model_name] = float(np.std(coefficients, ddof=0))

    return {
        "train_rows": len(x_train),
        "test_rows": len(x_test),
        "linear_regression": model_results["linear_regression"],
        "ridge": model_results["ridge"],
        "lasso": model_results["lasso"],
        "lasso_zero_coefficients": zero_coefficients,
        "hours_coefficient_stability_std_ddof0": stability,
    }, searches["ridge"].best_estimator_


def build_retention_priority(
    subscribers: pd.DataFrame,
    segments: pd.DataFrame,
    spend_model: Pipeline,
) -> tuple[pd.DataFrame, dict[str, object]]:
    """Score the Part B holdout by expected revenue at risk."""
    scores = pd.read_csv(SCORES_FILE)
    if len(scores) != 480 or scores[ID_COLUMN].nunique() != 480:
        raise AssertionError("Part B test_scores.csv must contain 480 unique subscribers.")
    if not CHURN_MODEL_FILE.exists():
        raise FileNotFoundError(f"Missing Part B churn model: {CHURN_MODEL_FILE}")
    # Confirm the existing Part B artifact can be loaded; probabilities come from its saved scores.
    joblib.load(CHURN_MODEL_FILE)
    metadata = json.loads(CHURN_METADATA_FILE.read_text(encoding="utf-8"))

    holdout = scores[[ID_COLUMN, "churn_probability", "churned"]].rename(
        columns={"churned": "churned_in_scores"}
    ).merge(
        subscribers[[ID_COLUMN, "churned"] + SPEND_FEATURES],
        on=ID_COLUMN,
        how="left",
        validate="one_to_one",
    )
    if holdout["churned"].isna().any():
        raise AssertionError("Part B test scores contain subscriber IDs absent from clean data.")
    if not np.array_equal(
        holdout["churned"].to_numpy(dtype=int),
        holdout["churned_in_scores"].to_numpy(dtype=int),
    ):
        raise AssertionError("Failed to reconcile Part B holdout churn labels.")
    holdout = holdout.drop(columns="churned_in_scores")

    holdout["predicted_next_recharge_inr"] = spend_model.predict(
        holdout[SPEND_FEATURES]
    )
    holdout["revenue_at_risk_inr"] = (
        holdout["churn_probability"] * holdout["predicted_next_recharge_inr"]
    )
    holdout = holdout.merge(
        segments[[ID_COLUMN, "segment_name"]],
        on=ID_COLUMN,
        how="left",
        validate="one_to_one",
    )
    ordered_columns = [
        ID_COLUMN,
        "churn_probability",
        "predicted_next_recharge_inr",
        "revenue_at_risk_inr",
        "segment_name",
        "churned",
    ]
    top_priority = holdout.nlargest(15, "revenue_at_risk_inr")[ordered_columns].copy()
    if len(top_priority) != 15 or top_priority.columns.tolist() != ordered_columns:
        raise AssertionError("Retention priority output schema or row count is incorrect.")
    return top_priority, {
        "test_subscriber_count": len(holdout),
        "total_revenue_at_risk_inr": float(holdout["revenue_at_risk_inr"].sum()),
        "actual_churn_count": int(holdout["churned"].sum()),
        "churn_model": metadata.get("selected_model"),
        "churn_validation_threshold": metadata.get("validation_threshold"),
    }


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    subscribers = pd.read_csv(DATA_FILE)
    if len(subscribers) != 2400:
        raise AssertionError(f"Expected 2,400 clean subscribers, found {len(subscribers)}.")

    segments, clustering = build_segments(subscribers)
    segments.to_csv(OUTPUT_DIR / "segments.csv", index=False)
    pd.DataFrame(clustering["evaluations"]).to_csv(
        OUTPUT_DIR / "cluster_evaluation.csv", index=False
    )
    clustering["profiles"].to_csv(OUTPUT_DIR / "segment_profiles.csv", index_label="segment_id")

    correlations = subscribers[CORRELATION_FEATURES].corr()
    correlations.to_csv(OUTPUT_DIR / "feature_correlations.csv")
    strong_correlations = [
        {
            "feature_1": left,
            "feature_2": right,
            "correlation": float(correlations.loc[left, right]),
        }
        for index, left in enumerate(CORRELATION_FEATURES)
        for right in CORRELATION_FEATURES[index + 1 :]
        if abs(correlations.loc[left, right]) > 0.9
    ]

    spend_results, spend_model = evaluate_spend_model(subscribers)
    joblib.dump(spend_model, OUTPUT_DIR / "spend_model.joblib")
    retention, retention_results = build_retention_priority(
        subscribers, segments, spend_model
    )
    retention.to_csv(OUTPUT_DIR / "retention_priority.csv", index=False)

    results = {
        "cluster_evaluation": clustering["evaluations"],
        "selected_k": 4,
        "selection_rationale": (
            "K=4 balances the diminishing inertia improvements beyond four clusters "
            "with silhouette scores comparable to K=3 and K=5, while producing "
            "four interpretable, actionable subscriber groups."
        ),
        "segment_profiles": clustering["profiles"].reset_index().to_dict(orient="records"),
        "new_subscriber_assignment": clustering["hand_assignment"],
        "correlation_matrix": correlations.to_dict(),
        "correlations_abs_greater_than_0_9": strong_correlations,
        "spend_model": spend_results,
        "retention": retention_results,
    }
    (OUTPUT_DIR / "part_c_results.json").write_text(
        json.dumps(results, indent=2, allow_nan=False), encoding="utf-8"
    )

    print("KMeans evaluation (K=2..8):")
    print(pd.DataFrame(clustering["evaluations"]).to_string(index=False))
    print(
        "\nSelected K=4: diminishing inertia improvements after four clusters, "
        "similar silhouette to K=3 and K=5, and actionable profiles."
    )
    print("\nK=4 segment profiles (feature means and churn rates use all members):")
    profile_columns = [
        "subscriber_count",
        "churn_rate",
        "mean_tenure_months",
        "mean_hours_watched_per_week",
        "mean_monthly_recharge_inr",
        "segment_name",
        "recommended_action",
    ]
    print(clustering["profiles"][profile_columns].to_string())
    print("\nNew subscriber nearest-centroid check:")
    print(json.dumps(clustering["hand_assignment"], indent=2))
    print("\nFeature correlations (abs(corr) > 0.9):")
    print(json.dumps(strong_correlations, indent=2))
    print("\nSpend models:")
    print(json.dumps(spend_results, indent=2))
    print("\nRetention priority:")
    print(json.dumps(retention_results, indent=2))
    print(f"\nSaved 2,400 segments and top-{len(retention)} retention priorities under outputs/.")


if __name__ == "__main__":
    main()
