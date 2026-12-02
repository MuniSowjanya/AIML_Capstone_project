"""Build the Part B churn modelling table using only historical features."""

from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.utils import assert_all_finite
import joblib
import json


ROOT = Path(__file__).parent
CLEAN_DIR = ROOT / "data" / "clean"
OUTPUT_DIR = ROOT / "data" / "modeling"
OUTPUT_FILE = OUTPUT_DIR / "churn_features.csv"
SPLIT_FILE = OUTPUT_DIR / "churn_split.csv"
OUTPUTS_DIR = ROOT / "outputs"
CUTOFF = pd.Timestamp("2026-03-31")
WINDOW_START = CUTOFF - pd.DateOffset(months=6)

ID_COLUMN = "subscriber_id"
TARGET = "churned"
NUMERIC_FEATURES = [
    "tenure_months",
    "age",
    "add_on_count",
    "monthly_recharge_inr",
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched",
    "support_calls_90d",
    "n_success_6m",
    "n_failed_6m",
    "recency_days",
]
CATEGORICAL_FEATURES = ["city", "plan_id", "payment_mode", "auto_renew"]
LEAKAGE_COLUMNS = {"closure_request_logged", "next_cycle_recharge_inr"}


def build_recharge_features(recharges: pd.DataFrame) -> pd.DataFrame:
    recharges = recharges.copy()
    recharges["recharge_date"] = pd.to_datetime(recharges["recharge_date"], errors="raise")
    in_window = recharges.loc[
        recharges["recharge_date"].between(WINDOW_START, CUTOFF, inclusive="both")
    ]

    counted = in_window.loc[in_window["status"].isin(["success", "failed"])]
    counts = (
        counted.groupby([ID_COLUMN, "status"])
        .size()
        .unstack(fill_value=0)
        .reindex(columns=["success", "failed"], fill_value=0)
        .rename(columns={"success": "n_success_6m", "failed": "n_failed_6m"})
    )

    successful = in_window.loc[in_window["status"] == "success"]
    last_success = successful.groupby(ID_COLUMN)["recharge_date"].max()
    counts["recency_days"] = (CUTOFF - last_success).dt.days
    counts[["n_success_6m", "n_failed_6m"]] = counts[
        ["n_success_6m", "n_failed_6m"]
    ].astype("int64")
    return counts


def build_modeling_table() -> pd.DataFrame:
    subscribers = pd.read_csv(CLEAN_DIR / "subscribers.csv")
    recharges = pd.read_csv(CLEAN_DIR / "recharges.csv")

    if subscribers[ID_COLUMN].duplicated().any():
        raise ValueError("Clean subscriber data contains duplicate subscriber IDs.")
    if not set(subscribers[TARGET].unique()).issubset({0, 1}):
        raise ValueError("The churn target must contain only 0 and 1.")

    recharge_features = build_recharge_features(recharges)
    modeling = subscribers.merge(
        recharge_features,
        how="left",
        on=ID_COLUMN,
        validate="one_to_one",
    )
    modeling[["n_success_6m", "n_failed_6m"]] = modeling[
        ["n_success_6m", "n_failed_6m"]
    ].fillna(0).astype("int64")

    required_columns = [
        ID_COLUMN,
        *NUMERIC_FEATURES,
        *CATEGORICAL_FEATURES,
        TARGET,
    ]
    unexpected_features = LEAKAGE_COLUMNS.intersection(required_columns)
    if unexpected_features:
        raise AssertionError(f"Leakage columns included as features: {unexpected_features}")
    modeling = modeling[required_columns]

    if len(modeling) != len(subscribers):
        raise AssertionError("The modelling table must retain one row per subscriber.")
    if modeling["recency_days"].isna().sum() != 76:
        raise AssertionError("Expected 76 subscribers with no successful-recharge recency.")

    return modeling


def split_data(modeling: pd.DataFrame) -> pd.DataFrame:
    labels = modeling[TARGET]
    development_idx, test_idx = train_test_split(
        modeling.index,
        test_size=0.2,
        stratify=labels,
        random_state=42,
    )
    train_idx, validation_idx = train_test_split(
        development_idx,
        test_size=0.25,
        stratify=labels.loc[development_idx],
        random_state=42,
    )

    split = pd.Series(index=modeling.index, dtype="string", name="split")
    split.loc[train_idx] = "train"
    split.loc[validation_idx] = "validation"
    split.loc[test_idx] = "test"

    if split.isna().any():
        raise AssertionError("Some subscribers were not assigned to a data split.")

    split_summary = (
        pd.DataFrame({"split": split, TARGET: labels})
        .groupby("split", sort=False)[TARGET]
        .agg(rows="size", churners="sum")
        .reindex(["train", "validation", "test"])
    )
    expected = {
        "train": (1440, 308),
        "validation": (480, 103),
        "test": (480, 103),
    }
    for name, (expected_rows, expected_churners) in expected.items():
        actual = split_summary.loc[name]
        if (actual["rows"], actual["churners"]) != (expected_rows, expected_churners):
            raise AssertionError(
                f"Unexpected {name} split: {actual['rows']} rows, "
                f"{actual['churners']} churners."
            )

    return modeling[[ID_COLUMN]].assign(split=split)


def make_preprocessor() -> ColumnTransformer:
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, NUMERIC_FEATURES),
            ("categorical", categorical_pipeline, CATEGORICAL_FEATURES),
        ]
    )


def fit_and_check_preprocessor(
    modeling: pd.DataFrame, split: pd.DataFrame
) -> tuple[ColumnTransformer, dict[str, float | int]]:
    train_mask = split["split"].eq("train")
    validation_mask = split["split"].eq("validation")
    test_mask = split["split"].eq("test")

    feature_columns = NUMERIC_FEATURES + CATEGORICAL_FEATURES
    train_features = modeling.loc[train_mask, feature_columns]
    validation_features = modeling.loc[validation_mask, feature_columns]
    test_features = modeling.loc[test_mask, feature_columns]

    preprocessor = make_preprocessor()
    train_transformed = preprocessor.fit_transform(train_features)
    validation_transformed = preprocessor.transform(validation_features)
    test_transformed = preprocessor.transform(test_features)

    for name, transformed in (
        ("training", train_transformed),
        ("validation", validation_transformed),
        ("test", test_transformed),
    ):
        assert_all_finite(transformed, input_name=f"{name} transformed features")

    numeric_pipeline = preprocessor.named_transformers_["numeric"]
    imputer = numeric_pipeline.named_steps["imputer"]
    scaler = numeric_pipeline.named_steps["scaler"]
    age_index = NUMERIC_FEATURES.index("age")
    tenure_index = NUMERIC_FEATURES.index("tenure_months")
    metrics: dict[str, float | int] = {
        "output_columns": int(train_transformed.shape[1]),
        "median_age": float(imputer.statistics_[age_index]),
        "train_tenure_mean": float(scaler.mean_[tenure_index]),
        "full_tenure_mean": float(modeling["tenure_months"].mean()),
    }

    if metrics["output_columns"] != 31:
        raise AssertionError(f"Expected 31 transformed columns, got {metrics['output_columns']}.")
    if metrics["median_age"] != 38.0:
        raise AssertionError(f"Expected training median age 38.0, got {metrics['median_age']}.")
    if round(float(metrics["train_tenure_mean"]), 2) != 22.65:
        raise AssertionError(
            f"Unexpected training scaler tenure mean: {metrics['train_tenure_mean']}."
        )

    return preprocessor, metrics


def make_model_pipeline(
    estimator: object,
    numeric_features: list[str] | None = None,
    categorical_features: list[str] | None = None,
) -> Pipeline:
    numeric_columns = numeric_features or NUMERIC_FEATURES
    categorical_columns = categorical_features or CATEGORICAL_FEATURES
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    preprocessor = ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, numeric_columns),
            ("categorical", categorical_pipeline, categorical_columns),
        ]
    )
    return Pipeline([("preprocessor", preprocessor), ("model", estimator)])


def validation_experiments(
    modeling: pd.DataFrame,
    split: pd.DataFrame,
) -> dict[str, object]:
    train_mask = split["split"].eq("train")
    validation_mask = split["split"].eq("validation")
    target = modeling[TARGET]
    feature_columns = NUMERIC_FEATURES + CATEGORICAL_FEATURES
    x_train = modeling.loc[train_mask, feature_columns]
    y_train = target.loc[train_mask]
    x_validation = modeling.loc[validation_mask, feature_columns]
    y_validation = target.loc[validation_mask]

    baseline_prediction = pd.Series(0, index=y_validation.index)
    baseline = {
        "accuracy": accuracy_score(y_validation, baseline_prediction),
        "churn_f1": f1_score(y_validation, baseline_prediction, zero_division=0),
    }

    logistic = make_model_pipeline(LogisticRegression(max_iter=1000))
    logistic.fit(x_train, y_train)
    logistic_prediction = logistic.predict(x_validation)
    logistic_metrics = {
        "accuracy": accuracy_score(y_validation, logistic_prediction),
        "precision": precision_score(y_validation, logistic_prediction, zero_division=0),
        "recall": recall_score(y_validation, logistic_prediction, zero_division=0),
        "f1": f1_score(y_validation, logistic_prediction, zero_division=0),
    }

    decision_tree = make_model_pipeline(DecisionTreeClassifier(random_state=42))
    decision_tree.fit(x_train, y_train)
    tree_train_accuracy = accuracy_score(y_train, decision_tree.predict(x_train))
    tree_prediction = decision_tree.predict(x_validation)
    tree_validation_accuracy = accuracy_score(y_validation, tree_prediction)
    tree_validation_f1 = f1_score(y_validation, tree_prediction, zero_division=0)

    random_forest = make_model_pipeline(
        RandomForestClassifier(n_estimators=100, random_state=42)
    )
    random_forest.fit(x_train, y_train)
    forest_train_accuracy = accuracy_score(y_train, random_forest.predict(x_train))
    forest_prediction = random_forest.predict(x_validation)
    forest_validation_accuracy = accuracy_score(y_validation, forest_prediction)
    forest_validation_f1 = f1_score(y_validation, forest_prediction, zero_division=0)

    depth_rows: list[dict[str, float | int]] = []
    for depth in range(1, 11):
        tree = make_model_pipeline(
            DecisionTreeClassifier(max_depth=depth, random_state=42)
        )
        tree.fit(x_train, y_train)
        depth_rows.append(
            {
                "max_depth": depth,
                "train_accuracy": accuracy_score(y_train, tree.predict(x_train)),
                "validation_f1": f1_score(
                    y_validation, tree.predict(x_validation), zero_division=0
                ),
            }
        )

    raw_subscribers = pd.read_csv(CLEAN_DIR / "subscribers.csv").set_index(ID_COLUMN)
    leaky_columns = ["closure_request_logged", "next_cycle_recharge_inr"]
    leaky_train = modeling.loc[train_mask, feature_columns].copy()
    leaky_validation = modeling.loc[validation_mask, feature_columns].copy()
    for column in leaky_columns:
        leaky_train[column] = modeling.loc[train_mask, ID_COLUMN].map(
            raw_subscribers[column]
        ).to_numpy()
        leaky_validation[column] = modeling.loc[validation_mask, ID_COLUMN].map(
            raw_subscribers[column]
        ).to_numpy()
    leaky_numeric = NUMERIC_FEATURES + ["next_cycle_recharge_inr"]
    leaky_categorical = CATEGORICAL_FEATURES + ["closure_request_logged"]
    leaky_forest = make_model_pipeline(
        RandomForestClassifier(n_estimators=100, random_state=42),
        numeric_features=leaky_numeric,
        categorical_features=leaky_categorical,
    )
    leaky_forest.fit(leaky_train, y_train)
    leaky_prediction = leaky_forest.predict(leaky_validation)
    leaky_metrics = {
        "accuracy": accuracy_score(y_validation, leaky_prediction),
        "f1": f1_score(y_validation, leaky_prediction, zero_division=0),
    }

    return {
        "baseline": baseline,
        "logistic": logistic_metrics,
        "tree": {
            "train_accuracy": tree_train_accuracy,
            "validation_accuracy": tree_validation_accuracy,
            "validation_f1": tree_validation_f1,
        },
        "forest": {
            "train_accuracy": forest_train_accuracy,
            "validation_accuracy": forest_validation_accuracy,
            "validation_f1": forest_validation_f1,
        },
        "tree_depths": pd.DataFrame(depth_rows),
        "leaky": leaky_metrics,
        "logistic_model": logistic,
    }


def threshold_cost(y_true: pd.Series, probabilities: object, threshold: float) -> int:
    """Return the business cost of missed churners and unnecessary offers."""
    predicted = pd.Series(probabilities, index=y_true.index) >= threshold
    missed = int(((y_true == 1) & ~predicted).sum())
    unnecessary = int(((y_true == 0) & predicted).sum())
    return 1200 * missed + 300 * unnecessary


def choose_cost_threshold(y_true: pd.Series, probabilities: object) -> tuple[float, int, pd.DataFrame]:
    """Choose the lowest-cost threshold using validation labels only."""
    thresholds = [round(value / 100, 2) for value in range(10, 91, 5)]
    rows = [
        {
            "threshold": threshold,
            "cost_inr": threshold_cost(y_true, probabilities, threshold),
        }
        for threshold in thresholds
    ]
    curve = pd.DataFrame(rows)
    best = curve.loc[curve["cost_inr"].idxmin()]
    return float(best["threshold"]), int(best["cost_inr"]), curve


def tune_and_evaluate(modeling: pd.DataFrame, split: pd.DataFrame) -> dict[str, object]:
    """Tune on train, choose thresholds on validation, and evaluate once on test."""
    feature_columns = NUMERIC_FEATURES + CATEGORICAL_FEATURES
    train_mask = split["split"].eq("train")
    validation_mask = split["split"].eq("validation")
    test_mask = split["split"].eq("test")
    x_train = modeling.loc[train_mask, feature_columns]
    y_train = modeling.loc[train_mask, TARGET]
    x_validation = modeling.loc[validation_mask, feature_columns]
    y_validation = modeling.loc[validation_mask, TARGET]
    x_test = modeling.loc[test_mask, feature_columns]
    y_test = modeling.loc[test_mask, TARGET]

    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    logistic_search = GridSearchCV(
        make_model_pipeline(LogisticRegression(max_iter=1000)),
        {"model__C": [0.01, 0.1, 1, 10, 100]},
        scoring="f1",
        cv=folds,
        n_jobs=1,
        return_train_score=False,
    )
    logistic_search.fit(x_train, y_train)

    forest_search = GridSearchCV(
        make_model_pipeline(
            RandomForestClassifier(random_state=42),
        ),
        {
            "model__n_estimators": [50, 100, 150],
            "model__max_depth": [3, 4, 5, 6, 8],
            "model__max_features": [3, 4, 5],
        },
        scoring="f1",
        cv=folds,
        n_jobs=1,
        return_train_score=False,
    )
    forest_search.fit(x_train, y_train)

    best_models = {
        "logistic": logistic_search.best_estimator_,
        "random_forest": forest_search.best_estimator_,
    }
    validation_probabilities = {
        name: model.predict_proba(x_validation)[:, 1]
        for name, model in best_models.items()
    }
    threshold_results = {
        name: choose_cost_threshold(y_validation, probabilities)
        for name, probabilities in validation_probabilities.items()
    }

    test_results: dict[str, dict[str, object]] = {}
    for name, model in best_models.items():
        probabilities = model.predict_proba(x_test)[:, 1]
        threshold = threshold_results[name][0]
        predictions = (probabilities >= threshold).astype("int64")
        tn, fp, fn, tp = confusion_matrix(y_test, predictions, labels=[0, 1]).ravel()
        test_results[name] = {
            "probabilities": probabilities,
            "predictions": predictions,
            "threshold": threshold,
            "tn": int(tn),
            "fp": int(fp),
            "fn": int(fn),
            "tp": int(tp),
            "precision": precision_score(y_test, predictions, zero_division=0),
            "recall": recall_score(y_test, predictions, zero_division=0),
            "f1": f1_score(y_test, predictions, zero_division=0),
            "cost": threshold_cost(y_test, probabilities, threshold),
        }

    selected_name = min(
        threshold_results,
        key=lambda name: (threshold_results[name][1], name != "random_forest"),
    )
    selected_model = best_models[selected_name]
    selected_result = test_results[selected_name]
    forest_model = best_models["random_forest"]
    forest_feature_names = forest_model.named_steps["preprocessor"].get_feature_names_out()
    forest_importances = pd.DataFrame(
        {
            "feature": forest_feature_names,
            "importance": forest_model.named_steps["model"].feature_importances_,
        }
    ).sort_values("importance", ascending=False)
    logistic_model = best_models["logistic"]
    logistic_feature_names = logistic_model.named_steps["preprocessor"].get_feature_names_out()
    logistic_coefficients = pd.Series(
        logistic_model.named_steps["model"].coef_[0], index=logistic_feature_names
    )
    no_action_cost = 1200 * int(y_test.sum())
    offer_everyone_cost = 300 * int((y_test == 0).sum())
    if selected_result["cost"] > 0.6 * no_action_cost:
        raise AssertionError("Selected model did not meet the test cost acceptance threshold.")
    if selected_result["recall"] < 0.55 or selected_result["f1"] < 0.50:
        raise AssertionError("Selected model did not meet the test recall/F1 acceptance thresholds.")

    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    model_path = OUTPUTS_DIR / "churn_model.joblib"
    joblib.dump(selected_model, model_path)
    reloaded = joblib.load(model_path)
    reloaded_probabilities = reloaded.predict_proba(x_test)[:, 1]
    if not (reloaded_probabilities == selected_result["probabilities"]).all():
        raise AssertionError("Reloaded model did not exactly reproduce original test probabilities.")

    score_file = modeling.loc[test_mask, [ID_COLUMN]].copy()
    score_file["churn_probability"] = selected_result["probabilities"]
    score_file["churned"] = y_test.to_numpy()
    score_file.to_csv(OUTPUTS_DIR / "test_scores.csv", index=False)
    metadata = {
        "selected_model": selected_name,
        "validation_threshold": selected_result["threshold"],
        "validation_cost_inr": threshold_results[selected_name][1],
    }
    (OUTPUTS_DIR / "churn_model_metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )

    return {
        "logistic_search": logistic_search,
        "forest_search": forest_search,
        "threshold_results": threshold_results,
        "test_results": test_results,
        "selected_name": selected_name,
        "no_action_cost": no_action_cost,
        "offer_everyone_cost": offer_everyone_cost,
        "reload_exact": bool((reloaded_probabilities == selected_result["probabilities"]).all()),
        "best_models": best_models,
        "x_train": x_train,
        "y_train": y_train,
        "x_test": x_test,
        "y_test": y_test,
        "test_ids": modeling.loc[test_mask, ID_COLUMN].to_numpy(),
        "forest_importances": forest_importances,
        "logistic_coefficients": logistic_coefficients,
    }


def main() -> None:
    modeling = build_modeling_table()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    modeling.to_csv(OUTPUT_FILE, index=False)
    split = split_data(modeling)
    split.to_csv(SPLIT_FILE, index=False)
    _, preprocessing_metrics = fit_and_check_preprocessor(modeling, split)
    experiments = validation_experiments(modeling, split)
    tuned = tune_and_evaluate(modeling, split)

    print(f"Modelling rows: {len(modeling)}")
    print(f"Churners: {int(modeling[TARGET].sum())} ({modeling[TARGET].mean():.2%})")
    print(f"Numeric features: {len(NUMERIC_FEATURES)}")
    print(f"Categorical features: {len(CATEGORICAL_FEATURES)}")
    print(f"Missing recency values: {modeling['recency_days'].isna().sum()}")
    print(f"Subscribers with zero successful and failed recharges: "
          f"{((modeling['n_success_6m'] == 0) & (modeling['n_failed_6m'] == 0)).sum()}")
    print(f"Leakage columns excluded: {', '.join(sorted(LEAKAGE_COLUMNS))}")
    print(f"Saved modelling table: {OUTPUT_FILE.relative_to(ROOT)}")
    print("\nStratified split counts (rows / churners):")
    split_summary = (
        pd.DataFrame({"split": split["split"], TARGET: modeling[TARGET]})
        .groupby("split", sort=False)[TARGET]
        .agg(rows="size", churners="sum")
        .reindex(["train", "validation", "test"])
    )
    print(split_summary.to_string())
    print(f"Saved split assignments: {SPLIT_FILE.relative_to(ROOT)}")
    print("\nTraining-only preprocessing")
    print(f"Transformed columns: {preprocessing_metrics['output_columns']}")
    print(f"Training median age: {preprocessing_metrics['median_age']:.1f}")
    print(
        "Training scaler mean for tenure_months: "
        f"{preprocessing_metrics['train_tenure_mean']:.2f}"
    )
    print(
        "Full-data mean for tenure_months (comparison only): "
        f"{preprocessing_metrics['full_tenure_mean']:.2f}"
    )
    print("All transformed train, validation, and test features are finite.")

    baseline = experiments["baseline"]
    print("\nMajority-class baseline (always stays)")
    print(
        f"Validation accuracy: {baseline['accuracy']:.3f}; "
        f"churn F1: {baseline['churn_f1']:.3f}"
    )
    logistic = experiments["logistic"]
    print("\nLogistic regression validation metrics")
    print(
        f"Accuracy: {logistic['accuracy']:.3f}; precision: {logistic['precision']:.3f}; "
        f"recall: {logistic['recall']:.3f}; churn F1: {logistic['f1']:.3f}"
    )
    for model_name in ("tree", "forest"):
        metrics = experiments[model_name]
        print(
            f"\n{model_name.capitalize()} training accuracy / validation accuracy / "
            f"validation F1: {metrics['train_accuracy']:.3f} / {metrics['validation_accuracy']:.3f} / "
            f"{metrics['validation_f1']:.3f}"
        )
    print("\nDecision-tree depth sweep")
    print(experiments["tree_depths"].to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    leaky = experiments["leaky"]
    print("\nRandom-forest leakage demonstration (validation)")
    print(f"With future columns: accuracy={leaky['accuracy']:.3f}, churn F1={leaky['f1']:.3f}")

    print("\nCross-validation tuning")
    print("Random forest combinations: 45; model fits: 225")
    for name, search in (
        ("Logistic regression", tuned["logistic_search"]),
        ("Random forest", tuned["forest_search"]),
    ):
        index = search.best_index_
        print(
            f"{name}: best_params={search.best_params_}; "
            f"mean CV F1={search.cv_results_['mean_test_score'][index]:.3f}; "
            f"std={search.cv_results_['std_test_score'][index]:.3f}"
        )

    print("\nValidation cost-based threshold search")
    for name, (threshold, cost, curve) in tuned["threshold_results"].items():
        print(f"{name}: threshold={threshold:.2f}; validation cost=INR {cost:,}")
    print("\nOne-time final test results")
    for name, result in tuned["test_results"].items():
        print(
            f"{name}: threshold={result['threshold']:.2f}; "
            f"TN/FP/FN/TP={result['tn']}/{result['fp']}/{result['fn']}/{result['tp']}; "
            f"precision={result['precision']:.3f}; recall={result['recall']:.3f}; "
            f"F1={result['f1']:.3f}; cost=INR {result['cost']:,}"
        )
    print(
        f"No-action cost=INR {tuned['no_action_cost']:,}; "
        f"offer-everyone cost=INR {tuned['offer_everyone_cost']:,}"
    )
    print(
        f"Selected by validation cost: {tuned['selected_name']}; "
        f"model reload predictions exact: {tuned['reload_exact']}"
    )
    print("\nRandom-forest top five feature importances")
    print(tuned["forest_importances"].head(5).to_string(index=False))
    print("\nSelected logistic-regression coefficients")
    for feature in (
        "numeric__support_calls_90d",
        "numeric__tenure_months",
        "numeric__n_failed_6m",
    ):
        print(f"{feature}: {tuned['logistic_coefficients'].get(feature, float('nan')):+.3f}")


if __name__ == "__main__":
    main()
