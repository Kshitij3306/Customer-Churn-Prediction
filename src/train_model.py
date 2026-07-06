import os
import joblib
import pandas as pd

from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score
)

from data_preprocessing import prepare_data


# Project paths
BASE_DIR = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

DATA_PATH = os.path.join(
    BASE_DIR,
    "data",
    "customer_churn.csv"
)

MODEL_DIR = os.path.join(
    BASE_DIR,
    "models"
)

os.makedirs(MODEL_DIR, exist_ok=True)


def evaluate_model(model, X_test, y_test):
    """
    Calculate classification metrics.
    """

    predictions = model.predict(X_test)

    probabilities = model.predict_proba(X_test)[:, 1]

    accuracy = accuracy_score(
        y_test,
        predictions
    )

    precision = precision_score(
        y_test,
        predictions,
        zero_division=0
    )

    recall = recall_score(
        y_test,
        predictions,
        zero_division=0
    )

    f1 = f1_score(
        y_test,
        predictions,
        zero_division=0
    )

    roc_auc = roc_auc_score(
        y_test,
        probabilities
    )

    return {
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1 Score": f1,
        "ROC-AUC": roc_auc
    }


def main():

    print("=" * 60)
    print("CUSTOMER CHURN PREDICTION")
    print("=" * 60)

    (
        X_train,
        X_test,
        y_train,
        y_test,
        preprocessor
    ) = prepare_data(DATA_PATH)

    models = {
        "Logistic Regression": LogisticRegression(
            max_iter=1000,
            random_state=42
        ),

        "Decision Tree": DecisionTreeClassifier(
            max_depth=6,
            random_state=42
        ),

        "Random Forest": RandomForestClassifier(
            n_estimators=200,
            max_depth=10,
            random_state=42,
            class_weight="balanced"
        )
    }

    results = []

    best_model = None
    best_model_name = None
    best_roc_auc = -1

    print("\n" + "=" * 60)
    print("MODEL TRAINING STARTED")
    print("=" * 60)

    for model_name, classifier in models.items():

        print(f"\nTraining: {model_name}")

        pipeline = Pipeline(
            steps=[
                ("preprocessor", preprocessor),
                ("classifier", classifier)
            ]
        )

        pipeline.fit(
            X_train,
            y_train
        )

        metrics = evaluate_model(
            pipeline,
            X_test,
            y_test
        )

        results.append({
            "Model": model_name,
            **metrics
        })

        print(f"Accuracy : {metrics['Accuracy']:.4f}")
        print(f"Precision: {metrics['Precision']:.4f}")
        print(f"Recall   : {metrics['Recall']:.4f}")
        print(f"F1 Score : {metrics['F1 Score']:.4f}")
        print(f"ROC-AUC  : {metrics['ROC-AUC']:.4f}")

        if metrics["ROC-AUC"] > best_roc_auc:
            best_roc_auc = metrics["ROC-AUC"]
            best_model = pipeline
            best_model_name = model_name

    results_df = pd.DataFrame(results)

    print("\n" + "=" * 60)
    print("MODEL COMPARISON")
    print("=" * 60)

    print(
        results_df.to_string(
            index=False
        )
    )

    # Save comparison results
    results_path = os.path.join(
        MODEL_DIR,
        "model_results.csv"
    )

    results_df.to_csv(
        results_path,
        index=False
    )

    # Save best model
    model_path = os.path.join(
        MODEL_DIR,
        "churn_model.pkl"
    )

    joblib.dump(
        best_model,
        model_path
    )

    print("\n" + "=" * 60)
    print("BEST MODEL")
    print("=" * 60)

    print(f"Model: {best_model_name}")
    print(f"ROC-AUC: {best_roc_auc:.4f}")

    print(
        f"\nBest model saved at:\n{model_path}"
    )

    print(
        f"\nModel results saved at:\n{results_path}"
    )


if __name__ == "__main__":
    main()