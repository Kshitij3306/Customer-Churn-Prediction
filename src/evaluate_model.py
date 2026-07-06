import os
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    roc_curve,
    roc_auc_score
)

from data_preprocessing import prepare_data


BASE_DIR = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

DATA_PATH = os.path.join(
    BASE_DIR,
    "data",
    "customer_churn.csv"
)

MODEL_PATH = os.path.join(
    BASE_DIR,
    "models",
    "churn_model.pkl"
)

IMAGE_DIR = os.path.join(
    BASE_DIR,
    "images"
)

os.makedirs(
    IMAGE_DIR,
    exist_ok=True
)


def main():

    print("=" * 60)
    print("MODEL EVALUATION")
    print("=" * 60)

    (
        X_train,
        X_test,
        y_train,
        y_test,
        preprocessor
    ) = prepare_data(DATA_PATH)

    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            "Model not found. "
            "Run train_model.py first."
        )

    model = joblib.load(MODEL_PATH)

    print("\nModel loaded successfully!")

    predictions = model.predict(X_test)

    probabilities = model.predict_proba(
        X_test
    )[:, 1]

    # Classification Report
    print("\nClassification Report:")
    print(
        classification_report(
            y_test,
            predictions,
            target_names=[
                "Stayed",
                "Churned"
            ]
        )
    )

    # -----------------------------
    # Confusion Matrix
    # -----------------------------

    cm = confusion_matrix(
        y_test,
        predictions
    )

    plt.figure(
        figsize=(7, 5)
    )

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=[
            "Stayed",
            "Churned"
        ],
        yticklabels=[
            "Stayed",
            "Churned"
        ]
    )

    plt.title(
        "Customer Churn Confusion Matrix"
    )

    plt.xlabel(
        "Predicted Label"
    )

    plt.ylabel(
        "Actual Label"
    )

    plt.tight_layout()

    confusion_path = os.path.join(
        IMAGE_DIR,
        "confusion_matrix.png"
    )

    plt.savefig(
        confusion_path,
        dpi=300
    )

    plt.close()

    print(
        f"\nConfusion matrix saved at:\n"
        f"{confusion_path}"
    )

    # -----------------------------
    # ROC Curve
    # -----------------------------

    fpr, tpr, thresholds = roc_curve(
        y_test,
        probabilities
    )

    auc_score = roc_auc_score(
        y_test,
        probabilities
    )

    plt.figure(
        figsize=(7, 5)
    )

    plt.plot(
        fpr,
        tpr,
        linewidth=2,
        label=f"ROC Curve (AUC = {auc_score:.3f})"
    )

    plt.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        label="Random Classifier"
    )

    plt.xlabel(
        "False Positive Rate"
    )

    plt.ylabel(
        "True Positive Rate"
    )

    plt.title(
        "ROC Curve - Customer Churn Prediction"
    )

    plt.legend()

    plt.grid(
        alpha=0.3
    )

    plt.tight_layout()

    roc_path = os.path.join(
        IMAGE_DIR,
        "roc_curve.png"
    )

    plt.savefig(
        roc_path,
        dpi=300
    )

    plt.close()

    print(
        f"\nROC curve saved at:\n"
        f"{roc_path}"
    )

    print(
        f"\nROC-AUC Score: {auc_score:.4f}"
    )


if __name__ == "__main__":
    main()