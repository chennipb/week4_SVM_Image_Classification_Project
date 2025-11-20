import joblib
import numpy as np
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score,
    roc_curve
)
import matplotlib.pyplot as plt
from data_prep import create_train_test_split


def evaluate():
    # Load train/test split
    X_train, X_test, y_train, y_test = create_train_test_split()

    # Load trained model
    model = joblib.load("models/best_svm_model.pkl")

    # Predictions
    y_pred = model.predict(X_test)

    print("\n=== Classification Report ===\n")
    print(classification_report(y_test, y_pred))

    # Confusion Matrix
    cm = confusion_matrix(y_test, y_pred)
    print("=== Confusion Matrix ===\n", cm)

    # --- Confusion Matrix Plot ---
    plt.figure(figsize=(6, 5))
    plt.imshow(cm, cmap="Blues")
    plt.title("Confusion Matrix")
    plt.colorbar()
    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")
    plt.xticks([0, 1], ["NORMAL", "PNEUMONIA"])
    plt.yticks([0, 1], ["NORMAL", "PNEUMONIA"])

    # Label cells
    for i in range(2):
        for j in range(2):
            plt.text(j, i, cm[i, j], ha="center", va="center", color="black")

    plt.tight_layout()
    plt.savefig("figures/confusion_matrix.png")
    plt.show()

    # --- ROC Curve ---
    print("\n=== ROC Curve ===")

    # Get decision scores
    try:
        y_scores = model.decision_function(X_test)
    except:
        print("Model does not support decision_function. Skipping ROC.")
        return

    auc = roc_auc_score(y_test, y_scores)
    print(f"ROC-AUC Score: {auc:.4f}")

    fpr, tpr, thresholds = roc_curve(y_test, y_scores)

    plt.figure(figsize=(6, 5))
    plt.plot(fpr, tpr, label=f"AUC = {auc:.4f}")
    plt.plot([0, 1], [0, 1], linestyle="--")
    plt.title("ROC Curve")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.legend()
    plt.grid(True)

    plt.tight_layout()
    plt.savefig("figures/roc_curve.png")
    plt.show()


if __name__ == "__main__":
    evaluate()
