import joblib
from sklearn.svm import SVC
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline   # <-- FIXED (missing import)
from features import create_feature_pipeline
from data_prep import create_train_test_split
from utils import ensure_dirs


def train_svm():
    ensure_dirs()

    X_train, X_test, y_train, y_test = create_train_test_split()

    # Feature extraction pipeline (HOG + StandardScaler)
    feature_pipeline = create_feature_pipeline()

    # Define the SVM model
    svm = SVC(probability=False)  # decision_function works without probability=True

    # Wrap features + classifier into one full pipeline
    pipe = Pipeline([
        ("features", feature_pipeline),
        ("svm", svm)
    ])

    # Hyperparameter search space
    param_grid = {
        "svm__kernel": ["linear", "rbf", "poly"],
        "svm__C": [0.1, 1, 10],
        "svm__gamma": ["scale", "auto", 0.01, 0.1],
        "svm__degree": [2, 3]
    }

    grid = GridSearchCV(
        pipe,
        param_grid,
        cv=5,
        scoring="accuracy",
        n_jobs=-1,
        verbose=2
    )

    print("Training GridSearchCV... (this may take several minutes)")
    grid.fit(X_train, y_train)

    print("\n=== Best Parameters ===")
    print(grid.best_params_)
    print("Best Cross-Validation Accuracy:", grid.best_score_)

    # Save the best model
    joblib.dump(grid.best_estimator_, "models/best_svm_model.pkl")
    print("\nModel saved to models/best_svm_model.pkl")


if __name__ == "__main__":
    train_svm()
