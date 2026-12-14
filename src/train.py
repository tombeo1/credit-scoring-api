import joblib
import mlflow
import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from src.preprocess import load_training_data

MLFLOW_URI = "sqlite:///mlflow.db"
EXPERIMENT = "credit-scoring"


def ks_score(y_true, y_prob) -> float:
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    return float(np.max(tpr - fpr))


def main():
    # Cho MLflow biết lưu sổ thí nghiệm ở đâu và tên thí nghiệm
    mlflow.set_tracking_uri(MLFLOW_URI)
    mlflow.set_experiment(EXPERIMENT)

    X, y = load_training_data("data/cs-training.csv")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    logreg_params = {"max_iter": 1000}
    xgb_params = {
        "n_estimators": 300,
        "max_depth": 4,
        "learning_rate": 0.05,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "random_state": 42,
    }

    models = {
        "logreg": (
            make_pipeline(
                SimpleImputer(strategy="median"),
                StandardScaler(),
                LogisticRegression(**logreg_params),
            ),
            logreg_params,
        ),
        "xgboost": (XGBClassifier(**xgb_params), xgb_params),
    }

    best_name, best_auc = None, 0.0
    for name, (model, params) in models.items():
        # Mỗi mô hình là một "run" trong MLflow
        with mlflow.start_run(run_name=name):
            model.fit(X_train, y_train)
            prob = model.predict_proba(X_test)[:, 1]
            auc = roc_auc_score(y_test, prob)
            ks = ks_score(y_test, prob)

            mlflow.log_param("model_type", name)
            mlflow.log_params(params)
            mlflow.log_param("test_size", 0.2)
            mlflow.log_metrics({"auc": auc, "ks": ks})

            print(f"{name}: AUC={auc:.4f}  KS={ks:.4f}")
            if auc > best_auc:
                best_name, best_auc = name, auc

    print(f"Best model: {best_name} (AUC={best_auc:.4f})")
    joblib.dump(
        {"model": models[best_name][0], "features": list(X.columns)},
        "models/model.joblib",
    )


if __name__ == "__main__":
    main()