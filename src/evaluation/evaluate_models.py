from pathlib import Path

import joblib
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    ConfusionMatrixDisplay
)

dataset_path = "data/test_landmarks.csv"

model_dir = Path("portfolio_outputs/training_demo")
output_dir = Path("portfolio_outputs/evaluation")

df = pd.read_csv(dataset_path)

label_column = "label" if "label" in df.columns else "Label"

feature_columns = [
    col for col in df.columns
    if col.startswith(("landmark", "img1_landmark",
                       "img2_landmark", "feature_"))
]

X_test = df[feature_columns]
y_test = df[label_column]

model_files = sorted(
    list(model_dir.glob("DT.pkl"))
    + list(model_dir.glob("RF_*.pkl"))
    + list(model_dir.glob("SVM_*.pkl"))
    + list(model_dir.glob("ANN_*.pkl"))
)

if not model_files:
    raise FileNotFoundError("No trained models found")

output_dir.mkdir(parents=True, exist_ok=False)

results = []

for model_path in model_files:

    model_name = model_path.stem

    print("Evaluating:", model_name)

    model = joblib.load(model_path)

    if model_name.startswith(("SVM", "ANN")):

        scaler = joblib.load(model_dir / "scaler.pkl")

        X_input = scaler.transform(X_test)

    else:

        X_input = X_test

    prediction = model.predict(X_input)

    accuracy = accuracy_score(y_test, prediction)

    report = classification_report(
        y_test,
        prediction,
        output_dict=True,
        zero_division=0
    )

    results.append({
        "Model": model_name,
        "Accuracy": accuracy,
        "Precision": report["weighted avg"]["precision"],
        "Recall": report["weighted avg"]["recall"],
        "F1": report["weighted avg"]["f1-score"],
        "Macro_F1": report["macro avg"]["f1-score"]
    })

    pd.DataFrame(report).transpose().to_csv(
        output_dir / f"{model_name}_report.csv"
    )

    ConfusionMatrixDisplay.from_predictions(
        y_test,
        prediction,
        cmap="Blues",
        xticks_rotation=45
    )

    plt.title(model_name)
    plt.tight_layout()

    plt.savefig(
        output_dir / f"{model_name}_confusion_matrix.png",
        dpi=300
    )

    plt.close()

    print("Accuracy:", accuracy)


pd.DataFrame(results).to_csv(
    output_dir / "evaluation_summary.csv",
    index=False
)

print("Evaluation completed")
