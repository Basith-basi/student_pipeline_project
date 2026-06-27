import joblib

from src.load_data import load_data
from src.train import train_model
from src.evaluate import evaluate_model

# Load Data
X_train, X_test, y_train, y_test = load_data(
    "data/student_data.csv"
)

# Train
model = train_model(X_train, y_train)

# Evaluate
metrics = evaluate_model(
    model,
    X_test,
    y_test
)

# Save Model
joblib.dump(
    model,
    "models/student_pipeline.pkl"
)

# Save Metrics
with open("outputs/metrics.txt", "w") as file:

    file.write(f"Accuracy : {metrics['Accuracy']:.2f}\n")
    file.write(f"Precision : {metrics['Precision']:.2f}\n")
    file.write(f"Recall : {metrics['Recall']:.2f}\n")
    file.write(f"F1 Score : {metrics['F1 Score']:.2f}\n")
    file.write(f"Confusion Matrix:\n{metrics['Confusion Matrix']}\n")

# Experiment Log
with open("logs/experiment_log.txt", "a") as log:

    log.write("\n-----------------\n")
    log.write("Run\n")
    log.write("Model : Logistic Regression\n")
    log.write("Random State : 42\n")
    log.write(f"Accuracy : {metrics['Accuracy']:.2f}\n")
    log.write(f"Precision : {metrics['Precision']:.2f}\n")
    log.write(f"Recall : {metrics['Recall']:.2f}\n")
    log.write(f"F1 Score : {metrics['F1 Score']:.2f}\n")

print("Pipeline Executed Successfully!")
print(metrics)
print("Pipeline Executed Successfully!")
print(metrics)
print("="*45)
print("Student Performance Prediction")
print("="*45)

print("\nModel : Logistic Regression\n")

print(f"Accuracy  : {metrics['Accuracy']*100:.2f}%")
print(f"Precision : {metrics['Precision']*100:.2f}%")
print(f"Recall    : {metrics['Recall']*100:.2f}%")
print(f"F1 Score  : {metrics['F1 Score']*100:.2f}%")

print("\nConfusion Matrix\n")
print(metrics["Confusion Matrix"])

print("\nModel saved successfully.")
print("Metrics saved successfully.")
print("Classification report saved.")
print("Confusion Matrix image saved.")
print("ROC Curve image saved.")
print("Experiment logged successfully.")