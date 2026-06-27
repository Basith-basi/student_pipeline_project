import pandas as pd
from sklearn.model_selection import train_test_split
from pathlib import Path


def load_data(filepath):
    # Read CSV
    data = pd.read_csv(filepath)

    # Features (X)
    X = data.drop("result", axis=1)

    # Target (y)
    y = data["result"]

    # Split Dataset
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42
    )

    return X_train, X_test, y_train, y_test


if __name__ == "__main__":
    # Get the project root folder
    project_root = Path(__file__).resolve().parent.parent

    # Build the dataset path
    dataset_path = project_root / "data" / "student_data.csv"

    # Load the data
    X_train, X_test, y_train, y_test = load_data(dataset_path)

    # Display information
    print("Dataset loaded successfully!")
    print("Training Data Shape:", X_train.shape)
    print("Testing Data Shape :", X_test.shape)
    print("\nFirst 5 rows of Training Data:")
    print(X_train.head())