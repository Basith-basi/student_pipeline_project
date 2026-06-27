from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression

from src.preprocess import get_preprocessor

def build_pipeline():
    pipeline = Pipeline([
        ("scaler", get_preprocessor()),
        ("model", LogisticRegression(random_state=42))
    ])
    return pipeline