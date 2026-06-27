from src.pipeline import build_pipeline

def train_model(X_train, y_train):

    pipeline = build_pipeline()

    pipeline.fit(X_train, y_train)

    return pipeline