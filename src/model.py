from xgboost import XGBClassifier

def train_model(X, y) -> XGBClassifier:
    """Trains an XGBoost classifier with regularization to prevent overfitting."""
    model = XGBClassifier(
        n_estimators=100, 
        learning_rate=0.1,
        max_depth=4,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42, 
        eval_metric='mlogloss'
    )
    model.fit(X, y)
    return model
