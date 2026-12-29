"""
Train minutes prediction models (two-stage architecture).
Stage A: Classifier (Will player play?)
Stage B: Regressor (How many minutes?)
"""

import pandas as pd
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.inspection import permutation_importance
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import accuracy_score, mean_absolute_error, roc_auc_score
import joblib
import os
try:
    from src.features import build_training_features
    from src.security_utils import resolve_contained_path
except ImportError:
    from features import build_training_features
    from security_utils import resolve_contained_path


def prepare_minutes_data(features_df):
    """
    Prepare data for minutes prediction models.
    
    Args:
        features_df: DataFrame with engineered features
        
    Returns:
        tuple: (X_train, y_class, y_reg, train_mask)
    """
    # Feature columns for minutes prediction
    feature_cols = [
        'Minutes_Avg',
        'Rest_Days',
        'Is_Home',
        'Opponent_Pace',
        'USG_Avg',
        'Games_Played'
    ]
    
    # Add role as one-hot encoding
    role_dummies = pd.get_dummies(features_df['Role'], prefix='Role')
    
    # Ensure numeric types for base features
    for col in feature_cols:
        features_df[col] = pd.to_numeric(features_df[col], errors='coerce').fillna(0)
        
    X = pd.concat([features_df[feature_cols], role_dummies], axis=1)
    
    # Fill any remaining NaNs
    X = X.fillna(0)
    
    # Convert booleans to ints
    for col in X.columns:
        if X[col].dtype == 'bool':
            X[col] = X[col].astype(int)
            
    # Ensure all column names are strings
    X.columns = X.columns.astype(str)
    
    # Debug types
    print("\nFeature Data Types:")
    print(X.dtypes)
    
    # Target for classifier: Will_Play (1 if Minutes > 0)
    y_class = (features_df['Minutes'] > 0).astype(int)
    
    # Target for regressor: Minutes (only for games where Minutes > 0)
    y_reg = features_df['Minutes'].copy()
    
    # Mask for regressor training (only games with Minutes > 0)
    train_mask = y_class == 1
    
    return X, y_class, y_reg, train_mask


def train_will_play_classifier(X, y, test_size=0.2):
    """
    Train Stage A: Will_Play classifier.
    
    Args:
        X: Feature matrix
        y: Target (1 if played, 0 if DNP)
        test_size: Proportion of data for validation
        
    Returns:
        tuple: (model, metrics)
    """
    print("\n=== Training Will_Play Classifier ===")
    
    # Time-series split (no shuffling)
    split_idx = int(len(X) * (1 - test_size))
    X_train, X_val = X[:split_idx], X[split_idx:]
    y_train, y_val = y[:split_idx], y[split_idx:]
    
    print(f"Training samples: {len(X_train)}, Validation samples: {len(X_val)}")
    print(f"Class distribution in training: {y_train.value_counts().to_dict()}")
    
    # Train classifier
    clf = HistGradientBoostingClassifier(
        max_iter=200,
        learning_rate=0.05,
        max_depth=6,
        random_state=42
    )
    
    # Convert to numpy to avoid feature name issues
    clf.fit(X_train.values, y_train.values)
    
    # Predictions
    y_pred_train = clf.predict(X_train.values)
    y_pred_val = clf.predict(X_val.values)
    y_proba_val = clf.predict_proba(X_val.values)[:, 1]
    
    # Metrics
    train_acc = accuracy_score(y_train, y_pred_train)
    val_acc = accuracy_score(y_val, y_pred_val)
    val_auc = roc_auc_score(y_val, y_proba_val)
    
    print(f"Train Accuracy: {train_acc:.4f}")
    print(f"Val Accuracy: {val_acc:.4f}")
    print(f"Val AUC-ROC: {val_auc:.4f}")
    
    # Feature importance using permutation importance
    print("Calculating feature importance...")
    result = permutation_importance(clf, X_val.values, y_val.values, n_repeats=10, random_state=42, n_jobs=-1)
    
    feature_importance = pd.DataFrame({
        'feature': X.columns,
        'importance': result.importances_mean
    }).sort_values('importance', ascending=False)
    
    print("\nTop 5 Features:")
    print(feature_importance.head())
    
    metrics = {
        'train_accuracy': train_acc,
        'val_accuracy': val_acc,
        'val_auc': val_auc,
        'feature_importance': feature_importance
    }
    
    return clf, metrics


def train_minutes_regressor(X, y, train_mask, test_size=0.2):
    """
    Train Stage B: Minutes regressor (only on games where Minutes > 0).
    
    Args:
        X: Feature matrix
        y: Target (minutes played)
        train_mask: Boolean mask for games with Minutes > 0
        test_size: Proportion of data for validation
        
    Returns:
        tuple: (model, metrics)
    """
    print("\n=== Training Minutes Regressor ===")
    
    # Filter to only games with Minutes > 0
    X_filtered = X[train_mask].reset_index(drop=True)
    y_filtered = y[train_mask].reset_index(drop=True)
    
    # Time-series split
    split_idx = int(len(X_filtered) * (1 - test_size))
    X_train, X_val = X_filtered[:split_idx], X_filtered[split_idx:]
    y_train, y_val = y_filtered[:split_idx], y_filtered[split_idx:]
    
    print(f"Training samples: {len(X_train)}, Validation samples: {len(X_val)}")
    print(f"Target stats - Mean: {y_train.mean():.2f}, Std: {y_train.std():.2f}")
    
    # Train regressor
    reg = HistGradientBoostingRegressor(
        max_iter=200,
        learning_rate=0.05,
        max_depth=6,
        random_state=42
    )
    
    reg.fit(X_train.values, y_train.values)
    
    # Predictions
    y_pred_train = reg.predict(X_train.values)
    y_pred_val = reg.predict(X_val.values)
    
    # Metrics
    train_mae = mean_absolute_error(y_train, y_pred_train)
    val_mae = mean_absolute_error(y_val, y_pred_val)
    
    print(f"Train MAE: {train_mae:.2f} minutes")
    print(f"Val MAE: {val_mae:.2f} minutes")
    
    # Feature importance using permutation importance
    print("Calculating feature importance...")
    result = permutation_importance(reg, X_val.values, y_val.values, n_repeats=10, random_state=42, n_jobs=-1)
    
    feature_importance = pd.DataFrame({
        'feature': X.columns,
        'importance': result.importances_mean
    }).sort_values('importance', ascending=False)
    
    print("\nTop 5 Features:")
    print(feature_importance.head())
    
    metrics = {
        'train_mae': train_mae,
        'val_mae': val_mae,
        'feature_importance': feature_importance
    }
    
    return reg, metrics


def save_models(classifier, regressor, output_dir='data/models'):
    """Save trained models to disk"""
    os.makedirs(output_dir, exist_ok=True)
    
    clf_path = str(resolve_contained_path(output_dir, "minutes_classifier.pkl"))
    reg_path = str(resolve_contained_path(output_dir, "minutes_regressor.pkl"))
    
    joblib.dump(classifier, clf_path)
    joblib.dump(regressor, reg_path)
    
    print(f"\n✓ Saved models:")
    print(f"  - {clf_path}")
    print(f"  - {reg_path}")


def load_models(models_dir='data/models'):
    """Load trained models from disk (contained within models_dir)."""
    clf_path = resolve_contained_path(models_dir, "minutes_classifier.pkl")
    reg_path = resolve_contained_path(models_dir, "minutes_regressor.pkl")
    
    if not clf_path.exists() or not reg_path.exists():
        raise FileNotFoundError("Models not found. Train models first.")
    
    classifier = joblib.load(str(clf_path))
    regressor = joblib.load(str(reg_path))
    
    return classifier, regressor


def predict_minutes(X, classifier, regressor, threshold=0.5):
    """
    Predict minutes using two-stage approach.
    
    Args:
        X: Feature matrix
        classifier: Trained Will_Play classifier
        regressor: Trained minutes regressor
        threshold: Probability threshold for playing
        
    Returns:
        np.array: Predicted minutes
    """
    # Convert to numpy if DataFrame to avoid feature name warnings
    if hasattr(X, 'values'):
        X = X.values
        
    # Stage A: Predict probability of playing
    play_proba = classifier.predict_proba(X)[:, 1]
    
    # Stage B: Predict minutes (for all, will filter later)
    minutes_pred = regressor.predict(X)
    
    # Combine: Set minutes to 0 if probability of playing < threshold
    final_pred = np.where(play_proba >= threshold, minutes_pred, 0)
    
    return final_pred, play_proba


if __name__ == '__main__':
    print("=== Minutes Model Training Pipeline ===\n")
    
    # Load features
    print("Loading features...")
    features_df = build_training_features()
    
    # Prepare data
    X, y_class, y_reg, train_mask = prepare_minutes_data(features_df)
    print(f"\nDataset shape: {X.shape}")
    print(f"Features: {list(X.columns)}")
    
    # Train Stage A: Classifier
    classifier, clf_metrics = train_will_play_classifier(X, y_class)
    
    # Train Stage B: Regressor
    regressor, reg_metrics = train_minutes_regressor(X, y_reg, train_mask)
    
    # Save models
    save_models(classifier, regressor)
    
    print("\n✓ Training complete!")
