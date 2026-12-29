"""
Train stats prediction model (multi-output for PTS, REB, AST).
Predicts stats based on projected minutes and game context.
"""

import pandas as pd
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.multioutput import MultiOutputRegressor
from sklearn.inspection import permutation_importance
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error
import joblib
import os
try:
    from src.features import build_training_features
    from src.security_utils import resolve_contained_path
except ImportError:
    from features import build_training_features
    from security_utils import resolve_contained_path


def prepare_stats_data(features_df, min_minutes=10):
    """
    Prepare data for stats prediction model.
    Only use "representative games" (Minutes > min_minutes).
    
    Args:
        features_df: DataFrame with engineered features
        min_minutes: Minimum minutes threshold for training
        
    Returns:
        tuple: (X_train, y_train)
    """
    # Filter to representative games only
    df = features_df[features_df['Minutes'] > min_minutes].copy()
    print(f"Filtered to {len(df)} games with Minutes > {min_minutes}")
    
    # Feature columns for stats prediction
    feature_cols = [
        'Minutes',  # Actual minutes (will use predicted minutes in inference)
        'Opponent_Pace',
        'Is_Home',
        'Rest_Days',
        'USG_Avg'
    ]
    
    # Add position as one-hot encoding
    position_dummies = pd.get_dummies(df['Position'], prefix='Pos')
    X = pd.concat([df[feature_cols], position_dummies], axis=1)
    
    # Fill NaNs
    X = X.fillna(0)
    
    # Multi-output targets: PTS, REB, AST
    y = df[['PTS', 'REB', 'AST']].copy()
    
    return X, y


def train_stats_model(X, y, test_size=0.2):
    """
    Train multi-output stats prediction model.
    
    Args:
        X: Feature matrix
        y: Target matrix (PTS, REB, AST)
        test_size: Proportion of data for validation
        
    Returns:
        tuple: (model, metrics)
    """
    print("\n=== Training Stats Prediction Model ===")
    
    # Time-series split
    split_idx = int(len(X) * (1 - test_size))
    X_train, X_val = X[:split_idx], X[split_idx:]
    y_train, y_val = y[:split_idx], y[split_idx:]
    
    print(f"Training samples: {len(X_train)}, Validation samples: {len(X_val)}")
    print(f"Target stats:")
    print(y_train.describe())
    
    # Train multi-output model
    base_model = HistGradientBoostingRegressor(
        max_iter=200,
        learning_rate=0.05,
        max_depth=6,
        random_state=42
    )
    
    model = MultiOutputRegressor(base_model, n_jobs=-1)
    
    print("\nTraining...")
    # Convert to numpy to avoid feature name issues
    model.fit(X_train.values, y_train.values)
    
    # Predictions
    y_pred_train = model.predict(X_train.values)
    y_pred_val = model.predict(X_val.values)
    
    # Calculate MAE for each stat
    metrics = {}
    stat_names = ['PTS', 'REB', 'AST']
    
    print("\n--- Metrics ---")
    for i, stat in enumerate(stat_names):
        train_mae = mean_absolute_error(y_train.iloc[:, i], y_pred_train[:, i])
        val_mae = mean_absolute_error(y_val.iloc[:, i], y_pred_val[:, i])
        
        metrics[f'{stat}_train_mae'] = train_mae
        metrics[f'{stat}_val_mae'] = val_mae
        
        print(f"{stat}:")
        print(f"  Train MAE: {train_mae:.2f}")
        print(f"  Val MAE: {val_mae:.2f}")
    
    # Feature importance using permutation importance (averaged across outputs)
    print("\nCalculating feature importance...")
    # MultiOutputRegressor doesn't support permutation_importance directly on the wrapper easily
    # But we can do it on the wrapper if it implements predict.
    # However, y_val is multi-output. permutation_importance supports this.
    
    result = permutation_importance(model, X_val.values, y_val.values, n_repeats=5, random_state=42, n_jobs=-1)
    
    feature_importance = pd.DataFrame({
        'feature': X.columns,
        'importance': result.importances_mean
    }).sort_values('importance', ascending=False)
    
    print("\nTop 5 Features (averaged across outputs):")
    print(feature_importance.head())
    
    metrics['feature_importance'] = feature_importance
    
    return model, metrics


def save_stats_model(model, output_dir='data/models'):
    """Save trained stats model to disk"""
    os.makedirs(output_dir, exist_ok=True)
    
    model_path = str(resolve_contained_path(output_dir, "stats_predictor.pkl"))
    joblib.dump(model, model_path)
    
    print(f"\n✓ Saved model: {model_path}")


def load_stats_model(models_dir='data/models'):
    """Load trained stats model from disk (contained within models_dir)."""
    model_path = resolve_contained_path(models_dir, "stats_predictor.pkl")
    
    if not model_path.exists():
        raise FileNotFoundError("Stats model not found. Train model first.")
    
    model = joblib.load(str(model_path))
    return model


def predict_stats(X, model):
    """
    Predict PTS, REB, AST using trained model.
    
    Args:
        X: Feature matrix (should include projected minutes, not actual)
        model: Trained multi-output model
        
    Returns:
        pd.DataFrame: Predictions with columns [PTS_Pred, REB_Pred, AST_Pred]
    """
    # Convert to numpy if DataFrame to avoid feature name warnings
    if hasattr(X, 'values'):
        X = X.values
        
    predictions = model.predict(X)
    
    pred_df = pd.DataFrame(predictions, columns=['PTS_Pred', 'REB_Pred', 'AST_Pred'])
    
    return pred_df


def create_prediction_features(projected_minutes, opponent_pace=100.0, is_home=1, 
                               rest_days=1, usg_avg=0.2, position='Wing'):
    """
    Create feature vector for prediction.
    
    Args:
        projected_minutes: Predicted minutes from minutes model
        opponent_pace: Opponent's pace (possessions per 48 min)
        is_home: 1 if home, 0 if away
        rest_days: Days since last game
        usg_avg: Player's average usage rate
        position: Player position (Guard, Wing, Big)
        
    Returns:
        pd.DataFrame: Feature vector ready for model.predict()
    """
    # Base features
    features = {
        'Minutes': projected_minutes,
        'Opponent_Pace': opponent_pace,
        'Is_Home': is_home,
        'Rest_Days': rest_days,
        'USG_Avg': usg_avg
    }
    
    # Position one-hot encoding
    for pos in ['Guard', 'Wing', 'Big']:
        features[f'Pos_{pos}'] = 1 if pos == position else 0
    
    return pd.DataFrame([features])


if __name__ == '__main__':
    print("=== Stats Model Training Pipeline ===\n")
    
    # Load features
    print("Loading features...")
    features_df = build_training_features()
    
    # Prepare data (representative games only)
    X, y = prepare_stats_data(features_df, min_minutes=10)
    print(f"\nDataset shape: {X.shape}")
    print(f"Features: {list(X.columns)}")
    
    # Train model
    model, metrics = train_stats_model(X, y)
    
    # Save model
    save_stats_model(model)
    
    # Example prediction
    print("\n--- Example Prediction ---")
    test_features = create_prediction_features(
        projected_minutes=32.0,
        opponent_pace=102.5,
        is_home=1,
        rest_days=1,
        usg_avg=0.28,
        position='Guard'
    )
    
    pred = predict_stats(test_features, model)
    print(f"Predicted stats for 32 minutes:")
    print(f"  PTS: {pred['PTS_Pred'].iloc[0]:.1f}")
    print(f"  REB: {pred['REB_Pred'].iloc[0]:.1f}")
    print(f"  AST: {pred['AST_Pred'].iloc[0]:.1f}")
    
    print("\n✓ Training complete!")
