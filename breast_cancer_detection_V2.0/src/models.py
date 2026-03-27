"""
Machine Learning Models Module

This module contains definitions for all base models used in the ensemble:
- Logistic Regression
- Random Forest
- Gradient Boosting
- XGBoost
- CatBoost
"""

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from xgboost import XGBClassifier
from catboost import CatBoostClassifier
from typing import Dict
import warnings

warnings.filterwarnings('ignore', category=UserWarning)


def get_logistic_regression(random_state: int = 42) -> LogisticRegression:
    """
    Create a Logistic Regression classifier.
    
    Args:
        random_state: Random seed for reproducibility
        
    Returns:
        LogisticRegression: Configured classifier
    """
    return LogisticRegression(
        max_iter=1000,
        random_state=random_state,
        solver='lbfgs',
        C=1.0
    )


def get_random_forest(random_state: int = 42) -> RandomForestClassifier:
    """
    Create a Random Forest classifier.
    
    Args:
        random_state: Random seed for reproducibility
        
    Returns:
        RandomForestClassifier: Configured classifier
    """
    return RandomForestClassifier(
        n_estimators=100,
        max_depth=10,
        min_samples_split=5,
        min_samples_leaf=2,
        random_state=random_state,
        n_jobs=-1
    )


def get_gradient_boosting(random_state: int = 42) -> GradientBoostingClassifier:
    """
    Create a Gradient Boosting classifier.
    
    Args:
        random_state: Random seed for reproducibility
        
    Returns:
        GradientBoostingClassifier: Configured classifier
    """
    return GradientBoostingClassifier(
        n_estimators=100,
        learning_rate=0.1,
        max_depth=5,
        min_samples_split=5,
        min_samples_leaf=2,
        random_state=random_state
    )


def get_xgboost(random_state: int = 42) -> XGBClassifier:
    """
    Create an XGBoost classifier.
    
    Args:
        random_state: Random seed for reproducibility
        
    Returns:
        XGBClassifier: Configured classifier
    """
    return XGBClassifier(
        n_estimators=100,
        learning_rate=0.1,
        max_depth=5,
        min_child_weight=1,
        gamma=0,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=random_state,
        eval_metric='logloss',
        use_label_encoder=False,
        n_jobs=-1
    )


def get_catboost(random_state: int = 42) -> CatBoostClassifier:
    """
    Create a CatBoost classifier.
    
    Args:
        random_state: Random seed for reproducibility
        
    Returns:
        CatBoostClassifier: Configured classifier
    """
    return CatBoostClassifier(
        iterations=100,
        learning_rate=0.1,
        depth=6,
        l2_leaf_reg=3,
        random_state=random_state,
        verbose=False,
        thread_count=-1
    )


def get_base_models(random_state: int = 42) -> Dict[str, object]:
    """
    Get all base models in a dictionary.
    
    Args:
        random_state: Random seed for reproducibility
        
    Returns:
        Dict[str, object]: Dictionary of model name -> model instance
    """
    models = {
        'Logistic Regression': get_logistic_regression(random_state),
        'Random Forest': get_random_forest(random_state),
        'Gradient Boosting': get_gradient_boosting(random_state),
        'XGBoost': get_xgboost(random_state),
        'CatBoost': get_catboost(random_state)
    }
    
    return models


def train_model(model, X_train, y_train, model_name: str = "Model"):
    """
    Train a single model.
    
    Args:
        model: The model to train
        X_train: Training features
        y_train: Training labels
        model_name: Name of the model for display
        
    Returns:
        Trained model
    """
    print(f"\nTraining {model_name}...")
    model.fit(X_train, y_train)
    print(f"{model_name} training complete!")
    return model


def train_all_models(models: Dict[str, object], X_train, y_train) -> Dict[str, object]:
    """
    Train all models in the dictionary.
    
    Args:
        models: Dictionary of model name -> model instance
        X_train: Training features
        y_train: Training labels
        
    Returns:
        Dict[str, object]: Dictionary of trained models
    """
    print("\n" + "="*60)
    print("Training Base Models")
    print("="*60)
    
    trained_models = {}
    for name, model in models.items():
        trained_models[name] = train_model(model, X_train, y_train, name)
    
    print("\n" + "="*60)
    print("All base models trained successfully!")
    print("="*60)
    
    return trained_models


if __name__ == "__main__":
    # Test the module
    from data_loader import load_and_preprocess_data
    
    print("="*60)
    print("Testing Models Module")
    print("="*60)
    
    # Load data
    X_train, X_test, y_train, y_test = load_and_preprocess_data()
    
    # Get models
    models = get_base_models()
    print(f"\nAvailable models: {list(models.keys())}")
    
    # Train one model as test
    print("\nTraining sample model (Logistic Regression)...")
    lr = get_logistic_regression()
    lr.fit(X_train, y_train)
    
    # Make predictions
    y_pred = lr.predict(X_test)
    from sklearn.metrics import accuracy_score
    accuracy = accuracy_score(y_test, y_pred)
    
    print(f"\nSample model accuracy: {accuracy:.4f}")
    print("\nModels module test complete!")
