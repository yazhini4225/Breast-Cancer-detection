"""
Model Evaluation Module

This module provides comprehensive evaluation metrics for all models
including accuracy, precision, recall, F1-score, and confusion matrix.
"""

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_auc_score, roc_curve
)
from typing import Dict, Tuple
import warnings

warnings.filterwarnings('ignore')


def evaluate_single_model(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_pred_proba: np.ndarray = None,
    model_name: str = "Model"
) -> Dict[str, float]:
    """
    Evaluate a single model's performance.
    
    Args:
        y_true: True labels
        y_pred: Predicted labels
        y_pred_proba: Predicted probabilities (optional)
        model_name: Name of the model
        
    Returns:
        Dict[str, float]: Dictionary of metric scores
    """
    metrics = {
        'Model': model_name,
        'Accuracy': accuracy_score(y_true, y_pred),
        'Precision': precision_score(y_true, y_pred, average='weighted'),
        'Recall': recall_score(y_true, y_pred, average='weighted'),
        'F1-Score': f1_score(y_true, y_pred, average='weighted')
    }
    
    # Add ROC-AUC if probabilities are provided
    if y_pred_proba is not None:
        # For binary classification
        if len(np.unique(y_true)) == 2:
            metrics['ROC-AUC'] = roc_auc_score(y_true, y_pred_proba[:, 1])
        else:
            metrics['ROC-AUC'] = roc_auc_score(
                y_true, y_pred_proba, multi_class='ovr', average='weighted'
            )
    
    return metrics


def evaluate_models(
    models: Dict[str, object],
    X_test: np.ndarray,
    y_test: np.ndarray
) -> pd.DataFrame:
    """
    Evaluate multiple models and return comparison DataFrame.
    
    Args:
        models: Dictionary of trained models {name: model}
        X_test: Test features
        y_test: Test labels
        
    Returns:
        pd.DataFrame: DataFrame with metrics for all models
    """
    print("\n" + "="*60)
    print("Evaluating Models")
    print("="*60)
    
    results = []
    
    for name, model in models.items():
        print(f"\nEvaluating {name}...")
        
        # Make predictions
        y_pred = model.predict(X_test)
        
        # Get probabilities if available
        try:
            y_pred_proba = model.predict_proba(X_test)
        except:
            y_pred_proba = None
        
        # Calculate metrics
        metrics = evaluate_single_model(y_test, y_pred, y_pred_proba, name)
        results.append(metrics)
        
        # Print metrics
        print(f"  Accuracy:  {metrics['Accuracy']:.4f}")
        print(f"  Precision: {metrics['Precision']:.4f}")
        print(f"  Recall:    {metrics['Recall']:.4f}")
        print(f"  F1-Score:  {metrics['F1-Score']:.4f}")
        if 'ROC-AUC' in metrics:
            print(f"  ROC-AUC:   {metrics['ROC-AUC']:.4f}")
    
    # Create DataFrame
    results_df = pd.DataFrame(results)
    results_df = results_df.set_index('Model')
    
    print("\n" + "="*60)
    print("Evaluation Complete!")
    print("="*60)
    
    return results_df


def get_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    """
    Generate confusion matrix.
    
    Args:
        y_true: True labels
        y_pred: Predicted labels
        
    Returns:
        np.ndarray: Confusion matrix
    """
    return confusion_matrix(y_true, y_pred)


def get_classification_report(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    target_names: list = None
) -> str:
    """
    Generate detailed classification report.
    
    Args:
        y_true: True labels
        y_pred: Predicted labels
        target_names: Names of target classes
        
    Returns:
        str: Classification report
    """
    return classification_report(y_true, y_pred, target_names=target_names)


def get_roc_curve_data(
    y_true: np.ndarray,
    y_pred_proba: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Calculate ROC curve data.
    
    Args:
        y_true: True labels
        y_pred_proba: Predicted probabilities (positive class)
        
    Returns:
        Tuple: (fpr, tpr, thresholds)
    """
    fpr, tpr, thresholds = roc_curve(y_true, y_pred_proba)
    return fpr, tpr, thresholds


def print_detailed_evaluation(
    model_name: str,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    target_names: list = None
):
    """
    Print detailed evaluation for a model.
    
    Args:
        model_name: Name of the model
        y_true: True labels
        y_pred: Predicted labels
        target_names: Names of target classes
    """
    print("\n" + "="*60)
    print(f"Detailed Evaluation: {model_name}")
    print("="*60)
    
    # Confusion Matrix
    cm = get_confusion_matrix(y_true, y_pred)
    print("\nConfusion Matrix:")
    print(cm)
    
    # Classification Report
    print("\nClassification Report:")
    print(get_classification_report(y_true, y_pred, target_names))
    
    print("="*60)


def compare_models(results_df: pd.DataFrame, metric: str = 'Accuracy'):
    """
    Compare models based on a specific metric.
    
    Args:
        results_df: DataFrame with model metrics
        metric: Metric to compare ('Accuracy', 'Precision', 'Recall', 'F1-Score')
    """
    print("\n" + "="*60)
    print(f"Model Comparison - {metric}")
    print("="*60)
    
    sorted_df = results_df.sort_values(by=metric, ascending=False)
    
    print("\nRankings:")
    for i, (model, score) in enumerate(sorted_df[metric].items(), 1):
        print(f"{i}. {model}: {score:.4f}")
    
    best_model = sorted_df.index[0]
    best_score = sorted_df[metric].iloc[0]
    
    print(f"\n🏆 Best Model: {best_model} ({metric}: {best_score:.4f})")
    print("="*60)


def save_results(
    results_df: pd.DataFrame,
    filepath: str = "results/model_comparison.csv"
):
    """
    Save evaluation results to CSV file.
    
    Args:
        results_df: DataFrame with model metrics
        filepath: Path to save the results
    """
    results_df.to_csv(filepath)
    print(f"\nResults saved to: {filepath}")


if __name__ == "__main__":
    # Test the evaluation module
    from data_loader import load_and_preprocess_data
    from models import get_base_models, train_all_models
    
    print("="*60)
    print("Testing Evaluation Module")
    print("="*60)
    
    # Load data
    X_train, X_test, y_train, y_test = load_and_preprocess_data()
    
    # Get and train models
    models = get_base_models()
    trained_models = train_all_models(models, X_train, y_train)
    
    # Evaluate models
    results = evaluate_models(trained_models, X_test, y_test)
    
    print("\n" + "="*60)
    print("Results Summary")
    print("="*60)
    print(results)
    
    # Compare models
    compare_models(results, 'Accuracy')
    compare_models(results, 'F1-Score')
    
    print("\nEvaluation module test complete!")
