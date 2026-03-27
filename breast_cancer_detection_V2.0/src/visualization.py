"""
Visualization Module

This module provides functions for creating visualizations of model
performance including comparison charts, confusion matrices, and ROC curves.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, roc_curve, auc
from typing import Dict, List
import warnings

warnings.filterwarnings('ignore')

# Set style
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 8)
plt.rcParams['font.size'] = 10


def plot_model_comparison(
    results_df: pd.DataFrame,
    save_path: str = None,
    figsize: tuple = (14, 8)
):
    """
    Create bar chart comparing all models across metrics.
    
    Args:
        results_df: DataFrame with model evaluation results
        save_path: Path to save the figure (optional)
        figsize: Figure size (width, height)
    """
    # Prepare data
    metrics = [col for col in results_df.columns if col != 'Model']
    n_metrics = len(metrics)
    n_models = len(results_df)
    
    # Create figure
    fig, axes = plt.subplots(1, n_metrics, figsize=figsize)
    if n_metrics == 1:
        axes = [axes]
    
    # Color palette
    colors = sns.color_palette("husl", n_models)
    
    for idx, metric in enumerate(metrics):
        ax = axes[idx]
        
        # Create bar plot
        bars = ax.bar(
            range(n_models),
            results_df[metric],
            color=colors,
            alpha=0.8,
            edgecolor='black',
            linewidth=1.5
        )
        
        # Customize plot
        ax.set_xlabel('Models', fontsize=12, fontweight='bold')
        ax.set_ylabel(metric, fontsize=12, fontweight='bold')
        ax.set_title(f'{metric} Comparison', fontsize=14, fontweight='bold')
        ax.set_xticks(range(n_models))
        ax.set_xticklabels(results_df.index, rotation=45, ha='right')
        ax.set_ylim(0.9, 1.0)
        ax.grid(axis='y', alpha=0.3)
        
        # Add value labels on bars
        for bar in bars:
            height = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width()/2., height,
                f'{height:.4f}',
                ha='center', va='bottom',
                fontsize=9, fontweight='bold'
            )
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Model comparison plot saved to: {save_path}")
    
    plt.show()


def plot_confusion_matrices(
    models: Dict[str, object],
    X_test: np.ndarray,
    y_test: np.ndarray,
    class_names: List[str] = None,
    save_path: str = None,
    figsize: tuple = (18, 12)
):
    """
    Plot confusion matrices for all models.
    
    Args:
        models: Dictionary of trained models
        X_test: Test features
        y_test: Test labels
        class_names: Names of classes
        save_path: Path to save the figure
        figsize: Figure size
    """
    n_models = len(models)
    
    # Determine grid size
    n_cols = 3
    n_rows = (n_models + n_cols - 1) // n_cols
    
    fig, axes = plt.subplots(n_rows, n_cols, figsize=figsize)
    axes = axes.flatten() if n_models > 1 else [axes]
    
    if class_names is None:
        class_names = ['Malignant', 'Benign']
    
    for idx, (name, model) in enumerate(models.items()):
        ax = axes[idx]
        
        # Get predictions
        y_pred = model.predict(X_test)
        
        # Calculate confusion matrix
        cm = confusion_matrix(y_test, y_pred)
        
        # Plot heatmap
        sns.heatmap(
            cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=class_names,
            yticklabels=class_names,
            ax=ax,
            cbar_kws={'label': 'Count'},
            annot_kws={'size': 14, 'weight': 'bold'}
        )
        
        ax.set_title(f'{name}', fontsize=14, fontweight='bold', pad=10)
        ax.set_ylabel('True Label', fontsize=12, fontweight='bold')
        ax.set_xlabel('Predicted Label', fontsize=12, fontweight='bold')
        
        # Calculate accuracy for this model
        accuracy = (cm[0, 0] + cm[1, 1]) / cm.sum()
        ax.text(
            0.5, -0.15, f'Accuracy: {accuracy:.4f}',
            ha='center', va='top',
            transform=ax.transAxes,
            fontsize=11, fontweight='bold',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5)
        )
    
    # Hide extra subplots
    for idx in range(n_models, len(axes)):
        axes[idx].axis('off')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Confusion matrices saved to: {save_path}")
    
    plt.show()


def plot_roc_curves(
    models: Dict[str, object],
    X_test: np.ndarray,
    y_test: np.ndarray,
    save_path: str = None,
    figsize: tuple = (12, 10)
):
    """
    Plot ROC curves for all models on the same plot.
    
    Args:
        models: Dictionary of trained models
        X_test: Test features
        y_test: Test labels
        save_path: Path to save the figure
        figsize: Figure size
    """
    plt.figure(figsize=figsize)
    
    # Color palette
    colors = sns.color_palette("husl", len(models))
    
    for idx, (name, model) in enumerate(models.items()):
        # Get predicted probabilities
        try:
            y_pred_proba = model.predict_proba(X_test)[:, 1]
        except:
            print(f"Warning: {name} doesn't support predict_proba, skipping...")
            continue
        
        # Calculate ROC curve
        fpr, tpr, _ = roc_curve(y_test, y_pred_proba)
        roc_auc = auc(fpr, tpr)
        
        # Plot
        plt.plot(
            fpr, tpr,
            color=colors[idx],
            lw=2.5,
            label=f'{name} (AUC = {roc_auc:.4f})',
            alpha=0.8
        )
    
    # Plot diagonal line
    plt.plot([0, 1], [0, 1], 'k--', lw=2, label='Random Classifier (AUC = 0.50)', alpha=0.5)
    
    # Customize plot
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate', fontsize=14, fontweight='bold')
    plt.ylabel('True Positive Rate', fontsize=14, fontweight='bold')
    plt.title('ROC Curves - Model Comparison', fontsize=16, fontweight='bold', pad=20)
    plt.legend(loc='lower right', fontsize=11, frameon=True, shadow=True)
    plt.grid(alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"ROC curves saved to: {save_path}")
    
    plt.show()


def plot_feature_importance(
    model,
    feature_names: List[str],
    model_name: str = "Model",
    top_n: int = 20,
    save_path: str = None,
    figsize: tuple = (12, 10)
):
    """
    Plot feature importance for tree-based models.
    
    Args:
        model: Trained model with feature_importances_ attribute
        feature_names: List of feature names
        model_name: Name of the model
        top_n: Number of top features to display
        save_path: Path to save the figure
        figsize: Figure size
    """
    # Check if model has feature importances
    if not hasattr(model, 'feature_importances_'):
        print(f"Warning: {model_name} doesn't have feature_importances_ attribute")
        return
    
    # Get feature importances
    importances = model.feature_importances_
    
    # Create DataFrame
    importance_df = pd.DataFrame({
        'Feature': feature_names,
        'Importance': importances
    })
    
    # Sort and get top N
    importance_df = importance_df.sort_values('Importance', ascending=False).head(top_n)
    
    # Create plot
    plt.figure(figsize=figsize)
    
    bars = plt.barh(
        range(len(importance_df)),
        importance_df['Importance'],
        color=sns.color_palette("viridis", len(importance_df)),
        edgecolor='black',
        linewidth=1.5
    )
    
    plt.yticks(range(len(importance_df)), importance_df['Feature'])
    plt.xlabel('Importance', fontsize=14, fontweight='bold')
    plt.ylabel('Features', fontsize=14, fontweight='bold')
    plt.title(f'Top {top_n} Feature Importances - {model_name}', 
              fontsize=16, fontweight='bold', pad=20)
    plt.gca().invert_yaxis()
    plt.grid(axis='x', alpha=0.3)
    
    # Add value labels
    for i, bar in enumerate(bars):
        width = bar.get_width()
        plt.text(
            width, bar.get_y() + bar.get_height()/2,
            f'{width:.4f}',
            ha='left', va='center',
            fontsize=9, fontweight='bold'
        )
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Feature importance plot saved to: {save_path}")
    
    plt.show()


def create_results_summary_plot(
    results_df: pd.DataFrame,
    save_path: str = None,
    figsize: tuple = (14, 10)
):
    """
    Create a comprehensive summary plot with all metrics.
    
    Args:
        results_df: DataFrame with model evaluation results
        save_path: Path to save the figure
        figsize: Figure size
    """
    fig, axes = plt.subplots(2, 2, figsize=figsize)
    
    metrics = ['Accuracy', 'Precision', 'Recall', 'F1-Score']
    colors = sns.color_palette("Set2", len(results_df))
    
    for idx, (ax, metric) in enumerate(zip(axes.flatten(), metrics)):
        if metric not in results_df.columns:
            continue
        
        # Create bar plot
        bars = ax.barh(
            range(len(results_df)),
            results_df[metric],
            color=colors,
            edgecolor='black',
            linewidth=1.5,
            alpha=0.8
        )
        
        ax.set_yticks(range(len(results_df)))
        ax.set_yticklabels(results_df.index)
        ax.set_xlabel('Score', fontsize=12, fontweight='bold')
        ax.set_title(metric, fontsize=14, fontweight='bold', pad=10)
        ax.set_xlim(0.9, 1.0)
        ax.grid(axis='x', alpha=0.3)
        
        # Add value labels
        for bar in bars:
            width = bar.get_width()
            ax.text(
                width, bar.get_y() + bar.get_height()/2,
                f'{width:.4f}',
                ha='left', va='center',
                fontsize=9, fontweight='bold'
            )
    
    plt.suptitle('Model Performance Summary', 
                 fontsize=18, fontweight='bold', y=1.00)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Results summary plot saved to: {save_path}")
    
    plt.show()


if __name__ == "__main__":
    # Test visualization module
    from data_loader import load_and_preprocess_data, get_feature_names
    from models import get_base_models, train_all_models
    from evaluation import evaluate_models
    
    print("="*60)
    print("Testing Visualization Module")
    print("="*60)
    
    # Load data
    X_train, X_test, y_train, y_test = load_and_preprocess_data()
    feature_names = get_feature_names()
    
    # Train models
    models = get_base_models()
    trained_models = train_all_models(models, X_train, y_train)
    
    # Evaluate
    results = evaluate_models(trained_models, X_test, y_test)
    
    # Create visualizations
    print("\nCreating visualizations...")
    plot_model_comparison(results)
    plot_confusion_matrices(trained_models, X_test, y_test)
    plot_roc_curves(trained_models, X_test, y_test)
    
    # Feature importance for Random Forest
    rf_model = trained_models['Random Forest']
    plot_feature_importance(rf_model, feature_names, 'Random Forest', top_n=15)
    
    print("\nVisualization module test complete!")
