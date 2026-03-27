"""
Breast Cancer Detection - Main Execution Script

This script runs the complete pipeline:
1. Load and preprocess data
2. Train base models
3. Build stack ensemble
4. Evaluate all models
5. Generate visualizations
6. Save results
"""

import os
import sys
import joblib
import numpy as np
import pandas as pd
from datetime import datetime

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from src.data_loader import load_and_preprocess_data, get_feature_names, get_class_names
from src.models import get_base_models, train_all_models
from src.ensemble import StackEnsemble
from src.evaluation import evaluate_models, compare_models, save_results
from src.visualization import (
    plot_model_comparison,
    plot_confusion_matrices,
    plot_roc_curves,
    plot_feature_importance,
    create_results_summary_plot
)

# Configuration
CONFIG = {
    'test_size': 0.2,
    'random_state': 42,
    'n_folds': 5,
    'scale_features': True,
    'save_models': True,
    'results_dir': 'results',
    'models_dir': 'models'
}


def ensure_directories():
    """Create necessary directories if they don't exist."""
    os.makedirs(CONFIG['results_dir'], exist_ok=True)
    os.makedirs(CONFIG['models_dir'], exist_ok=True)


def save_model(model, name: str):
    """Save a trained model to disk."""
    if CONFIG['save_models']:
        filepath = os.path.join(CONFIG['models_dir'], f"{name.lower().replace(' ', '_')}.pkl")
        joblib.dump(model, filepath)
        print(f"Model saved: {filepath}")


def print_header(text: str):
    """Print formatted header."""
    print("\n" + "="*70)
    print(text.center(70))
    print("="*70)


def main():
    """Main execution function."""
    
    # Print welcome message
    print_header("BREAST CANCER DETECTION USING STACK ENSEMBLING")
    print(f"\nExecution started at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    # Ensure directories exist
    ensure_directories()
    
    # Step 1: Load and preprocess data
    print_header("STEP 1: DATA LOADING AND PREPROCESSING")
    
    X_train, X_test, y_train, y_test = load_and_preprocess_data(
        test_size=CONFIG['test_size'],
        random_state=CONFIG['random_state'],
        scale_features=CONFIG['scale_features']
    )
    
    feature_names = get_feature_names()
    class_names = get_class_names()
    
    print(f"\n✓ Data loaded and preprocessed successfully")
    print(f"  Training samples: {X_train.shape[0]}")
    print(f"  Test samples: {X_test.shape[0]}")
    print(f"  Number of features: {X_train.shape[1]}")
    
    # Step 2: Train base models
    print_header("STEP 2: TRAINING BASE MODELS")
    
    base_models = get_base_models(random_state=CONFIG['random_state'])
    trained_base_models = train_all_models(base_models, X_train, y_train)
    
    print(f"\n✓ All base models trained successfully")
    
    # Save base models
    if CONFIG['save_models']:
        print("\nSaving base models...")
        for name, model in trained_base_models.items():
            save_model(model, name)
    
    # Step 3: Build stack ensemble
    print_header("STEP 3: BUILDING STACK ENSEMBLE")
    
    ensemble = StackEnsemble(
        base_models=base_models,
        n_folds=CONFIG['n_folds'],
        random_state=CONFIG['random_state']
    )
    
    ensemble.fit(X_train, y_train)
    
    print(f"\n✓ Stack ensemble built successfully")
    
    # Save ensemble
    if CONFIG['save_models']:
        save_model(ensemble, "stack_ensemble")
    
    # Step 4: Evaluate all models
    print_header("STEP 4: MODEL EVALUATION")
    
    # Evaluate base models
    base_results = evaluate_models(trained_base_models, X_test, y_test)
    
    # Evaluate ensemble
    print("\nEvaluating Stack Ensemble...")
    ensemble_pred = ensemble.predict(X_test)
    ensemble_proba = ensemble.predict_proba(X_test)
    
    from src.evaluation import evaluate_single_model
    ensemble_metrics = evaluate_single_model(
        y_test, ensemble_pred, ensemble_proba, "Stack Ensemble"
    )
    
    # Combine results
    all_models = {**trained_base_models, 'Stack Ensemble': ensemble}
    
    # Create combined results DataFrame
    ensemble_row = pd.DataFrame([ensemble_metrics]).set_index('Model')
    results_df = pd.concat([base_results, ensemble_row])
    
    print("\n" + "="*70)
    print("RESULTS SUMMARY")
    print("="*70)
    print(results_df.to_string())
    
    # Compare models
    compare_models(results_df, 'Accuracy')
    compare_models(results_df, 'F1-Score')
    
    # Save results
    save_results(results_df, os.path.join(CONFIG['results_dir'], 'model_comparison.csv'))
    
    # Step 5: Generate visualizations
    print_header("STEP 5: GENERATING VISUALIZATIONS")
    
    print("\nCreating visualizations...")
    
    # Model comparison
    print("  1. Model comparison bar chart...")
    plot_model_comparison(
        results_df,
        save_path=os.path.join(CONFIG['results_dir'], 'model_comparison.png')
    )
    
    # Confusion matrices
    print("  2. Confusion matrices...")
    plot_confusion_matrices(
        all_models,
        X_test,
        y_test,
        class_names=class_names,
        save_path=os.path.join(CONFIG['results_dir'], 'confusion_matrices.png')
    )
    
    # ROC curves
    print("  3. ROC curves...")
    plot_roc_curves(
        all_models,
        X_test,
        y_test,
        save_path=os.path.join(CONFIG['results_dir'], 'roc_curves.png')
    )
    
    # Feature importance
    print("  4. Feature importance (Random Forest)...")
    plot_feature_importance(
        trained_base_models['Random Forest'],
        feature_names,
        model_name='Random Forest',
        top_n=20,
        save_path=os.path.join(CONFIG['results_dir'], 'feature_importance_rf.png')
    )
    
    print("  5. Feature importance (XGBoost)...")
    plot_feature_importance(
        trained_base_models['XGBoost'],
        feature_names,
        model_name='XGBoost',
        top_n=20,
        save_path=os.path.join(CONFIG['results_dir'], 'feature_importance_xgb.png')
    )
    
    # Results summary
    print("  6. Results summary plot...")
    create_results_summary_plot(
        results_df,
        save_path=os.path.join(CONFIG['results_dir'], 'results_summary.png')
    )
    
    print(f"\n✓ All visualizations saved to '{CONFIG['results_dir']}/' directory")
    
    # Final summary
    print_header("EXECUTION COMPLETE")
    
    best_model_name = results_df['Accuracy'].idxmax()
    best_accuracy = results_df['Accuracy'].max()
    
    print(f"\n🏆 Best Performing Model: {best_model_name}")
    print(f"   Accuracy: {best_accuracy:.4f}")
    print(f"\n📊 Results saved to: {CONFIG['results_dir']}/")
    print(f"💾 Models saved to: {CONFIG['models_dir']}/")
    print(f"\n✓ Pipeline executed successfully!")
    print(f"\nExecution completed at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("="*70)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\nExecution interrupted by user.")
        sys.exit(1)
    except Exception as e:
        print(f"\n\nError occurred: {str(e)}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
