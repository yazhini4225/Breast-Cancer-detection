"""
Unit Tests for Breast Cancer Detection Project

This module contains tests for the main components of the project.
"""

import pytest
import numpy as np
import sys
import os

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from src.data_loader import load_and_preprocess_data, load_breast_cancer_data
from src.models import get_base_models, get_logistic_regression
from src.ensemble import StackEnsemble
from src.evaluation import evaluate_single_model


class TestDataLoader:
    """Tests for data loading and preprocessing."""
    
    def test_load_breast_cancer_data(self):
        """Test data loading."""
        X, y = load_breast_cancer_data()
        
        assert X is not None
        assert y is not None
        assert X.shape[0] == y.shape[0]
        assert X.shape[0] == 569  # Known dataset size
        assert X.shape[1] == 30   # Known number of features
    
    def test_preprocess_data(self):
        """Test data preprocessing and splitting."""
        X_train, X_test, y_train, y_test = load_and_preprocess_data(
            test_size=0.2,
            random_state=42
        )
        
        # Check shapes
        assert X_train.shape[0] > 0
        assert X_test.shape[0] > 0
        assert y_train.shape[0] == X_train.shape[0]
        assert y_test.shape[0] == X_test.shape[0]
        
        # Check split ratio (approximately)
        total = X_train.shape[0] + X_test.shape[0]
        test_ratio = X_test.shape[0] / total
        assert 0.15 < test_ratio < 0.25  # Allow some variance
    
    def test_feature_scaling(self):
        """Test feature scaling."""
        X_train, X_test, _, _ = load_and_preprocess_data(
            test_size=0.2,
            random_state=42,
            scale_features=True
        )
        
        # Check that features are approximately standardized
        mean = np.mean(X_train, axis=0)
        std = np.std(X_train, axis=0)
        
        assert np.allclose(mean, 0, atol=1e-7)
        assert np.allclose(std, 1, atol=0.1)


class TestModels:
    """Tests for model definitions."""
    
    def test_get_base_models(self):
        """Test getting all base models."""
        models = get_base_models(random_state=42)
        
        assert len(models) == 5
        assert 'Logistic Regression' in models
        assert 'Random Forest' in models
        assert 'Gradient Boosting' in models
        assert 'XGBoost' in models
        assert 'CatBoost' in models
    
    def test_logistic_regression_training(self):
        """Test training a logistic regression model."""
        X_train, X_test, y_train, y_test = load_and_preprocess_data(
            test_size=0.2,
            random_state=42
        )
        
        model = get_logistic_regression(random_state=42)
        model.fit(X_train, y_train)
        
        # Test prediction
        y_pred = model.predict(X_test)
        assert y_pred.shape[0] == y_test.shape[0]
        assert set(y_pred).issubset({0, 1})
        
        # Test probability prediction
        y_proba = model.predict_proba(X_test)
        assert y_proba.shape == (y_test.shape[0], 2)
        assert np.allclose(y_proba.sum(axis=1), 1.0)


class TestEnsemble:
    """Tests for stack ensemble."""
    
    @pytest.fixture
    def sample_data(self):
        """Fixture to provide sample data."""
        return load_and_preprocess_data(test_size=0.2, random_state=42)
    
    def test_ensemble_initialization(self):
        """Test ensemble initialization."""
        models = get_base_models(random_state=42)
        ensemble = StackEnsemble(
            base_models=models,
            n_folds=3,
            random_state=42
        )
        
        assert ensemble.base_models is not None
        assert ensemble.n_folds == 3
        assert ensemble.random_state == 42
    
    def test_ensemble_training(self, sample_data):
        """Test ensemble training."""
        X_train, X_test, y_train, y_test = sample_data
        
        # Use only 2 models for faster testing
        models = {
            'Logistic Regression': get_logistic_regression(random_state=42),
            'Random Forest': get_base_models(random_state=42)['Random Forest']
        }
        
        ensemble = StackEnsemble(
            base_models=models,
            n_folds=2,  # Use fewer folds for speed
            random_state=42
        )
        
        ensemble.fit(X_train, y_train)
        
        assert ensemble.trained_meta_learner is not None
        assert len(ensemble.trained_base_models) == 2
    
    def test_ensemble_prediction(self, sample_data):
        """Test ensemble predictions."""
        X_train, X_test, y_train, y_test = sample_data
        
        # Use only 2 models for faster testing
        models = {
            'Logistic Regression': get_logistic_regression(random_state=42),
            'Random Forest': get_base_models(random_state=42)['Random Forest']
        }
        
        ensemble = StackEnsemble(
            base_models=models,
            n_folds=2,
            random_state=42
        )
        
        ensemble.fit(X_train, y_train)
        
        # Test predictions
        y_pred = ensemble.predict(X_test)
        assert y_pred.shape[0] == y_test.shape[0]
        assert set(y_pred).issubset({0, 1})
        
        # Test probability predictions
        y_proba = ensemble.predict_proba(X_test)
        assert y_proba.shape == (y_test.shape[0], 2)
        assert np.allclose(y_proba.sum(axis=1), 1.0)


class TestEvaluation:
    """Tests for evaluation functions."""
    
    def test_evaluate_single_model(self):
        """Test single model evaluation."""
        # Create dummy predictions
        y_true = np.array([0, 1, 0, 1, 1, 0, 1, 0])
        y_pred = np.array([0, 1, 0, 1, 0, 1, 1, 0])
        y_proba = np.array([
            [0.9, 0.1], [0.2, 0.8], [0.8, 0.2], [0.3, 0.7],
            [0.6, 0.4], [0.4, 0.6], [0.1, 0.9], [0.7, 0.3]
        ])
        
        metrics = evaluate_single_model(
            y_true, y_pred, y_proba, "Test Model"
        )
        
        assert 'Model' in metrics
        assert 'Accuracy' in metrics
        assert 'Precision' in metrics
        assert 'Recall' in metrics
        assert 'F1-Score' in metrics
        assert 'ROC-AUC' in metrics
        
        # Check metric ranges
        assert 0 <= metrics['Accuracy'] <= 1
        assert 0 <= metrics['Precision'] <= 1
        assert 0 <= metrics['Recall'] <= 1
        assert 0 <= metrics['F1-Score'] <= 1
        assert 0 <= metrics['ROC-AUC'] <= 1


def test_complete_pipeline():
    """Integration test for the complete pipeline."""
    # Load data
    X_train, X_test, y_train, y_test = load_and_preprocess_data(
        test_size=0.2,
        random_state=42
    )
    
    # Get one model for quick test
    model = get_logistic_regression(random_state=42)
    
    # Train
    model.fit(X_train, y_train)
    
    # Predict
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)
    
    # Evaluate
    metrics = evaluate_single_model(y_true=y_test, y_pred=y_pred, 
                                   y_pred_proba=y_proba, model_name="Test")
    
    # Check that we get reasonable accuracy (should be > 0.9 for this dataset)
    assert metrics['Accuracy'] > 0.90
    
    print("\n✓ Complete pipeline test passed!")
    print(f"  Accuracy: {metrics['Accuracy']:.4f}")


if __name__ == "__main__":
    # Run tests with pytest
    pytest.main([__file__, "-v", "--tb=short"])
