"""
Stack Ensemble Module

This module implements the stacking ensemble approach that combines
predictions from multiple base models using a meta-learner.
"""

import numpy as np
from sklearn.model_selection import StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.base import clone
from typing import Dict, List, Tuple
import warnings

warnings.filterwarnings('ignore')


class StackEnsemble:
    """
    Stack Ensemble Classifier using meta-learning approach.
    
    The ensemble uses out-of-fold predictions from base models to train
    a meta-learner, which learns to optimally combine the base model predictions.
    """
    
    def __init__(
        self,
        base_models: Dict[str, object] = None,
        meta_learner = None,
        n_folds: int = 5,
        random_state: int = 42,
        use_probas: bool = True
    ):
        """
        Initialize the Stack Ensemble.
        
        Args:
            base_models: Dictionary of base models {name: model}
            meta_learner: Meta-learner model (default: LogisticRegression)
            n_folds: Number of folds for cross-validation
            random_state: Random seed for reproducibility
            use_probas: Use predicted probabilities instead of class labels
        """
        self.base_models = base_models or {}
        self.meta_learner = meta_learner or LogisticRegression(max_iter=1000)
        self.n_folds = n_folds
        self.random_state = random_state
        self.use_probas = use_probas
        
        # Storage for trained models
        self.trained_base_models = {}
        self.trained_meta_learner = None
        
    def _get_oof_predictions(
        self,
        model,
        X,
        y
    ) -> np.ndarray:
        """
        Generate out-of-fold predictions for a single model.
        
        Args:
            model: Base model to use
            X: Training features
            y: Training labels
            
        Returns:
            np.ndarray: Out-of-fold predictions
        """
        n_samples = X.shape[0]
        n_classes = len(np.unique(y))
        
        if self.use_probas:
            oof_predictions = np.zeros((n_samples, n_classes))
        else:
            oof_predictions = np.zeros(n_samples)
        
        # Stratified K-Fold cross-validation
        skf = StratifiedKFold(
            n_splits=self.n_folds,
            shuffle=True,
            random_state=self.random_state
        )
        
        for fold, (train_idx, val_idx) in enumerate(skf.split(X, y)):
            # Split data
            X_train_fold, X_val_fold = X[train_idx], X[val_idx]
            y_train_fold = y.iloc[train_idx] if hasattr(y, 'iloc') else y[train_idx]
            
            # Clone and train model
            model_clone = clone(model)
            model_clone.fit(X_train_fold, y_train_fold)
            
            # Predict on validation fold
            if self.use_probas:
                oof_predictions[val_idx] = model_clone.predict_proba(X_val_fold)
            else:
                oof_predictions[val_idx] = model_clone.predict(X_val_fold)
        
        return oof_predictions
    
    def fit(self, X, y):
        """
        Fit the stack ensemble.
        
        This method:
        1. Trains each base model using k-fold CV to get out-of-fold predictions
        2. Uses these predictions as features to train the meta-learner
        3. Retrains base models on full training set for final predictions
        
        Args:
            X: Training features
            y: Training labels
            
        Returns:
            self
        """
        print("\n" + "="*60)
        print("Training Stack Ensemble")
        print("="*60)
        
        if len(self.base_models) == 0:
            raise ValueError("No base models provided!")
        
        # Generate out-of-fold predictions for meta-learner training
        print(f"\nGenerating out-of-fold predictions ({self.n_folds}-fold CV)...")
        meta_features = []
        
        for name, model in self.base_models.items():
            print(f"  Processing {name}...")
            oof_preds = self._get_oof_predictions(model, X, y)
            
            # Store predictions as meta-features
            if self.use_probas and len(oof_preds.shape) > 1:
                meta_features.append(oof_preds)
            else:
                meta_features.append(oof_preds.reshape(-1, 1))
        
        # Concatenate all meta-features
        X_meta = np.hstack(meta_features)
        print(f"\nMeta-features shape: {X_meta.shape}")
        
        # Train meta-learner
        print("\nTraining meta-learner...")
        self.trained_meta_learner = clone(self.meta_learner)
        self.trained_meta_learner.fit(X_meta, y)
        print("Meta-learner training complete!")
        
        # Train base models on full training set
        print("\nTraining base models on full dataset...")
        for name, model in self.base_models.items():
            print(f"  Training {name}...")
            trained_model = clone(model)
            trained_model.fit(X, y)
            self.trained_base_models[name] = trained_model
        
        print("\n" + "="*60)
        print("Stack Ensemble training complete!")
        print("="*60)
        
        return self
    
    def _get_base_predictions(self, X) -> np.ndarray:
        """
        Get predictions from all base models.
        
        Args:
            X: Features to predict
            
        Returns:
            np.ndarray: Concatenated predictions from all base models
        """
        predictions = []
        
        for name, model in self.trained_base_models.items():
            if self.use_probas:
                pred = model.predict_proba(X)
            else:
                pred = model.predict(X).reshape(-1, 1)
            predictions.append(pred)
        
        return np.hstack(predictions)
    
    def predict(self, X) -> np.ndarray:
        """
        Make predictions using the ensemble.
        
        Args:
            X: Features to predict
            
        Returns:
            np.ndarray: Predicted class labels
        """
        if self.trained_meta_learner is None:
            raise ValueError("Ensemble not trained! Call fit() first.")
        
        # Get base model predictions
        base_predictions = self._get_base_predictions(X)
        
        # Use meta-learner to combine predictions
        final_predictions = self.trained_meta_learner.predict(base_predictions)
        
        return final_predictions
    
    def predict_proba(self, X) -> np.ndarray:
        """
        Predict class probabilities using the ensemble.
        
        Args:
            X: Features to predict
            
        Returns:
            np.ndarray: Predicted probabilities for each class
        """
        if self.trained_meta_learner is None:
            raise ValueError("Ensemble not trained! Call fit() first.")
        
        # Get base model predictions
        base_predictions = self._get_base_predictions(X)
        
        # Use meta-learner to get probability predictions
        final_probas = self.trained_meta_learner.predict_proba(base_predictions)
        
        return final_probas
    
    def get_base_model_predictions(self, X) -> Dict[str, np.ndarray]:
        """
        Get individual predictions from each base model.
        
        Args:
            X: Features to predict
            
        Returns:
            Dict[str, np.ndarray]: Dictionary of model predictions
        """
        predictions = {}
        
        for name, model in self.trained_base_models.items():
            predictions[name] = model.predict(X)
        
        return predictions


def create_ensemble_from_models(
    models: Dict[str, object],
    n_folds: int = 5,
    random_state: int = 42
) -> StackEnsemble:
    """
    Convenience function to create a stack ensemble from base models.
    
    Args:
        models: Dictionary of base models
        n_folds: Number of CV folds
        random_state: Random seed
        
    Returns:
        StackEnsemble: Configured ensemble
    """
    return StackEnsemble(
        base_models=models,
        n_folds=n_folds,
        random_state=random_state,
        use_probas=True
    )


if __name__ == "__main__":
    # Test the ensemble
    from data_loader import load_and_preprocess_data
    from models import get_base_models
    from sklearn.metrics import accuracy_score
    
    print("="*60)
    print("Testing Stack Ensemble")
    print("="*60)
    
    # Load data
    X_train, X_test, y_train, y_test = load_and_preprocess_data()
    
    # Get base models
    base_models = get_base_models()
    
    # Create and train ensemble
    ensemble = create_ensemble_from_models(base_models, n_folds=3)
    ensemble.fit(X_train, y_train)
    
    # Make predictions
    y_pred = ensemble.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    
    print(f"\nEnsemble Test Accuracy: {accuracy:.4f}")
    print("\nStack Ensemble test complete!")
