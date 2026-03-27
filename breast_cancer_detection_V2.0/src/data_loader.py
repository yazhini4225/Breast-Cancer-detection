"""
Data Loading and Preprocessing Module

This module handles loading the Wisconsin Breast Cancer Dataset,
preprocessing, and preparing data for model training.
"""

import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from typing import Tuple, Optional


def load_breast_cancer_data() -> Tuple[pd.DataFrame, pd.Series]:
    """
    Load the Wisconsin Breast Cancer Dataset from sklearn.
    
    Returns:
        Tuple[pd.DataFrame, pd.Series]: Features DataFrame and target Series
    """
    print("Loading Wisconsin Breast Cancer Dataset...")
    
    # Load dataset
    data = load_breast_cancer()
    
    # Create DataFrame
    X = pd.DataFrame(data.data, columns=data.feature_names)
    y = pd.Series(data.target, name='target')
    
    print(f"Dataset loaded successfully!")
    print(f"Shape: {X.shape}")
    print(f"Classes: {np.unique(y)} (0=Malignant, 1=Benign)")
    print(f"Class distribution: {y.value_counts().to_dict()}")
    
    return X, y


def preprocess_data(
    X: pd.DataFrame,
    y: pd.Series,
    test_size: float = 0.2,
    random_state: int = 42,
    scale_features: bool = True
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, Optional[StandardScaler]]:
    """
    Preprocess data: split into train/test and optionally scale features.
    
    Args:
        X: Feature matrix
        y: Target vector
        test_size: Proportion of data for testing
        random_state: Random seed for reproducibility
        scale_features: Whether to standardize features
        
    Returns:
        Tuple: X_train, X_test, y_train, y_test, scaler (None if not scaled)
    """
    print("\nPreprocessing data...")
    
    # Split data with stratification
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=test_size,
        random_state=random_state,
        stratify=y
    )
    
    print(f"Train set size: {X_train.shape[0]}")
    print(f"Test set size: {X_test.shape[0]}")
    print(f"Train class distribution: {pd.Series(y_train).value_counts().to_dict()}")
    print(f"Test class distribution: {pd.Series(y_test).value_counts().to_dict()}")
    
    scaler = None
    if scale_features:
        print("Scaling features using StandardScaler...")
        scaler = StandardScaler()
        X_train = scaler.fit_transform(X_train)
        X_test = scaler.transform(X_test)
        print("Features scaled successfully!")
    
    return X_train, X_test, y_train, y_test, scaler


def load_and_preprocess_data(
    test_size: float = 0.2,
    random_state: int = 42,
    scale_features: bool = True
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Convenience function to load and preprocess data in one step.
    
    Args:
        test_size: Proportion of data for testing
        random_state: Random seed for reproducibility
        scale_features: Whether to standardize features
        
    Returns:
        Tuple: X_train, X_test, y_train, y_test
    """
    X, y = load_breast_cancer_data()
    X_train, X_test, y_train, y_test, _ = preprocess_data(
        X, y, test_size, random_state, scale_features
    )
    return X_train, X_test, y_train, y_test


def get_feature_names() -> list:
    """
    Get the feature names from the dataset.
    
    Returns:
        list: List of feature names
    """
    data = load_breast_cancer()
    return list(data.feature_names)


def get_class_names() -> list:
    """
    Get the class names from the dataset.
    
    Returns:
        list: List of class names
    """
    data = load_breast_cancer()
    return list(data.target_names)


if __name__ == "__main__":
    # Test the module
    print("="*60)
    print("Testing Data Loader Module")
    print("="*60)
    
    X_train, X_test, y_train, y_test = load_and_preprocess_data()
    
    print("\n" + "="*60)
    print("Data Loading Complete!")
    print("="*60)
    print(f"\nTraining data shape: {X_train.shape}")
    print(f"Test data shape: {X_test.shape}")
    print(f"\nFeature names: {get_feature_names()[:5]}... (showing first 5)")
    print(f"Class names: {get_class_names()}")
