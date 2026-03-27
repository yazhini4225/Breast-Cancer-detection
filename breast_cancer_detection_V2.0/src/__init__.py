"""
Breast Cancer Detection using Stack Ensembling

A comprehensive machine learning package for breast cancer classification
using Wisconsin Breast Cancer Dataset and advanced ensemble techniques.
"""

__version__ = "1.0.0"
__author__ = "Your Name"
__email__ = "your.email@example.com"

from .data_loader import load_and_preprocess_data
from .models import get_base_models
from .ensemble import StackEnsemble
from .evaluation import evaluate_models, evaluate_single_model
from .visualization import plot_model_comparison, plot_confusion_matrices, plot_roc_curves

__all__ = [
    'load_and_preprocess_data',
    'get_base_models',
    'StackEnsemble',
    'evaluate_models',
    'evaluate_single_model',
    'plot_model_comparison',
    'plot_confusion_matrices',
    'plot_roc_curves'
]
