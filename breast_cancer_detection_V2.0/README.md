# Breast Cancer Detection Using Stack Ensembling

A comprehensive machine learning project for breast cancer detection using the Wisconsin Breast Cancer Dataset with advanced stack ensembling techniques.

## 🎯 Project Overview

This project implements a robust breast cancer classification system that:
- Uses multiple state-of-the-art machine learning algorithms
- Implements stack ensembling with meta-learning
- Provides comprehensive model evaluation and comparison
- Achieves high accuracy with improved generalization

## 🏗️ Architecture

### Base Models
1. **Logistic Regression** - Linear baseline model
2. **Random Forest** - Ensemble of decision trees
3. **Gradient Boosting** - Sequential boosting algorithm
4. **XGBoost** - Optimized gradient boosting
5. **CatBoost** - Gradient boosting with categorical features support

### Stack Ensemble
- **Meta-Learner**: Logistic Regression
- **Strategy**: Combines predictions from all base models
- **Cross-Validation**: 5-fold stratified CV for robust training

## 📊 Dataset

**Wisconsin Breast Cancer Dataset**
- **Samples**: 569 instances
- **Features**: 30 numeric features
- **Classes**: 2 (Malignant, Benign)
- **Source**: UCI Machine Learning Repository / sklearn.datasets

### Features
- Mean, standard error, and worst values of:
  - Radius, Texture, Perimeter, Area
  - Smoothness, Compactness, Concavity
  - Concave points, Symmetry, Fractal dimension

## 🚀 Installation

### Prerequisites
- Python 3.8+
- pip or conda

### Setup

```bash
# Clone or download the project
cd breast_cancer_detection

# Create virtual environment (optional but recommended)
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

## 📁 Project Structure

```
breast_cancer_detection/
├── src/
│   ├── __init__.py
│   ├── data_loader.py          # Data loading and preprocessing
│   ├── models.py                # Model definitions
│   ├── ensemble.py              # Stack ensemble implementation
│   ├── evaluation.py            # Model evaluation metrics
│   └── visualization.py         # Plotting and visualizations
├── notebooks/
│   └── exploratory_analysis.ipynb  # EDA notebook
├── data/                        # Dataset storage (auto-downloaded)
├── models/                      # Saved model files
├── results/                     # Output plots and results
├── tests/
│   └── test_models.py          # Unit tests
├── main.py                      # Main execution script
├── requirements.txt             # Python dependencies
└── README.md                    # This file
```

## 🎮 Usage

### Quick Start

```bash
# Run the complete pipeline
python main.py
```

This will:
1. Load and preprocess the Wisconsin Breast Cancer Dataset
2. Train all base models
3. Build the stack ensemble
4. Evaluate all models
5. Generate comparison visualizations
6. Save results to `results/` directory

### Custom Configuration

```python
from src.data_loader import load_and_preprocess_data
from src.ensemble import StackEnsemble
from src.evaluation import evaluate_models

# Load data
X_train, X_test, y_train, y_test = load_and_preprocess_data(test_size=0.2)

# Create and train ensemble
ensemble = StackEnsemble(n_folds=5)
ensemble.fit(X_train, y_train)

# Make predictions
predictions = ensemble.predict(X_test)
probabilities = ensemble.predict_proba(X_test)
```

### Jupyter Notebook

```bash
jupyter notebook notebooks/exploratory_analysis.ipynb
```

## 📈 Performance Metrics

The project evaluates models using:
- **Accuracy**: Overall correctness
- **Precision**: True positive rate among positive predictions
- **Recall**: True positive rate among actual positives
- **F1-Score**: Harmonic mean of precision and recall
- **ROC-AUC**: Area under ROC curve
- **Confusion Matrix**: Detailed classification breakdown

### Expected Results

| Model | Accuracy | Precision | Recall | F1-Score |
|-------|----------|-----------|--------|----------|
| Logistic Regression | ~96% | ~95% | ~97% | ~96% |
| Random Forest | ~97% | ~96% | ~98% | ~97% |
| Gradient Boosting | ~97% | ~96% | ~98% | ~97% |
| XGBoost | ~98% | ~97% | ~99% | ~98% |
| CatBoost | ~98% | ~97% | ~99% | ~98% |
| **Stack Ensemble** | **~98-99%** | **~98%** | **~99%** | **~98%** |

*Note: Results may vary based on random seed and data split*

## 🔬 Key Features

### 1. Robust Preprocessing
- Feature scaling using StandardScaler
- Train-test split with stratification
- Handling of class imbalance (if present)

### 2. Model Optimization
- Hyperparameter tuning for base models
- Cross-validation for reliable estimates
- Early stopping to prevent overfitting

### 3. Stack Ensembling
- Out-of-fold predictions for training meta-learner
- Reduces overfitting compared to simple averaging
- Leverages complementary strengths of different algorithms

### 4. Comprehensive Evaluation
- Multiple metrics for thorough assessment
- Confusion matrices and classification reports
- ROC curves and AUC scores
- Feature importance analysis

### 5. Visualization
- Model comparison bar charts
- Confusion matrix heatmaps
- ROC curves for all models
- Feature importance plots

## 🧪 Testing

```bash
# Run unit tests
python -m pytest tests/

# Run with coverage
python -m pytest tests/ --cov=src
```

## 📊 Output Files

After running the project, you'll find:

### Results Directory
- `model_comparison.png` - Bar chart comparing all models
- `confusion_matrices.png` - Confusion matrices for each model
- `roc_curves.png` - ROC curves comparison
- `feature_importance.png` - Feature importance rankings
- `results_summary.csv` - Detailed metrics table

### Models Directory
- `stack_ensemble.pkl` - Trained ensemble model
- `logistic_regression.pkl` - Individual model files
- `random_forest.pkl`
- `gradient_boosting.pkl`
- `xgboost_model.pkl`
- `catboost_model.pkl`

## 🔧 Configuration

Edit configuration in `main.py`:

```python
CONFIG = {
    'test_size': 0.2,           # Test set proportion
    'random_state': 42,         # Reproducibility seed
    'n_folds': 5,               # CV folds for stacking
    'scale_features': True,     # Feature scaling
    'save_models': True,        # Save trained models
}
```

## 📚 Dependencies

- **numpy** - Numerical computing
- **pandas** - Data manipulation
- **scikit-learn** - ML algorithms and utilities
- **xgboost** - Extreme Gradient Boosting
- **catboost** - Gradient Boosting with categorical features
- **matplotlib** - Plotting
- **seaborn** - Statistical visualizations
- **joblib** - Model serialization

## 🤝 Contributing

Contributions are welcome! Areas for improvement:
- Additional ensemble methods (voting, blending)
- Deep learning models (Neural Networks)
- Hyperparameter optimization (Optuna, GridSearch)
- SHAP values for explainability
- Web interface for predictions
- Docker containerization

## 📝 Citation

If you use this project, please cite:

```bibtex
@dataset{wisconsin_breast_cancer,
  title={Wisconsin Breast Cancer Dataset},
  author={Wolberg, William H. and Street, W. Nick and Mangasarian, Olvi L.},
  year={1995},
  publisher={UCI Machine Learning Repository}
}
```

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 🙏 Acknowledgments

- UCI Machine Learning Repository for the dataset
- scikit-learn community
- XGBoost and CatBoost developers

## 📧 Contact

For questions or suggestions, please open an issue on the project repository.

---

**Note**: This project is for educational and research purposes. Always consult with medical professionals for actual breast cancer diagnosis.
