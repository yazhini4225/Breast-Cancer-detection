# Quick Start Guide

## Installation (5 minutes)

1. **Navigate to project directory:**
   ```bash
   cd breast_cancer_detection
   ```

2. **Create virtual environment (recommended):**
   ```bash
   # On Mac/Linux:
   python3 -m venv venv
   source venv/bin/activate
   
   # On Windows:
   python -m venv venv
   venv\Scripts\activate
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

**OR use the automated scripts:**
   ```bash
   # On Mac/Linux:
   ./run.sh
   
   # On Windows:
   run.bat
   ```

## Running the Project

### Option 1: Run Complete Pipeline (Recommended)

**Easy way (automated):**
```bash
# On Mac/Linux:
./run.sh

# On Windows:
run.bat
```

**Manual way:**
```bash
python3 main.py   # On Mac/Linux
python main.py    # On Windows
```

This will:
- Load the Wisconsin Breast Cancer Dataset
- Train 5 base models (Logistic Regression, Random Forest, Gradient Boosting, XGBoost, CatBoost)
- Build a stack ensemble
- Evaluate all models
- Generate visualizations
- Save results to `results/` directory

**Expected runtime:** 2-5 minutes

### Option 2: Jupyter Notebook (Interactive)
```bash
jupyter notebook notebooks/exploratory_analysis.ipynb
```

Run cells step-by-step to:
- Explore the dataset
- Train models interactively
- Visualize results
- Experiment with parameters

### Option 3: Use as Python Module
```python
from src.data_loader import load_and_preprocess_data
from src.models import get_base_models
from src.ensemble import StackEnsemble
from src.evaluation import evaluate_models

# Load data
X_train, X_test, y_train, y_test = load_and_preprocess_data()

# Train models
models = get_base_models()
from src.models import train_all_models
trained = train_all_models(models, X_train, y_train)

# Build ensemble
ensemble = StackEnsemble(base_models=models, n_folds=5)
ensemble.fit(X_train, y_train)

# Evaluate
results = evaluate_models(trained, X_test, y_test)
print(results)
```

## Expected Output

### Console Output
```
======================================================================
                BREAST CANCER DETECTION USING STACK ENSEMBLING                
======================================================================

Execution started at: 2026-02-16 12:00:00

======================================================================
                    STEP 1: DATA LOADING AND PREPROCESSING                    
======================================================================

Loading Wisconsin Breast Cancer Dataset...
Dataset loaded successfully!
Shape: (569, 30)
...
```

### Generated Files

**In `results/` directory:**
- `model_comparison.png` - Bar chart comparing all models
- `confusion_matrices.png` - Confusion matrices for each model
- `roc_curves.png` - ROC curves comparison
- `feature_importance_rf.png` - Random Forest feature importance
- `feature_importance_xgb.png` - XGBoost feature importance
- `results_summary.png` - Overall performance summary
- `model_comparison.csv` - Detailed metrics table

**In `models/` directory:**
- `logistic_regression.pkl`
- `random_forest.pkl`
- `gradient_boosting.pkl`
- `xgboost_model.pkl`
- `catboost_model.pkl`
- `stack_ensemble.pkl`

## Expected Performance

All models achieve excellent performance on this dataset:

| Model | Accuracy | F1-Score |
|-------|----------|----------|
| Logistic Regression | ~96% | ~96% |
| Random Forest | ~97% | ~97% |
| Gradient Boosting | ~97% | ~97% |
| XGBoost | ~98% | ~98% |
| CatBoost | ~98% | ~98% |
| **Stack Ensemble** | **~98-99%** | **~98-99%** |

## Troubleshooting

### Issue: ModuleNotFoundError
**Solution:** Make sure you've installed all dependencies:
```bash
pip install -r requirements.txt
```

### Issue: Import errors
**Solution:** Make sure you're running from the project root directory:
```bash
cd breast_cancer_detection
python main.py
```

### Issue: Slow training
**Solution:** The ensemble uses 5-fold cross-validation. To speed up:
```python
# In main.py, change:
ensemble = StackEnsemble(n_folds=3)  # Instead of 5
```

### Issue: Memory error
**Solution:** Your system might be low on RAM. Try:
- Close other applications
- Reduce n_folds to 3
- Train models individually instead of all at once

## Next Steps

1. **Experiment with hyperparameters** - Modify model configurations in `src/models.py`
2. **Try different ensemble strategies** - Explore voting classifiers, blending
3. **Add more models** - Neural networks, SVM, etc.
4. **Feature engineering** - Create new features, select best features
5. **Deploy model** - Create API endpoint or web interface

## Getting Help

- Check the main `README.md` for detailed documentation
- Review code comments in `src/` modules
- Run tests: `python -m pytest tests/`
- Open an issue on the project repository

## Example Use Case

```python
# Load a trained model and make predictions
import joblib

# Load saved ensemble
ensemble = joblib.load('models/stack_ensemble.pkl')

# Make predictions on new data
# X_new should have same 30 features as training data
predictions = ensemble.predict(X_new)
probabilities = ensemble.predict_proba(X_new)

print(f"Prediction: {'Benign' if predictions[0] == 1 else 'Malignant'}")
print(f"Confidence: {probabilities[0][predictions[0]]:.2%}")
```

---

**Ready to start?** Run `python main.py` and watch the magic happen! 🚀
