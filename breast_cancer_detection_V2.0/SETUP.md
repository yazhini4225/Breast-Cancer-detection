# Setup Instructions

## System Requirements
- Python 3.8 or higher (Python 3.12+ recommended)
- 4GB RAM minimum
- 500MB disk space

## Installation Methods

### Method 1: Automated Setup (Easiest) ⭐

**On Mac/Linux:**
```bash
cd breast_cancer_detection
./run.sh
```

**On Windows:**
```cmd
cd breast_cancer_detection
run.bat
```

The script will automatically:
1. Create a virtual environment
2. Install all dependencies
3. Run the complete pipeline

---

### Method 2: Manual Setup

#### Step 1: Extract the Archive
```bash
tar -xzf breast_cancer_detection.tar.gz
cd breast_cancer_detection
```

#### Step 2: Create Virtual Environment

**On Mac/Linux:**
```bash
python3 -m venv venv
source venv/bin/activate
```

**On Windows:**
```cmd
python -m venv venv
venv\Scripts\activate
```

#### Step 3: Install Dependencies
```bash
pip install -r requirements.txt
```

#### Step 4: Run the Project

**On Mac/Linux:**
```bash
python3 main.py
```

**On Windows:**
```cmd
python main.py
```

---

## Verification

After installation, verify everything works:

```bash
# Run tests (Mac/Linux)
python3 -m pytest tests/ -v

# Run tests (Windows)
python -m pytest tests/ -v
```

Expected output:
```
============================= test session starts ==============================
collected 10 items

tests/test_models.py::TestDataLoader::test_load_breast_cancer_data PASSED
tests/test_models.py::TestDataLoader::test_preprocess_data PASSED
...
============================== 10 passed in 15.23s ==============================
```

---

## What Happens When You Run the Project?

1. **Loads Data** - Downloads Wisconsin Breast Cancer Dataset (569 samples)
2. **Preprocesses** - Scales features, splits into train/test (80/20)
3. **Trains Models** - Trains 5 base models (2-3 minutes)
4. **Builds Ensemble** - Creates stack ensemble with 5-fold CV
5. **Evaluates** - Calculates metrics for all models
6. **Generates Visualizations** - Creates charts and plots
7. **Saves Results** - Outputs to `results/` and `models/` folders

**Total runtime:** 2-5 minutes

---

## Output Files

After running, you'll find:

### results/ Directory
- `model_comparison.png` - Bar chart comparing all models
- `confusion_matrices.png` - Confusion matrices for each model
- `roc_curves.png` - ROC curves on one plot
- `feature_importance_rf.png` - Random Forest feature importance
- `feature_importance_xgb.png` - XGBoost feature importance
- `results_summary.png` - Overall performance summary
- `model_comparison.csv` - Detailed metrics table

### models/ Directory
- `logistic_regression.pkl` - Trained Logistic Regression
- `random_forest.pkl` - Trained Random Forest
- `gradient_boosting.pkl` - Trained Gradient Boosting
- `xgboost_model.pkl` - Trained XGBoost
- `catboost_model.pkl` - Trained CatBoost
- `stack_ensemble.pkl` - Trained Stack Ensemble

---

## Alternative: Jupyter Notebook

For interactive exploration:

```bash
# Install Jupyter (if not already installed)
pip install jupyter

# Start Jupyter
jupyter notebook notebooks/exploratory_analysis.ipynb
```

Then run cells step-by-step to:
- Explore the dataset
- Train models interactively
- Create custom visualizations
- Experiment with parameters

---

## Troubleshooting

### Issue: "python3: command not found"
**Solution:** Use `python` instead:
```bash
python --version  # Check version
python main.py    # Run project
```

### Issue: "ModuleNotFoundError"
**Solution:** Ensure virtual environment is activated and dependencies installed:
```bash
source venv/bin/activate  # Mac/Linux
venv\Scripts\activate     # Windows
pip install -r requirements.txt
```

### Issue: Permission denied on run.sh
**Solution:** Make it executable:
```bash
chmod +x run.sh
./run.sh
```

### Issue: Slow training
**Solution:** Reduce cross-validation folds. Edit `main.py`:
```python
CONFIG = {
    'n_folds': 3,  # Change from 5 to 3
    ...
}
```

### Issue: Out of memory
**Solution:** Close other applications or train models individually:
```python
# In main.py, comment out some models
base_models = {
    'Logistic Regression': get_logistic_regression(random_state),
    'XGBoost': get_xgboost(random_state),
    # Comment out others temporarily
}
```

---

## Python Version Check

To verify your Python version:
```bash
python3 --version  # Should show 3.8 or higher
```

If you have an older version, consider upgrading:
- **Mac:** `brew install python3` (using Homebrew)
- **Ubuntu/Debian:** `sudo apt-get install python3.12`
- **Windows:** Download from python.org

---

## Next Steps

1. ✅ **Run the project** - See it in action!
2. 📊 **Check results/** - View generated visualizations
3. 📓 **Try the notebook** - Interactive exploration
4. 🧪 **Run tests** - Verify everything works
5. 🔧 **Customize** - Modify parameters and experiment

---

## Quick Command Reference

```bash
# Setup
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt

# Run
python3 main.py              # Full pipeline
jupyter notebook             # Interactive notebook
python3 -m pytest tests/     # Run tests

# Using helper scripts
./run.sh                     # Mac/Linux
run.bat                      # Windows
```

---

## Getting Help

- 📖 Read `README.md` for detailed documentation
- 🚀 Check `QUICKSTART.md` for quick reference
- 📋 Review `PROJECT_OVERVIEW.md` for project summary
- 💬 Check code comments in `src/` files

---

**Ready to go?** Run `./run.sh` (Mac/Linux) or `run.bat` (Windows) to start! 🚀
