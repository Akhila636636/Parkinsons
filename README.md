# Parkinson's Voice Classification: Checking for Subject-Level Leakage

This project studies the UCI Parkinson's voice dataset and asks a specific question: **do the reported accuracy numbers hold up when the same person's recordings never appear in both the training and test sets?**

When a dataset contains several recordings per person, a model can learn to recognize people instead of learning the disease. Random splits can then report inflated results. This project separates subjects across folds, compares the results to a non-subject-level split, and measures how much each result changes.

## What's in the notebooks

- **`Parkinsons_Leakage_Optimized.ipynb`**: the main analysis. A faster, in-memory version. Sections:
  1. Data loading
  2. Models (single-threaded, with parallelism at the fold level)
  3. Cross-validation with nested hyperparameter tuning, and metrics
  4. Repeated experiments with statistics
  5. A speaker-identifiability probe, which tests whether the model can recognize individual speakers
  6. SHAP comparison, on held-out folds only
- **`Parkinsons.ipynb`**: the original version of the analysis.

Both notebooks open in Google Colab. Use the badge at the top of each one.

## Running it

1. Open a notebook in Google Colab, or run it locally with Jupyter.
2. Run the cells from top to bottom, starting with the data-loading section.

## Requirements

Python with the packages each notebook imports (typically scikit-learn, pandas, NumPy, and SHAP). Colab includes most of them already.

## Data

The [UCI Parkinson's dataset](https://archive.ics.uci.edu/dataset/174/parkinsons) of voice measurements. Check its license and citation requirements before reusing the data.
