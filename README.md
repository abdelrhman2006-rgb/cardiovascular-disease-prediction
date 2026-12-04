# Cardiovascular Disease Prediction

A complete machine learning project: binary classification of the `cardio` label on the Kaggle *Cardiovascular Disease* dataset (70,000 records), with a Streamlit demo app.

> **Educational use only.** This is a classroom project. It is not medical advice, a diagnosis or a screening tool. The app is meant to be used with invented example values. It does not save, log or send anything you enter.

## Quick Demo

- Live app: https://cardio-disease-prediction-abdelrhman.streamlit.app/
- Run locally:

```bash
pip install -r requirements.txt
streamlit run app.py
```

The app asks for age, gender code, height, weight, blood pressure, cholesterol, glucose, smoking, alcohol and activity. It computes BMI and pulse pressure itself, then shows the model's probability for the dataset's `cardio = 1` label.

## Project files

| File | Purpose |
|---|---|
| `Cardiovascular_ML_Project.ipynb` | Full notebook: Task 1 (data + EDA), Task 2 (features + preprocessing), Task 3 (models, validation, evaluation, explanations, saving) |
| `app.py` | Streamlit app |
| `cardio_model.joblib` | Saved model bundle (fitted pipeline, feature list, reference values, metrics) |
| `results.json` | All key numbers from the notebook run |
| `requirements.txt` | Pinned dependencies |

`app.py`, `requirements.txt` and `cardio_model.joblib` must stay in the repo root so Streamlit can find them.

## Data

Kaggle: [Cardiovascular Disease dataset](https://www.kaggle.com/datasets/sulianova/cardiovascular-disease-dataset) (70,000 rows, 11 features + target). The CSV is **not** included in this repo. The notebook downloads `cardio_train.csv` automatically from a public mirror if it is missing, or you can place the Kaggle file next to the notebook. Check the Kaggle page for the license terms. The measurements are not clinically verified, so the notebook marks impossible values as missing instead of deleting patients.

## Method

1. **Data and EDA:** inspection, duplicates, IQR outlier report, invalid values (height, weight, blood pressure, age) marked as missing, distributions, feature vs target, correlations, group summaries.
2. **Features and preprocessing:** `age_years`, `bmi`, `pulse_pressure` (row-wise formulas); stratified 80/20 split; median/most-frequent imputation, scaling and one-hot encoding fitted inside each training fold (no leakage).
3. **Models:** Logistic Regression, Decision Tree and Random Forest compared on the same 5-fold stratified CV folds, ROC-AUC as the selection metric, defaults vs `GridSearchCV`-tuned, plus a majority-class baseline. Random Forest won. (The movie project used a regression setup with Linear Regression, KNN and Random Forest; this is a classification task, so Logistic Regression is the linear model.)
4. **Evaluation:** one test-set evaluation after selection; confusion matrix, ROC and precision-recall curves, calibration curve, Brier score, threshold table, error analysis by subgroup.
5. **Explanation:** permutation importance and a local what-if for an invented patient.

## Results (seed 42, 5-fold CV, 14,000 held-out test rows)

| Model | Default CV ROC-AUC | Tuned CV ROC-AUC |
|---|---|---|
| Majority-class baseline | 0.500 | n/a |
| Logistic Regression | 0.7894 | 0.7894 |
| Decision Tree | 0.6314 | 0.7878 |
| **Random Forest** | 0.7666 | **0.7971** (max_depth 10, min_samples_leaf 3) |

Final test metrics for the tuned Random Forest: accuracy **0.7246**, precision **0.7522**, recall **0.6692**, F1 **0.7083**, ROC-AUC **0.7929**, Brier score **0.1846**.

Most important inputs by permutation importance: systolic blood pressure (`ap_hi`, AUC drop 0.109), cholesterol (0.034) and age (0.034). The model is well calibrated overall (mean gap per bin 0.014). Error rate is highest for patients with a missing/invalid blood pressure (55.8%, only 265 test rows). Lowering the threshold to 0.3 raises recall to 0.88 at 0.62 precision.

All numbers come from `results.json` and the notebook outputs in this repo.

## Limitations

- Labels come from one public practice dataset, not a validated clinical study; "high score" does not mean medical accuracy.
- The gender codes (1/2) have no verified meaning in the dataset.
- Related inputs (weight, BMI) share information, so importance values overlap. Importance describes the model, not causes.
- A real system would need clinical review, external validation and fairness checks.

## Reproduce

Open the notebook in Colab and choose **Runtime → Run all** (the first code cell installs the pinned packages), or run it locally with the versions in `requirements.txt`. It regenerates `cardio_model.joblib` and `results.json`.
