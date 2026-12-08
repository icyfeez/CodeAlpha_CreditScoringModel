# CodeAlpha – Task 1: Credit Scoring Model

Predicts whether a loan applicant is a **high credit risk** from their financial history.
Built during the CodeAlpha Machine Learning internship (20 Sep – 20 Oct 2026).

## Dataset
[German Credit (Statlog), UCI](https://archive.ics.uci.edu/dataset/144/statlog+german+credit+data): 1,000 applicants, 20 attributes
(checking account, credit history, loan amount and duration, savings, employment, age, housing, ...).
30% of applicants are labelled high risk.

## Approach
1. **Preprocess:** decode category codes into readable labels, one-hot encode categories, scale numbers
2. **Feature engineering:** monthly payment, payment burden, credit-per-age, poor-history and low-savings flags
3. **Models:** Logistic Regression, Decision Tree and Random Forest (class-balanced)
4. **Evaluation:** 80/20 stratified split + 5-fold cross-validation; Precision, Recall, F1-Score, ROC-AUC

## Results (test set, positive class = high risk)

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | CV ROC-AUC |
|---|---|---|---|---|---|---|
| Logistic Regression | 0.750 | 0.557 | 0.817 | 0.662 | 0.810 | 0.766 |
| Decision Tree | 0.600 | 0.396 | 0.633 | 0.487 | 0.631 | 0.692 |
| **Random Forest** | **0.790** | **0.667** | 0.600 | 0.632 | 0.801 | **0.799** |

Random Forest is selected as the final model (best cross-validated ROC-AUC). Logistic Regression catches
the most risky applicants (highest recall), useful when missing a defaulter is costly.

Charts are in `outputs/`: ROC curves, model comparison, confusion matrix, feature importance.

## Run
```bash
pip install -r requirements.txt
python credit_scoring.py
```
