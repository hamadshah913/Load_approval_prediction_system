# Loan Approval Prediction

A Logistic Regression model and Streamlit app that predict whether a loan application would be approved. Educational project, not for real lending decisions.

**Live app:** https://loadapprovalpredictionsystem-opr3btzyhzwmj6n4xtsudh.streamlit.app/

## Tools used

Python, pandas, scikit-learn, Matplotlib, Seaborn, Streamlit, Google Colab

## Project structure

```
app.py                  Streamlit application
loan_approval.ipynb     Full workflow
model.pkl, scaler.pkl   Trained model and scaler
requirements.txt        Dependencies
screenshots/            Proof of results
```

## Problem

Manual loan screening is slow and can be inconsistent. This is a binary classification problem. Target: `loan_approved` (1 = approved, 0 = rejected).

## Dataset

`loan_approval.csv`: 2,000 applications and 8 columns (`name`, `city`, `income`, `credit_score`, `loan_amount`, `years_employed`, `points`, `loan_approved`). 879 approved (43.95%) and 1,121 rejected (56.05%).

## Preprocessing

- No missing values or duplicate rows were found.
- Removed `name` (identifier), `city` (1,882 unique values) and `points` (60 or more always meant approved, so it leaks the outcome).
- Encoded the target as 0/1.
- Stratified 80/20 split (`random_state=42`): 1,600 training and 400 testing records.
- Standardised the features, fitting the scaler on training data only.

## Exploratory analysis

| Feature | Correlation with approval |
|---|---|
| credit_score | 0.72 |
| income | 0.24 |
| loan_amount | -0.16 |
| years_employed | 0.10 |

## Model and training

scikit-learn `LogisticRegression` with default settings. Training accuracy: 89.81%.

## Test results (threshold 0.5)

| Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|
| 93.75% | 94.67% | 90.91% | 92.75% | 0.985 |

Confusion matrix: 215 true negatives, 9 false positives, 16 false negatives, 160 true positives.

## Example predictions

| Income | Credit score | Loan | Years | Result |
|---|---|---|---|---|
| 120,000 | 780 | 15,000 | 20 | Approved (about 99.8%) |
| 35,000 | 400 | 45,000 | 2 | Rejected (below 0.1%) |
| 90,000 | 600 | 25,000 | 10 | Rejected (about 32.6%) |

## Screenshots

![Correlation heatmap](screenshots/heatmap.png)
![Confusion matrix](https://github.com/hamadshah913/Load_approval_prediction_system/commit/2606188be9af1e221487d8dbb207b5ceb139173a)
![Working application](screenshots/app.png)

## How to reproduce

1. Open `loan_approval.ipynb` in Google Colab and run the cells in order.
2. To run the app locally: `pip install -r requirements.txt`, then `streamlit run app.py`.

## Limitations

- The model learns past approval decisions, not whether loans were repaid.
- Only four features are used. There is no credit history, education or debt information.
- Credit scores outside 300 to 850 are not supported.
- Fairness across applicant groups has not been tested.
- The result comes from a single train/test split.

## Future improvements

- Cross-validation and comparison with other models
- Fairness checks
- More financial features, such as debt and repayment history

## Author

Hamad Shah, computer science student
