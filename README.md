# Telco Customer Churn Prediction using Logistic Regression

A machine learning project that predicts whether a telecom customer is likely to leave the service (churn), based on their tenure, billing and contract details. The model is built with Logistic Regression in Python using scikit-learn.

---

## Problem Statement

Losing customers is costly for telecom companies. If customers who are likely to churn can be identified early, the company can offer them better plans or support to keep them. This project builds a classification model that predicts churn (Yes / No) for each customer.

---

## Dataset

- **Name:** Telco Customer Churn (IBM sample dataset)
- **File:** `WA_Fn-UseC_-Telco-Customer-Churn.csv`
- **Size:** 7,043 customers, 21 columns
- **Target column:** `Churn` (Yes = customer left, No = customer stayed)

The dataset includes customer demographics, account information (tenure, contract, payment method) and the services each customer uses.

---

## Features Used

| Feature | Description |
|---------|-------------|
| tenure | Number of months the customer has stayed with the company |
| MonthlyCharges | Amount charged to the customer every month |
| TotalCharges | Total amount charged over the customer's tenure |
| SeniorCitizen | Whether the customer is a senior citizen (1 = Yes, 0 = No) |
| Contract | Contract type: month-to-month, one year or two year |
| InternetService | Type of internet service: DSL, fiber optic or none |

---

## Workflow

1. **Data loading** – read the CSV file with pandas.
2. **Data exploration** – check data types, shape and missing values.
3. **Data cleaning** – convert `TotalCharges` from text to numbers and fill blank values with the median.
4. **Encoding** – convert all categorical (text) columns into numeric codes using `LabelEncoder`.
5. **Feature selection** – choose six features and the `Churn` target.
6. **Train-test split** – 70% training data and 30% testing data (`random_state=42`).
7. **Feature scaling** – standardise features using `StandardScaler`.
8. **Model training** – train a `LogisticRegression` model.
9. **Prediction and evaluation** – predict churn on the test set and measure accuracy.
10. **Visualisation** – plot the churn distribution and compare actual vs predicted values.

---

## Results

| Metric | Value |
|--------|-------|
| Training samples | 4,930 |
| Testing samples | 2,113 |
| Model accuracy | 79.27% |

### Visualisations

- **Customer Churn Distribution** – bar chart showing how many customers stayed and how many churned, with the count labelled on each bar.
- **Actual vs Predicted Churn** – line-and-marker chart comparing actual and predicted churn for the first 20 test customers.

---

## Key Observations

- More customers stayed than churned, so the dataset is imbalanced.
- Tenure, contract type and monthly charges are useful signals for predicting churn.
- The model predicts customers who stay quite well, but misses some customers who churn. Recall for the churn class could be improved.

---

## Technologies Used

- Python 3
- pandas – data loading and manipulation
- Matplotlib – data visualisation
- scikit-learn – preprocessing, model training and evaluation
- Jupyter Notebook – development environment

---

## Project Structure

```
customer-churn-prediction/
├── Customer_Churn_Logistic_Regression.ipynb   # Main notebook
├── WA_Fn-UseC_-Telco-Customer-Churn.csv      # Dataset
└── README.md                                  # Project documentation
```

---

## How to Run

1. **Clone the repository**
   ```bash
   git clone https://github.com/<your-username>/customer-churn-prediction.git
   cd customer-churn-prediction
   ```
2. **Install the required libraries**
   ```bash
   pip install pandas matplotlib scikit-learn jupyter
   ```
3. **Place the dataset** `WA_Fn-UseC_-Telco-Customer-Churn.csv` in the same folder as the notebook.
4. **Open the notebook**
   ```bash
   jupyter notebook Customer_Churn_Logistic_Regression.ipynb
   ```
5. **Run all cells** from top to bottom.

---

## Future Improvements

- Use one-hot encoding instead of label encoding for multi-category columns
- Handle class imbalance with class weights or SMOTE
- Add precision, recall, F1-score and a confusion matrix
- Compare with other models such as Random Forest and XGBoost
- Use more features from the dataset

---

## Author

**<Your Name>**
- GitHub: [<your-username>](https://github.com/<your-username>)
- LinkedIn: [<Your Name>](https://www.linkedin.com/in/<your-profile>)
