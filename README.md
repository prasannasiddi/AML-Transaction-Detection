\# AML Transaction Detection Using Machine Learning



\## Project Overview



This project develops a machine learning-based Anti-Money Laundering (AML) transaction detection prototype using the IBM HI-Small synthetic transaction dataset.



The objective is to identify potentially suspicious financial transactions from highly imbalanced transaction data using feature engineering, data preprocessing, XGBoost classification, and decision threshold tuning.



\## Dataset



\- \*\*Dataset:\*\* IBM HI-Small

\- \*\*Total transactions:\*\* 5,078,345

\- \*\*Original features:\*\* 11

\- \*\*Normal transactions:\*\* 5,073,168

\- \*\*Suspicious transactions:\*\* 5,177

\- \*\*Suspicious transaction proportion:\*\* Approximately 0.102%



The dataset contains transaction details such as timestamps, sender and receiver information, transaction amounts, currencies, payment formats, and laundering labels.



\## Technologies Used



\- Python

\- Pandas and NumPy

\- Scikit-learn

\- XGBoost

\- SciPy

\- Matplotlib

\- Joblib



\## Project Workflow



1\. Dataset loading and initial inspection.

2\. Missing-value and class-imbalance analysis.

3\. Date-wise transaction analysis.

4\. Sender account identity creation.

5\. Transaction history and previous transaction gap calculation.

6\. Previous 24-hour sender activity feature engineering.

7\. Chronological training, validation, and testing split.

8\. Feature engineering and memory optimisation.

9\. Numerical and categorical preprocessing.

10\. Logistic Regression baseline model.

11\. XGBoost model training and evaluation.

12\. Decision threshold tuning.

13\. Final evaluation on held-out test data.

14\. Saving the trained model and preprocessing pipeline.



\## Feature Engineering



The project uses transaction-level features, including:



\- Log-transformed received and paid amounts.

\- Same-bank and same-account indicators.

\- Previous transaction gap in minutes.

\- Previous sender transaction indicator.

\- Number of sender transactions in the previous 24 hours.

\- Transaction hour and weekday.

\- Receiving currency, payment currency, and payment format.



Raw account identifiers, timestamps, and target labels are excluded from model inputs.



\## Data Splitting Strategy



A chronological split is used to reduce temporal leakage:



| Dataset | Transactions |

|---|---:|

| Training | 3,731,672 |

| Validation | 482,773 |

| Testing | 862,792 |



The later September 11–18 records exhibit a substantial distribution shift and are kept separate from the standard test evaluation.



\## Models



\### 1. Logistic Regression Baseline



An SGD-based Logistic Regression classifier was trained with class balancing.



Validation PR-AUC: \*\*0.0104\*\*



\### 2. XGBoost Model 1



XGBoost was trained using class imbalance handling through `scale\_pos\_weight`.



Validation PR-AUC: \*\*0.2397\*\*



\### 3. Tuned XGBoost Configuration



A second configuration was evaluated using adjusted tree depth, learning rate, and minimum child weight.



Validation PR-AUC: \*\*0.2005\*\*



XGBoost Model 1 was retained because it achieved the higher validation PR-AUC.



\## Decision Threshold Tuning



The default classification threshold of 0.5 was not assumed to be optimal.



Two validation-based threshold strategies were compared:



| Strategy | Threshold | Precision | Recall | F1 |

|---|---:|---:|---:|---:|

| Best F1 | 0.983531 | 42.69% | 27.09% | 0.3314 |

| 20% Precision Target | 0.956735 | 20.02% | 43.60% | 0.2744 |



The 20% precision-target threshold was selected for the final test evaluation to retain more suspicious transactions while maintaining a higher precision than the default threshold.



\## Final Test Results



\*\*Selected model:\*\* XGBoost Model 1  

\*\*Decision threshold:\*\* 0.956735



| Metric | Test Result |

|---|---:|

| Precision | 10.94% |

| Recall | 50.63% |

| F1 Score | 0.1799 |

| PR-AUC | 0.2740 |



\### Confusion Matrix



| | Predicted Normal | Predicted Suspicious |

|---|---:|---:|

| Actual Normal | 857,896 | 3,940 |

| Actual Suspicious | 472 | 484 |



The model identified 484 of the 956 suspicious transactions in the held-out test set.



The results also show that false positives remain a challenge, highlighting the difficulty of detecting rare suspicious transactions.



\## Saved Model



The final model, preprocessing pipeline, and selected decision threshold are saved together using Joblib.



```text

artifacts/

└── aml\_xgboost\_pipeline.joblib

```



\## Limitations



\- The dataset is synthetic and may not represent real-world financial crime patterns.

\- Severe distribution shifts can affect model performance.

\- False positives remain significant.

\- The model is an educational prototype and requires further validation before any real-world AML application.



\## Future Improvements



\- Evaluate additional feature configurations.

\- Explore temporal and graph-based transaction features.

\- Improve precision and recall trade-offs.

\- Test robustness under distribution shifts.

\- Develop an API for transaction risk scoring.



\## Disclaimer



This project is developed for educational and portfolio purposes. It is not intended to replace professional AML investigation, regulatory compliance, or financial institution monitoring systems.

