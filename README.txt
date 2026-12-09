WEEK 2 LOAN ASSESSMENT - RUN INSTRUCTIONS

Files:
1. Task1_Concepts_Splits_Leakage.py
2. Task2_Preprocessing_Pipeline.py
3. Task3_Models_Clustering.py
4. Task4_Evaluation_Tuning.py

Project Overview


This project is based on a loan dataset and covers the major concepts of Machine Learning using Python.
The main objective is to predict loan approval, estimate loan amounts and identify customer segments using different machine learning algorithms.


Dataset Information


Dataset: "loan_data_set.csv"Total records: 614Total columns: 13Classification target: "Loan_Status"Regression target: "LoanAmount"


Tasks Completed
Task 1 – Concepts, Splits and Leakage
Train, validation and test split (60/20/20).Decision Tree with different maximum depths.Training and validation accuracy comparison.Logistic Regression with 5-fold cross-validation.Data leakage demonstration.Supervised and unsupervised learning concepts.

Task 2 – Preprocessing, Features and Pipeline
Missing value handling using SimpleImputer.KNNImputer for numerical columns.OneHotEncoder and OrdinalEncoder.Feature engineering.ColumnTransformer and Pipeline.Model saving and loading using Joblib.Predictions for three new input rows.

Task 3 – Supervised and Unsupervised Models
Logistic Regression.Decision Tree Classifier.Random Forest Classifier.XGBoost Classifier.Linear Regression, Ridge and Lasso.K-Means clustering.Elbow curve and silhouette score analysis.

Task 4 – Evaluation and Hyperparameter Tuning
Accuracy, Precision, Recall and F1-score.Confusion matrix.ROC curve and ROC-AUC.Decision threshold selection.GridSearchCV.RandomizedSearchCV.Regression evaluation using MAE, RMSE and R-squared.Final test evaluation.

Technologies Used

Python, Pandas, NumPy, Matplotlib, Scikit-learn, XGBoost, Joblib

Installation
Install the required libraries:
pip install pandas numpy matplotlib scikit-learn joblib xgboost


How to Run
Run each task separately:
python Task1.py
python Task2.py
python Task3.py
python Task4.py
Keep the dataset in the same folder as the Python files before running the programs.


Project Structure


Week2_Machine_Learning_Assessment/
│
├── loan_data_set.csv
├── Task1.py
├── Task2.py
├── Task3.py
├── Task4.py
├── README.md
└── .gitignore


Learning Outcome


Through this assessment, I practised data preprocessing, feature engineering, classification, regression, 
clustering, model evaluation and hyperparameter tuning using Python and Scikit-learn.


Before running:
- Put loan_data_set.csv in the same folder as the Python scripts.
- Install required libraries:
  pip install pandas numpy matplotlib scikit-learn joblib xgboost

Run one task at a time:
  python Task1_Concepts_Splits_Leakage.py
  python Task2_Preprocessing_Pipeline.py
  python Task3_Models_Clustering.py
  python Task4_Evaluation_Tuning.py

Dataset notes:
- Classification target: Loan_Status (Y/N).
- Regression target: LoanAmount.
- Loan_ID is an identifier and is removed from model features.
- The CSV does not contain a date column. Task 2 therefore creates three
  available-data features (total income, income-to-loan ratio and log income)
  and documents why date decomposition cannot be performed.
- Dependents is treated as an ordered category: 0, 1, 2, 3+.

Run each script from the directory containing the CSV. Some scores may vary
slightly with library versions. The scripts print actual results; do not copy
the assessment's example scores as your own results.
