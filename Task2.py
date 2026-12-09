import numpy as np
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer, KNNImputer
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler, FunctionTransformer
from sklearn.linear_model import LogisticRegression


df = pd.read_csv("loan_data_set.csv")
df = df.drop(columns=["Loan_ID"])
df["Loan_Status"] = df["Loan_Status"].map({"Y": 1, "N": 0})
df = df.dropna(subset=["Loan_Status"])

X = df.drop(columns=["Loan_Status"])
y = df["Loan_Status"].astype(int)


X_train_val, X_test, y_train_val, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

X_train, X_val, y_train, y_val = train_test_split(
    X_train_val, y_train_val, test_size=0.25,
    random_state=42, stratify=y_train_val
)


numeric_cols_original = X.select_dtypes(include=["int64", "float64"]).columns.tolist()

knn_imputer = KNNImputer(n_neighbors=5)
knn_result = knn_imputer.fit_transform(X_train[numeric_cols_original])

print("KNNImputer numeric output shape:", knn_result.shape)
print("KNNImputer was tested on training numeric columns only.")


def add_features(data):
    data = data.copy()

    data["Total_Income"] = data["ApplicantIncome"] + data["CoapplicantIncome"]

    # Add 1 to avoid division by zero.
    data["Income_to_Loan"] = data["Total_Income"] / (data["LoanAmount"] + 1)

    # Log transform helps reduce the skew in applicant income.
    data["Log_ApplicantIncome"] = np.log1p(data["ApplicantIncome"].clip(lower=0))

    return data

feature_step = FunctionTransformer(add_features, validate=False)


ordinal_cols = ["Dependents"]
ordinal_categories = [["0", "1", "2", "3+"]]

onehot_cols = [
    "Gender", "Married", "Education", "Self_Employed", "Property_Area"
]

numeric_cols = [
    "ApplicantIncome", "CoapplicantIncome", "LoanAmount",
    "Loan_Amount_Term", "Credit_History", "Total_Income",
    "Income_to_Loan", "Log_ApplicantIncome"
]

numeric_pipe = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

ordinal_pipe = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OrdinalEncoder(
        categories=ordinal_categories,
        handle_unknown="use_encoded_value",
        unknown_value=-1
    ))
])

onehot_pipe = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer([
    ("numeric", numeric_pipe, numeric_cols),
    ("ordered", ordinal_pipe, ordinal_cols),
    ("categories", onehot_pipe, onehot_cols)
])


loan_pipeline = Pipeline([
    ("features", feature_step),
    ("preprocessing", preprocessor),
    ("model", LogisticRegression(max_iter=1500, random_state=42))
])

cv_scores = cross_val_score(
    loan_pipeline, X_train_val, y_train_val, cv=5, scoring="accuracy"
)

print("\nPipeline CV scores:", cv_scores)
print("Pipeline CV accuracy:", round(cv_scores.mean(), 3))


from sklearn.metrics import accuracy_score

loan_pipeline.fit(X_train, y_train)
val_predictions = loan_pipeline.predict(X_val)
print("Validation accuracy:", round(accuracy_score(y_val, val_predictions), 3))

joblib.dump(loan_pipeline, "loan_approval_pipeline.pkl")
print("Pipeline saved as loan_approval_pipeline.pkl")


loaded_pipeline = joblib.load("loan_approval_pipeline.pkl")

new_rows = X_val.head(3).copy()
new_predictions = loaded_pipeline.predict(new_rows)

print("\nThree raw input rows:")
print(new_rows)
print("Predictions (1 = approved, 0 = not approved):", new_predictions)

