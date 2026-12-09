import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split, GridSearchCV, RandomizedSearchCV
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.dummy import DummyRegressor
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, roc_curve, roc_auc_score,
    mean_absolute_error, mean_squared_error, r2_score
)
from xgboost import XGBClassifier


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

numeric_cols = X.select_dtypes(include=["int64", "float64"]).columns.tolist()
categorical_cols = X.select_dtypes(include=["object","str"]).columns.tolist()

preprocessor = ColumnTransformer([
    ("num", Pipeline([("imputer", SimpleImputer(strategy="median")),
                      ("scale", StandardScaler())]), numeric_cols),
    ("cat", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),
                      ("encode", OneHotEncoder(handle_unknown="ignore"))]),
     categorical_cols)
])


basic_models = {
    "Logistic Regression": LogisticRegression(max_iter=1500, random_state=42),
    "Decision Tree": DecisionTreeClassifier(max_depth=5, random_state=42),
    "Random Forest": RandomForestClassifier(
        n_estimators=200, random_state=42, n_jobs=-1
    )
}

validation_models = {}
validation_probabilities = {}

print("VALIDATION CLASSIFICATION METRICS")

for name, model in basic_models.items():
    pipe = Pipeline([
        ("preprocessing", preprocessor),
        ("model", model)
    ])
    pipe.fit(X_train, y_train)

    pred = pipe.predict(X_val)
    probability = pipe.predict_proba(X_val)[:, 1]

    validation_models[name] = pipe
    validation_probabilities[name] = probability

    print(f"\n{name}")
    print("Accuracy:", round(accuracy_score(y_val, pred), 3))
    print("Precision:", round(precision_score(y_val, pred, zero_division=0), 3))
    print("Recall:", round(recall_score(y_val, pred, zero_division=0), 3))
    print("F1:", round(f1_score(y_val, pred, zero_division=0), 3))
    print("Confusion matrix:\n", confusion_matrix(y_val, pred))


xgb_pipe = Pipeline([
    ("preprocessing", preprocessor),
    ("model", XGBClassifier(
        n_estimators=250, max_depth=3, learning_rate=0.05,
        subsample=0.9, colsample_bytree=0.9,
        eval_metric="logloss", random_state=42
    ))
])
xgb_pipe.fit(X_train, y_train)
xgb_probability = xgb_pipe.predict_proba(X_val)[:, 1]
validation_probabilities["XGBoost"] = xgb_probability
validation_models["XGBoost"] = xgb_pipe

xgb_pred = (xgb_probability >= 0.5).astype(int)
print("\nXGBoost")
print("Accuracy:", round(accuracy_score(y_val, xgb_pred), 3))
print("Precision:", round(precision_score(y_val, xgb_pred, zero_division=0), 3))
print("Recall:", round(recall_score(y_val, xgb_pred, zero_division=0), 3))
print("F1:", round(f1_score(y_val, xgb_pred, zero_division=0), 3))
print("Confusion matrix:\n", confusion_matrix(y_val, xgb_pred))

plt.figure(figsize=(8, 6))
for name in ["Logistic Regression", "Random Forest", "XGBoost"]:
    prob = validation_probabilities[name]
    fpr, tpr, thresholds = roc_curve(y_val, prob)
    auc_value = roc_auc_score(y_val, prob)
    plt.plot(fpr, tpr, label=f"{name} (AUC = {auc_value:.3f})")

plt.plot([0, 1], [0, 1], linestyle="--", label="Random guess")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curves")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()


thresholds_to_try = np.arange(0.05, 0.96, 0.01)
chosen_threshold = None
chosen_precision = None
chosen_recall = None

for threshold in thresholds_to_try:
    pred_at_threshold = (xgb_probability >= threshold).astype(int)
    rec = recall_score(y_val, pred_at_threshold, zero_division=0)

    if rec >= 0.75:
        chosen_threshold = threshold
        chosen_precision = precision_score(
            y_val, pred_at_threshold, zero_division=0
        )
        chosen_recall = rec
        break

print("\nThreshold with at least 75% recall:")
if chosen_threshold is not None:
    print("Threshold:", round(chosen_threshold, 2))
    print("Recall:", round(chosen_recall, 3))
    print("Precision:", round(chosen_precision, 3))
else:
    print("No tested threshold reached 75% recall.")


rf_pipe = Pipeline([
    ("preprocessing", preprocessor),
    ("model", RandomForestClassifier(random_state=42, n_jobs=-1))
])

rf_grid = {
    "model__n_estimators": [100, 200],
    "model__max_depth": [None, 5, 10],
    "model__min_samples_split": [2, 5]
}

rf_search = GridSearchCV(
    rf_pipe, rf_grid, cv=5, scoring="roc_auc", n_jobs=-1
)
rf_search.fit(X_train_val, y_train_val)

print("\nRandom Forest best parameters:")
print(rf_search.best_params_)
print("Random Forest best CV ROC-AUC:", round(rf_search.best_score_, 3))


xgb_pipe_for_search = Pipeline([
    ("preprocessing", preprocessor),
    ("model", XGBClassifier(
        eval_metric="logloss", random_state=42
    ))
])

xgb_parameters = {
    "model__n_estimators": [100, 150, 200, 250, 300],
    "model__max_depth": [2, 3, 4, 5],
    "model__learning_rate": [0.01, 0.03, 0.05, 0.1],
    "model__subsample": [0.7, 0.8, 0.9, 1.0],
    "model__colsample_bytree": [0.7, 0.8, 0.9, 1.0]
}

xgb_search = RandomizedSearchCV(
    xgb_pipe_for_search,
    param_distributions=xgb_parameters,
    n_iter=15,
    cv=3,
    scoring="roc_auc",
    random_state=42,
    n_jobs=-1
)
xgb_search.fit(X_train_val, y_train_val)

print("\nXGBoost best parameters:")
print(xgb_search.best_params_)
print("XGBoost best CV ROC-AUC:", round(xgb_search.best_score_, 3))


candidate_models = {
    "Tuned Random Forest": rf_search.best_estimator_,
    "Tuned XGBoost": xgb_search.best_estimator_
}

best_name = None
best_model = None
best_auc = -1

for name, model in candidate_models.items():
    prob = model.predict_proba(X_val)[:, 1]
    auc_value = roc_auc_score(y_val, prob)
    print(name, "validation ROC-AUC:", round(auc_value, 3))

    if auc_value > best_auc:
        best_auc = auc_value
        best_name = name
        best_model = model

print("\nSelected best model:", best_name)
print("Validation ROC-AUC:", round(best_auc, 3))


reg_df = pd.read_csv("loan_data_set.csv")
reg_df = reg_df.drop(columns=["Loan_ID", "Loan_Status"])
reg_df = reg_df.dropna(subset=["LoanAmount"])

X_reg = reg_df.drop(columns=["LoanAmount"])
y_reg = reg_df["LoanAmount"]

Xr_train, Xr_test, yr_train, yr_test = train_test_split(
    X_reg, y_reg, test_size=0.20, random_state=42
)

reg_num = X_reg.select_dtypes(include=["int64", "float64"]).columns.tolist()
reg_cat = X_reg.select_dtypes(include=["object","str"]).columns.tolist()

reg_preprocessor = ColumnTransformer([
    ("num", Pipeline([("imputer", SimpleImputer(strategy="median")),
                      ("scale", StandardScaler())]), reg_num),
    ("cat", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),
                      ("encode", OneHotEncoder(handle_unknown="ignore"))]),
     reg_cat)
])

reg_model = Pipeline([
    ("preprocessing", reg_preprocessor),
    ("model", RandomForestRegressor(
        n_estimators=200, random_state=42, n_jobs=-1
    ))
])

mean_model = DummyRegressor(strategy="mean")

reg_model.fit(Xr_train, yr_train)
mean_model.fit(Xr_train, yr_train)

reg_prediction = reg_model.predict(Xr_test)
mean_prediction = mean_model.predict(Xr_test)

print("\nREGRESSION RESULTS")
print("Random Forest MAE:", round(mean_absolute_error(yr_test, reg_prediction), 3))
print("Random Forest RMSE:", round(np.sqrt(mean_squared_error(yr_test, reg_prediction)), 3))
print("Random Forest R-squared:", round(r2_score(yr_test, reg_prediction), 3))

print("\nMean baseline MAE:", round(mean_absolute_error(yr_test, mean_prediction), 3))
print("Mean baseline RMSE:", round(np.sqrt(mean_squared_error(yr_test, mean_prediction)), 3))
print("Mean baseline R-squared:", round(r2_score(yr_test, mean_prediction), 3))

final_test_probability = best_model.predict_proba(X_test)[:, 1]
final_test_prediction = (final_test_probability >= 0.5).astype(int)
print("\nFINAL TEST RESULT - evaluated once")
print("Best model:", best_name)
print("Test accuracy:", round(accuracy_score(y_test, final_test_prediction), 3))
print("Test precision:", round(precision_score(y_test, final_test_prediction, zero_division=0), 3))
print("Test recall:", round(recall_score(y_test, final_test_prediction, zero_division=0), 3))
print("Test F1:", round(f1_score(y_test, final_test_prediction, zero_division=0), 3))
print("Test ROC-AUC:", round(roc_auc_score(y_test, final_test_probability), 3))
print("Test confusion matrix:\n", confusion_matrix(y_test, final_test_prediction))
