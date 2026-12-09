import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression, LinearRegression, Ridge, Lasso
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.cluster import KMeans
from sklearn.metrics import accuracy_score, silhouette_score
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


models = {
    "Logistic Regression": LogisticRegression(max_iter=1500, random_state=42),
    "Decision Tree": DecisionTreeClassifier(max_depth=5, random_state=42),
    "Random Forest": RandomForestClassifier(
        n_estimators=200, oob_score=True, bootstrap=True,
        random_state=42, n_jobs=-1
    )
}

trained_models = {}
print("CLASSIFICATION RESULTS")

for name, model in models.items():
    pipe = Pipeline([
        ("preprocessing", preprocessor),
        ("model", model)
    ])
    pipe.fit(X_train, y_train)
    predictions = pipe.predict(X_val)
    score = accuracy_score(y_val, predictions)
    trained_models[name] = pipe
    print(f"{name} validation accuracy: {score:.3f}")

    if name == "Random Forest":
        print("Random Forest OOB score:", round(pipe.named_steps["model"].oob_score_, 3))


lr_pipe = trained_models["Logistic Regression"]
print("\nLogistic Regression first 5 predicted probabilities:")
print(lr_pipe.predict_proba(X_val.head(5)))
print("Logistic Regression first 5 class predictions:")
print(lr_pipe.predict(X_val.head(5)))

xgb_preprocessor_for_eval = clone(preprocessor)
xgb_preprocessor_for_eval.fit(X_train, y_train)
X_val_ready = xgb_preprocessor_for_eval.transform(X_val)

xgb_pipe = Pipeline([
    ("preprocessing", clone(preprocessor)),
    ("model", XGBClassifier(
        n_estimators=400,
        max_depth=3,
        learning_rate=0.05,
        subsample=0.9,
        colsample_bytree=0.9,
        eval_metric="logloss",
        early_stopping_rounds=20,
        random_state=42
    ))
])

xgb_pipe.fit(
    X_train, y_train,
    model__eval_set=[(X_val_ready, y_val)],
    model__verbose=False
)

xgb_predictions = xgb_pipe.predict(X_val)
print("\nXGBoost validation accuracy:",
      round(accuracy_score(y_val, xgb_predictions), 3))

xgb_preprocessor = xgb_pipe.named_steps["preprocessing"]
xgb_model = xgb_pipe.named_steps["model"]
feature_names = xgb_preprocessor.get_feature_names_out()

forest = trained_models["Random Forest"].named_steps["model"]
forest_importance = pd.Series(
    forest.feature_importances_, index=feature_names
).sort_values(ascending=False)

xgb_importance = pd.Series(
    xgb_model.feature_importances_, index=feature_names
).sort_values(ascending=False)

print("\nTop 5 Random Forest features:")
print(forest_importance.head(5))

print("\nTop 5 XGBoost features:")
print(xgb_importance.head(5))

reg_df = pd.read_csv("loan_data_set.csv")
reg_df = reg_df.drop(columns=["Loan_ID", "Loan_Status"])
reg_df = reg_df.dropna(subset=["LoanAmount"])

X_reg = reg_df.drop(columns=["LoanAmount"])
y_reg = reg_df["LoanAmount"]

Xr_train, Xr_val, yr_train, yr_val = train_test_split(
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

reg_models = {
    "Linear Regression": LinearRegression(),
    "Ridge": Ridge(alpha=1.0),
    "Lasso": Lasso(alpha=1.0, max_iter=5000)
}

print("\nREGRESSION COEFFICIENT COMPARISON")
for name, model in reg_models.items():
    reg_pipe = Pipeline([
        ("preprocessing", reg_preprocessor),
        ("model", model)
    ])
    reg_pipe.fit(Xr_train, yr_train)

    coefficients = reg_pipe.named_steps["model"].coef_
    zero_count = int(np.sum(np.isclose(coefficients, 0)))

    print(f"\n{name}")
    print("First 10 coefficients:", coefficients[:10])
    if name == "Lasso":
        print("Number of zero coefficients:", zero_count)

cluster_data = df[["ApplicantIncome", "CoapplicantIncome", "LoanAmount"]].copy()

cluster_prep = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scale", StandardScaler())
])
cluster_ready = cluster_prep.fit_transform(cluster_data)

k_values = range(2, 9)
inertias = []
silhouette_values = []

for k in k_values:
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    labels = kmeans.fit_predict(cluster_ready)

    inertias.append(kmeans.inertia_)
    silhouette_values.append(silhouette_score(cluster_ready, labels))

    print(f"k={k}: silhouette score = {silhouette_values[-1]:.3f}")


plt.figure(figsize=(7, 5))
plt.plot(list(k_values), inertias, marker="o")
plt.xlabel("Number of clusters (k)")
plt.ylabel("Inertia")
plt.title("K-Means Elbow Curve")
plt.grid(True)
plt.tight_layout()
plt.show()

plt.figure(figsize=(7, 5))
plt.plot(list(k_values), silhouette_values, marker="o")
plt.xlabel("Number of clusters (k)")
plt.ylabel("Silhouette score")
plt.title("K-Means Silhouette Scores")
plt.grid(True)
plt.tight_layout()
plt.show()

best_k = list(k_values)[int(np.argmax(silhouette_values))]
final_kmeans = KMeans(n_clusters=best_k, random_state=42, n_init=10)
cluster_data["Customer_Segment"] = final_kmeans.fit_predict(cluster_ready)

print("\nSelected number of clusters:", best_k)
print("Segment averages:")
print(cluster_data.groupby("Customer_Segment").mean().round(2))

