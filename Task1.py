import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score


df = pd.read_csv("loan_data_set.csv")
df = df.drop(columns=["Loan_ID"])
df["Loan_Status"] = df["Loan_Status"].map({"Y": 1, "N": 0})
df = df.dropna(subset=["Loan_Status"])

X = df.drop(columns=["Loan_Status"])
y = df["Loan_Status"].astype(int)


numeric_cols = X.select_dtypes(include=["int64", "float64"]).columns.tolist()
categorical_cols = X.select_dtypes(include=["object","str"]).columns.tolist()


X_train_val, X_test, y_train_val, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

X_train, X_val, y_train, y_val = train_test_split(
    X_train_val, y_train_val, test_size=0.25,
    random_state=42, stratify=y_train_val
)

print("Train rows:", len(X_train))
print("Validation rows:", len(X_val))
print("Test rows:", len(X_test))


numeric_pipe = Pipeline([
    ("imputer", SimpleImputer(strategy="median"))
])

categorical_pipe = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer([
    ("num", numeric_pipe, numeric_cols),
    ("cat", categorical_pipe, categorical_cols)
])


depth_values = [1, 3, 5, 10, None]
train_scores = []
val_scores = []

for depth in depth_values:
    tree_pipe = Pipeline([
        ("preprocessing", preprocessor),
        ("model", DecisionTreeClassifier(max_depth=depth, random_state=42))
    ])

    tree_pipe.fit(X_train, y_train)

    train_pred = tree_pipe.predict(X_train)
    val_pred = tree_pipe.predict(X_val)

    train_acc = accuracy_score(y_train, train_pred)
    val_acc = accuracy_score(y_val, val_pred)

    train_scores.append(train_acc)
    val_scores.append(val_acc)

    print(f"Depth {depth}: train accuracy = {train_acc:.3f}, "
          f"validation accuracy = {val_acc:.3f}")

plt.figure(figsize=(8, 5))
depth_labels = ["1", "3", "5", "10", "None"]
plt.plot(depth_labels, train_scores, marker="o", label="Train accuracy")
plt.plot(depth_labels, val_scores, marker="o", label="Validation accuracy")
plt.xlabel("Decision tree max_depth")
plt.ylabel("Accuracy")
plt.title("Decision Tree: Train vs Validation Accuracy")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

logistic_pipe = Pipeline([
    ("preprocessing", preprocessor),
    ("scaler", StandardScaler(with_mean=False)),
    ("model", LogisticRegression(max_iter=1000, random_state=42))
])

cv_scores = cross_val_score(
    logistic_pipe, X_train_val, y_train_val, cv=5, scoring="accuracy"
)

print("\nLogistic Regression 5-fold CV scores:", cv_scores)
print("CV mean:", round(cv_scores.mean(), 3))
print("CV standard deviation:", round(cv_scores.std(), 3))

leak_imputer = SimpleImputer(strategy="median")
all_numeric = leak_imputer.fit_transform(X[numeric_cols])
leak_scaler = StandardScaler()
scaled_before_split = leak_scaler.fit_transform(all_numeric)

print("\nIncorrect scaling: scaler was fitted using the full dataset.")
print("Shape after scaling before split:", scaled_before_split.shape)

correct_imputer = SimpleImputer(strategy="median")
train_numeric = correct_imputer.fit_transform(X_train[numeric_cols])
val_numeric = correct_imputer.transform(X_val[numeric_cols])

correct_scaler = StandardScaler()
train_scaled = correct_scaler.fit_transform(train_numeric)
val_scaled = correct_scaler.transform(val_numeric)

print("Correct scaling: scaler was fitted only on training data.")
print("Train scaled shape:", train_scaled.shape)
print("Validation scaled shape:", val_scaled.shape)


####Question/Answer########

# Leakage explanation (4 lines):
# 1. Scaling before splitting allows information from validation/test rows into training.
# 2. The scaler learns means and standard deviations from the full dataset.
# 3. This can make validation results look better than real-world performance.
# 4. Fit the scaler on training data and use transform() on validation/test data.

## Supervised or unsupervised learning examples.

# Spam detection: Supervised classification (known spam/not-spam labels).
# Customer segmentation: Unsupervised learning (groups without labels).
# House price prediction: Supervised regression (known house prices).
# Anomaly detection: Usually unsupervised when normal/anomaly labels are unavailable.

## Seven steps in a machine learning workflow.

# 1. Understand the problem and define the target.",
# 2. Collect and inspect the dataset.",
# 3. Clean data and handle missing values.",
# 4. Prepare features using encoding and scaling.",
# 5. Split data into train, validation and test sets.",
# 6. Train, validate and tune suitable models.",
# 7. Evaluate once on test data and save the final model."
