# train.py

import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report


# --------------------------------------------------
# 1. Load Dataset
# --------------------------------------------------

DATA_FILE = "WA_Fn-UseC_-Telco-Customer-Churn.csv"

df = pd.read_csv(DATA_FILE)

print("✅ Dataset loaded successfully!")
print("Dataset shape:", df.shape)


# --------------------------------------------------
# 2. Data Cleaning
# --------------------------------------------------

# TotalCharges sometimes contains blank spaces
df["TotalCharges"] = pd.to_numeric(
    df["TotalCharges"],
    errors="coerce"
)

# Remove rows with missing values
df = df.dropna()

# Remove customer ID because it is not useful for prediction
if "customerID" in df.columns:
    df = df.drop(columns=["customerID"])


# --------------------------------------------------
# 3. Convert Target Variable
# --------------------------------------------------

df["Churn"] = df["Churn"].map({
    "Yes": 1,
    "No": 0
})


# --------------------------------------------------
# 4. Separate Features and Target
# --------------------------------------------------

X = df.drop(columns=["Churn"])
y = df["Churn"]


# --------------------------------------------------
# 5. Train-Test Split
# --------------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)


# --------------------------------------------------
# 6. Identify Feature Types
# --------------------------------------------------

numeric_features = X_train.select_dtypes(
    include=["int64", "float64"]
).columns.tolist()

categorical_features = X_train.select_dtypes(
    include=["object"]
).columns.tolist()


print("\nNumeric features:")
print(numeric_features)

print("\nCategorical features:")
print(categorical_features)


# --------------------------------------------------
# 7. Create Preprocessing
# --------------------------------------------------

preprocessor = ColumnTransformer(
    transformers=[
        (
            "num",
            StandardScaler(),
            numeric_features
        ),
        (
            "cat",
            OneHotEncoder(
                handle_unknown="ignore"
            ),
            categorical_features
        )
    ]
)


# --------------------------------------------------
# 8. Create Machine Learning Pipeline
# --------------------------------------------------

pipeline = Pipeline(
    steps=[
        (
            "preprocessor",
            preprocessor
        ),
        (
            "model",
            LogisticRegression(
                max_iter=1000,
                random_state=42
            )
        )
    ]
)


# --------------------------------------------------
# 9. Train Model
# --------------------------------------------------

print("\n🔄 Training model...")

pipeline.fit(
    X_train,
    y_train
)

print("✅ Model training completed!")


# --------------------------------------------------
# 10. Evaluate Model
# --------------------------------------------------

y_pred = pipeline.predict(X_test)

accuracy = accuracy_score(
    y_test,
    y_pred
)

print("\n📊 Model Performance")
print("--------------------")
print(f"Accuracy: {accuracy:.4f}")

print("\nClassification Report:")
print(
    classification_report(
        y_test,
        y_pred
    )
)


# --------------------------------------------------
# 11. Save Complete Pipeline
# --------------------------------------------------

MODEL_FILE = "churn_model.pkl"

joblib.dump(
    pipeline,
    MODEL_FILE
)

print("\n" + "=" * 50)
print("✅ Model saved successfully!")
print(f"📁 File created: {MODEL_FILE}")
print("=" * 50)