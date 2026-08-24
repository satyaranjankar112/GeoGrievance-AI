import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from sklearn.metrics import accuracy_score
from sklearn.metrics import classification_report
from sklearn.metrics import confusion_matrix


# -----------------------------------------
# 1. Load Dataset
# -----------------------------------------

df = pd.read_csv("municipal_complaints_dataset.csv")

print("Dataset shape:", df.shape)

print("\nCategories:")
print(df["category"].value_counts())


# -----------------------------------------
# 2. Remove Missing Values
# -----------------------------------------

df = df.dropna(subset=["complaint", "category"])


# -----------------------------------------
# 3. Input and Output
# -----------------------------------------

X = df["complaint"]
y = df["category"]


# -----------------------------------------
# 4. Train/Test Split
# -----------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)


print("\nTraining samples:", len(X_train))
print("Testing samples:", len(X_test))


# -----------------------------------------
# 5. Create ML Pipeline
# -----------------------------------------

model = Pipeline([
    
    (
        "tfidf",
        TfidfVectorizer(
            lowercase=True,
            stop_words="english",
            ngram_range=(1, 2),
            max_features=10000
        )
    ),

    (
        "classifier",
        LogisticRegression(
            max_iter=2000
        )
    )
])


# -----------------------------------------
# 6. Train
# -----------------------------------------

print("\nTraining category model...")

model.fit(X_train, y_train)


# -----------------------------------------
# 7. Prediction
# -----------------------------------------

y_pred = model.predict(X_test)


# -----------------------------------------
# 8. Evaluation
# -----------------------------------------

accuracy = accuracy_score(y_test, y_pred)

print("\nCategory Model Accuracy:")
print(accuracy)

print("\nClassification Report:")
print(classification_report(y_test, y_pred))


# -----------------------------------------
# 9. Confusion Matrix
# -----------------------------------------

print("\nConfusion Matrix:")

print(confusion_matrix(y_test, y_pred))


# -----------------------------------------
# 10. Save Model
# -----------------------------------------

joblib.dump(
    model,
    "models/category_model.pkl"
)

print("\nCategory model saved successfully!")
