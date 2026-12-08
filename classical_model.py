import pandas as pd
import json

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    confusion_matrix,
    classification_report
)

df = pd.read_csv("data/texts.csv")

train = df[df["split"] == "train"]
valid = df[df["split"] == "validation"]
test = df[df["split"] == "test"]

# Fit vectorizer using training data only
vectorizer = TfidfVectorizer(
    ngram_range=(1, 2),
    max_features=3000
)

X_train = vectorizer.fit_transform(train["text"])
X_valid = vectorizer.transform(valid["text"])
X_test = vectorizer.transform(test["text"])

# Train model
model = LogisticRegression(max_iter=1000)
model.fit(X_train, train["label"])

# Validation predictions
valid_pred = model.predict(X_valid)

print("Validation accuracy:",
      accuracy_score(valid["label"], valid_pred))

# Test predictions
test_pred = model.predict(X_test)

print("\nTest Results")
print(classification_report(
    test["label"], test_pred, zero_division=0
))

print("Confusion Matrix:")
print(confusion_matrix(
    test["label"], test_pred,
    labels=["positive", "negative", "neutral"]
))

# Save predictions
result = test[["text_id", "text", "label"]].copy()
result["predicted_label"] = test_pred
result.to_csv("classical_predictions.csv", index=False)

print("\nPredictions saved successfully!")
import joblib

joblib.dump(model, "classical_model.joblib")
joblib.dump(vectorizer, "tfidf_vectorizer.joblib")

print("Classical model saved!")
from sklearn.metrics import confusion_matrix
import pandas as pd

cm = confusion_matrix(
    test["label"],
    test_pred,
    labels=["negative", "neutral", "positive"]
)

print("\nLogistic Regression Confusion Matrix:")
print(cm)

cm_df = pd.DataFrame(
    cm,
    index=["negative", "neutral", "positive"],
    columns=["negative", "neutral", "positive"]
)

cm_df.to_csv("classical_confusion_matrix.csv")

print("Confusion matrix saved!")