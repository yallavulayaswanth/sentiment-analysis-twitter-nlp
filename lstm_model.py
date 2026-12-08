import pandas as pd
import numpy as np
import json

from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, LSTM, Dense, Dropout
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, accuracy_score
import joblib

# Load dataset
df = pd.read_csv("data/texts.csv")

train = df[df["split"] == "train"]
valid = df[df["split"] == "validation"]
test = df[df["split"] == "test"]

# Encode labels
encoder = LabelEncoder()
y_train = encoder.fit_transform(train["label"])
y_valid = encoder.transform(valid["label"])
y_test = encoder.transform(test["label"])

# Tokenization
tokenizer = Tokenizer(num_words=5000, oov_token="<OOV>")
tokenizer.fit_on_texts(train["text"])

X_train = pad_sequences(
    tokenizer.texts_to_sequences(train["text"]),
    maxlen=50
)

X_valid = pad_sequences(
    tokenizer.texts_to_sequences(valid["text"]),
    maxlen=50
)

X_test = pad_sequences(
    tokenizer.texts_to_sequences(test["text"]),
    maxlen=50
)

# Build LSTM model
model = Sequential([
    Embedding(5000, 64),
    LSTM(32),
    Dropout(0.3),
    Dense(3, activation="softmax")
])

model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

# Train
model.fit(
    X_train, y_train,
    validation_data=(X_valid, y_valid),
    epochs=15,
    batch_size=8,
    verbose=1
)

# Evaluate
predictions = np.argmax(model.predict(X_test), axis=1)

print("\nLSTM Test Results")
print("Accuracy:", accuracy_score(y_test, predictions))

print(classification_report(
    y_test,
    predictions,
    labels=[0, 1, 2],
    target_names=encoder.classes_,
    zero_division=0
))
from sklearn.metrics import confusion_matrix

# Generate confusion matrix
cm = confusion_matrix(
    y_test,
    predictions,
    labels=np.arange(len(encoder.classes_))
)

print("\nLSTM Confusion Matrix:")
print(cm)

# Save confusion matrix
cm_df = pd.DataFrame(
    cm,
    index=encoder.classes_,
    columns=encoder.classes_
)

cm_df.to_csv("lstm_confusion_matrix.csv")

# Save test predictions
results = test[["text_id", "text", "label"]].copy()

results["predicted_label"] = encoder.inverse_transform(
    predictions
)

results.to_csv("lstm_predictions.csv", index=False)

print("Evaluation files saved!")
# Save model and supporting files
model.save("lstm_sentiment.keras")
joblib.dump(encoder, "label_encoder.joblib")

with open("tokenizer.json", "w") as f:
    f.write(tokenizer.to_json())

print("LSTM model saved successfully!")