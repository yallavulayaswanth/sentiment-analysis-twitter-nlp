import streamlit as st
import numpy as np
import pandas as pd
import joblib
import json

from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.preprocessing.text import tokenizer_from_json

st.set_page_config(page_title="BrandPulse AI", page_icon="📊")

@st.cache_resource
def load_models():
    lstm = load_model("lstm_sentiment.keras")
    classical = joblib.load("classical_model.joblib")
    vectorizer = joblib.load("tfidf_vectorizer.joblib")
    encoder = joblib.load("label_encoder.joblib")

    with open("tokenizer.json") as f:
        tokenizer = tokenizer_from_json(f.read())

    return lstm, classical, vectorizer, encoder, tokenizer

lstm, classical, vectorizer, encoder, tokenizer = load_models()

st.title("📊 BrandPulse AI")
st.subheader("Twitter Sentiment Analysis Dashboard")

st.write("Analyze text using Machine Learning and Deep Learning.")

text = st.text_area("Enter your text here:")

if st.button("Analyze Sentiment"):
    if text.strip():
        # Logistic Regression prediction
        X = vectorizer.transform([text])
        classical_prob = classical.predict_proba(X)[0]
        classical_label = classical.classes_[np.argmax(classical_prob)]

        # LSTM prediction
        sequence = tokenizer.texts_to_sequences([text])
        padded = pad_sequences(sequence, maxlen=50)
        lstm_prob = lstm.predict(padded, verbose=0)[0]

        lstm_label = encoder.inverse_transform(
            [np.argmax(lstm_prob)]
        )[0]

        st.success("Analysis completed!")

        col1, col2 = st.columns(2)

        with col1:
            st.subheader("Logistic Regression")
            st.write(classical_label.title())
            st.metric(
                "Confidence",
                f"{np.max(classical_prob)*100:.2f}%"
            )

        with col2:
            st.subheader("LSTM")
            st.write(lstm_label.title())
            st.metric(
                "Confidence",
                f"{np.max(lstm_prob)*100:.2f}%"
            )

        st.subheader("LSTM Sentiment Probabilities")

        chart = pd.DataFrame({
            "Sentiment": encoder.classes_,
            "Probability": lstm_prob
        })

        st.bar_chart(
            chart.set_index("Sentiment")
        )

    else:
        st.warning("Please enter some text.")

st.divider()

st.subheader("Model Performance Comparison")

comparison = pd.DataFrame({
    "Model": ["Logistic Regression", "LSTM"],
    "Accuracy": [0.4167, 0.50],
    "Macro F1": [0.33, 0.41]
})

st.dataframe(comparison, use_container_width=True)

st.caption("BrandPulse AI | Sentiment Analysis Project")