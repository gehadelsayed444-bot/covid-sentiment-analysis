import json
import pickle
import re

import nltk
import numpy as np
import streamlit as st

MODELS_DIR = "saved_models"
BERT_DIR = f"{MODELS_DIR}/bert_sentiment_model"

for pkg in ["stopwords", "wordnet", "omw-1.4", "punkt", "punkt_tab"]:
    nltk.download(pkg, quiet=True)

import contractions
import emoji
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize

KEEP_WORDS = {"not", "no", "nor", "never"}
STOP_WORDS = set(stopwords.words("english")) - KEEP_WORDS
LEMMATIZER = WordNetLemmatizer()


def preprocess_text(text: str) -> str:
    # Same cleaning function used in the notebook for RNN/LSTM
    text = str(text).lower()
    text = re.sub(r"http\S+|www\.\S+", " ", text)
    text = re.sub(r"<.*?>", " ", text)
    text = re.sub(r"@\w+", " ", text)
    text = emoji.demojize(text, delimiters=(" ", " ")).replace("_", " ")
    text = contractions.fix(text)
    text = text.replace("#", "")
    text = re.sub(r"[^a-z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    tokens = word_tokenize(text)
    tokens = [t for t in tokens if t not in STOP_WORDS]
    tokens = [LEMMATIZER.lemmatize(t) for t in tokens]
    return " ".join(tokens)


def light_clean(text: str) -> str:
    # Light cleaning for BERT/DistilBERT
    text = str(text)
    text = re.sub(r"http\S+|www\.\S+", " ", text)
    text = re.sub(r"@\w+", " ", text)
    text = text.replace("#", "")
    return re.sub(r"\s+", " ", text).strip()


@st.cache_resource
def load_label_encoder():
    with open(f"{MODELS_DIR}/label_encoder.pkl", "rb") as f:
        return pickle.load(f)


@st.cache_resource
def load_keras_assets(model_file: str):
    import tensorflow as tf

    model = tf.keras.models.load_model(f"{MODELS_DIR}/{model_file}")
    with open(f"{MODELS_DIR}/keras_tokenizer.pkl", "rb") as f:
        tokenizer = pickle.load(f)
    with open(f"{MODELS_DIR}/sequence_config.json") as f:
        max_len = json.load(f)["max_len"]
    return model, tokenizer, max_len


@st.cache_resource
def load_bert_assets():
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(BERT_DIR)
    model = AutoModelForSequenceClassification.from_pretrained(BERT_DIR)
    model.eval()
    return model, tokenizer


def predict_keras(text, model_file):
    from tensorflow.keras.preprocessing.sequence import pad_sequences

    model, tokenizer, max_len = load_keras_assets(model_file)
    cleaned = preprocess_text(text)
    seq = tokenizer.texts_to_sequences([cleaned])
    padded = pad_sequences(seq, maxlen=max_len, padding="post", truncating="post")
    return model.predict(padded, verbose=0)[0]


def predict_bert(text):
    import torch

    model, tokenizer = load_bert_assets()
    inputs = tokenizer(light_clean(text), return_tensors="pt", truncation=True, max_length=128)
    with torch.no_grad():
        logits = model(**inputs).logits
    return torch.softmax(logits, dim=-1)[0].numpy()


st.set_page_config(page_title="COVID-19 Tweet Sentiment", page_icon="🦠")
st.title("COVID-19 Tweet Sentiment Analysis")
st.write("Enter a tweet, choose a model, and click Predict.")

text = st.text_area("Tweet / text", height=150, placeholder="Type or paste a tweet here...")
model_choice = st.selectbox("Model", ["LSTM", "RNN", "BERT/DistilBERT"])

if st.button("Predict"):
    if not text.strip():
        st.warning("Please enter some text first.")
    else:
        try:
            encoder = load_label_encoder()
            with st.spinner("Predicting..."):
                if model_choice == "LSTM":
                    probs = predict_keras(text, "lstm_model.keras")
                elif model_choice == "RNN":
                    probs = predict_keras(text, "rnn_model.keras")
                else:
                    probs = predict_bert(text)

            classes = list(encoder.classes_)
            idx = int(np.argmax(probs))
            st.subheader(f"Predicted sentiment: {classes[idx]}")
            st.metric("Confidence", f"{probs[idx] * 100:.2f}%")
            st.write("Class probabilities")
            st.bar_chart({c: float(p) for c, p in zip(classes, probs)})
            for c, p in zip(classes, probs):
                st.write(f"- {c}: {p * 100:.2f}%")
        except Exception as e:
            st.error(f"Could not run prediction: {e}")
