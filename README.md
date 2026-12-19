# COVID-19 Tweet Sentiment Analysis

Sentiment classification (Negative / Neutral / Positive) of COVID-19 tweets using three models: Simple RNN, BiLSTM and DistilBERT. The best model is deployed in a Streamlit app.

## Dataset
Corona NLP text classification dataset (Kaggle): `Corona_NLP_train.csv`, about 41k tweets. The original 5 classes were merged into 3 (Negative, Neutral, Positive).

## Results (test set, 20% split)

| Model | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| Simple RNN | 0.7824 | 0.7804 | 0.7824 | 0.7790 |
| BiLSTM | 0.8369 | 0.8378 | 0.8369 | 0.8363 |
| DistilBERT | 0.9068 | 0.9072 | 0.9068 | 0.9061 |

DistilBERT performs best because it is pre-trained on a large corpus and uses self-attention to build context-aware representations.

## Files
- `Sentiment_Analysis_LSTM_BERT.ipynb`: full pipeline (EDA, preprocessing, training, evaluation)
- `app.py`: Streamlit app
- `requirements.txt`: dependencies
- `cm_*.png`: confusion matrices
## App Screenshots

LSTM:

![LSTM prediction](app_lstm_1.jpg)
![LSTM probabilities](app_lstm_2.jpg)

Simple RNN:

![RNN prediction](app_rnn.jpg)

DistilBERT:

![DistilBERT prediction](app_bert.jpg)
## Run the app
The trained models are not included because of their size (about 290 MB). Download `saved_models` from: https://drive.google.com/file/d/1yb0aegYAAiL58xxdXekxLV6ysj8kZ4Xj/view?usp=sharing 

Place the `saved_models` folder next to `app.py`, then run (Python 3.12 recommended):

    pip install -r requirements.txt
    streamlit run app.py
