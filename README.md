# 📰 AI Fake News Detection System

An AI-powered Fake News Detection System that combines Machine Learning, TF-IDF, GNews live news verification, and local Ollama AI analysis.

## 🚀 Features

- 🤖 Machine Learning based fake/real news classification
- 📊 Fake and Real probability
- 🌐 Live news verification using GNews API
- 📰 Related live news sources
- 🧠 Local AI analysis using Ollama
- ⚖️ Combined final verdict
- 📁 CSV batch prediction
- 🕒 Prediction history
- 📊 Model performance information
- 🎨 Streamlit web interface

## 🛠️ Technologies Used

- Python
- Streamlit
- Pandas
- Scikit-learn
- TF-IDF
- Logistic Regression
- Joblib
- GNews API
- Ollama
- Requests
- python-dotenv

## 🧠 Machine Learning

The system uses:

1. Text cleaning
2. TF-IDF Vectorization
3. Logistic Regression
4. Train/Test split

### Model Performance

- Accuracy: 98.96%
- Precision: 99%
- Recall: 99%
- F1 Score: 99%
- Test Articles: 8,980

## 🌐 Live Verification

The application uses the GNews API to search for related news articles.

The system does not consider the absence of a live article as proof that news is fake.

## 🧠 Local AI

Ollama is used for local AI-based evidence analysis.

This allows the project to perform AI analysis without depending on OpenAI API credits.

## 📁 Project Structure

```text
fake-news-detection/
│
├── dataset/
│
├── model/
│   ├── fake_news_model.pkl
│   └── tfidf_vectorizer.pkl
│
├── src/
│   ├── app.py
│   ├── verifier.py
│   └── ai_verifier.py
│
├── requirements.txt
├── README.md
└── .env