# Sentiment-analysis-on-movie

# 🎬 Sentiment Analysis on Movie Reviews
> Binary sentiment classifier on the IMDB dataset using LSTM .

![Python](https://img.shields.io/badge/Python-3.10-blue)
![Keras](https://img.shields.io/badge/Keras-LSTM-red)
![Dataset](https://img.shields.io/badge/Dataset-IMDB%2050k-green)

---

## 📌 Problem Statement
Classify movie reviews as **Positive** or **Negative** using deep learning and machine learning approaches. Compare model performance and identify the best approach for sequence-based text data.

---

## 📂 Dataset
- **Source:** [IMDB Dataset — Kaggle](https://www.kaggle.com/datasets/lakshmi25npathi/imdb-dataset-of-50k-movie-reviews)
- **Size:** 50,000 reviews (25k train / 25k test)
- **Classes:** Positive (1), Negative (0) — perfectly balanced

---

## 🛠️ Models Used

| Model | Approach | Accuracy |
|---|---|---|
| TF-IDF + LogisticRegression  | Baseline | ~89% |
| Bidirectional LSTM | Deep Learning | ~86,9% | 

> Replace with your actual results after running the notebooks.

---

## 🧠 Methodology

### 1. Preprocessing
- Lowercasing, HTML tag removal, punctuation cleaning
- Tokenization and padding (max length = 200)
- GloVe 100d pre-trained word embeddings for LSTM

### 2. Baseline — TF-IDF + SVM
- TF-IDF vectorizer (unigram + bigram, max 50,000 features)


### 3. BiLSTM Model
- Embedding layer (GloVe 100d, frozen)
- 2×  LSTM layers (64 units)
- Dropout (0.2) + Dense(1, sigmoid)
- Optimizer: Adam 

---

## 📊 Results

```
Classification Report — LogisticRegression
 
              precision    recall  f1-score   support

           0       0.91      0.88      0.89      4961
           1       0.89      0.91      0.90      5039

    accuracy                           0.90     10000
   macro avg       0.90      0.90      0.90     10000
weighted avg       0.90      0.90      0.90     10000
```

---



---

## ⚙️ How to Run

```bash
# Clone the repo
git clone https://github.com/yourname/sentiment-analysis-lstm-svm.git
cd sentiment-analysis-lstm-svm

# Install dependencies
pip install -r requirements.txt

# Run notebooks in order
jupyter notebook notebooks/
```

---

## 📦 Requirements

```
tensorflow==2.13.0
scikit-learn==1.3.0
pandas==2.0.3
numpy==1.24.0
matplotlib==3.7.2
```

---



## 🔗 References
- [IMDB Dataset — Kaggle](https://www.kaggle.com/datasets/lakshmi25npathi/imdb-dataset-of-50k-movie-reviews)

