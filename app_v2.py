# ===============================
# Fake News Detection Project - Simplified
# ===============================

import pandas as pd
import numpy as np
import re
import nltk
import sys

from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

print("Step 1: Downloading NLTK data...", flush=True)
nltk.download('stopwords', quiet=True)

print("Step 2: Loading CSV files...", flush=True)
fake = pd.read_csv('Fake.csv')
real = pd.read_csv('True.csv')
print(f"  - Loaded {len(fake)} fake news records", flush=True)
print(f"  - Loaded {len(real)} real news records", flush=True)

print("Step 3: Preparing data...", flush=True)
fake['label'] = 1
real['label'] = 0
data = pd.concat([fake, real], axis=0)
data = data[['text', 'label']]
data = data.sample(frac=1).reset_index(drop=True)

print("Step 4: Text preprocessing (this may take a minute)...", flush=True)
ps = PorterStemmer()
stop_words = set(stopwords.words('english'))

def clean_text(text):
    try:
        text = re.sub('[^a-zA-Z]', ' ', str(text))
        text = text.lower()
        words = text.split()
        words = [ps.stem(word) for word in words if word not in stop_words]
        return ' '.join(words)
    except:
        return ''

data['text'] = data['text'].apply(clean_text)

print("Step 5: Feature extraction with TF-IDF...", flush=True)
tfidf = TfidfVectorizer(max_features=5000)
X = tfidf.fit_transform(data['text']).toarray()
y = data['label']

print("Step 6: Train-Test split...", flush=True)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("Step 7: Training Naive Bayes model...", flush=True)
model = MultinomialNB()
model.fit(X_train, y_train)

print("Step 8: Evaluating model...", flush=True)
y_pred = model.predict(X_test)

print("\n" + "="*50)
print("MODEL RESULTS")
print("="*50)
print(f"\nAccuracy: {accuracy_score(y_test, y_pred):.4f}")
print(f"\nClassification Report:\n{classification_report(y_test, y_pred)}")
print(f"\nConfusion Matrix:\n{confusion_matrix(y_test, y_pred)}")

def predict_news(text):
    text = clean_text(text)
    vector = tfidf.transform([text]).toarray()
    prediction = model.predict(vector)[0]
    if prediction == 1:
        return "Fake News ❌"
    else:
        return "Real News ✅"

print("\n" + "="*50)
print("INTERACTIVE PREDICTION")
print("="*50)
while True:
    user_input = input("\nEnter news text (or type 'exit'): ")
    if user_input.lower() == 'exit':
        print("Exiting... Goodbye!")
        break
    result = predict_news(user_input)
    print(f"Prediction: {result}")
