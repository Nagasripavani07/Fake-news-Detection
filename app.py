# ===============================
# Fake News Detection Project
# ===============================

import pandas as pd
import numpy as np
import re
import nltk

from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# Download stopwords
nltk.download('stopwords')

# ===============================
# 1. Load Dataset
# ===============================
# Replace with your dataset path
fake = pd.read_csv('Fake.csv', engine='python', on_bad_lines='skip')
real = pd.read_csv('True.csv', engine='python', on_bad_lines='skip')

fake['label'] = 1   # Fake = 1
real['label'] = 0   # Real = 0

data = pd.concat([fake, real], axis=0)
data = data[['text', 'label']]

# Shuffle dataset
data = data.sample(frac=1).reset_index(drop=True)

# ===============================
# 2. Preprocessing
# ===============================
ps = PorterStemmer()
stop_words = set(stopwords.words('english'))

def clean_text(text):
    text = re.sub('[^a-zA-Z]', ' ', text)
    text = text.lower()
    words = text.split()
    words = [ps.stem(word) for word in words if word not in stop_words]
    return ' '.join(words)

data['text'] = data['text'].apply(clean_text)

# ===============================
# 3. Feature Extraction (TF-IDF)
# ===============================
tfidf = TfidfVectorizer(max_features=5000)

X = tfidf.fit_transform(data['text']).toarray()
y = data['label']

# ===============================
# 4. Train-Test Split
# ===============================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ===============================
# 5. Model Training
# ===============================
model = MultinomialNB()
model.fit(X_train, y_train)

# ===============================
# 6. Evaluation
# ===============================
y_pred = model.predict(X_test)

print("\nAccuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))
print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))

# ===============================
# 7. Prediction Function
# ===============================
def predict_news(text):
    text = clean_text(text)
    vector = tfidf.transform([text]).toarray()
    prediction = model.predict(vector)[0]

    if prediction == 1:
        return "Fake News ❌"
    else:
        return "Real News ✅"

# ===============================
# 8. Test with Custom Input
# ===============================
while True:
    user_input = input("\nEnter news text (or type 'exit'): ")

    if user_input.lower() == 'exit':
        break

    result = predict_news(user_input)
    print("Prediction:", result)
