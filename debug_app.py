print("Starting Fake News Detection Project")

try:
    import pandas as pd
    print("✓ Pandas imported")
except Exception as e:
    print(f"✗ Error importing pandas: {e}")

try:
    import numpy as np
    print("✓ Numpy imported")
except Exception as e:
    print(f"✗ Error importing numpy: {e}")

try:
    import re
    print("✓ Re module imported")
except Exception as e:
    print(f"✗ Error importing re: {e}")

try:
    import nltk
    print("✓ NLTK imported")
except Exception as e:
    print(f"✗ Error importing nltk: {e}")

try:
    from nltk.corpus import stopwords
    print("✓ NLTK stopwords corpus imported")
except Exception as e:
    print(f"✗ Error importing stopwords: {e}")

try:
    from nltk.stem import PorterStemmer
    print("✓ PorterStemmer imported")
except Exception as e:
    print(f"✗ Error importing PorterStemmer: {e}")

try:
    from sklearn.model_selection import train_test_split
    print("✓ sklearn train_test_split imported")
except Exception as e:
    print(f"✗ Error importing train_test_split: {e}")

try:
    from sklearn.feature_extraction.text import TfidfVectorizer
    print("✓ TfidfVectorizer imported")
except Exception as e:
    print(f"✗ Error importing TfidfVectorizer: {e}")

try:
    from sklearn.naive_bayes import MultinomialNB
    print("✓ MultinomialNB imported")
except Exception as e:
    print(f"✗ Error importing MultinomialNB: {e}")

print("\nAttempting to load CSV files...")
try:
    fake = pd.read_csv('Fake.csv')
    print(f"✓ Fake.csv loaded: {fake.shape}")
except Exception as e:
    print(f"✗ Error loading Fake.csv: {e}")

try:
    real = pd.read_csv('True.csv')
    print(f"✓ True.csv loaded: {real.shape}")
except Exception as e:
    print(f"✗ Error loading True.csv: {e}")

print("\nRunning original app.py...")
exec(open('app.py').read())
