# ===============================
# TRAINING SCRIPT (CLEAN CATEGORY VERSION)
# ===============================

import pandas as pd
import joblib
from scipy.sparse import hstack

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report

# ===============================
# 1. LOAD DATA
# ===============================
df = pd.read_csv("data/fake reviews dataset.csv")
df = df.dropna()

# ===============================
# 2. CLEAN DATA
# ===============================
# Lowercase text
df['text_'] = df['text_'].str.lower()

# Convert labels
df['label'] = df['label'].map({
    'CG': 1,   # Fake
    'OR': 0    # Genuine
})

# ---- REMOVE _5 FROM CATEGORY FOREVER ----
df['category'] = df['category'].str.replace(r'_5$', '', regex=True)

print("Unique Categories After Cleaning:")
print(df['category'].unique())

# ===============================
# 3. FEATURE EXTRACTION
# ===============================

# ---- TEXT ----
tfidf = TfidfVectorizer(
    stop_words='english',
    max_features=5000
)
X_text = tfidf.fit_transform(df['text_'])

# ---- CATEGORY ----
encoder = OneHotEncoder(
    sparse_output=False,
    handle_unknown='ignore'
)
X_category = encoder.fit_transform(df[['category']])

# ---- RATING ----
X_rating = df[['rating']].values

# ---- COMBINE ----
X = hstack([X_text, X_category, X_rating])
y = df['label']

print("Final Feature Shape:", X.shape)

# ===============================
# 4. TRAIN-TEST SPLIT
# ===============================
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# ===============================
# 5. TRAIN MODEL
# ===============================
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

# ===============================
# 6. EVALUATION
# ===============================
print("\nMODEL PERFORMANCE:\n")
print(classification_report(y_test, model.predict(X_test)))

# ===============================
# 7. SAVE MODEL & ENCODERS
# ===============================
joblib.dump(model, "models/fake_review_model.pkl")
joblib.dump(tfidf, "models/tfidf_vectorizer.pkl")
joblib.dump(encoder, "models/category_encoder.pkl")

print("\n✅ Training completed and model saved successfully!")
