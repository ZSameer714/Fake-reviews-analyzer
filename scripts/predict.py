# ===============================
# PREDICTION SCRIPT
# ===============================
import joblib
import pandas as pd
from scipy.sparse import hstack

# -------------------------------
# 1. LOAD TRAINED OBJECTS
# -------------------------------
model = joblib.load("models/fake_review_model.pkl")
tfidf = joblib.load("models/tfidf_vectorizer.pkl")
encoder = joblib.load("models/category_encoder.pkl")

# -------------------------------
# 2. NEW REVIEW (UNSEEN DATA)
# -------------------------------
new_data = pd.DataFrame({
    "category": ["Home_and_Kitchen_5"],
    "rating": [2.0],
    "text_": ["did't Love this product its bad"]
})

new_data['text_'] = new_data['text_'].str.lower()

# -------------------------------
# 3. FEATURE EXTRACTION (NO FIT!)
# -------------------------------
X_text = tfidf.transform(new_data['text_'])
X_category = encoder.transform(new_data[['category']])
X_rating = new_data[['rating']].values

X_new = hstack([X_text, X_category, X_rating])

# -------------------------------
# 4. PREDICTION
# -------------------------------
prediction = model.predict(X_new)
probability = model.predict_proba(X_new)

label_map = {1: "FAKE (CG)", 0: "GENUINE (OR)"}

print("Prediction:", label_map[prediction[0]])
print("Fake Probability:", probability[0][1])
