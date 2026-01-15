import streamlit as st
import pandas as pd
import joblib
import re
from scipy.sparse import hstack

# ===============================
# LOAD MODEL & ENCODERS
# ===============================
model = joblib.load("models/fake_review_model.pkl")
tfidf = joblib.load("models/tfidf_vectorizer.pkl")
encoder = joblib.load("models/category_encoder.pkl")

# ===============================
# APP CONFIG
# ===============================
st.set_page_config(page_title="Fake Review Checker", layout="centered")

st.title("🕵️ Fake Review Checker")
st.write("Check whether a review is **Genuine** or **Fake (CG)** using ML")

# ===============================
# USER INPUTS
# ===============================
CATEGORIES = [
    "Sports_and_Outdoors",
    "Electronics",
    "Movies_and_TV",
    "Tools_and_Home_Improvement",
    "Kindle_Store",
    "Books",
    "Toys_and_Games",
    "Clothing_Shoes_and_Jewelry",
    "Pet_Supplies"
]

category = st.selectbox("📦 Product Category", CATEGORIES)

rating = st.slider(
    "⭐ Rating",
    min_value=1.0,
    max_value=5.0,
    step=0.5,
    value=3.0
)

review_text = st.text_area("📝 Review Text")

# ===============================
# GIBBERISH DETECTION FUNCTION
# ===============================
def is_gibberish(text):
    if len(text.strip()) < 10:
        return True

    words = re.findall(r"[a-zA-Z]{3,}", text)
    if len(words) < 2:
        return True

    return False

# ===============================
# PREDICTION BUTTON
# ===============================
if st.button("🔍 Check Review"):

    # ---- Input validation ----
    if not review_text.strip():
        st.error("🚨 Please enter review text.")
        st.stop()

    # ---- Gibberish detection ----
    if is_gibberish(review_text):
        st.error("🚨 Invalid review text (random or meaningless input detected).")
        st.stop()

    # ---- Create DataFrame ----
    new_data = pd.DataFrame({
        "category": [category],
        "rating": [rating],
        "text_": [review_text.lower()]
    })

    # ---- Feature extraction (NO FIT!) ----
    X_text = tfidf.transform(new_data['text_'])
    X_category = encoder.transform(new_data[['category']])
    X_rating = new_data[['rating']].values

    X_final = hstack([X_text, X_category, X_rating])

    # ---- Predict probability ----
    fake_prob = model.predict_proba(X_final)[0][1]

    # ===============================
    # DECISION LOGIC (IMPORTANT)
    # ===============================
    if fake_prob < 0.30:
        st.success("✅ This review is likely **GENUINE (OR)**")
    elif fake_prob > 0.70:
        st.error("🚨 This review is likely **FAKE (CG)**")
    else:
        st.warning("⚠️ **Uncertain Review** — needs human verification")

    st.write(f"**Fake Probability:** `{fake_prob:.2f}`")
