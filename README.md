# 🕵️ Fake Review Checker (ML-Based)

A Machine Learning–powered web application to classify product reviews as Genuine or Fake (CG) using text, rating, and product category, with a clean frontend built using Streamlit.

⚠️ This project focuses on practical ML behavior, not just accuracy — including uncertainty handling and input validation.

## 📌 Project Overview

- Fake reviews distort customer trust and business revenue.
This project builds an end-to-end ML system that:

- Learns fake review patterns from real datasets

- Predicts fake probability for new, unseen reviews

- Handles edge cases like generic or meaningless reviews

- Provides explainable, probabilistic outputs

## 🚀 Features

✅ ML-based Fake vs Genuine classification

✅ Uses Review Text + Rating + Product Category

✅ Cleaned & normalized category handling (no _5 suffixes)

✅ Probability-based decision logic

✅ Uncertain state (human verification recommended)

✅ Rule-based gibberish detection

✅ Interactive Streamlit frontend

## 🧠 Machine Learning Details
### Model

- Logistic Regression

- Feature Engineering

- Text → TF-IDF Vectorization

- Category → One-Hot Encoding

- Rating → Numeric feature

### Labels

- CG → Fake Review (1)

- OR → Genuine Review (0)

```bash
📂 Project Structure
Fake-Review-Checker/
│
├── app.py                     # Streamlit frontend
├── train_model.py              # Model training script
├── reviews.csv                 # Training dataset
│
├── models/
│   ├── fake_review_model.pkl
│   ├── tfidf_vectorizer.pkl
│   └── category_encoder.pkl
│
├── README.md
```
##  🧾 Supported Product Categories

- Sports_and_Outdoors

- Electronics

- Movies_and_TV

- Tools_and_Home_Improvement

- Kindle_Store

- Books

- Toys_and_Games

- Clothing_Shoes_and_Jewelry

- Pet_Supplies

## ⚙️ Installation & Setup
```bash
1️⃣ Clone the Repository
git clone https://github.com/your-username/Fake-Review-Checker.git
cd Fake-Review-Checker

2️⃣ Install Dependencies
pip install -r requirements.txt
```

(Or manually)
```bash
pip install streamlit scikit-learn pandas scipy joblib
```
## 🏋️‍♂️ Train the Model (One-Time)
```bash
python train_model.py
```

This generates:

fake_review_model.pkl

tfidf_vectorizer.pkl

category_encoder.pkl

## 🌐 Run the Web App
```bash
python -m streamlit run app.py
```

Open in browser:

http://localhost:8501

## 🖥️ How the Prediction Works

- User enters:

- Product Category (dropdown)

- Rating (slider)

- Review Text

- System validates input:

- Blocks meaningless / random text

- ML model predicts fake probability

### Final output:

✅ Genuine

🚨 Fake

⚠️ Uncertain (human review needed)

## 🧑‍💻 Author
```bash
3rd Year AI & ML Student
Aspiring Machine Learning Engineer
```