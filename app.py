import streamlit as st
import os
import pickle
import pandas as pd
import matplotlib.pyplot as plt
from src.preprocess import preprocess

# --------------------------
# Load Model & Data
# --------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "models", "bloom_classifier.pkl")
DATA_PATH = os.path.join(BASE_DIR, "data", "blooms_questions.csv")

with open(MODEL_PATH, "rb") as f:
    model, vectorizer = pickle.load(f)

data = pd.read_csv(DATA_PATH)

# --------------------------
# LEVEL MAPPING (ADD HERE ✅)
# --------------------------
LEVEL_MAP = {
    "Remember": 1,
    "Understand": 2,
    "Apply": 3,
    "Analyze": 4,
    "Evaluate": 5,
    "Create": 5
}

# --------------------------
# Page Title
# --------------------------
st.title("📘 Bloom's Taxonomy Classifier")

# --------------------------
# Prediction Function (UPDATED ✅)
# --------------------------
def predict_bloom(question):
    question_lower = question.lower()

    # Rule-based override
    if question_lower.startswith(("list", "define", "name")):
        return "Remember", LEVEL_MAP["Remember"]

    if question_lower.startswith(("explain", "describe", "summarize")):
        return "Understand", LEVEL_MAP["Understand"]

    if question_lower.startswith(("apply", "solve", "use", "implement")):
        return "Apply", LEVEL_MAP["Apply"]

    if question_lower.startswith(("compare", "differentiate", "analyze")):
        return "Analyze", LEVEL_MAP["Analyze"]

    if question_lower.startswith(("justify", "evaluate", "critique")):
        return "Evaluate", LEVEL_MAP["Evaluate"]

    if question_lower.startswith(("design", "develop", "create")):
        return "Create", LEVEL_MAP["Create"]

    # ML prediction
    cleaned = preprocess(question)
    vec = vectorizer.transform([cleaned])

    prediction = model.predict(vec)[0]
    level = LEVEL_MAP.get(prediction, "Unknown")

    return prediction, level


# --------------------------
# User Input
# --------------------------
question = st.text_input("Enter your question:")

# --------------------------
# Prediction Output (UPDATED ✅)
# --------------------------
if st.button("Predict"):

    if question.strip() == "":
        st.warning("Please enter a question.")
    else:
        prediction, level = predict_bloom(question)

        st.success(f"Predicted Bloom Level: {prediction}")
        st.info(f"Mapped Difficulty Level: Level {level}")

# --------------------------
# Dataset Distribution Graph
# --------------------------
st.subheader("📈 Bloom Level Distribution")

fig, ax = plt.subplots(figsize=(8, 5))
data['bloom_level'].value_counts().sort_index().plot(kind='bar', ax=ax)
plt.xticks(rotation=45)
plt.tight_layout()

st.pyplot(fig)