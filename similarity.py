import os
import pandas as pd
import pickle
from sklearn.metrics.pairwise import cosine_similarity
from src.preprocess import preprocess

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(BASE_DIR, "data", "blooms_questions.csv")
MODEL_PATH = os.path.join(BASE_DIR, "models", "bloom_classifier.pkl")

data = pd.read_csv(DATA_PATH)
data['cleaned'] = data['question'].apply(preprocess)

with open(MODEL_PATH, "rb") as f:
    model, vectorizer = pickle.load(f)

X = vectorizer.transform(data['cleaned'])

def find_similar_questions(question, top_n=3):
    cleaned = preprocess(question)
    vec = vectorizer.transform([cleaned])
    scores = cosine_similarity(vec, X)[0]
    top_idx = scores.argsort()[-top_n:][::-1]
    return [(data.iloc[i]['question'], scores[i]) for i in top_idx]
