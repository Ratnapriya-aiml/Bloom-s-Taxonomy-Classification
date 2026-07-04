import os
import pickle
from src.preprocess import preprocess

# ------------------------
# Paths
# ------------------------
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(BASE_DIR, "models", "bloom_classifier.pkl")

# ------------------------
# Load model + vectorizer
# ------------------------
with open(MODEL_PATH, "rb") as f:
    model, vectorizer = pickle.load(f)


# ------------------------
# Prediction function
# ------------------------
def predict_bloom(question: str) -> str:

    question_lower = question.lower()

    # Rule-based override
    if question_lower.startswith(("list", "define", "name","identify","recall","state")):
        return "Remember"

    if question_lower.startswith(("explain", "describe", "summarize")):
        return "Understand"

    if question_lower.startswith(("apply", "solve", "use", "implement","train","build")):
        return "Apply"

    if question_lower.startswith(("compare", "differentiate", "analyze")):
        return "Analyze"

    if question_lower.startswith(("justify", "evaluate", "critique")):
        return "Evaluate"

    if question_lower.startswith(("design", "develop", "create")):
        return "Create"

    # ML prediction
    cleaned = preprocess(question)
    vec = vectorizer.transform([cleaned])
    prediction = model.predict(vec)
    return prediction[0]


# ------------------------
# Quick test
# ------------------------
if __name__ == "__main__":
    q = "create a flow chart of classification in ML"
    print("Question:", q)
    print("Predicted Bloom Level:", predict_bloom(q))
