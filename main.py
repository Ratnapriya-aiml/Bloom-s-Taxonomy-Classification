from src.predict import predict_bloom
from src.similarity import find_similar_questions

q = "create a flow chart of classification in ML"
print("Question:", q)
print("Predicted Bloom Level:", predict_bloom(q))

print("\nSimilar Questions:")
for ques, score in find_similar_questions(q):
    print(f"- {ques} (Score: {score:.2f})")
