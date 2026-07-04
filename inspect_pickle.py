import pickle
from pprint import pprint  # pretty print for nicer output

# Path to your model
pickle_path = "models/bloom_classifier.pkl"

# Load the pickle file
with open(pickle_path, "rb") as f:
    model, vectorizer = pickle.load(f)

# Inspect
print("Model object:")
print(model)

print("\nVectorizer object:")
print(vectorizer)

# Optional: show feature names
print("\nSample TF-IDF features:")
print(vectorizer.get_feature_names_out()[:20])
