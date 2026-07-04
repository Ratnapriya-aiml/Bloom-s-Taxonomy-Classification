import os
import pandas as pd
import pickle
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from src.preprocess import preprocess

# ------------------------
# Paths
# ------------------------
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(BASE_DIR, "data", "blooms_questions.csv")
MODEL_DIR = os.path.join(BASE_DIR, "models")
MODEL_PATH = os.path.join(MODEL_DIR, "bloom_classifier.pkl")

# Ensure models folder exists
os.makedirs(MODEL_DIR, exist_ok=True)

# ------------------------
# Load and preprocess data
# ------------------------
print("Loading data from:", DATA_PATH)
data = pd.read_csv(DATA_PATH)

# Make sure you check the column name in your CSV
print("Columns in CSV:", data.columns)  # <-- helps debug
y_column = 'bloom_level'  # <-- change to match your CSV
if y_column not in data.columns:
    raise ValueError(f"Column '{y_column}' not found in CSV. Please check column names.")

data['cleaned'] = data['question'].apply(preprocess)

# ------------------------
# Features and labels
# ------------------------
vectorizer = TfidfVectorizer(
    ngram_range=(1,2),
    stop_words='english'
)

X = vectorizer.fit_transform(data['cleaned'])
y = data[y_column]

# ------------------------
# Train/test split
# ------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ------------------------
# Train model
# ------------------------
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

# ------------------------
# Evaluate
# ------------------------
y_pred = model.predict(X_test)
print("Accuracy:", accuracy_score(y_test, y_pred))

# ------------------------
# Save model + vectorizer
# ------------------------
with open(MODEL_PATH, "wb") as f:
    pickle.dump((model, vectorizer), f)

print("Model and vectorizer saved to:", MODEL_PATH)
