import pandas as pd
import matplotlib.pyplot as plt
import os

# Proper path handling
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(BASE_DIR, "data", "blooms_questions.csv")

data = pd.read_csv(DATA_PATH)

# Increase figure size
plt.figure(figsize=(10, 6))

# Plot
data['bloom_level'].value_counts().plot(kind='bar')

# Improve formatting
plt.title("Bloom's Taxonomy Distribution", fontsize=14)
plt.xlabel("Bloom Level", fontsize=12)
plt.ylabel("Count", fontsize=12)

# Rotate X labels
plt.xticks(rotation=45, fontsize=11)

# Adjust layout to avoid cutting labels
plt.tight_layout()

plt.show()
