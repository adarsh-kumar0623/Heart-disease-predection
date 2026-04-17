# train.py
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
import joblib

# 1. CSV load karo
data = pd.read_csv("ml/data/heart.csv")

# 2. X (features) aur y (label) alag karo
X = data.drop("target", axis=1)
y = data["target"]

# 3. Train/test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 4. Model train karo
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

# 5. Accuracy check
y_pred = model.predict(X_test)
acc = accuracy_score(y_test, y_pred)
print(f"✅ Model trained successfully! Accuracy: {acc:.2f}")

# 6. Model save karo
joblib.dump(model, "api/model.joblib")
print("📂 Model saved as api/model.joblib")
