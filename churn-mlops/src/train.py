import os
import sys
import joblib
from preprocess import load_data
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

# Load data
data_path = sys.argv[1] if len(sys.argv) > 1 else "../data/Telco.csv"
data = load_data(data_path)

X = data.drop("Churn", axis=1)
y = data["Churn"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

model = RandomForestClassifier()
model.fit(X_train, y_train)

preds = model.predict(X_test)
acc = accuracy_score(y_test, preds)

print("Accuracy:", acc)

# 🔥 IMPORTANT PART
os.makedirs("outputs", exist_ok=True)
joblib.dump(model, "outputs/model.pkl")