import pandas as pd

def load_data(path):
    data = pd.read_csv(path)

    # Convert target
    data["Churn"] = data["Churn"].map({"Yes":1, "No":0})

    # Fix TotalCharges
    data["TotalCharges"] = pd.to_numeric(data["TotalCharges"], errors='coerce')
    data.fillna(0, inplace=True)

    # Drop ID
    data = data.drop("customerID", axis=1)

    # One-hot encoding
    data = pd.get_dummies(data)

    return data