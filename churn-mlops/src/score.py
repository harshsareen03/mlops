import json
import joblib
import numpy as np

# Global model variable
model = None

def init():
    global model
    # Load model from Azure mounted path
    model_path = "model.pkl"
    model = joblib.load(model_path)

def run(raw_data):
    try:
        # Convert JSON input to numpy array
        data = json.loads(raw_data)

        # Expecting: {"data": [[...features...]]}
        inputs = np.array(data["data"])

        # Predict
        predictions = model.predict(inputs)

        return {
            "predictions": predictions.tolist()
        }

    except Exception as e:
        return {"error": str(e)}