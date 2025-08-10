from flask import Flask, request, jsonify
import pandas as pd
import joblib

app = Flask(__name__)
model = joblib.load("bigmart_qty_model.pkl")
df = pd.read_csv("train.csv")

@app.route("/predict", methods=["POST"])
def predict():
    data = request.json
    item_mrp = float(data["item_mrp"])
    stock = int(data.get("stock", 0))

    features = [[item_mrp]]  # Match your model input shape
    predicted_qty = int(round(model.predict(features)[0]))
    restock_needed = predicted_qty > stock

    return jsonify({
        "predicted_sales": predicted_qty,
        "stock": stock,
        "restock_needed": restock_needed
    })

if __name__ == "__main__":
    app.run(debug=True)
