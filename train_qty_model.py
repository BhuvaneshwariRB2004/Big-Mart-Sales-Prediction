# train_qty_model.py

import pandas as pd
import numpy as np
import joblib
from sklearn.preprocessing import OrdinalEncoder
from sklearn.model_selection import train_test_split
from xgboost import XGBRFRegressor
import datetime as dt

# 1. Load raw data
data = pd.read_csv("train.csv")

# 2. Compute Outlet_Age
current_year = dt.datetime.today().year
data['Outlet_Age'] = current_year - data['Outlet_Establishment_Year']

# 3. Approximate Quantity_Sold = Item_Outlet_Sales / Item_MRP
data["Quantity_Sold"] = data["Item_Outlet_Sales"] / data["Item_MRP"]

# 4. Drop columns not used for features (including original revenue)
data = data.drop(
    ["Item_Weight", "Item_Visibility", "Outlet_Establishment_Year", "Item_Outlet_Sales"],
    axis=1
)

# 5. Encode categorical features
encoder = OrdinalEncoder()
for col in ["Item_Fat_Content", "Item_Type", "Outlet_Identifier", "Outlet_Size", "Outlet_Type"]:
    data[col] = encoder.fit_transform(data[[col]])

# 6. Define X_qty (features) and y_qty (target)
y_qty = data["Quantity_Sold"]
X_qty = data.drop(["Quantity_Sold", "Item_Identifier", "Outlet_Location_Type"], axis=1)

# 7. (Optional) Split into train/test sets to compute RMSE or debug
X_train, X_test, y_train, y_test = train_test_split(X_qty, y_qty, test_size=0.2, random_state=42)

# 8. Train XGBoost Regressor on quantity
qty_model = XGBRFRegressor(n_estimators=100, random_state=42)
qty_model.fit(X_train, y_train)

# 9. (Optional) Print validation RMSE
from sklearn.metrics import mean_squared_error
y_pred = qty_model.predict(X_test)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
print(f"Quantity model RMSE: {rmse:.2f}")

# 10. Save the trained quantity model
joblib.dump(qty_model, "bigmart_qty_model.pkl")
print("Quantity model saved to bigmart_qty_model.pkl")
