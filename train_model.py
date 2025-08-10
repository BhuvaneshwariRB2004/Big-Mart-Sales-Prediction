# train_model.py

import pandas as pd
import numpy as np
import joblib
from sklearn.preprocessing import OrdinalEncoder
from xgboost import XGBRFRegressor
import datetime as dt

# 1. Load raw data
data = pd.read_csv("train.csv")

# 2. Compute Outlet_Age
current_year = dt.datetime.today().year
data['Outlet_Age'] = current_year - data['Outlet_Establishment_Year']

# 3. Handle missing or unnecessary columns
#    - Drop Item_Weight and Item_Visibility (we interpolated or dropped them earlier)
#    - Drop Outlet_Establishment_Year since we now have Outlet_Age
data = data.drop(['Item_Weight', 'Item_Visibility', 'Outlet_Establishment_Year'], axis=1)

# 4. Clean up Item_Fat_Content if needed
data.replace({'Item_Fat_Content': {'Low Fat': 'LF', 'low fat': 'LF', 'reg': 'Regular'}}, inplace=True)

# 5. Encode categorical features using OrdinalEncoder
encoder = OrdinalEncoder()
for col in ["Item_Fat_Content", "Item_Type", "Outlet_Identifier", "Outlet_Size", "Outlet_Type"]:
    data[col] = encoder.fit_transform(data[[col]])

# 6. Prepare feature matrix X and target vector y
#    - Drop columns that are not used as features:
#      * Item_Outlet_Sales (target)
#      * Item_Identifier (ID, not predictive)
#      * Outlet_Location_Type (not used)
X = data.drop(['Item_Outlet_Sales', 'Item_Identifier', 'Outlet_Location_Type'], axis=1)
y = data['Item_Outlet_Sales']

# 7. Train XGBoost Random Forest Regressor
model = XGBRFRegressor(n_estimators=100, random_state=42)
model.fit(X, y)

# 8. Save the trained model to a file
joblib.dump(model, "bigmart_model.pkl")
print("Revenue model saved to bigmart_model.pkl")
