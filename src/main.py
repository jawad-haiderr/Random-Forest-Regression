# -------------------------------------------
# RANDOM FOREST REGRESSOR ON CALIFORNIA HOUSING DATA
# -------------------------------------------

import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_squared_error
from sklearn.preprocessing import StandardScaler


housing = fetch_california_housing(as_frame=True)
housing_data = housing.frame

print("Dataset shape:", housing_data.shape)
print(housing_data.head())

X = housing_data.drop("MedHouseVal", axis=1)
y = housing_data["MedHouseVal"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Why Random Forest?
# - Handles non-linear relationships automatically
# - Handles feature interactions without polynomial features
# - Reduces variance by averaging many decision trees
# - Works very well on tabular datasets like California Housing

rf = RandomForestRegressor(
    n_estimators=300,      # more trees → more stable performance
    max_depth=None,        # allow trees to grow fully
    min_samples_split=2,
    min_samples_leaf=1,
    random_state=42,
    n_jobs=-1              # use all CPU cores
)
rf.fit(X_train_scaled, y_train)

y_pred = rf.predict(X_test_scaled)


r2 = r2_score(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))

print("\n--- Random Forest Performance ---")
print(f"R² = {r2:.3f} | RMSE = {rmse:.3f}")

importances = rf.feature_importances_
features = X.columns

plt.figure(figsize=(10, 6))
plt.barh(features, importances)
plt.xlabel("Feature Importance")
plt.title("Random Forest Regressor - Feature Importance")
plt.tight_layout()
plt.savefig("feature_importance_rf.png")
plt.show()