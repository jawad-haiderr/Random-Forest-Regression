Random Forest Regressor – California Housing Price Prediction

This project applies a Random Forest Regressor to predict Median House Value using the California Housing dataset from scikit-learn.

I previously trained models using Ridge Regression and Polynomial Ridge Regression, but Random Forest was added because it captures non-linear relationships more effectively and typically achieves better R² and lower RMSE.

Steps Performed
1. Load Dataset

Used `fetch_california_housing()` to load numerical features and the target variable `MedHouseVal`.

2. Train–Test Split

Split into training and testing sets (80/20).

3. Feature Scaling

Applied `StandardScaler` for consistent model performance.

4. Model Training (Random Forest Regressor)

* Trained a Random Forest model with:

   `n_estimators = 300`
   `max_depth = None`
   `random_state = 42`
   `n_jobs = -1`
    These parameters help the model capture complex patterns and improve prediction stability.

5. Model Evaluation

  a) R² Score
  
  b) Root Mean Squared Error (RMSE)

Results

Random Forest improved the predictive performance due to its ability to model non-linear patterns, interactions, and feature importance naturally.
It outperformed linear models in both R² and RMSE.
