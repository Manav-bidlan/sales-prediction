import pandas as pd
import joblib
import os

BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "sales_prediction_model_v2.joblib")

# All 24 features the model was trained on — used for input validation
EXPECTED_FEATURES = [
    "stock", "price",
    "sales_lag_1", "sales_lag_7", "sales_lag_14",
    "rolling_mean_7", "rolling_mean_14", "rolling_std_7",
    "stock_lag_1", "price_lag_1",
    "year", "month", "dayofweek", "weekend", "quarter",
    "is_zero_stock", "is_zero_price",
    "stock_depleting", "price_change",
    "price_x_stock", "lag1_x_dow", "rolling7_x_month",
    "is_restock", "stock_sold",
]

# Reasonable input bounds based on training data — catches obviously wrong values
FEATURE_BOUNDS = {
    "stock":           (0,    10_000),
    "price":           (0,    50.0),
    "sales_lag_1":     (0,    2_000),
    "sales_lag_7":     (0,    2_000),
    "sales_lag_14":    (0,    2_000),
    "rolling_mean_7":  (0,    2_000),
    "rolling_mean_14": (0,    2_000),
    "rolling_std_7":   (0,    1_000),
    "stock_lag_1":     (0,    10_000),
    "price_lag_1":     (0,    50.0),
}

def load_model(model_path):
    """Loads the trained model pipeline."""
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model file not found at {model_path}. Please ensure the model is trained and saved.")
    return joblib.load(model_path)

def predict_sales(model, new_data_point):
    """
    Makes a sales prediction for a new data point.

    Args:
        model: The trained XGBRegressor model (loaded via load_model).
        new_data_point (dict or pd.DataFrame): A dictionary for a single data point
            or a DataFrame for batch prediction. Must contain all 24 engineered
            features used during training (see FEATURES list in predict.py).
            The 'date' column must NOT be present — pass explicit date-derived
            features (year, month, dayofweek, weekend, quarter) instead.

    Returns:
        np.ndarray: Predicted sales value(s), clipped to >= 0.
    """
    if isinstance(new_data_point, dict):
        new_data_df = pd.DataFrame([new_data_point])
    elif isinstance(new_data_point, pd.DataFrame):
        new_data_df = new_data_point
    else:
        raise ValueError("new_data_point must be a dictionary or a pandas DataFrame.")

    # Ensure 'date' column is not present; date-derived features must be explicit
    if 'date' in new_data_df.columns:
        raise ValueError(
            "The 'date' column must not be present. "
            "Provide explicit date features: year, month, dayofweek, weekend, quarter."
        )

    # ── Feature validation ────────────────────────────────────────────────────
    # 1. Check all expected features are present
    missing = set(EXPECTED_FEATURES) - set(new_data_df.columns)
    if missing:
        raise ValueError(
            f"Missing {len(missing)} required feature(s): {sorted(missing)}\n"
            f"All 24 features must be provided. See EXPECTED_FEATURES in inference.py."
        )

    # 2. Enforce column order to match training exactly
    new_data_df = new_data_df[EXPECTED_FEATURES]

    # 3. Bounds check on key input fields (warns but does not block)
    warnings = []
    for feat, (lo, hi) in FEATURE_BOUNDS.items():
        val = new_data_df[feat].iloc[0]
        if not (lo <= val <= hi):
            warnings.append(f"  {feat}={val:.2f} is outside expected range [{lo}, {hi}]")
    if warnings:
        import warnings as _w
        _w.warn(
            "Input value(s) outside training range — predictions may be unreliable:\n"
            + "\n".join(warnings),
            UserWarning,
            stacklevel=2,
        )

    prediction = model.predict(new_data_df)
    return prediction.clip(min=0)  # sales cannot be negative

if __name__ == "__main__":
    # Load the model
    try:
        trained_model = load_model(MODEL_PATH)
        print(f"Model loaded successfully from {MODEL_PATH}")
    except FileNotFoundError as e:
        print(e)
        print("Please run predict.py first to train and save the model.")
        exit()

    # ── Single prediction example ─────────────────────────────────────────────
    # All 24 features the model was trained on must be present.
    # Lag/rolling values should come from actual historical data in production.
    new_sample = {
        # Raw inputs
        'stock': 125,
        'price': 1.29,
        # Lagged sales (ideally from real history)
        'sales_lag_1': 50,
        'sales_lag_7': 300,
        'sales_lag_14': 280,
        # Rolling statistics
        'rolling_mean_7': 250,
        'rolling_mean_14': 240,
        'rolling_std_7': 30,
        # Lagged stock & price
        'stock_lag_1': 175,          # stock yesterday
        'price_lag_1': 1.29,         # price yesterday
        # Calendar features
        'year': 2016,
        'month': 1,
        'dayofweek': 2,              # Wednesday (0=Monday, 6=Sunday)
        'weekend': 0,
        'quarter': 1,
        # Hard constraint flags
        'is_zero_stock': 0,
        'is_zero_price': 0,
        # Delta / interaction features
        'stock_depleting': 125 - 175,       # stock - stock_lag_1
        'price_change': 1.29 - 1.29,        # price - price_lag_1
        'price_x_stock': 1.29 * 125,
        'lag1_x_dow': 50 * 2,               # sales_lag_1 * dayofweek
        'rolling7_x_month': 250 * 1,        # rolling_mean_7 * month
        # Restock separation
        'is_restock': 0,
        'stock_sold': 50,                   # clip(-stock_depleting, 0)
    }

    predicted_value = predict_sales(trained_model, new_sample)
    print(f"Predicted sales: {predicted_value[0]:.2f}")

    # ── Batch prediction example ──────────────────────────────────────────────
    new_samples_df = pd.DataFrame([
        {
            'stock': 100, 'price': 1.09, 'sales_lag_1': 45, 'sales_lag_7': 280,
            'sales_lag_14': 260, 'rolling_mean_7': 240, 'rolling_mean_14': 230,
            'rolling_std_7': 25, 'stock_lag_1': 145, 'price_lag_1': 1.09,
            'year': 2016, 'month': 1, 'dayofweek': 3, 'weekend': 0, 'quarter': 1,
            'is_zero_stock': 0, 'is_zero_price': 0,
            'stock_depleting': -45, 'price_change': 0.0,
            'price_x_stock': 1.09 * 100, 'lag1_x_dow': 45 * 3,
            'rolling7_x_month': 240 * 1, 'is_restock': 0, 'stock_sold': 45,
        },
        {
            'stock': 150, 'price': 1.39, 'sales_lag_1': 60, 'sales_lag_7': 310,
            'sales_lag_14': 290, 'rolling_mean_7': 260, 'rolling_mean_14': 250,
            'rolling_std_7': 28, 'stock_lag_1': 110, 'price_lag_1': 1.29,
            'year': 2016, 'month': 1, 'dayofweek': 4, 'weekend': 0, 'quarter': 1,
            'is_zero_stock': 0, 'is_zero_price': 0,
            'stock_depleting': 40, 'price_change': 0.10,
            'price_x_stock': 1.39 * 150, 'lag1_x_dow': 60 * 4,
            'rolling7_x_month': 260 * 1, 'is_restock': 1, 'stock_sold': 0,
        },
    ])
    predicted_values_batch = predict_sales(trained_model, new_samples_df)
    print(f"\nBatch predictions: {predicted_values_batch.round(2)}")