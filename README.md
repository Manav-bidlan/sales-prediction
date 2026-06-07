# Sales Prediction — Time Series Forecasting

End-to-end machine learning project that predicts **daily product sales** from stock levels, price, and historical patterns. Built with XGBoost and 24 engineered time-series features, with a desktop GUI for interactive predictions.

## Results

| Metric | Value |
|--------|-------|
| R² | 0.76 |
| MAE | 24 units |
| RMSE | 44 units |
| MAE vs test mean | 17.3% |

Trained on ~754 days, evaluated on the final 189 days (Jan–Jul 2016).

## Project structure

```
Sale_prediction/
├── README.md
├── requirements.txt
├── run_gui.py              # Launch GUI from project root
├── run_train.py            # Train model from project root
└── src/
    ├── predict.py          # Train, evaluate, save model
    ├── inference.py        # Load model and predict
    ├── gui.py              # Tkinter desktop app
    ├── mock_kaggle.csv     # Dataset
    ├── model_metadata.json # Training metrics (auto-generated)
    └── sales_prediction_model_v2.joblib  # Trained model
```

## Tech stack

Python · Pandas · NumPy · XGBoost · scikit-learn · Matplotlib · Seaborn · Tkinter · joblib

## Setup

**Requirements:** Python 3.10+

```powershell
cd Sale_prediction
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

On macOS/Linux:

```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

## Usage

### 1. Train the model

From the project root:

```powershell
python run_train.py
```

Or directly:

```powershell
python src/predict.py
```

This will:
- Load and clean the dataset (fill missing calendar dates)
- Engineer 24 features (lags, rolling stats, calendar, interactions)
- Train XGBoost with a chronological 80/20 split
- Print evaluation metrics and show performance plots
- Save `src/sales_prediction_model_v2.joblib` and `src/model_metadata.json`

### 2. Run predictions (CLI)

```powershell
python src/inference.py
```

### 3. Run the GUI

From the project root:

```powershell
python run_gui.py
```

Or:

```powershell
python src/gui.py
```

**Input tips for accurate predictions:**
- Enter **opening stock** (before today's sales), not end-of-day stock
- Fill historical fields (yesterday's sales, 7-day average, etc.) with real values when possible

## Key insight

The strongest predictor is `stock_depleting` (today's stock minus yesterday's stock). On normal sell days it approximates sales; on restock days it flips positive. Companion features `is_restock` and `stock_sold` help the model separate both patterns.

## ML workflow covered

1. **Problem definition** — regression: predict daily sales
2. **Data loading & cleaning** — date parsing, gap filling, forward-fill
3. **Feature engineering** — lags, rolling windows, calendar, interactions
4. **Model training** — XGBoost with time-based split (no leakage from future data)
5. **Evaluation** — MSE, MAE, R², residual plots, feature importance
6. **Inference** — saved model + input validation
7. **Deployment** — desktop GUI for end users

## Limitations

- Built on a mock retail time-series dataset (~937 rows) for learning purposes
- Prototype / portfolio project — not production-validated on live business data
- Predictions depend on accurate historical inputs (lags and rolling stats)

## License

MIT — free to use for learning and portfolio purposes.
