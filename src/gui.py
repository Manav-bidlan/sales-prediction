import sys
import os

# Allow running as `python src/gui.py` from project root or `python gui.py` from src/
_SRC_DIR = os.path.dirname(os.path.abspath(__file__))
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

import tkinter as tk
from tkinter import messagebox
import pandas as pd
from inference import load_model, predict_sales, MODEL_PATH


class SalesPredictorApp:
    def __init__(self, master):
        self.master = master
        master.title("Sales Prediction GUI")
        master.resizable(False, False)

        self.model = None
        self.load_model_on_startup()

        # ── Section: Required inputs ──────────────────────────────────────────
        req_frame = tk.LabelFrame(master, text="Required Inputs", padx=10, pady=8)
        req_frame.grid(row=0, column=0, columnspan=2, padx=10, pady=(10, 4), sticky="ew")

        tk.Label(req_frame, text="Stock (units):").grid(row=0, column=0, sticky="w", pady=3)
        self.stock_entry = tk.Entry(req_frame, width=18)
        self.stock_entry.grid(row=0, column=1, pady=3)
        self._add_tooltip(self.stock_entry, "Today's OPENING stock (before sales happen).")

        tk.Label(req_frame, text="Price (£):").grid(row=1, column=0, sticky="w", pady=3)
        self.price_entry = tk.Entry(req_frame, width=18)
        self.price_entry.grid(row=1, column=1, pady=3)
        self._add_tooltip(self.price_entry, "Today's selling price.")

        tk.Label(req_frame, text="Date (YYYY-MM-DD):").grid(row=2, column=0, sticky="w", pady=3)
        self.date_entry = tk.Entry(req_frame, width=18)
        self.date_entry.insert(0, pd.Timestamp.today().strftime("%Y-%m-%d"))
        self.date_entry.grid(row=2, column=1, pady=3)
        self._add_tooltip(self.date_entry, "Date to predict sales for (affects day-of-week, month, season).")

        # ── Section: Optional historical context ─────────────────────────────
        hist_frame = tk.LabelFrame(
            master,
            text="Optional: Historical Context  (use real values for best accuracy)",
            padx=10, pady=8,
        )
        hist_frame.grid(row=1, column=0, columnspan=2, padx=10, pady=4, sticky="ew")

        # Defaults are dataset averages — far better than 0 when history is unknown.
        # Replace with real historical values whenever possible for accurate predictions.
        fields = [
            ("Sales yesterday:",        "sales_lag_1_entry",     "90"),
            ("Sales 7 days ago:",        "sales_lag_7_entry",     "90"),
            ("Sales 14 days ago:",       "sales_lag_14_entry",    "90"),
            ("7-day avg sales:",         "rolling_mean_7_entry",  "90"),
            ("14-day avg sales:",        "rolling_mean_14_entry", "90"),
            ("7-day std dev sales:",     "rolling_std_7_entry",   "80"),
            ("Stock yesterday (open):",  "stock_lag_1_entry",     "1608"),
            ("Price yesterday (£):",     "price_lag_1_entry",     "1.59"),
        ]
        for i, (label, attr, default) in enumerate(fields):
            tk.Label(hist_frame, text=label).grid(row=i, column=0, sticky="w", pady=2)
            entry = tk.Entry(hist_frame, width=18)
            entry.insert(0, default)
            entry.grid(row=i, column=1, pady=2)
            setattr(self, attr, entry)

        # Tooltips for historical fields
        _tips = [
            "Actual sales from yesterday. Most impactful lag feature.",
            "Actual sales from exactly 7 days ago.",
            "Actual sales from exactly 14 days ago.",
            "Average of daily sales over the past 7 days.",
            "Average of daily sales over the past 14 days.",
            "Standard deviation of daily sales over the past 7 days (measures volatility).",
            "Opening stock (before sales) from yesterday. Used to compute stock change.",
            "Selling price from yesterday. Used to compute price change.",
        ]
        for (label, attr, default), tip in zip(fields, _tips):
            self._add_tooltip(getattr(self, attr), tip)

        # ── Predict button ────────────────────────────────────────────────────
        self.predict_button = tk.Button(
            master, text="Predict Sales", command=self.make_prediction,
            bg="#4CAF50", fg="white", font=("Arial", 10, "bold"), padx=8, pady=4,
        )
        self.predict_button.grid(row=2, column=0, columnspan=2, pady=10)

        # ── Result display ────────────────────────────────────────────────────
        self.result_label = tk.Label(
            master, text="Predicted Sales: —",
            font=("Arial", 13, "bold"), fg="#1a1a1a",
        )
        self.result_label.grid(row=3, column=0, columnspan=2, pady=(0, 4))

        # ── Stock timing note ─────────────────────────────────────────────────
        note = (
            "⚠  Enter 'Stock (units)' and 'Stock yesterday' as OPENING stock\n"
            "(before today's sales) for accurate predictions."
        )
        tk.Label(
            master, text=note,
            font=("Arial", 8), fg="#b05000", justify="center", wraplength=320,
        ).grid(row=4, column=0, columnspan=2, pady=(0, 10))

    # ── Helpers ───────────────────────────────────────────────────────────────

    @staticmethod
    def _add_tooltip(widget, text):
        """Show a small tooltip when the user hovers over a widget."""
        tip = None

        def on_enter(event):
            nonlocal tip
            x = widget.winfo_rootx() + widget.winfo_width() + 4
            y = widget.winfo_rooty()
            tip = tk.Toplevel(widget)
            tip.wm_overrideredirect(True)
            tip.wm_geometry(f"+{x}+{y}")
            tk.Label(
                tip, text=text, background="#ffffe0", relief="solid",
                borderwidth=1, font=("Arial", 8), wraplength=200, justify="left",
            ).pack()

        def on_leave(event):
            nonlocal tip
            if tip:
                tip.destroy()
                tip = None

        widget.bind("<Enter>", on_enter)
        widget.bind("<Leave>", on_leave)

    def load_model_on_startup(self):
        """Attempts to load the model when the application starts."""
        try:
            self.model = load_model(MODEL_PATH)
            print(f"Model loaded successfully from {MODEL_PATH}")
        except FileNotFoundError as e:
            messagebox.showerror(
                "Model Error",
                str(e) + "\nPlease run predict.py first to train and save the model.",
            )
            self.master.destroy()
        except Exception as e:
            messagebox.showerror("Model Error", f"Unexpected error loading model: {e}")
            self.master.destroy()

    def _get_float(self, entry, field_name):
        """Parse a float from an Entry widget, raising ValueError with a clear message."""
        raw = entry.get().strip()
        try:
            return float(raw)
        except ValueError:
            raise ValueError(f"'{field_name}' must be a number (got: '{raw}')")

    def make_prediction(self):
        """Build the full 24-feature vector and call the model."""
        if self.model is None:
            messagebox.showerror("Error", "Model not loaded. Please run predict.py first.")
            return

        try:
            stock  = self._get_float(self.stock_entry, "Stock")
            price  = self._get_float(self.price_entry, "Price")
            date   = pd.to_datetime(self.date_entry.get().strip())

            sales_lag_1    = self._get_float(self.sales_lag_1_entry,    "Sales yesterday")
            sales_lag_7    = self._get_float(self.sales_lag_7_entry,    "Sales 7 days ago")
            sales_lag_14   = self._get_float(self.sales_lag_14_entry,   "Sales 14 days ago")
            rolling_mean_7 = self._get_float(self.rolling_mean_7_entry, "7-day avg sales")
            rolling_mean_14= self._get_float(self.rolling_mean_14_entry,"14-day avg sales")
            rolling_std_7  = self._get_float(self.rolling_std_7_entry,  "7-day std dev")
            stock_lag_1    = self._get_float(self.stock_lag_1_entry,    "Stock yesterday")
            price_lag_1    = self._get_float(self.price_lag_1_entry,    "Price yesterday")

        except ValueError as e:
            messagebox.showerror("Invalid Input", str(e))
            return

        # ── Derived features (must match predict.py engineering exactly) ──────
        stock_depleting = stock - stock_lag_1
        price_change    = price - price_lag_1
        is_restock      = int(stock_depleting > 0)
        stock_sold      = max(-stock_depleting, 0)

        new_data_point = {
            # Raw inputs
            "stock":             stock,
            "price":             price,
            # Lagged sales
            "sales_lag_1":       sales_lag_1,
            "sales_lag_7":       sales_lag_7,
            "sales_lag_14":      sales_lag_14,
            # Rolling stats
            "rolling_mean_7":    rolling_mean_7,
            "rolling_mean_14":   rolling_mean_14,
            "rolling_std_7":     rolling_std_7,
            # Lagged supply/demand
            "stock_lag_1":       stock_lag_1,
            "price_lag_1":       price_lag_1,
            # Calendar
            "year":              date.year,
            "month":             date.month,
            "dayofweek":         date.dayofweek,
            "weekend":           int(date.dayofweek >= 5),
            "quarter":           (date.month - 1) // 3 + 1,
            # Hard constraint flags
            "is_zero_stock":     int(stock == 0),
            "is_zero_price":     int(price == 0),
            # Delta / interaction features
            "stock_depleting":   stock_depleting,
            "price_change":      price_change,
            "price_x_stock":     price * stock,
            "lag1_x_dow":        sales_lag_1 * date.dayofweek,
            "rolling7_x_month":  rolling_mean_7 * date.month,
            # Restock separation
            "is_restock":        is_restock,
            "stock_sold":        stock_sold,
        }

        predicted_value = predict_sales(self.model, new_data_point)
        self.result_label.config(text=f"Predicted Sales: {predicted_value[0]:.0f} units")


if __name__ == "__main__":
    root = tk.Tk()
    app = SalesPredictorApp(root)
    root.mainloop()
