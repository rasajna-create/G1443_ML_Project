"""
Evaluation metrics and plots (Steps 12-13 of the guide).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def evaluate_model(y_true, y_pred, model_name: str) -> dict:
    mae = mean_absolute_error(y_true, y_pred)
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_true, y_pred)
    print(f"\n{model_name}")
    print(f"MAE:  {mae:.4f} V")
    print(f"RMSE: {rmse:.4f} V")
    print(f"R2:   {r2:.4f}")
    return {"Model": model_name, "MAE": mae, "RMSE": rmse, "R2": r2}


def plot_predictions(y_true, y_pred, model_name: str, save_path: str | None = None):
    import matplotlib.pyplot as plt

    plt.figure(figsize=(7, 5))
    plt.scatter(y_true, y_pred, alpha=0.5, s=18)
    min_v = min(np.min(y_true), np.min(y_pred))
    max_v = max(np.max(y_true), np.max(y_pred))
    plt.plot([min_v, max_v], [min_v, max_v], linestyle="--", color="black")
    plt.xlabel("Actual Voltage (V)")
    plt.ylabel("Predicted Voltage (V)")
    plt.title(f"{model_name}: Actual vs Predicted")
    plt.grid(True, alpha=0.3)
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()


def plot_loss_curves(history, save_path: str | None = None):
    import matplotlib.pyplot as plt

    plt.figure(figsize=(7, 5))
    plt.plot(history.history["loss"], label="train loss (MSE)")
    plt.plot(history.history["val_loss"], label="val loss (MSE)")
    plt.xlabel("Epoch")
    plt.ylabel("Loss (MSE)")
    plt.title("DNN Training / Validation Loss")
    plt.legend()
    plt.grid(True, alpha=0.3)
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()


def plot_model_comparison(results_df: pd.DataFrame, save_path: str | None = None):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    for ax, metric in zip(axes, ["MAE", "RMSE", "R2"]):
        ax.bar(results_df["Model"], results_df[metric], color=["#4C72B0", "#DD8452", "#55A868", "#C44E52"][: len(results_df)])
        ax.set_title(metric)
        ax.grid(True, alpha=0.3, axis="y")
        ax.tick_params(axis="x", rotation=25)
        for label in ax.get_xticklabels():
            label.set_ha("right")
    plt.suptitle("Model Comparison")
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
