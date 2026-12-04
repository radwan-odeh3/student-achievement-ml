"""One evaluation function for every model so results are comparable in the report."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, classification_report,
                             f1_score, precision_score, recall_score)

from . import config as C


def evaluate_model(name, fitted_pipeline, X, y, save_cm=True):
    """Print the report, save the confusion matrix, return a dict (one row of the results table)."""
    pred = fitted_pipeline.predict(X)
    print(f"=== {name} ===")
    print(classification_report(y, pred, labels=C.TARGET_ORDER, digits=3))
    if save_cm:
        fig, ax = plt.subplots(figsize=(4.5, 4))
        ConfusionMatrixDisplay.from_predictions(y, pred, labels=C.TARGET_ORDER, ax=ax, colorbar=False)
        ax.set_title(f"Confusion matrix - {name}")
        fig.tight_layout()
        fig.savefig(C.FIG_DIR / f"cm_{name.replace(' ', '_')}.png", dpi=150)
        plt.close(fig)
    return {
        "model": name,
        "accuracy": accuracy_score(y, pred),
        "precision_macro": precision_score(y, pred, average="macro", zero_division=0),
        "recall_macro": recall_score(y, pred, average="macro", zero_division=0),
        "f1_macro": f1_score(y, pred, average="macro"),
    }


def save_results(rows, filename):
    """rows = list of dicts from evaluate_model -> outputs/<filename>.csv"""
    pd.DataFrame(rows).to_csv(C.OUT_DIR / filename, index=False)
