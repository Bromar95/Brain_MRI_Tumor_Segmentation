"""Training logger: saves one row per epoch to a CSV file and prints it."""
import csv
import os


class Logger:

    def __init__(self, path):
        self.path = path
        self.rows = []
        folder = os.path.dirname(path)
        if folder:
            os.makedirs(folder, exist_ok=True)

    def log(self, **values):
        """Add one row, for example log(epoch=1, train_loss=0.52, val_dsc=0.61)."""
        self.rows.append(values)
        with open(self.path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(values))
            writer.writeheader()
            writer.writerows(self.rows)
        print(" | ".join(f"{k} {v:.4f}" if isinstance(v, float) else f"{k} {v}"
                         for k, v in values.items()))