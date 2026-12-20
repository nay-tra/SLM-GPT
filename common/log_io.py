# Github: https://github.com/nay-tra/SLM-GPT
# Copyright (c) Tra Nay.

import os
import csv
import pandas as pd

def save_metrics(path, step, train_loss, val_loss, lr):
    with open(path, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if os.path.getsize(path) == 0:
            writer.writerow([
                "step",
                "train_loss",
                "val_loss",
                "learning_rate"
            ])

        writer.writerow([
            step,
            train_loss,
            val_loss,
            lr
        ])


def sync_metrics(metrics_path, state):
    if os.path.exists(metrics_path) and state is not None:
        step = state["step"]
        df = pd.read_csv(metrics_path)
        df = df[df["step"] <= step]
        df.to_csv(metrics_path, index=False)
