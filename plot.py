import os
import math
import argparse
import pandas as pd
import matplotlib.pyplot as plt


parser = argparse.ArgumentParser()
parser.add_argument("-mc", "--metrics-csv", default="metrics.csv")
parser.add_argument("-od", "--output-dir", default=None)
args = parser.parse_args()

if not os.path.exists(args.metrics_csv):
    raise ValueError(f"{args.metrics_csv} is not found.")

training_loss_file = "training_loss.png"
learning_rate_file = "learning_rate.png"
perplexity_file = "perplexity.png"

if args.output_dir is not None:
    os.makedirs(args.output_dir, exist_ok=True)

    training_loss_file = os.path.join(args.output_dir, training_loss_file)
    learning_rate_file = os.path.join(args.output_dir, learning_rate_file)
    perplexity_file = os.path.join(args.output_dir, perplexity_file)

df = pd.read_csv(args.metrics_csv)

required_columns = ["step", "train_loss", "val_loss", "learning_rate"]
if not all(col in df.columns for col in required_columns):
    raise ValueError("step, train_loss, val_loss, learning_rate columns is not exist.")

# plot training & validation loss
plt.figure(figsize=(12, 6))
plt.plot(
    df["step"],
    df["train_loss"],
    label="Train Loss"
)

plt.plot(
    df["step"],
    df["val_loss"],
    label="Validation Loss"
)
plt.xlabel("Training Steps")
plt.ylabel("Loss")
plt.title("Training and Validation Loss")
plt.legend()
plt.grid(alpha=0.3)
plt.savefig(
    training_loss_file,
    dpi=200,
    bbox_inches="tight"
)
plt.close()

# plot learning rate
plt.figure(figsize=(12, 6))
plt.plot(
    df["step"],
    df["learning_rate"],
    label="Learning Rate"
)
plt.xlabel("Training Steps")
plt.ylabel("Learning Rate")
plt.title("Learning Rate Schedule")
plt.legend()
plt.grid(alpha=0.3)
plt.savefig(
    learning_rate_file,
    dpi=200,
    bbox_inches="tight"
)
plt.close()

# plot validation perplexity
plt.figure(figsize=(12, 6))
perplexity = df["val_loss"].apply(math.exp)
plt.plot(
    df["step"],
    perplexity,
    label="Validation Perplexity"
)
plt.xlabel("Training Steps")
plt.ylabel("Perplexity")
plt.title("Validation Perplexity")
plt.legend()
plt.grid(alpha=0.3)
plt.savefig(
    perplexity_file,
    dpi=200,
    bbox_inches="tight"
)
plt.close()


print(f"Logged records: {len(df)}")
print(f"Final Train Loss: {df['train_loss'].iloc[-1]:.4f}")
print(f"Final Val Loss: {df['val_loss'].iloc[-1]:.4f}")
print("\nGenerated files:")
print(f"- {args.metrics_csv}")
print(f"- {training_loss_file}")
print(f"- {learning_rate_file}")
print(f"- {perplexity_file}")
print("\nAll plots generated successfully!")
