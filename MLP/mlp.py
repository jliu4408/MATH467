import copy
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from datetime import datetime
from pathlib import Path
import argparse
import json


from pob_python import SP500_stocks_2015to2020

# --------------------------------------------------
# 1. Settings
# --------------------------------------------------


parser = argparse.ArgumentParser(
    description="Train mean and mean-variance portfolio MLPs."
)

parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--n-stocks", type=int, default=10)
parser.add_argument("--lookback", type=int, default=20)
parser.add_argument("--epochs", type=int, default=300)

parser.add_argument("--hidden-size-1", type=int, default=64)
parser.add_argument("--hidden-size-2", type=int, default=32)
parser.add_argument("--learning-rate", type=float, default=0.001)
parser.add_argument("--weight-decay", type=float, default=1e-4)
parser.add_argument("--risk-aversion", type=float, default=10.0)

# Optional separate seeds; otherwise both use --seed.
parser.add_argument("--stock-seed", type=int, default=None)
parser.add_argument("--model-seed", type=int, default=None)

parser.add_argument("--save-results", action="store_true")
parser.add_argument(
    "--results-file",
    type=str,
    default="portfolio_results.txt"
)
parser.add_argument("--graph-dir", type=str, default="graphs")

args = parser.parse_args()

# Validate settings.
for name in (
    "n_stocks", "lookback", "epochs",
    "hidden_size_1", "hidden_size_2"
):
    if getattr(args, name) <= 0:
        parser.error(f"--{name.replace('_', '-')} must be positive.")

if args.learning_rate <= 0:
    parser.error("--learning-rate must be positive.")

if args.weight_decay < 0 or args.risk_aversion < 0:
    parser.error("--weight-decay and --risk-aversion cannot be negative.")

# Keep the existing variable names used throughout your program.
SEED = args.seed
STOCK_SEED = args.stock_seed if args.stock_seed is not None else SEED
MODEL_SEED = args.model_seed if args.model_seed is not None else SEED

N_STOCKS = args.n_stocks
LOOKBACK = args.lookback
EPOCHS = args.epochs

HIDDEN_SIZE_1 = args.hidden_size_1
HIDDEN_SIZE_2 = args.hidden_size_2
LEARNING_RATE = args.learning_rate
WEIGHT_DECAY = args.weight_decay
RISK_AVERSION = args.risk_aversion

SAVE_RESULTS = args.save_results
RESULTS_FILE = args.results_file
GRAPH_DIR = args.graph_dir

torch.manual_seed(MODEL_SEED)
rng = np.random.default_rng(STOCK_SEED)

# --------------------------------------------------
# 2. Load prices and randomly select 10 stocks
# --------------------------------------------------
prices = SP500_stocks_2015to2020.copy().sort_index()
prices = prices.astype(float)

# Invalid prices become missing values.
prices = prices.where(np.isfinite(prices) & (prices > 0))

# Choose eligible stocks using only the initial training period.
training_price_end = int(len(prices) * 0.60)
eligible = prices.columns[
    prices.iloc[:training_price_end].notna().all()
]

if len(eligible) < N_STOCKS:
    raise ValueError("Not enough stocks with complete training history.")

stocks = rng.choice(eligible.to_numpy(), N_STOCKS, replace=False)
prices = prices.loc[:, stocks]

# Stop rather than silently filling gaps in later periods.
if prices.isna().any().any():
    raise ValueError(
        "Selected stocks contain missing prices after the training period. "
        "Inspect these gaps before continuing."
    )

print("Selected stocks:", list(stocks))

returns = prices.pct_change(fill_method=None).iloc[1:]
values = returns.to_numpy(dtype=np.float32)

# --------------------------------------------------
# 3. Create examples
# --------------------------------------------------
# X: previous 20 days of returns for all 10 stocks
# y: each stock's return on the following day
X = []
y = []

for t in range(LOOKBACK, len(values)):
    X.append(values[t - LOOKBACK:t])
    y.append(values[t])

X = np.stack(X)  # Shape: [examples, 20, 10]
y = np.stack(y)  # Shape: [examples, 10]

target_dates = returns.index[LOOKBACK:]

# Chronological split based on target dates.
train_boundary = prices.index[training_price_end]
validation_boundary = prices.index[int(len(prices) * 0.80)]

train_end = int((target_dates < train_boundary).sum())
val_end = int((target_dates < validation_boundary).sum())

if min(train_end, val_end - train_end, len(X) - val_end) < 2:
    raise ValueError("Not enough data for train, validation, and test sets.")

# Normalize inputs using training data only.
mean = X[:train_end].mean(axis=(0, 1), keepdims=True)
std = X[:train_end].std(axis=(0, 1), keepdims=True)
X = (X - mean) / np.maximum(std, 1e-8)

# Keep target returns in their original decimal units.
X = torch.from_numpy(X)
y = torch.from_numpy(y)

X_train, y_train = X[:train_end], y[:train_end]
X_val, y_val = X[train_end:val_end], y[train_end:val_end]
X_test, y_test = X[val_end:], y[val_end:]

# --------------------------------------------------
# 4. MLP with two hidden layers
# --------------------------------------------------
class PortfolioMLP(nn.Module):
    def __init__(self):
        super().__init__()

        self.network = nn.Sequential(
            nn.Flatten(),                  # 20 × 10 -> 200
            nn.Linear(LOOKBACK * N_STOCKS, HIDDEN_SIZE_1),
            nn.ReLU(),
            nn.Linear(HIDDEN_SIZE_1, HIDDEN_SIZE_2),
            nn.ReLU(),
            nn.Linear(HIDDEN_SIZE_2, N_STOCKS),
            nn.Softmax(dim=-1)
        )

    def forward(self, x):
        return self.network(x)


model = PortfolioMLP()
optimizer = torch.optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE,
    weight_decay=1e-4
)

# --------------------------------------------------
# 5. Portfolio loss
# --------------------------------------------------
def portfolio_loss(weights, next_returns, loss_type):
    portfolio_returns = (weights * next_returns).sum(dim=1)
    average_return = portfolio_returns.mean()

    if loss_type == "mean":
        return -average_return

    elif loss_type == "mean_variance":
        variance = portfolio_returns.var(unbiased=False)
        return -average_return + RISK_AVERSION * variance

    else:
        raise ValueError(f"Unknown loss type: {loss_type}")

# --------------------------------------------------
# 6. Train and keep the best validation model
# --------------------------------------------------
# Create identical starting parameters for both models.
torch.manual_seed(MODEL_SEED)
initial_state = copy.deepcopy(PortfolioMLP().state_dict())

models = {}
histories = {}

for loss_type in ["mean", "mean_variance"]:
    print(f"\nTraining model with {loss_type} loss")

    model = PortfolioMLP()
    model.load_state_dict(initial_state)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY
    )

    train_losses = []
    val_losses = []

    best_val_loss = float("inf")
    best_state = None

    for epoch in range(1, EPOCHS + 1):
        model.train()
        optimizer.zero_grad()

        weights = model(X_train)
        loss = portfolio_loss(weights, y_train, loss_type)

        loss.backward()
        optimizer.step()

        model.eval()
        with torch.no_grad():
            val_weights = model(X_val)
            val_loss = portfolio_loss(
                val_weights, y_val, loss_type
            ).item()

        train_losses.append(loss.item())
        val_losses.append(val_loss)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = copy.deepcopy(model.state_dict())

        if epoch == 1 or epoch % 50 == 0:
            print(
                f"Epoch {epoch:3d} | "
                f"Train: {loss.item():.6f} | "
                f"Validation: {val_loss:.6f}"
            )

    # Restore this model's best validation checkpoint.
    model.load_state_dict(best_state)
    model.eval()

    models[loss_type] = model
    histories[loss_type] = {
        "train": train_losses,
        "validation": val_losses
    }



#-----------plotting--------
graph_folder = Path(GRAPH_DIR)
graph_folder.mkdir(parents=True, exist_ok=True)

settings = (
    f"stocks{N_STOCKS}_days{LOOKBACK}"
    f"_hidden{HIDDEN_SIZE_1}-{HIDDEN_SIZE_2}"
    f"_lr{LEARNING_RATE}_wd{WEIGHT_DECAY}"
    f"_epochs{EPOCHS}_risk{RISK_AVERSION}"
    f"_stockseed{STOCK_SEED}_modelseed{MODEL_SEED}"
)

graph_path = graph_folder / f"loss_{settings}.png"

fig, axes = plt.subplots(1, 2, figsize=(12, 5))

for ax, loss_type in zip(axes, ["mean", "mean_variance"]):
    history = histories[loss_type]
    epochs = range(1, len(history["train"]) + 1)

    ax.plot(epochs, history["train"], label="Training")
    ax.plot(epochs, history["validation"], label="Validation")

    ax.set_title(f"{loss_type} loss")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.legend()
    ax.grid(alpha=0.3)

fig.suptitle(
    f"Hidden layers: {HIDDEN_SIZE_1}, {HIDDEN_SIZE_2} | "
    f"LR: {LEARNING_RATE} | Epochs: {EPOCHS}\n"
    f"Lookback: {LOOKBACK} | Risk aversion: {RISK_AVERSION} | "
    f"Stock seed: {STOCK_SEED} | Model seed: {MODEL_SEED}"
)

fig.tight_layout()

fig.savefig(graph_path, dpi=200, bbox_inches="tight")

print(f"Graph saved to: {graph_path}")

plt.close(fig)

# --------------------------------------------------
# 7. Evaluate once on the unseen test period
# --------------------------------------------------
results = {}

with torch.no_grad():
    for loss_type, model in models.items():
        weights = model(X_test)
        portfolio_returns = (weights * y_test).sum(dim=1)

        results[loss_type] = {
            "Cumulative return (%)": (
                (1 + portfolio_returns).prod().item() - 1
            ) * 100,
            "Daily volatility (%)": (
                portfolio_returns.std(unbiased=False).item()
            ) * 100
        }

    equal_returns = y_test.mean(dim=1)

    results["equal_weight"] = {
        "Cumulative return (%)": (
            (1 + equal_returns).prod().item() - 1
        ) * 100,
        "Daily volatility (%)": (
            equal_returns.std(unbiased=False).item()
        ) * 100
    }

print("\nTest results:")
print(pd.DataFrame(results).T.round(3))

summary = []

with torch.no_grad():
    for loss_type, model in models.items():
        weights = model(X_val)
        validation_returns = (weights * y_val).sum(dim=1)

        summary.append({
            "loss_type": loss_type,
            "validation_return_pct": (
                (1 + validation_returns).prod().item() - 1
            ) * 100,
            "validation_volatility_pct": (
                validation_returns.std(unbiased=False).item()
            ) * 100,
            "test_return_pct": (
                results[loss_type]["Cumulative return (%)"]
            ),
            "test_volatility_pct": (
                results[loss_type]["Daily volatility (%)"]
            ),
        })

print("EXPERIMENT_SUMMARY=" + json.dumps(summary))

# --------------------------------------------------
# 8. Generate allocations from the latest 20 days
# --------------------------------------------------
latest = values[-LOOKBACK:][None, :, :]
latest = (latest - mean) / np.maximum(std, 1e-8)
latest = torch.tensor(latest, dtype=torch.float32)

allocations = {}

with torch.no_grad():
    for loss_type, model in models.items():
        allocations[loss_type] = (
            model(latest).squeeze(0).numpy() * 100
        )

allocation_table = pd.DataFrame(allocations, index=stocks)

print("\nAllocations after the final dataset date (%):")
print(allocation_table.round(2))

report = "\n".join([
    "\n" + "=" * 60,
    f"Run: {datetime.now().astimezone().isoformat(timespec='seconds')}",
    f"Stocks: {', '.join(stocks)}",
    f"Lookback: {LOOKBACK}",
    f"Hidden layers: {HIDDEN_SIZE_1}, {HIDDEN_SIZE_2}",
    f"Learning rate: {LEARNING_RATE}",
    f"Epochs: {EPOCHS}",
    f"Risk aversion: {RISK_AVERSION}",
    f"Stock seed: {STOCK_SEED}",
    f"Model seed: {MODEL_SEED}",
    f"Weight decay: {WEIGHT_DECAY}",
    "",
    "Test results:",
    pd.DataFrame(results).T.round(3).to_string(),
    "",
    "Allocations after the final dataset date (%):",
    allocation_table.round(2).to_string(),
    ""
])

# Optionally append the same report to a text file.
if SAVE_RESULTS:
    with open(RESULTS_FILE, "a", encoding="utf-8") as file:
        file.write(report + "\n")

    print(f"Results appended to {RESULTS_FILE}")