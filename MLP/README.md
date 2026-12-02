## Setup

Requires Python and Git.

```bash
python -m pip install -r requirements.txt
python mlp.py
```
## Configuration

Change the settings at the top of the script to adjust layer sizes, learning rate, epochs, risk aversion, etc

## Results

Trains two models: mean-return loss and mean–variance loss. Displays loss graphs and compares test performance against equal weighting.

Results and graphs from hyperparameter tuning can be found in their respective folders.

## Running Experiments

Edit these settings in `run_experiments.py`:

```python
VARIABLE = "learning-rate"
VALUES = [0.0001, 0.0003, 0.001]
STOCK_SEEDS = [1, 2, 3]
```

Then run:

```bash
python run_experiments.py
```

Each value is tested across all stock seeds, training both loss models. Results are averaged by value and loss type, then printed and optionally appended to the results file.

To vary both hidden layers together, use `VARIABLE = "hidden-sizes"` and `VALUES = [(16, 8), (32, 16), (64, 32)]`. Other settings come from `DEFAULTS`.

