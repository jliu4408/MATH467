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

Set `SAVE_RESULTS = True` to append results to `portfolio_results.txt`.