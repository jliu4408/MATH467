# MATH 467
# Final Project: Nonlinear Programming
# Name: Zeqin (Kevin) Wang
# Email: kwang846@usc.edu

"""Data loading: same dataset and stock-selection rule as the MLP part (Jasmine).

Dataset: Portfolio Optimization Book (dppalomar/pob) SP500_stocks_2015to2020,
daily prices, ~470 tickers. The raw .rds is converted once to
data/SP500_stocks_2015to2020.csv (local cache, not committed).
"""
# Import modules for file paths, downloading and data handling
from pathlib import Path
import urllib.request
import numpy as np
import pandas as pd

# Set the location of the cached CSV and the URL of the raw dataset
HERE = Path(__file__).parent
CSV = HERE / "data" / "SP500_stocks_2015to2020.csv"
URL = ("https://raw.githubusercontent.com/dppalomar/pob/master/python/"
       "pob_python/data/SP500_stocks_2015to2020.rds")


def load_prices() -> pd.DataFrame:
    # If the CSV cache is missing, then download the .rds once and convert it to CSV
    if not CSV.exists():
        import rdata
        CSV.parent.mkdir(exist_ok=True)
        rds = CSV.parent / "SP500_stocks_2015to2020.rds"
        urllib.request.urlretrieve(URL, rds)
        df = rdata.read_rds(str(rds))

        # Convert R dates (days since 1970-01-01) to real dates and save the cache
        df["Date"] = pd.to_datetime(df["Date"].astype(float), unit="D")
        df = df.set_index("Date").sort_index()
        df.to_csv(CSV)
        rds.unlink()

    # Load the cached prices in date order
    return pd.read_csv(CSV, index_col=0, parse_dates=True).sort_index()


def select_stocks(prices: pd.DataFrame, n_stocks=10, stock_seed=1):
    # Clean the prices, treating non-finite or non-positive values as missing
    prices = prices.astype(float)
    prices = prices.where(np.isfinite(prices) & (prices > 0))

    # Keep stocks with a complete price history over the first 60% of days, same rule as MLP/mlp.py
    cut = int(len(prices) * 0.60)
    eligible = prices.columns[prices.iloc[:cut].notna().all()]

    # Randomly pick the stocks with the same seed as the MLP part
    rng = np.random.default_rng(stock_seed)
    stocks = rng.choice(eligible.to_numpy(), n_stocks, replace=False)
    prices = prices.loc[:, stocks]

    # Check that the chosen stocks have no missing prices
    if prices.isna().any().any():
        raise ValueError("missing prices in selected stocks")
    return prices


def get_returns(n_stocks=10, stock_seed=1) -> pd.DataFrame:
    # Convert the selected prices into daily simple returns
    prices = select_stocks(load_prices(), n_stocks, stock_seed)
    return prices.pct_change(fill_method=None).iloc[1:]
