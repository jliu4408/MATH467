import json
import subprocess
import sys
from itertools import product
from pathlib import Path

import pandas as pd

PROGRAM = Path(__file__).resolve().parent / "mlp.py"

# --------------------------------------------------
# Experiment settings: edit these
# --------------------------------------------------
VARIABLE = "learning-rate"

# Each pair is (first hidden layer, second hidden layer).
VALUES = [0.001, 0.005, 0.0001]
STOCK_SEEDS = [1, 2, 3, 4, 5 ]


DEFAULTS = {
    "n-stocks": 10,
    "lookback": 10,
    "epochs": 300,
    "hidden-size-1": 64,
    "hidden-size-2": 32,
    "learning-rate": 0.001,
    "weight-decay": 0.0001,
    "risk-aversion": 1,
    "model-seed": 50,
    "save-results": True,
    "results-file": "experiments.txt",
    "graph-dir": "graphs/experiments",
}


def main():
    if VARIABLE not in DEFAULTS and VARIABLE != "hidden-sizes":
        raise ValueError(f"Unknown experiment variable: {VARIABLE}")

    if VARIABLE in {"save-results", "results-file", "graph-dir"}:
        raise ValueError("Choose a model or training setting to vary.")

    if not VALUES or not STOCK_SEEDS:
        raise ValueError("VALUES and STOCK_SEEDS cannot be empty.")

    if len(set(VALUES)) != len(VALUES):
        raise ValueError("VALUES contains duplicates.")

    if len(set(STOCK_SEEDS)) != len(STOCK_SEEDS):
        raise ValueError("STOCK_SEEDS contains duplicates.")

    records = []
    failed = []
    combinations = list(product(VALUES, STOCK_SEEDS))

    for number, (value, stock_seed) in enumerate(combinations, start=1):
        settings = {
            **DEFAULTS,
            "stock-seed": stock_seed,
        }

        if VARIABLE == "hidden-sizes":
            hidden_1, hidden_2 = value
            settings["hidden-size-1"] = hidden_1
            settings["hidden-size-2"] = hidden_2

            # Store a readable label for grouping results.
            value_label = f"{hidden_1}-{hidden_2}"
        else:
            settings[VARIABLE] = value
            value_label = value

        command = [sys.executable, str(PROGRAM)]

        for argument, argument_value in settings.items():
            if isinstance(argument_value, bool):
                if argument_value:
                    command.append(f"--{argument}")
            elif argument_value is not None:
                command.extend([
                    f"--{argument}",
                    str(argument_value),
                ])

        name = f"{VARIABLE}={value}, stock-seed={stock_seed}"

        print(
            f"\n[{number}/{len(combinations)}] {name}",
            flush=True,
        )

        result = subprocess.run(
            command,
            cwd=PROGRAM.parent,
            capture_output=True,
            text=True,
        )

        print(result.stdout)

        if result.stderr:
            print(result.stderr, file=sys.stderr)

        if result.returncode != 0:
            failed.append(name)
            continue

        prefix = "EXPERIMENT_SUMMARY="
        lines = [
            line for line in result.stdout.splitlines()
            if line.startswith(prefix)
        ]

        try:
            if not lines:
                raise ValueError("Missing experiment summary.")

            rows = json.loads(lines[-1][len(prefix):])

            if (
                len(rows) != 2
                or {row["loss_type"] for row in rows}
                != {"mean", "mean_variance"}
            ):
                raise ValueError("Expected summaries for both loss types.")

            run_records = []

            for row in rows:
                run_records.append({
                    "value": value_label,
                    "stock_seed": stock_seed,
                    "loss_type": row["loss_type"],
                    "validation_return_pct": float(
                        row["validation_return_pct"]
                    ),
                    "validation_volatility_pct": float(
                        row["validation_volatility_pct"]
                    ),
                    "test_return_pct": float(row["test_return_pct"]),
                    "test_volatility_pct": float(
                        row["test_volatility_pct"]
                    ),
                })

            records.extend(run_records)

        except (ValueError, KeyError, TypeError) as error:
            failed.append(name)
            print(f"Excluding run: {error}")

    if not records:
        print("No successful results to average.")
        return

    data = pd.DataFrame(records)

    # Use only seeds that succeeded for every tested value.
    # This keeps the stock groups identical across comparisons.
    value_labels = [
        f"{value[0]}-{value[1]}"
        if VARIABLE == "hidden-sizes"
        else value
        for value in VALUES
    ]

    successful_seeds = [
        set(data.loc[data["value"] == label, "stock_seed"])
        for label in value_labels
    ]
    common_seeds = set.intersection(*successful_seeds)

    if not common_seeds:
        print("No stock seeds completed every value; no averages calculated.")
        return

    data = data[data["stock_seed"].isin(common_seeds)]

    averages = data.groupby(
        ["value", "loss_type"], sort=False
    ).agg(
        runs=("stock_seed", "nunique"),
        validation_return_mean=("validation_return_pct", "mean"),
        validation_return_std=("validation_return_pct", "std"),
        validation_volatility_mean=("validation_volatility_pct", "mean"),
        test_return_mean=("test_return_pct", "mean"),
        test_return_std=("test_return_pct", "std"),
        test_volatility_mean=("test_volatility_pct", "mean"),
    )

    averages.index.names = [VARIABLE, "loss_type"]

    report = "\n".join([
        "\n" + "=" * 70,
        f"Experiment variable: {VARIABLE}",
        f"Values: {VALUES}",
        f"Stock seeds included: {sorted(common_seeds)}",
        f"Fixed settings: {dict(
            (key, val) for key, val in DEFAULTS.items()
            if key != VARIABLE
        )}",
        "Returns and volatility are percentages.",
        "Standard deviation measures variation across stock groups.",
        "",
        averages.round(4).to_string(),
        "",
    ])

    print(report)

    if DEFAULTS["save-results"]:
        results_path = Path(DEFAULTS["results-file"])

        if not results_path.is_absolute():
            results_path = PROGRAM.parent / results_path

        results_path.parent.mkdir(parents=True, exist_ok=True)

        with results_path.open("a", encoding="utf-8") as file:
            file.write(report + "\n")

    if failed:
        print("Failed runs:", "; ".join(failed))

    excluded = set(STOCK_SEEDS) - common_seeds
    if excluded:
        print("Seeds excluded from all averages:", sorted(excluded))


if __name__ == "__main__":
    main()