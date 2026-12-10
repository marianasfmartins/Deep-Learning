"""Put the summary.json of several cnn_scratch_resnet.py runs into one table.

    python compare_runs.py runs/step0 runs/step1 runs/step2 runs/step3 runs/run_a
    python compare_runs.py runs/step* --output runs/comparison.csv

Runs made before --arch/--head/--aug/--recipe existed are ResNet-18 runs with
the full augmentation and the new recipe, and are shown that way.
"""

import argparse
import json
from pathlib import Path

import pandas as pd

COLUMNS = {
    "run": "run",
    "arch": "arch",
    "head": "head",
    "aug": "aug",
    "recipe": "recipe",
    "params": "params",
    "best_epoch": "best epoch",
    "train_f1_clean": "train F1 (clean)",
    "val_f1_plain": "val F1 (plain)",
    "gap": "gap",
    "val_acc": "val acc",
    "val_top5": "top-5",
    "val_f1_tta_adjusted": "val F1 (TTA+adj)",
    "seconds_per_epoch": "s/epoch",
}


def summary_row(run_dir: Path) -> dict:
    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    settings = summary["settings"]
    plain = summary["validation"]["plain"]
    train_f1 = summary["train_clean"]["macro_f1"]
    return {
        "run": run_dir.name,
        "arch": settings.get("arch", "resnet18"),
        "head": settings.get("head") or "-",
        "aug": settings.get("aug", "full"),
        "recipe": settings.get("recipe", "new"),
        "params": summary["model"]["param_count"],
        "best_epoch": summary["training"]["best_epoch"],
        "train_f1_clean": train_f1,
        "val_f1_plain": plain["macro_f1"],
        "gap": summary.get("gap", train_f1 - plain["macro_f1"]),
        "val_acc": plain["accuracy"],
        "val_top5": plain["top5_accuracy"],
        # absent for --plain-only runs (no TTA / logit adjustment) -> shown as "-"
        "val_f1_tta_adjusted": summary["validation"].get("tta_adjusted", {}).get("macro_f1"),
        "seconds_per_epoch": summary["training"]["seconds_per_epoch_mean"],
    }


def compare(run_dirs: list[Path]) -> pd.DataFrame:
    missing = [str(d) for d in run_dirs if not (Path(d) / "summary.json").is_file()]
    if missing:
        raise FileNotFoundError(f"no summary.json in: {missing}")
    return pd.DataFrame([summary_row(Path(d)) for d in run_dirs])


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("runs", nargs="+", type=Path, help="run folders, in table order")
    parser.add_argument("--output", type=Path, default=None,
                        help="CSV to write (default: comparison.csv next to the first run)")
    args = parser.parse_args()
    table = compare(args.runs)
    output = args.output or args.runs[0].parent / "comparison.csv"
    table.to_csv(output, index=False)
    shown = table.rename(columns=COLUMNS)
    with pd.option_context("display.width", 200, "display.max_columns", None):
        print(shown.to_string(
            index=False,
            na_rep="-",   # e.g. TTA+adj of a --plain-only run
            formatters={
                "params": "{:,}".format,
                "s/epoch": lambda v: "-" if pd.isna(v) else f"{v:.1f}",
                **{c: "{:.4f}".format for c in (
                    "train F1 (clean)", "val F1 (plain)", "gap", "val acc", "top-5",
                    "val F1 (TTA+adj)",
                )},
            },
        ))
    print("\nval F1 (TTA+adj): TTA and tau were chosen on validation (optimistic).")
    print(f"Saved {output}")


if __name__ == "__main__":
    main()
