"""Reproduce the computed figures, tables, and values quoted in the text from the graded responses in results/
(no API access required).

    python analysis/reproduce_all.py [--out-dir PATH] [--only decisions sets calibration robustness]

Writes figures/ (PDFs with the CSVs they plot), tables/ (Supplementary Tables 2-9 as CSV), and text_values.csv.
Fig. 1 is a supplied schematic.
"""
from __future__ import annotations

import argparse
import shutil
import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import calibration  # noqa: E402
import common as C  # noqa: E402
import decisions  # noqa: E402
import robustness  # noqa: E402
import sets  # noqa: E402

MODULES = {"decisions": decisions, "sets": sets, "calibration": calibration, "robustness": robustness}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-dir", type=Path, default=C.RESULTS)
    ap.add_argument("--only", nargs="+", choices=list(MODULES), default=list(MODULES))
    args = ap.parse_args(argv)
    fig_dir, table_dir = args.out_dir / "figures", args.out_dir / "tables"
    fig_dir.mkdir(parents=True, exist_ok=True)
    table_dir.mkdir(parents=True, exist_ok=True)
    text = {}
    for name in args.only:
        t = time.time()
        print(f"{name} ...", flush=True)
        MODULES[name].run(fig_dir, table_dir, text)
        print(f"  done in {time.time() - t:.0f} s", flush=True)
    schematic = C.RESULTS / "figures/Fig1_Concept.pdf"
    if schematic.resolve() != (fig_dir / schematic.name).resolve():
        shutil.copy2(schematic, fig_dir / schematic.name)
    if len(args.only) == len(MODULES):
        values = pd.DataFrame(list(text.items()), columns=["quantity", "value"])
        values.to_csv(args.out_dir / "text_values.csv", index=False)
    print(f"Done: {args.out_dir}")


if __name__ == "__main__":
    main()
