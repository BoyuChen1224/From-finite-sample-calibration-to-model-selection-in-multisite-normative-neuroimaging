"""Command-line entry point. Only aggregate tables may be written by this script."""
import argparse
import csv
import json
import os
from pathlib import Path
import numpy as np


def export(out, tables):
    """Write a new local directory, never overwrite analysis outputs."""
    out = Path(out).resolve()
    root = Path(__file__).resolve().parent
    if out.is_relative_to(root):
        raise ValueError("Choose a separate output directory outside the code tree")
    out.mkdir(parents=True, exist_ok=False, mode=0o700)
    for name, rows in tables.items():
        if not rows:
            continue
        fields = list(dict.fromkeys(k for row in rows for k in row))
        with (out / (name + ".csv")).open("x", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)


def run(args):
    mode = args.analysis
    if mode in ("calibrate", "fixed", "dependence", "baseline"):
        from src.simulation import simulate
        from src.calibration import empirical_template
        template = None
        empirical = (mode in ("fixed", "baseline") and args.correlation == 2 or
                     mode == "dependence" and args.correlation == 7)
        if empirical and args.input:
            from src.pipeline import load_controls, development
            template = development(load_controls(args.input), template=True)
        elif empirical:
            if args.full:
                raise ValueError("full empirical cells require authorized inputs")
            rng = np.random.default_rng(123)
            template = empirical_template(rng.normal(size=(709, 360)), rng.normal(size=(709, 360)))
            print("Using independent synthetic template rows")
        result = simulate(args.n, mode, args.correlation, template, full=args.full)
        label = "full" if args.full else "demonstration"
        if mode == "calibrate":
            print(label, {k: v["validation_joint_false_failure"] for k, v in result.items()})
            return {"thresholds": list(result.values()),
                    "search": result["adaptive_joint_mc"]["candidate_search_table"]}
        print(label, mode, len(result), "rows")
        print("First regional pass probability", result[0]["region_pass_probability"])
        return {mode: result}
    from src.pipeline import fit, load_controls, decisions, development
    if args.input:
        data = load_controls(args.input)
    else:
        from examples.synthetic import generate
        data = generate()
        print("Synthetic controls only")
    if mode == "development":
        return development(data)
    fitted = fit(data)
    if mode == "history":
        from src.history import historical
        return historical(fitted)
    if mode == "mechanism":
        from src.mechanism import adaptation_simulation
        return {"mechanism": [r for m, src in fitted.items()
                              for r in adaptation_simulation(m, src, full=args.full)]}
    tables = decisions(fitted, args.exhaustive)
    print("Paired sites", tables["primary"][0]["n_sites"])
    print("G minus C (CRPS)", tables["primary"][0]["delta"])
    for row in tables["refit_contrasts"]:
        if row["role"] == "core_exploratory":
            print("Exploratory C_refit minus M2(15)", row["delta"])
    return tables


def main():
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("analysis", nargs="?", default="decision",
                   choices=["decision", "calibrate", "fixed", "dependence", "baseline",
                            "history", "development", "mechanism"])
    p.add_argument("--input", type=Path, help="authorized control-only NPZ")
    p.add_argument("--out", type=Path, help="new local output directory outside this repository")
    p.add_argument("--n", type=int, default=10)
    p.add_argument("--correlation", type=int, default=0, help="zero-based index in the mode's grid")
    p.add_argument("--full", action="store_true", help="use the large historical simulation budget")
    p.add_argument("--exhaustive", action="store_true", help="enumerate all 5 of 15 on minimal pools")
    args = p.parse_args()
    if args.input and not args.out:
        p.error("specify --out for an authorized analysis")
    if args.analysis == "development" and not args.input:
        p.error("development requires authorized controls")
    if args.input and args.analysis in ("calibrate", "baseline", "fixed", "dependence"):
        index = {"baseline": 2, "fixed": 2, "dependence": 7}.get(args.analysis)
        if args.correlation != index:
            p.error("this simulation cell does not use participant data")
    if args.analysis == "mechanism" and args.full and not args.input:
        p.error("the full prior-based experiment requires authorized controls")
    tables = run(args)
    if args.out:
        export(args.out, tables)
    print({k: len(v) for k, v in tables.items()})


if __name__ == "__main__":
    main()
