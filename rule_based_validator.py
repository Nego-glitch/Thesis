# ----------------------------------------------
# this file was temporary to test generated rule set
# it was not used for final validation
# ----------------------------------------------

import argparse, json
import pandas as pd
from typing import List, Dict, Any, Callable

# ---------- config ----------
FEATURES = [
    "Reljefu kopa",  # used to derive flags
    "Reljefs (galvenais)",
    "MGM tips",
    "Pēdējās zināmās atrašanās vietas noteiktība",
    "Meklēšanas teritorijas izmērs (km2)",
    "Redzamība",
]
TARGET = "Meklēšanas raksts"  # optional in CSV (for evaluation)

TERRAINS = [
    "Plakans", "Mežains", "Kalnains", "Piekrastes",
    "Pilsētas", "Arktisks/Ledājs", "Iekšzemes ūdeņi (Ezeri/Upes)", "Atklāti ūdeņi"
]


# ---------- preprocessing: derive "Has terrain: X" flags ----------
def add_terrain_flags(df, col="Reljefu kopa", sep=";"):
    present_sets = df[col].fillna("").apply(lambda s: set([x.strip() for x in str(s).split(sep) if x.strip()]))
    for t in TERRAINS:
        df[f"Has terrain: {t}"] = present_sets.apply(lambda S: "True" if t in S else "False")
    return df


# ---------- rule schema: {"name", "action", "all":[conds]} or {"any":[{"all":[...]}, ...]}
def _match_condition(row: pd.Series, cond: Dict[str, Any]) -> bool:
    op = cond["op"]
    field = cond["field"]
    if op == "eq":
        return row.get(field) == cond["value"]
    if op == "neq":
        return row.get(field) != cond["value"]
    if op == "in":
        return row.get(field) in cond["values"]
    if op == "nin":
        return row.get(field) not in cond["values"]
    raise ValueError(f"Unsupported op: {op}")


def _match_all(row: pd.Series, conds: List[Dict[str, Any]]) -> bool:
    return all(_match_condition(row, c) for c in conds)


def compile_rules(specs: List[Dict[str, Any]]) -> List[Callable[[pd.Series], str]]:
    compiled = []
    for spec in specs:
        if "all" in spec:
            pred = lambda r, all_=spec.get("all", []): _match_all(r, all_)
        elif "any" in spec:
            groups = [g.get("all", []) for g in spec["any"]]
            pred = lambda r, groups_=groups: any(_match_all(r, g) for g in groups_)
        else:
            pred = lambda r: True  # match-all (should be rare)
        compiled.append((spec.get("name", "rule"), spec["action"], pred))
    return compiled


def predict_by_rules(df: pd.DataFrame, compiled_rules) -> pd.Series:
    out = []
    for _, row in df.iterrows():
        decided = None
        for name, action, pred in compiled_rules:
            if pred(row):
                decided = action
                break
        out.append(decided or "Vizuālā skenēšana")  # fallback
    return pd.Series(out, index=df.index)


# ---------- CLI ----------
def parse_kv_pairs(kv_list):
    keymap = {
        "Reljefu_kopa": "Reljefu kopa",
        "Reljefs": "Reljefs (galvenais)",
        "MGM_tips": "MGM tips",
        "LKP": "Pēdējās zināmās atrašanās vietas noteiktība",
        "Area": "Meklēšanas teritorijas izmērs (km2)",
        "Redzamība": "Redzamība",
    }
    row = {}
    for kv in kv_list:
        if "=" not in kv: raise ValueError(f"Bad argument (key=value): {kv}")
        k, v = kv.split("=", 1)
        k, v = k.strip(), v.strip()
        row[keymap.get(k, k)] = v  # allow full names too
    # minimal required inputs for rules to work sensibly
    for c in ["Reljefu kopa", "MGM tips", "Pēdējās zināmās atrašanās vietas noteiktība",
              "Meklēšanas teritorijas izmērs (km2)", "Redzamība", "Reljefs (galvenais)"]:
        if c not in row:
            raise ValueError(f"Missing required field: {c}")
    return row


def main():
    ap = argparse.ArgumentParser(description="Check rule-based expert system predictions.")
    ap.add_argument("--rules", required=True, help="Path to rules.json (Apriori-mined or hand-authored)")
    ap.add_argument("--input_csv", help="CSV with features; optional target column for evaluation")
    ap.add_argument("--output_csv", help="Where to save predictions if using --input_csv")
    ap.add_argument("kv", nargs="*", help="Single-case key=value pairs")
    args = ap.parse_args()

    specs = json.load(open(args.rules, "r", encoding="utf-8"))
    compiled = compile_rules(specs)

    # Batch mode
    if args.input_csv:
        df = pd.read_csv(args.input_csv)
        # Normalize common short names
        df = df.rename(columns={
            "Reljefu_kopa": "Reljefu kopa",
            "Reljefs": "Reljefs (galvenais)",
            "MGM_tips": "MGM tips",
            "LKP": "Pēdējās zināmās atrašanās vietas noteiktība",
            "Area": "Meklēšanas teritorijas izmērs (km2)",
        })
        # Ensure needed columns exist
        missing = [c for c in FEATURES if c not in df.columns]
        if missing:
            raise ValueError(f"CSV missing columns: {missing}")
        df = add_terrain_flags(df)  # <- derive multi-terrain flags for rules that use them
        preds = predict_by_rules(df, compiled)
        out = df.copy()
        out["Predicted pattern (rules)"] = preds

        # Optional evaluation if ground truth present
        if TARGET in df.columns:
            try:
                from sklearn.metrics import classification_report, confusion_matrix
                print("\nRule-based classification report:")
                print(classification_report(df[TARGET], preds, digits=3))
                print("\nConfusion matrix:")
                print(confusion_matrix(df[TARGET], preds))
            except Exception as e:
                print(f"(Skipping metrics; install scikit-learn if you want them) [{e}]")

        if args.output_csv:
            out.to_csv(args.output_csv, index=False)
            print(f"Saved predictions to {args.output_csv}")
        else:
            print(out.to_string(index=False))
        return

    # Single-case mode
    if not args.kv:
        print("Provide either --input_csv or key=value pairs. Example:\n"
              "  python check_expert_system.py --rules rules.json "
              "Reljefu_kopa='Plakans;Mežains' Reljefs='Plakans' MGM_tips=Sauszemes "
              "LKP=Vidēja Area='Vidējs (1–10)' Redzamība=Vidēja")
        return

    row = parse_kv_pairs(args.kv)
    df_single = pd.DataFrame([row])
    df_single = add_terrain_flags(df_single)
    pred = predict_by_rules(df_single, compiled)[0]

    print("\nInput case:")
    for k, v in row.items():
        print(f"  {k}: {v}")
    print(f"\nExpert system predicted search pattern: {pred}\n")


if __name__ == "__main__":
    main()
