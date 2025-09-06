# --------------------------------------
# this script helps generate rule set for rule set system
# first version of rule generation, was used only for the first iteration of rule generation
# result too often was Hibrīdā meklēšana if Apvienotās was used
# --------------------------------------
import argparse
import json
import math

import pandas as pd
from mlxtend.frequent_patterns import apriori, association_rules
from tabulate import tabulate

# fields in CSV file
FIELDS = [
    "Reljefs (galvenais)",
    "MGM tips",
    "Pēdējās zināmās atrašanās vietas noteiktība",
    "Meklēšanas teritorijas izmērs (km2)",
    "Redzamība",
]
TARGET_COL = "Meklēšanas raksts"
TARGET_PREFIX = "TARGET_"

TERRAIN = [
    "Plakans", "Mežains", "Kalnains", "Piekrastes",
    "Pilsētas", "Arktisks/Ledājs", "Iekšzemes ūdeņi (Ezeri/Upes)", "Atklāti ūdeņi"
]


def add_terrain_flags(df, col="Reljefu kopa", sep=";"):
    """Derive 'Has terrain: <t>' = 'True'/'False' string fields from Reljefu kopa."""
    present_sets = df[col].fillna("").apply(lambda s: set([x.strip() for x in str(s).split(sep) if x.strip()]))
    for t in TERRAIN:
        df[f"Has terrain: {t}"] = present_sets.apply(lambda S: "True" if t in S else "False")
    return df


# ---------- stats ----------
def agresti_coull_ci(tp, n, alpha=0.05):
    if n == 0: return (None, None)
    z = 1.959963984540054  # 95%
    n_ = n + z * z
    p_ = (tp + 0.5 * z * z) / n_
    half = z * math.sqrt(p_ * (1 - p_) / n_)
    return max(0.0, p_ - half), min(1.0, p_ + half)


# ---------- encoding helpers ----------
def make_dummies(df: pd.DataFrame, use_multi_terrain: bool):
    """
    One-hot encode human fields and target.
    If use_multi_terrain: also add boolean columns HT_<terrain> for terrain presence in Reljefu kopa.
    """
    X = pd.get_dummies(df[FIELDS], prefix=FIELDS)

    if use_multi_terrain:
        # Boolean presence flags from Reljefu kopa
        rel = df["Reljefu kopa"].fillna("")
        for t in TERRAIN:
            X[f"HT_{t}"] = rel.apply(lambda s: t in [x.strip() for x in str(s).split(";") if x.strip()]).astype(bool)

    Y = pd.get_dummies(df[TARGET_COL], prefix=TARGET_PREFIX.rstrip("_"))
    return X, Y


def is_target_only(consq):
    return (len(consq) == 1) and list(consq)[0].startswith(TARGET_PREFIX)


def split_dummy(colname: str):
    # Split on the last underscore only – values can contain spaces/parentheses
    field, value = colname.rsplit("_", 1)
    return field, value


def antecedent_to_conditions(antecedent_fset):
    """
    Convert antecedent itemset to JSON conditions.
    - For standard dummy columns: FIELD_value  -> group same FIELD into {"op":"in"}.
    - For terrain presence flags: HT_<terrain> -> {"field":"Has terrain: <terrain>", "op":"eq", "value":"True"}
    """
    by_field = {}
    conds = []

    for dname in antecedent_fset:
        if dname.startswith("HT_"):
            terrain = dname.replace("HT_", "", 1)
            conds.append({"field": f"Has terrain: {terrain}", "op": "eq", "value": "True"})
            continue

        f, v = split_dummy(dname)  # e.g. "MGM tips_Sauszemes" -> ("MGM tips", "Sauszemes")
        if f.startswith(TARGET_PREFIX):
            continue
        by_field.setdefault(f, set()).add(v)

    for f, vals in by_field.items():
        vals = sorted(list(vals))
        if len(vals) == 1:
            conds.append({"field": f, "op": "eq", "value": vals[0]})
        else:
            conds.append({"field": f, "op": "in", "values": vals})
    return conds


# ---------- mining ----------
def mine_rules(df: pd.DataFrame, min_support=0.02, min_confidence=0.8, min_lift=1.5,
               max_len=3, min_n=200, alpha=0.05, preview_top=20, use_multi_terrain=True):
    X, Y = make_dummies(df, use_multi_terrain=use_multi_terrain)
    TX = pd.concat([X, Y], axis=1).astype(bool)

    freq = apriori(TX, min_support=min_support, use_colnames=True)
    rules = association_rules(freq, metric="confidence", min_threshold=min_confidence)
    rules = rules[rules["consequents"].apply(is_target_only)].copy()

    # antecedent length – count all items (HT_* and normal)
    rules["ante_len"] = rules["antecedents"].apply(len)

    # filters
    rules = rules[(rules["lift"] >= min_lift) & (rules["ante_len"] <= max_len)].copy()

    N = len(df)
    rules["n_covered"] = (rules["support"] * N).round().astype(int)
    rules["target"] = rules["consequents"].apply(lambda s: list(s)[0].replace(TARGET_PREFIX, "", 1))
    rules["tp"] = (rules["confidence"] * rules["n_covered"]).round().astype(int)

    lo, hi = [], []
    for tp, n in zip(rules["tp"], rules["n_covered"]):
        l, h = agresti_coull_ci(tp, n, alpha=alpha)
        lo.append(l if l is not None else 0.0)
        hi.append(h if h is not None else 1.0)
    rules["conf_lo"], rules["conf_hi"] = lo, hi

    # Chen/Agresti coverage guard
    rules = rules[rules["n_covered"] >= min_n].copy()

    rules = rules.sort_values(
        by=["confidence", "lift", "support", "ante_len"],
        ascending=[False, False, False, True]
    )

    if preview_top:
        cols = ["antecedents", "target", "support", "confidence", "conf_lo", "conf_hi", "lift", "n_covered", "ante_len"]
        # print("\nTop mined rules:")
        # print(rules[cols].head(preview_top).to_string(index=False))
        # Print the top rules as a pretty table
        print("\nTop mined rules:")
        print(tabulate(rules[cols].head(preview_top), headers='keys', tablefmt='pretty', showindex=False))

    specs = []
    for i, r in rules.iterrows():
        conds = antecedent_to_conditions(r["antecedents"])
        specs.append({
            "name": f"Apriori_{i}",
            "action": r["target"],
            "all": conds,
            "_metrics": {
                "support": float(r["support"]),
                "confidence": float(r["confidence"]),
                "conf_lo": float(r["conf_lo"]),
                "conf_hi": float(r["conf_hi"]),
                "lift": float(r["lift"]),
                "n_covered": int(r["n_covered"]),
                "antecedent_len": int(r["ante_len"]),
            }
        })
    return specs, rules


def main():
    ap = argparse.ArgumentParser()
    # input file with data, use case data, should include parameter values and target pattern, by
    # default will use rule_based_sar_multi.csv which is the largest file prepared
    ap.add_argument("--data", help="CSV file with synthetic data with cases to learn from",
                    default="sar_synthetic_10500_train.csv")
    # minimum support threshold, only rules over this threshold are selected 0.02 value means you need at least
    # 200 records out of 10000
    ap.add_argument("--min_support", type=float, default=0.02)
    # minimum confidence threshold, if condition is met the target is met, 0.80 means
    # 80% of targets is met because of this condition
    ap.add_argument("--min_confidence", type=float, default=0.80)
    # A rule must improve prediction at least 1.5× over random guessing (avoid spurious rules)
    # measures association strength beyond coincidence
    ap.add_argument("--min_lift", type=float, default=1.5)
    # maximum number of conditions on the left-hand side of a rule
    # a higher value increases search space and complexity
    ap.add_argument("--max_len", type=int, default=3)
    # rule must apply to at least 200 cases
    # useful when support as a percentage isn’t enough in small datasets
    ap.add_argument("--min_n", type=int, default=200)
    # statistical significance threshold (typically for hypothesis testing)
    # filter rules with statistically insignificant correlations
    # control false discovery rate
    ap.add_argument("--alpha", type=float, default=0.05)
    # how many top rules should be printed out, by default 20
    ap.add_argument("--preview_top", type=int, default=20)
    # file to output generated rules in json format
    ap.add_argument("--out", default="rules1.json")
    args = ap.parse_args()

    print("Generating rules based on file:", args.data)

    df = pd.read_csv(args.data)

    # check if all required fields are provided
    required = set(FIELDS + ["Reljefu kopa", TARGET_COL])
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Dataset missing required columns: {missing}")

    # call mine rules function to get rules
    specs, _ = mine_rules(
        df,
        min_support=args.min_support,
        min_confidence=args.min_confidence,
        min_lift=args.min_lift,
        max_len=args.max_len,
        min_n=args.min_n,
        alpha=args.alpha,
        preview_top=args.preview_top,
    )

    # write all rules to json file
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(specs, f, ensure_ascii=False, indent=2)

    print(f"\nExported {len(specs)} mined rules to: {args.out}")


if __name__ == "__main__":
    main()
