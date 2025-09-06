# --------------------------------------
# this script helps generate rule set for rule set system
# this is the final script used in the thesis
# it generates rules per class or in this case per search pattern
# also it adds some conditions not to set Apvienotais -> to Hibrīdais stright away
# --------------------------------------
import argparse
import json
import math
import pandas as pd
from mlxtend.frequent_patterns import apriori, association_rules
from tabulate import tabulate

# -------------------- Configuration --------------------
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

WATER = {"Atklāti ūdeņi", "Iekšzemes ūdeņi (Ezeri/Upes)", "Piekrastes"}
LAND = set(TERRAIN) - WATER


# -------------------- Stats helpers --------------------
def agresti_coull_ci(tp, n, alpha=0.05):
    """95% Agresti–Coull CI for a binomial proportion."""
    if n == 0:
        return (None, None)
    z = 1.959963984540054  # for alpha=0.05
    n_ = n + z * z
    p_ = (tp + 0.5 * z * z) / n_
    half = z * (p_ * (1 - p_) / n_) ** 0.5
    return max(0.0, p_ - half), min(1.0, p_ + half)


# -------------------- Encoding helpers --------------------
def make_dummies(df: pd.DataFrame, use_multi_terrain: bool):
    """
    One-hot encode categorical predictors and target.
    If use_multi_terrain=True: create HT_<terrain> boolean columns from 'Reljefu kopa'.
    """
    X = pd.get_dummies(df[FIELDS], prefix=FIELDS)
    if use_multi_terrain:
        rel = df["Reljefu kopa"].fillna("")
        for t in TERRAIN:
            X[f"HT_{t}"] = rel.apply(
                lambda s: t in [x.strip() for x in str(s).split(";") if x.strip()]
            ).astype(bool)
    Y = pd.get_dummies(df[TARGET_COL], prefix=TARGET_PREFIX.rstrip("_"))
    return X, Y


def is_target_only(consq):
    return (len(consq) == 1) and list(consq)[0].startswith(TARGET_PREFIX)


def split_dummy(colname: str):
    # Split on LAST '_' only, because values can contain spaces and parentheses
    field, value = colname.rsplit("_", 1)
    return field, value


def antecedent_to_conditions(antecedent_fset):
    """
    Convert an antecedent itemset to JSON-like rule conditions.
    - For standard dummy cols: FIELD_value -> group by field as 'eq'/'in'
    - For terrain flags: HT_<terrain> -> 'Has terrain: <terrain>' == True
    """
    by_field = {}
    conds = []
    for dname in antecedent_fset:
        if dname.startswith("HT_"):
            terrain = dname.replace("HT_", "", 1)
            conds.append({"field": f"Has terrain: {terrain}", "op": "eq", "value": "True"})
            continue
        f, v = split_dummy(dname)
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


# -------------------- Hybrid de-bias helpers --------------------
def antecedent_fields(ant):
    fields = set()
    has_any_ht = False
    terrs = set()
    for d in ant:
        if d.startswith("HT_"):
            has_any_ht = True
            terrs.add(d.replace("HT_", "", 1))
        else:
            f, _ = split_dummy(d)
            fields.add(f)
    return fields, has_any_ht, terrs


def is_informative_hybrid_rule(ant, target_label, ban_apvienotas_for_hybrid=False):
    """
    Reject trivial Hybrid rules that ONLY state terrain co-occurrence (e.g., water+land)
    without any operational context (area, visibility, LKP, MGM, or main relief).
    Optionally also ban rules that key on 'MGM tips_Apvienotās' → Hybrid.
    """
    if target_label != "Hibrīdā meklēšana":
        return True

    # Optional ban: antecedent includes MGM tips_Apvienotās
    if ban_apvienotas_for_hybrid and any(
            d.startswith("MGM tips_") and d.endswith("Apvienotās") for d in ant
    ):
        return False

    fields, has_ht, terrs = antecedent_fields(ant)
    # If antecedent contains at least one non-terrain field, accept (adds operational context)
    if any(f in fields for f in [
        "MGM tips", "Pēdējās zināmās atrašanās vietas noteiktība",
        "Meklēšanas teritorijas izmērs (km2)", "Redzamība", "Reljefs (galvenais)"
    ]):
        return True
    if not has_ht:
        return True

    # Terrain-only: treat as trivial → reject by default
    has_water = any(t in WATER for t in terrs)
    has_land = any(t in LAND for t in terrs)
    if has_water and has_land and len(terrs) >= 2:
        return False
    return False


# -------------------- Core mining utilities --------------------
def mine_once(df: pd.DataFrame,
              min_support=0.02, min_confidence=0.80, min_lift=1.5,
              max_len=3, min_n=200, alpha=0.05, min_leverage=0.0,
              use_multi_terrain=True,
              ban_apvienotas_for_hybrid=False,
              keep_trivial_hybrid=False):
    """One pass of Apriori + association_rules + filtering; returns a DataFrame of rules."""
    X, Y = make_dummies(df, use_multi_terrain=use_multi_terrain)
    TX = pd.concat([X, Y], axis=1).astype(bool)

    freq = apriori(TX, min_support=min_support, use_colnames=True)
    rules = association_rules(freq, metric="confidence", min_threshold=min_confidence)
    rules = rules[rules["consequents"].apply(is_target_only)].copy()

    rules["ante_len"] = rules["antecedents"].apply(len)

    # core filters
    rules = rules[(rules["lift"] >= min_lift) &
                  (rules["ante_len"] <= max_len)].copy()
    if min_leverage > 0 and "leverage" in rules.columns:
        rules = rules[rules["leverage"] >= min_leverage].copy()

    N = len(df)
    rules["n_covered"] = (rules["support"] * N).round().astype(int)
    rules["target"] = rules["consequents"].apply(lambda s: list(s)[0].replace(TARGET_PREFIX, "", 1))
    rules["tp"] = (rules["confidence"] * rules["n_covered"]).round().astype(int)

    # CIs
    lo, hi = [], []
    for tp, n in zip(rules["tp"], rules["n_covered"]):
        l, h = agresti_coull_ci(tp, n, alpha=alpha)
        lo.append(l if l is not None else 0.0)
        hi.append(h if h is not None else 1.0)
    rules["conf_lo"], rules["conf_hi"] = lo, hi

    # absolute coverage guard
    rules = rules[rules["n_covered"] >= min_n].copy()

    # de-bias hybrid
    if not keep_trivial_hybrid:
        mask_inf = []
        for ant, tgt in zip(rules["antecedents"], rules["target"]):
            mask_inf.append(is_informative_hybrid_rule(
                ant, tgt, ban_apvienotas_for_hybrid=ban_apvienotas_for_hybrid
            ))
        rules = rules[pd.Series(mask_inf, index=rules.index)]

    return rules


def select_top_per_class(rules_df: pd.DataFrame, per_class_top=25):
    """Return top-K per class sorted by confidence, lift, support, then shorter antecedents."""
    selected = []
    for klass, grp in rules_df.groupby("target", sort=False):
        g = grp.sort_values(by=["confidence", "lift", "support", "ante_len"],
                            ascending=[False, False, False, True]).head(per_class_top)
        selected.append(g)
    if selected:
        return pd.concat(selected, axis=0)
    return rules_df.iloc[0:0].copy()


# -------------------- Two-pass mining with per-class minimums --------------------
def mine_rules_two_pass(df: pd.DataFrame,
                        # strict/global thresholds
                        min_support=0.02, min_confidence=0.80, min_lift=1.5,
                        max_len=3, min_n=200, alpha=0.05, min_leverage=0.0,
                        use_multi_terrain=True,
                        per_class_top=25, per_class_min=10,
                        # relaxed thresholds for rare classes
                        relaxed_min_support=0.01, relaxed_min_confidence=0.75,
                        relaxed_min_lift=1.3, relaxed_min_n=100, relaxed_min_leverage=0.0,
                        # de-bias options
                        keep_trivial_hybrid=False,
                        ban_apvienotas_for_hybrid=False,
                        preview_top=20):
    # Pass 1: strict
    rules1 = mine_once(
        df,
        min_support=min_support, min_confidence=min_confidence, min_lift=min_lift,
        max_len=max_len, min_n=min_n, alpha=alpha, min_leverage=min_leverage,
        use_multi_terrain=use_multi_terrain,
        ban_apvienotas_for_hybrid=ban_apvienotas_for_hybrid,
        keep_trivial_hybrid=keep_trivial_hybrid
    )
    sel1 = select_top_per_class(rules1, per_class_top=per_class_top)

    # Identify deficits
    want_more = {}
    for klass in df[TARGET_COL].unique():
        have = len(sel1[sel1["target"] == klass]) if not sel1.empty else 0
        if have < per_class_min:
            want_more[klass] = per_class_min - have

    # Pass 2: relaxed (only if needed)
    if want_more:
        rules2 = mine_once(
            df,
            min_support=relaxed_min_support, min_confidence=relaxed_min_confidence, min_lift=relaxed_min_lift,
            max_len=max_len, min_n=relaxed_min_n, alpha=alpha, min_leverage=relaxed_min_leverage,
            use_multi_terrain=use_multi_terrain,
            ban_apvienotas_for_hybrid=ban_apvienotas_for_hybrid,
            keep_trivial_hybrid=keep_trivial_hybrid
        )
        # Deduplicate: remove rules already chosen in sel1 (by antecedent+target)
        if not sel1.empty and not rules2.empty:
            keys1 = set((frozenset(a), t) for a, t in zip(sel1["antecedents"], sel1["target"]))
            mask = []
            for a, t in zip(rules2["antecedents"], rules2["target"]):
                mask.append((frozenset(a), t) not in keys1)
            rules2 = rules2[pd.Series(mask, index=rules2.index)]

        # For each underrepresented class, add up to deficit
        add_chunks = []
        for klass, need in want_more.items():
            g = rules2[rules2["target"] == klass].sort_values(
                by=["confidence", "lift", "support", "ante_len"],
                ascending=[False, False, False, True]
            ).head(max(0, need))
            add_chunks.append(g)
        extra = pd.concat(add_chunks, axis=0) if add_chunks else rules2.iloc[0:0]
        # Combine with strict selection and then cap at per_class_top
        combined = pd.concat([sel1, extra], axis=0) if not sel1.empty else extra
        final = select_top_per_class(combined, per_class_top=per_class_top)
    else:
        final = sel1

    # Preview
    if preview_top:
        cols = ["target", "antecedents", "support", "confidence", "conf_lo", "conf_hi",
                "lift", "leverage", "n_covered", "ante_len"]
        print("\nTop mined rules per class (strict + relaxed, capped):")
        for klass, grp in final.groupby("target", sort=False):
            print(f"\n=== {klass} ===")
            print(tabulate(grp[cols].head(min(preview_top, len(grp))),
                           headers='keys', tablefmt='pretty', showindex=False))

    # JSON group
    grouped = {}
    for i, r in final.iterrows():
        conds = antecedent_to_conditions(r["antecedents"])
        spec = {
            "name": f"Apriori_{i}",
            "action": r["target"],
            "all": conds,
            "_metrics": {
                "support": float(r["support"]),
                "confidence": float(r["confidence"]),
                "conf_lo": float(r["conf_lo"]),
                "conf_hi": float(r["conf_hi"]),
                "lift": float(r["lift"]),
                "leverage": float(r.get("leverage", 0.0)),
                "n_covered": int(r["n_covered"]),
                "antecedent_len": int(r["ante_len"]),
            }
        }
        grouped.setdefault(r["target"], []).append(spec)

    # Return grouped JSON-ish and the final rules DF
    return grouped, final


# -------------------- Main --------------------
def main():
    # This is very important, we can tweak our algorithm with flags
    # Thresholds too strict
    # If no antecedent meets your min_support, min_confidence, min_lift, or min_n, the algorithm won’t generate any rules for that class.
    # Class is rare
    # If only ~0.5% of rows are, say, Paplašinātā kvadrāta, that’s ~50 cases in 10,500 rows. If your min_support=0.02 (~200 cases), you’ll get zero rules.
    # Feature combinations not distinctive
    # If the features for that class overlap too much with other classes (e.g. Spiral vs Expanding Square), no strong rules will emerge.

    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="sar_synthetic_10500_train.csv",
                    help="CSV file with synthetic data (must include features + target)")
    # Strict/global thresholds
    ap.add_argument("--min_support", type=float, default=0.02)
    ap.add_argument("--min_confidence", type=float, default=0.80)
    ap.add_argument("--min_lift", type=float, default=1.5)
    ap.add_argument("--max_len", type=int, default=3)
    ap.add_argument("--min_n", type=int, default=200)
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--min_leverage", type=float, default=0.0)
    # Per-class selection
    ap.add_argument("--per_class_top", type=int, default=25,
                    help="Max number of rules to keep per target class")
    ap.add_argument("--per_class_min", type=int, default=10,
                    help="Ensure at least this many rules per class using relaxed pass")
    # Relaxed thresholds for rare classes
    ap.add_argument("--relaxed_min_support", type=float, default=0.01)
    ap.add_argument("--relaxed_min_confidence", type=float, default=0.75)
    ap.add_argument("--relaxed_min_lift", type=float, default=1.3)
    ap.add_argument("--relaxed_min_n", type=int, default=100)
    ap.add_argument("--relaxed_min_leverage", type=float, default=0.0)
    # De-bias options
    ap.add_argument("--no_multi_terrain_flags", action="store_true",
                    help="Disable HT_* terrain presence flags to reduce Hybrid bias")
    ap.add_argument("--keep_trivial_hybrid", action="store_true",
                    help="Keep terrain-only Hybrid rules (off by default)")
    ap.add_argument("--ban_apvienotas_for_hybrid", action="store_true",
                    help="Drop Hybrid rules whose antecedent includes 'MGM tips_Apvienotās'")
    # Misc
    ap.add_argument("--preview_top", type=int, default=20)
    ap.add_argument("--out", default="rules2.json")
    args = ap.parse_args()

    print("Generating rules based on file:", args.data)
    df = pd.read_csv(args.data)

    # Required columns
    required_base = {
        "MGM tips", "Reljefu kopa", "Reljefs (galvenais)",
        "Pēdējās zināmās atrašanās vietas noteiktība",
        "Meklēšanas teritorijas izmērs (km2)", "Redzamība", "Meklēšanas raksts"
    }
    missing_base = [c for c in required_base if c not in df.columns]
    if missing_base:
        raise ValueError(f"Dataset missing required columns: {missing_base}")

    has_multi = "Reljefu kopa" in df.columns
    grouped, rules_final = mine_rules_two_pass(
        df,
        min_support=args.min_support,
        min_confidence=args.min_confidence,
        min_lift=args.min_lift,
        max_len=args.max_len,
        min_n=args.min_n,
        alpha=args.alpha,
        min_leverage=args.min_leverage,
        use_multi_terrain=(not args.no_multi_terrain_flags) and has_multi,
        per_class_top=args.per_class_top,
        per_class_min=args.per_class_min,
        relaxed_min_support=args.relaxed_min_support,
        relaxed_min_confidence=args.relaxed_min_confidence,
        relaxed_min_lift=args.relaxed_min_lift,
        relaxed_min_n=args.relaxed_min_n,
        relaxed_min_leverage=args.relaxed_min_leverage,
        keep_trivial_hybrid=args.keep_trivial_hybrid,
        ban_apvienotas_for_hybrid=args.ban_apvienotas_for_hybrid,
        preview_top=args.preview_top,
    )

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(grouped, f, ensure_ascii=False, indent=2)

    counts = {k: len(v) for k, v in grouped.items()}
    print("\nExported rules per class:", counts)
    print(f"Total exported rules: {sum(counts.values())}  →  {args.out}")


if __name__ == "__main__":
    main()
