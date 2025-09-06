# ----------------------------------------------
# this script file is the one used in final validation, where both rule based and decision tree bases systems
# are validated and their result compared
# ----------------------------------------------

import argparse, json
import joblib
import pandas as pd
import numpy as np

from sklearn.base import BaseEstimator, TransformerMixin  # to load pipeline
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

# -------------------- constants --------------------
TERRAINS = [
    "Plakans","Mežains","Kalnains","Piekrastes",
    "Pilsētas","Arktisks/Ledājs","Iekšzemes ūdeņi (Ezeri/Upes)","Atklāti ūdeņi"
]
FEATURES = [
    "Reljefu kopa",
    "MGM tips",
    "Pēdējās zināmās atrašanās vietas noteiktība",
    "Meklēšanas teritorijas izmērs (km2)",
    "Redzamība",
]
TARGET = "Meklēšanas raksts"

# -------------------- MultiTerrainBinarizer (for joblib) --------------------
class MultiTerrainBinarizer(BaseEstimator, TransformerMixin):
    def __init__(self, terrains=None, separator=";"):
        self.terrains = terrains if terrains is not None else TERRAINS
        self.separator = separator
    def fit(self, X, y=None): return self
    def transform(self, X):
        if isinstance(X, pd.DataFrame):
            col = X.iloc[:, 0].fillna("")
        else:
            col = pd.Series(X.ravel()).fillna("")
        rows = []
        for s in col:
            present = {t.strip() for t in str(s).split(self.separator) if t.strip()}
            rows.append([1 if t in present else 0 for t in self.terrains])
        return np.array(rows, dtype=np.float32)
    def get_feature_names_out(self, input_features=None):
        return [f"terr_{t}" for t in self.terrains]

# -------------------- helpers --------------------
def add_terrain_flags(df, col="Reljefu kopa", sep=";"):
    """Add 'Has terrain: <t>' = 'True'/'False' columns for rules engine."""
    S = df[col].fillna("").apply(lambda s: set([x.strip() for x in str(s).split(sep) if x.strip()]))
    for t in TERRAINS:
        df[f"Has terrain: {t}"] = S.apply(lambda st: "True" if t in st else "False")
    return df

def get_feature_names(preproc: ColumnTransformer):
    """Rebuild feature names after ColumnTransformer (terrain binarizer + OHE)."""
    names = []
    for name, trans, cols in preproc.transformers_:
        if name == "remainder" and trans == "drop":
            continue
        if name == "terrains":
            binarizer = trans.named_steps["multi_hot"]
            names.extend(list(binarizer.get_feature_names_out()))
        elif name == "cats":
            ohe = trans
            try:
                names.extend(list(ohe.get_feature_names_out(
                    ["MGM tips","Pēdējās zināmās atrašanās vietas noteiktība",
                     "Meklēšanas teritorijas izmērs (km2)","Redzamība"]
                )))
            except Exception:
                cats = [list(c) for c in ohe.categories_]
                bases = ["MGM tips","Pēdējās zināmās atrašanās vietas noteiktība",
                         "Meklēšanas teritorijas izmērs (km2)","Redzamība"]
                for base, cat_list in zip(bases, cats):
                    for v in cat_list:
                        names.append(f"{base}_{v}")
        else:
            names.append(str(name))
    return names

# -------------------- rules engine (keeps only rule itself) --------------------
def _match_condition(row: pd.Series, cond):
    op, field = cond["op"], cond["field"]
    if op == "eq":  return row.get(field) == cond.get("value")
    if op == "neq": return row.get(field) != cond.get("value")
    if op == "in":  return row.get(field) in cond.get("values", [])
    if op == "nin": return row.get(field) not in cond.get("values", [])
    return False

def _match_all(row: pd.Series, conds):
    return all(_match_condition(row, c) for c in conds)

def _compile_single_rule(rule_spec):
    """Return (name, action, predicate, spec_ref) where predicate(row)->bool."""
    if "any" in rule_spec:
        groups = [g.get("all", []) for g in rule_spec["any"]]
        pred = lambda s, groups_=groups: any(_match_all(s, g) for g in groups_)
    else:
        conds = rule_spec.get("all", [])
        pred = lambda s, conds_=conds: _match_all(s, conds_)
    return (rule_spec.get("name","rule"), rule_spec["action"], pred, rule_spec)

def compile_rules(spec):
    """
    Accepts:
      - list of rule specs, or
      - dict {class: [rule specs, ...]} (grouped export).
    Returns flat list of (name, action, predicate, spec_ref).
    """
    if isinstance(spec, dict):
        specs_all = []
        for _, arr in spec.items():
            specs_all.extend(arr)
    else:
        specs_all = list(spec)
    compiled = [_compile_single_rule(r) for r in specs_all]
    return compiled

def predict_rule_with_name_and_spec(row: pd.Series, compiled_rules):
    for name, action, pred, spec_ref in compiled_rules:
        if pred(row):
            return action, name, spec_ref
    return "Vizuālā skenēšana", "Fallback_default", {"name":"Fallback_default","action":"Vizuālā skenēšana","all":[]}

# -------------------- tree path explanation --------------------
def explain_tree_path(pipe: Pipeline, feature_names, class_names, row: pd.Series):
    pre = pipe.named_steps["prep"]
    clf = pipe.named_steps["clf"]

    X_raw = pd.DataFrame([{
        "Reljefu kopa": row["Reljefu kopa"],
        "MGM tips": row["MGM tips"],
        "Pēdējās zināmās atrašanās vietas noteiktība": row["Pēdējās zināmās atrašanās vietas noteiktība"],
        "Meklēšanas teritorijas izmērs (km2)": row["Meklēšanas teritorijas izmērs (km2)"],
        "Redzamība": row["Redzamība"],
    }])
    X_trans = pre.transform(X_raw)
    node_indicator = clf.decision_path(X_trans)
    nids = node_indicator.indices[node_indicator.indptr[0]: node_indicator.indptr[1]]

    steps = []
    for nid in nids:
        left = clf.tree_.children_left[nid]
        right = clf.tree_.children_right[nid]
        if left == -1 and right == -1:
            counts = clf.tree_.value[nid][0]
            pred = class_names[int(np.argmax(counts))]
            steps.append(f"leaf[{nid}] → '{pred}' (counts={counts.tolist()})")
        else:
            fid = int(clf.tree_.feature[nid])
            thr = float(clf.tree_.threshold[nid])
            fname = feature_names[fid] if 0 <= fid < len(feature_names) else f"f{fid}"
            val = float(X_trans[0, fid])
            direction = "left (≤)" if val <= thr else "right (>)"
            steps.append(f"node[{nid}]: {fname} ≤ {thr:.3f}? value={val:.3f} → {direction}")
    return " | ".join(steps)

# -------------------- main --------------------
def main():
    ap = argparse.ArgumentParser(description="Compare rules.json vs decision_tree_sar_pipeline.joblib on a labeled CSV.")
    ap.add_argument("--rules", required=True, help="Path to rules.json")
    ap.add_argument("--pipeline", required=True, help="Path to decision_tree_sar_pipeline.joblib")
    ap.add_argument("--input_csv", required=True, help="Path to sar_synthetic_4500_test.csv (must include ground truth)")
    ap.add_argument("--out_csv", default="", help="Optional: save full per-row comparison table to CSV")
    ap.add_argument("--show_head", type=int, default=10, help="Show first N rows of the comparison table")
    args = ap.parse_args()

    # Load data
    df = pd.read_csv(args.input_csv).rename(columns={
        "Reljefu_kopa": "Reljefu kopa",
        "MGM_tips": "MGM tips",
        "LKP": "Pēdējās zināmās atrašanās vietas noteiktība",
        "Area": "Meklēšanas teritorijas izmērs (km2)",
    })
    needed = set(FEATURES + [TARGET])
    missing = [c for c in needed if c not in df.columns]
    if missing:
        raise ValueError(f"Input CSV missing required columns: {missing}")

    # Add terrain flags for rules engine
    df = add_terrain_flags(df)

    # Load pipeline (prep + clf)
    pipe: Pipeline = joblib.load(args.pipeline)
    pre: ColumnTransformer = pipe.named_steps["prep"]
    clf = pipe.named_steps["clf"]
    feature_names = get_feature_names(pre)
    try:
        class_names = pipe.named_steps["clf"].classes_
    except Exception:
        class_names = pipe.classes_

    # Load rules (+ compile with spec retention)
    with open(args.rules, "r", encoding="utf-8") as f:
        rulespec = json.load(f)
    compiled_rules = compile_rules(rulespec)

    # Predictions
    X_raw = df[["Reljefu kopa","MGM tips","Pēdējās zināmās atrašanās vietas noteiktība",
                "Meklēšanas teritorijas izmērs (km2)","Redzamība"]]
    y_true = df[TARGET]

    y_tree = pipe.predict(X_raw)

    y_rules = []
    matched_rule = []
    matched_rule_spec = []
    for _, row in df.iterrows():
        pred, rname, rspec = predict_rule_with_name_and_spec(row, compiled_rules)
        y_rules.append(pred)
        matched_rule.append(rname)
        # keep ONLY the rule itself (no metrics)
        keep = {k: v for k, v in rspec.items() if k in ("name","action","all","any")}
        matched_rule_spec.append(keep)
    y_rules = np.array(y_rules)

    # Accuracies
    tree_acc = float((y_tree == y_true).mean())
    rules_acc = float((y_rules == y_true).mean())

    # Build output with explanations
    out = df.copy()
    out["Predicted_tree"] = y_tree
    out["Predicted_rules"] = y_rules
    out["Matched_rule"] = matched_rule
    out["Matched_rule_spec"] = matched_rule_spec
    out["Tree_correct?"] = (y_tree == y_true)
    out["Rules_correct?"] = (y_rules == y_true)

    # One example where RULES were incorrect (if any)
    rules_wrong_example = None
    ix = np.where(~out["Rules_correct?"].values)[0]
    if len(ix) > 0:
        i = int(ix[0])
        row = out.iloc[i]
        try:
            tree_path = explain_tree_path(pipe, feature_names, class_names, row)
        except Exception as e:
            tree_path = f"(could not trace tree path: {e})"
        rules_wrong_example = {
            "index": i,
            "input": {k: row[k] for k in FEATURES},
            "matched_rule": row["Matched_rule"],
            "matched_rule_spec": row["Matched_rule_spec"],  # only rule, no metrics
            "rules_pred": row["Predicted_rules"],
            "true_target": row[TARGET],
            "tree_pred": row["Predicted_tree"],
            "tree_path": tree_path
        }

    # One example where TREE was incorrect (if any)
    tree_wrong_example = None
    ix2 = np.where(~out["Tree_correct?"].values)[0]
    if len(ix2) > 0:
        j = int(ix2[0])
        row2 = out.iloc[j]
        try:
            tree_path2 = explain_tree_path(pipe, feature_names, class_names, row2)
        except Exception as e:
            tree_path2 = f"(could not trace tree path: {e})"
        tree_wrong_example = {
            "index": j,
            "input": {k: row2[k] for k in FEATURES},
            "tree_pred": row2["Predicted_tree"],
            "true_target": row2[TARGET],
            "tree_path": tree_path2,
            "matched_rule": row2["Matched_rule"],
            "matched_rule_spec": row2["Matched_rule_spec"],  # only rule, no metrics
            "rules_pred": row2["Predicted_rules"]
        }

    # Print summary
    print(f"\nAccuracy (Decision Tree): {tree_acc*100:.2f}%")
    print(f"Accuracy (Rules):         {rules_acc*100:.2f}%")

    if rules_wrong_example:
        print("\nExample where RULES were incorrect (showing the exact rule only):")
        print(json.dumps(rules_wrong_example, ensure_ascii=False, indent=2))
    else:
        print("\nNo incorrect RULES examples found (all correct on this set).")

    if tree_wrong_example:
        print("\nExample where TREE was incorrect (shows node-by-node path):")
        print(json.dumps(tree_wrong_example, ensure_ascii=False, indent=2))
    else:
        print("\nNo incorrect TREE examples found (all correct on this set).")

    # Optional CSV output (flatten rule spec to a single JSON string for CSV)
    if args.out_csv:
        out_csv = out.copy()
        out_csv["Matched_rule_spec"] = out_csv["Matched_rule_spec"].apply(lambda x: json.dumps(x, ensure_ascii=False))
        out_cols = FEATURES + [TARGET, "Predicted_tree","Predicted_rules",
                               "Matched_rule","Matched_rule_spec","Tree_correct?","Rules_correct?"]
        out_csv[out_cols].to_csv(args.out_csv, index=False, encoding="utf-8")
        print(f"\nSaved detailed comparison to: {args.out_csv}")

if __name__ == "__main__":
    main()
