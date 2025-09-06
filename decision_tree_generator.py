# ----------------------------------------------
# this file was used to generate decision tree
# it outputs all required information for validation afterward
# this script is also capable to describe step by step a specific decision
# parameters --trace_csv and --trace_out should be used in that case
# it was used for final decision tree generation
# ----------------------------------------------
import argparse
import json
import joblib
import numpy as np
import pandas as pd
from pathlib import Path
import unicodedata

from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier, export_graphviz
from sklearn.metrics import classification_report, confusion_matrix

# Optional matplotlib import for PNG plot fallback
import matplotlib.pyplot as plt
from sklearn import tree as sktree

# -------------------- constants --------------------
TERRAIN_ALL = [
    "Plakans","Mežains","Kalnains","Piekrastes",
    "Pilsētas","Arktisks/Ledājs","Iekšzemes ūdeņi (Ezeri/Upes)","Atklāti ūdeņi"
]

FEATURES_CATEG = [
    "MGM tips",
    "Pēdējās zināmās atrašanās vietas noteiktība",
    "Meklēšanas teritorijas izmērs (km2)",
    "Redzamība",
]
TERRAIN_SET_COL = "Reljefu kopa"
TARGET = "Meklēšanas raksts"

# -------------------- multi-terrain binarizer --------------------
class MultiTerrainBinarizer(BaseEstimator, TransformerMixin):
    """
    Converts the semicolon-separated 'Reljefu kopa' into multi-hot binary columns
    in the fixed order TERRAIN_ALL.
    """
    def __init__(self, terrains=None, separator=";"):
        self.terrains = terrains if terrains is not None else TERRAIN_ALL
        self.separator = separator

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        # X is expected to be a single-column 2D (DataFrame or 2D array)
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
        # nice readable names
        return [f"terr_{t}" for t in self.terrains]

# -------------------- helpers --------------------
def sanitize_label(s: str) -> str:
    """
    Make a string Graphviz/label safe:
    - Normalize to NFKD and strip combining marks (diacritics).
    - Replace some punctuation, remove parentheses to avoid DOT parsing issues.
    - Collapse spaces to underscores.
    """
    if not isinstance(s, str):
        s = str(s)
    # Normalize and strip accents
    s_norm = unicodedata.normalize("NFKD", s)
    s_ascii = "".join(ch for ch in s_norm if not unicodedata.combining(ch))
    # Replace problem characters
    s_ascii = s_ascii.replace("–", "-").replace("—", "-")
    s_ascii = s_ascii.replace("(", "").replace(")", "")
    s_ascii = s_ascii.replace("[", "").replace("]", "")
    s_ascii = s_ascii.replace("{", "").replace("}", "")
    s_ascii = s_ascii.replace("≤", "<=").replace("≥", ">=")
    # Spaces to underscores
    s_ascii = "_".join(s_ascii.split())
    return s_ascii

def get_feature_names(preproc: ColumnTransformer):
    """
    Build the final feature name list after ColumnTransformer.
    - terrains: names from MultiTerrainBinarizer.get_feature_names_out()
    - cats: OneHotEncoder categories_
    """
    names = []
    for name, trans, cols in preproc.transformers_:
        if name == "remainder" and trans == "drop":
            continue
        if name == "terrains":
            # our Pipeline -> MultiTerrainBinarizer
            binarizer = trans.named_steps["multi_hot"]
            names.extend(list(binarizer.get_feature_names_out()))
        elif name == "cats":
            ohe = trans
            try:
                names.extend(list(ohe.get_feature_names_out(FEATURES_CATEG)))
            except Exception:
                cats = [list(c) for c in ohe.categories_]
                for base, cat_list in zip(FEATURES_CATEG, cats):
                    for v in cat_list:
                        names.append(f"{base}_{v}")
        else:
            names.append(str(name))
    return names

def export_tree_json(clf: DecisionTreeClassifier, feature_names, class_names, out_path: str):
    """
    Export the fitted sklearn DecisionTreeClassifier into a JSON list of nodes.
    Each node includes split feature (if any), threshold, children, impurity, samples, and prediction.
    """
    tree_ = clf.tree_
    nodes = []
    for i in range(tree_.node_count):
        is_leaf = (tree_.children_left[i] == -1)
        node = {
            "id": int(i),
            "is_leaf": bool(is_leaf),
            "impurity": float(tree_.impurity[i]),
            "n_node_samples": int(tree_.n_node_samples[i]),
            "weighted_n_node_samples": float(tree_.weighted_n_node_samples[i]),
        }
        # class distribution at node
        value = tree_.value[i][0].tolist()
        node["class_counts"] = value
        node["predicted_class"] = class_names[int(np.argmax(tree_.value[i][0]))]

        if not is_leaf:
            fid = int(tree_.feature[i])
            thresh = float(tree_.threshold[i])
            node.update({
                "feature_index": fid,
                "feature_name": feature_names[fid] if 0 <= fid < len(feature_names) else f"f{fid}",
                "threshold": thresh,
                "left_child": int(tree_.children_left[i]),
                "right_child": int(tree_.children_right[i]),
                # Reminder: sklearn splits with condition X[feature] <= threshold to go left
                "rule": f"{feature_names[fid]} <= {thresh:.6f} -> left else right"
            })
        nodes.append(node)

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({
            "n_nodes": int(tree_.node_count),
            "n_features": int(tree_.n_features),
            "classes": list(class_names),
            "feature_names": list(feature_names),
            "nodes": nodes
        }, f, ensure_ascii=False, indent=2)

def try_export_graphviz(clf, feature_names, class_names, dot_path, dot_png_path=None):
    """
    Export Graphviz DOT. If Graphviz 'dot' is available and dot_png_path is provided,
    also render a PNG from the DOT.
    """
    # Sanitize names for DOT to avoid syntax errors
    safe_features = [sanitize_label(f) for f in feature_names]
    safe_classes  = [sanitize_label(c) for c in class_names]

    export_graphviz(
        clf,
        out_file=dot_path,
        feature_names=safe_features,
        class_names=list(safe_classes),
        filled=True, rounded=True, special_characters=True,
        proportion=True, impurity=True
    )
    print(f"DOT exported to: {dot_path}")
    if dot_png_path:
        try:
            import subprocess, shlex
            cmd = f'dot -Tpng "{dot_path}" -o "{dot_png_path}"'
            subprocess.check_call(shlex.split(cmd))
            print(f"Graphviz PNG exported to: {dot_png_path}")
        except Exception as e:
            print(f"(Skipping Graphviz PNG; 'dot' not found or failed) Reason: {e}")

def export_tree_matplotlib_png(clf, feature_names, class_names, png_path, dpi=300):
    """
    Render the tree with matplotlib (no Graphviz required).
    """
    # Use original (unsanitized) names here; matplotlib handles unicode fine.
    plt.figure(figsize=(28, 16))
    sktree.plot_tree(
        clf,
        feature_names=feature_names,
        class_names=list(class_names),
        filled=True,
        rounded=True,
        proportion=True,  # draw boxes proportional to samples
        impurity=True
    )
    plt.tight_layout()
    plt.savefig(png_path, dpi=dpi)
    plt.close()
    print(f"Matplotlib PNG exported to: {png_path}")

def trace_paths_for_cases(pipeline: Pipeline, clf: DecisionTreeClassifier,
                          feature_names: list, class_names: list,
                          df_cases: pd.DataFrame):
    """
    For each input case (with raw columns), write the decision path (nodes and conditions used).
    """
    X_raw = df_cases[[TERRAIN_SET_COL] + FEATURES_CATEG]
    X_trans = pipeline.named_steps["prep"].transform(X_raw)  # preprocessed matrix
    paths = clf.decision_path(X_trans)  # CSR matrix (n_samples, n_nodes)
    leaf_ids = clf.apply(X_trans)

    reports = []
    for idx in range(X_trans.shape[0]):
        case = df_cases.iloc[idx].to_dict()
        node_indices = paths[idx].indices  # nodes visited
        leaf = int(leaf_ids[idx])
        steps = []
        for nid in node_indices:
            left = clf.tree_.children_left[nid]
            right = clf.tree_.children_right[nid]
            if left == -1 and right == -1:
                # leaf
                pred = class_names[int(np.argmax(clf.tree_.value[nid][0]))]
                steps.append({
                    "node": int(nid),
                    "leaf": True,
                    "predict": pred,
                    "class_counts": clf.tree_.value[nid][0].tolist()
                })
            else:
                fid = int(clf.tree_.feature[nid])
                thr = float(clf.tree_.threshold[nid])
                fname = feature_names[fid] if 0 <= fid < len(feature_names) else f"f{fid}"
                # Determine side taken
                went_left = (X_trans[idx, fid] <= thr)
                go = "left" if went_left else "right"
                steps.append({
                    "node": int(nid),
                    "leaf": False,
                    "feature": fname,
                    "threshold": thr,
                    "sample_value": float(X_trans[idx, fid]),
                    "direction": go
                })
        reports.append({
            "case_index": idx,
            "input": case,
            "leaf_id": leaf,
            "path": steps
        })
    return reports

# -------------------- main --------------------
def main():
    ap = argparse.ArgumentParser(description="Train + export a decision tree for SAR pattern selection.")
    ap.add_argument("--data", default="sar_synthetic_full_15000.csv",
                    help="Path to training CSV with required columns.")
    ap.add_argument("--out_pipeline", default="decision_tree_sar_pipeline.joblib",
                    help="Where to save the fitted pipeline (preprocessing + tree).")
    ap.add_argument("--out_tree", default="decision_tree_sar_tree_only.joblib",
                    help="Where to save the tree model alone (sklearn DecisionTreeClassifier).")
    ap.add_argument("--out_tree_json", default="decision_tree_sar_tree.json",
                    help="Where to save the JSON dump of the tree structure.")
    ap.add_argument("--out_dot", default="decision_tree_sar_tree.dot",
                    help="Where to save Graphviz DOT of the tree.")
    ap.add_argument("--out_dot_png", default="",
                    help="Optional: Graphviz-rendered PNG path (requires Graphviz installed).")
    ap.add_argument("--out_png", default="decision_tree_sar_tree.png",
                    help="Matplotlib PNG path (no Graphviz needed).")
    ap.add_argument("--trace_csv", default="",
                    help="Optional CSV of raw cases to trace decision paths for.")
    ap.add_argument("--trace_out", default="trace_paths.json",
                    help="Where to save decision-path traces (if --trace_csv provided).")
    args = ap.parse_args()

    # Load data
    df = pd.read_csv(args.data)
    required = {TERRAIN_SET_COL, TARGET, *FEATURES_CATEG}
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Dataset missing required columns: {missing}")

    X = df[[TERRAIN_SET_COL] + FEATURES_CATEG].copy()
    y = df[TARGET].copy()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )

    # Preprocessing: terrains + categorical OHE
    terrain_pipe = Pipeline([
        ("multi_hot", MultiTerrainBinarizer(terrains=TERRAIN_ALL))
    ])
    try:
        cat_ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:
        cat_ohe = OneHotEncoder(handle_unknown="ignore", sparse=False)

    preproc = ColumnTransformer(
        transformers=[
            ("terrains", terrain_pipe, [TERRAIN_SET_COL]),
            ("cats", cat_ohe, FEATURES_CATEG),
        ],
        remainder="drop",
        verbose_feature_names_out=False
    )

    clf = DecisionTreeClassifier(random_state=42, class_weight="balanced")

    pipe = Pipeline([
        ("prep", preproc),
        ("clf", clf),
    ])

    param_grid = {
        "clf__criterion": ["gini", "entropy", "log_loss"],
        "clf__max_depth": [3, 4, 5, 6, None],
        "clf__min_samples_split": [2, 10, 25],
        "clf__min_samples_leaf": [1, 5, 10],
    }

    search = GridSearchCV(
        pipe, param_grid, cv=5, n_jobs=-1, scoring="f1_macro", verbose=1
    )
    search.fit(X_train, y_train)

    print("Best params:", search.best_params_)
    best = search.best_estimator_

    # Evaluate
    y_pred = best.predict(X_test)
    print("\nClassification report:")
    print(classification_report(y_test, y_pred, digits=3))
    print("\nConfusion matrix:")
    print(confusion_matrix(y_test, y_pred))

    # Save the pipeline
    joblib.dump(best, args.out_pipeline)
    print(f"\nSaved trained pipeline to: {args.out_pipeline}")

    # Extract fitted components
    fitted_preproc: ColumnTransformer = best.named_steps["prep"]
    fitted_tree: DecisionTreeClassifier = best.named_steps["clf"]
    feature_names = get_feature_names(fitted_preproc)
    class_names = best.classes_

    # Save tree alone
    joblib.dump(fitted_tree, args.out_tree)
    print(f"Saved tree-only model to: {args.out_tree}")

    # Export JSON of the tree
    export_tree_json(fitted_tree, feature_names, class_names, args.out_tree_json)
    print(f"Saved tree JSON to: {args.out_tree_json}")

    # Export DOT and (optionally) Graphviz PNG
    export_graphviz_path = Path(args.out_dot)
    try_export_graphviz(
        fitted_tree, feature_names, class_names,
        dot_path=str(export_graphviz_path),
        dot_png_path=(args.out_dot_png if args.out_dot_png else None)
    )

    # Always export a Matplotlib PNG (no Graphviz required)
    if args.out_png:
        export_tree_matplotlib_png(fitted_tree, feature_names, class_names, args.out_png)

    # Optional: trace decision paths for provided cases
    if args.trace_csv:
        df_cases = pd.read_csv(args.trace_csv)
        needed = [TERRAIN_SET_COL] + FEATURES_CATEG
        missing = [c for c in needed if c not in df_cases.columns]
        if missing:
            raise ValueError(f"--trace_csv is missing required columns: {missing}")
        traces = trace_paths_for_cases(best, fitted_tree, feature_names, class_names, df_cases)
        with open(args.trace_out, "w", encoding="utf-8") as f:
            json.dump(traces, f, ensure_ascii=False, indent=2)
        print(f"Saved decision-path traces for {len(traces)} cases → {args.trace_out}")

if __name__ == "__main__":
    main()
