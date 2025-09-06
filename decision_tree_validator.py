# ----------------------------------------------
# this file was temporary to decision tree
# it was not used for final validation
# ----------------------------------------------

import argparse
import joblib
import pandas as pd

# Must redeclare the custom transformer class so joblib can load the pipeline
from sklearn.base import BaseEstimator, TransformerMixin
import numpy as np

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

class MultiTerrainBinarizer(BaseEstimator, TransformerMixin):
    def __init__(self, terrains=None, separator=";"):
        self.terrains = terrains if terrains is not None else TERRAIN_ALL
        self.separator = separator
    def fit(self, X, y=None): return self
    def transform(self, X):
        if isinstance(X, pd.DataFrame):
            col = X.iloc[:, 0].fillna("")
        else:
            col = pd.Series(X.ravel()).fillna("")
        rows = []
        for s in col:
            present = set([t.strip() for t in str(s).split(self.separator) if t.strip()])
            rows.append([1 if t in present else 0 for t in self.terrains])
        return np.array(rows, dtype=np.float32)
    def get_feature_names_out(self, input_features=None):
        return [f"terr_{t}" for t in self.terrains]

def parse_kv_pairs(kv_list):
    # Accepts keys: MGM_tips / MGM tips, Reljefu_kopa / Reljefu kopa, LKP, Area, Redzamība
    keymap = {
        "MGM_tips": "MGM tips",
        "Reljefu_kopa": "Reljefu kopa",
        "Reljefu kopa": "Reljefu kopa",
        "LKP": "Pēdējās zināmās atrašanās vietas noteiktība",
        "Area": "Meklēšanas teritorijas izmērs (km2)",
        "Redzamība": "Redzamība",
        # also allow long keys directly
        "MGM tips": "MGM tips",
        "Pēdējās zināmās atrašanās vietas noteiktība": "Pēdējās zināmās atrašanās vietas noteiktība",
        "Meklēšanas teritorijas izmērs (km2)": "Meklēšanas teritorijas izmērs (km2)",
    }
    row = {}
    for kv in kv_list:
        if "=" not in kv:
            raise ValueError(f"Bad argument (expect key=value): {kv}")
        k, v = kv.split("=", 1)
        k, v = k.strip(), v.strip()
        if k not in keymap:
            raise ValueError(f"Unknown key: {k}")
        row[keymap[k]] = v
    # sanity checks
    if "Reljefu kopa" not in row:
        raise ValueError("Missing Reljefu kopa. Example: Reljefu_kopa='Plakans;Mežains'")
    for needed in ["MGM tips","Pēdējās zināmās atrašanās vietas noteiktība","Meklēšanas teritorijas izmērs (km2)","Redzamība"]:
        if needed not in row:
            raise ValueError(f"Missing required field: {needed}")
    return row

def main():
    ap = argparse.ArgumentParser(description="Predict SAR search pattern using a trained decision-tree pipeline.")
    ap.add_argument("--model", default="decision_tree_sar_pipeline.joblib", help="Path to saved pipeline")
    ap.add_argument("--input_csv", help="CSV with columns: Reljefu kopa, MGM tips, Pēdējās zināmās atrašanās vietas noteiktība, Meklēšanas teritorijas izmērs (km2), Redzamība")
    ap.add_argument("--output_csv", help="Where to save predictions for --input_csv")
    ap.add_argument("kv", nargs="*", help="Single-case key=value pairs (see examples)")
    args = ap.parse_args()

    pipe = joblib.load(args.model)

    if args.input_csv:
        df = pd.read_csv(args.input_csv)
        # normalize optional short headers
        df = df.rename(columns={
            "MGM_tips": "MGM tips",
            "Reljefu_kopa": "Reljefu kopa",
            "LKP": "Pēdējās zināmās atrašanās vietas noteiktība",
            "Area": "Meklēšanas teritorijas izmērs (km2)",
        })
        needed = ["Reljefu kopa"] + FEATURES_CATEG
        missing = [c for c in needed if c not in df.columns]
        if missing:
            raise ValueError(f"CSV is missing required columns: {missing}")
        preds = pipe.predict(df[needed])
        out = df.copy()
        out["Predicted pattern"] = preds
        if args.output_csv:
            out.to_csv(args.output_csv, index=False)
            print(f"Saved predictions to {args.output_csv}")
        else:
            print(out.to_string(index=False))
        return

    # Single case via CLI
    if not args.kv:
        print("Provide either --input_csv or key=value pairs. Example:\n"
              "  python predict_from_tree.py MGM_tips=Sauszemes Reljefu_kopa='Plakans;Mežains' LKP=Vidēja Area='Vidējs (1–10)' Redzamība=Vidēja")
        return

    row = parse_kv_pairs(args.kv)
    df_single = pd.DataFrame([row], columns=["Reljefu kopa"] + FEATURES_CATEG)
    pred = pipe.predict(df_single)[0]

    print("\nInput case:")
    for k, v in row.items():
        print(f"  {k}: {v}")
    print(f"\nPredicted best search pattern: {pred}\n")

if __name__ == "__main__":
    main()

# python predict_from_tree.py \
#   MGM_tips=Sauszemes \
#   Reljefu_kopa="Plakans;Mežains" \
#   LKP=Vidēja \
#   Area="Vidējs (1–10)" \
#   Redzamība=Vidēja
