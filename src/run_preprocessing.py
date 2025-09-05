import argparse
from pathlib import Path
import joblib
import pandas as pd
import pipeline as pp

def ensure_parent(path: str):
    Path(path).parent.mkdir(parents=True, exist_ok=True)

def main(args):
    df = pd.read_excel(args.input)
    print(f"[OK] Veri okundu: {args.input} -> shape={df.shape}")

    drop_cols = [c for c in pp.ID_COLS if c in df.columns]
    if pp.TARGET in df.columns:
        drop_cols.append(pp.TARGET)
        y = pp.to_numeric_safe(df[pp.TARGET])
    else:
        y = None
    X = df.drop(columns=drop_cols, errors="ignore")

    if hasattr(pp, "USE_WINSOR"):
        pp.USE_WINSOR = bool(args.winsor)
        print(f"[INFO] USE_WINSOR = {pp.USE_WINSOR}")

    pre = pp.make_preprocessing_pipeline(X.copy())
    print("[OK] Pipeline hazır.")

    X_mat = pre.fit_transform(X, y)
    print(f"[OK] Fit/transform bitti. Çıktı tipi={type(X_mat)}, shape={getattr(X_mat, 'shape', None)}")

    ensure_parent(args.out_model)
    joblib.dump(pre, args.out_model)
    print(f"[OK] Pipeline kaydedildi -> {args.out_model}")

    domain_imputed = pre.named_steps["domain_imputer"].transform(X.copy())
    if y is not None:
        domain_imputed[pp.TARGET] = y.values
    ensure_parent(args.out_csv)
    domain_imputed.to_csv(args.out_csv, index=False, encoding="utf-8")
    print(f"[OK] DomainImputer sonrası önizleme CSV -> {args.out_csv} (shape={domain_imputed.shape})")

    try:
        features = pre.named_steps["features"]
        try:
            names = list(features.get_feature_names_out())
        except Exception:
            names = []
        if names:
            featnames_path = args.out_model.replace(".joblib", "_feature_names.txt")
            ensure_parent(featnames_path)
            with open(featnames_path, "w", encoding="utf-8") as f:
                f.write("\n".join(names))
            print(f"[OK] Özellik isimleri -> {featnames_path} (n={len(names)})")
    except Exception as e:
        print(f"[INFO] Özellik isimleri alınamadı: {e}")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, type=str,
                    help="Excel yolu (örn. data/raw/Talent_Academy_Case_DT_2025.xlsx)")
    ap.add_argument("--out_csv", required=True, type=str,
                    help="DomainImputer sonrası önizleme CSV (insan-okur).")
    ap.add_argument("--out_model", required=True, type=str,
                    help="Kaydedilecek sklearn pipeline (.joblib).")
    ap.add_argument("--winsor", action="store_true", default=False,
                    help="Outlier baskılamayı aç (Winsorizer + RobustScaler). Varsayılan: kapalı.")
    args = ap.parse_args()
    main(args)
