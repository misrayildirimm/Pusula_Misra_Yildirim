import os
import argparse
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

sns.set_theme(style="whitegrid")
plt.rcParams["figure.dpi"] = 150
plt.rcParams["savefig.dpi"] = 150
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["font.family"] = ["DejaVu Sans", "Arial", "Liberation Sans"]

def to_numeric_safe(s: pd.Series) -> pd.Series:
    """'12 gün', '17,5' gibi yazımlardan güvenli numerik çıkarım."""
    if pd.api.types.is_numeric_dtype(s):
        return pd.to_numeric(s, errors="coerce")
    s = s.astype(str)
    s = s.str.replace(r"[^0-9,\.]", "", regex=True)
    s = s.str.replace(",", ".", regex=False)
    return pd.to_numeric(s, errors="coerce")

def ensure_dir(p: str):
    os.makedirs(p, exist_ok=True)

def save_current_fig(path: str):
    plt.tight_layout()
    plt.savefig(path, bbox_inches="tight")
    plt.close()

def bar_topk(df: pd.DataFrame, col: str, k: int, out_path: str, title: str,
             na_label: str = "Belirtilmemiş", bilinmiyor_cols=("Cinsiyet", "KanGrubu")):
    s = df[col]
    if col in bilinmiyor_cols:
        s = s.fillna("Bilinmiyor")
    else:
        s = s.fillna(na_label)
    s = s.astype(str).str.strip().replace({"": na_label})

    vc = s.value_counts().head(k).sort_values(ascending=True)  # hbar için küçükten büyüğe
    plt.figure(figsize=(10, 6))
    ax = sns.barplot(x=vc.values, y=vc.index)
    ax.set_title(title)
    ax.set_xlabel("Adet")
    ax.set_ylabel(col)
    for i, v in enumerate(vc.values):
        ax.text(v + max(vc.values) * 0.01, i, f"{int(v)}", va="center")
    save_current_fig(out_path)

def main(args):
    inp = args.input
    out_dir = os.path.join("reports", "figures")
    ensure_dir(out_dir)

    df = pd.read_excel(inp)

    df["TedaviSuresi_num"] = to_numeric_safe(df["TedaviSuresi"])
    if "UygulamaSuresi" in df.columns:
        df["UygulamaSuresi_num"] = to_numeric_safe(df["UygulamaSuresi"])

    miss = df.isna().sum().sort_values(ascending=False)
    miss = miss[miss > 0]
    plt.figure(figsize=(10, 6))
    ax = sns.barplot(x=miss.values, y=miss.index)
    ax.set_title("Eksik Değer Sayıları")
    ax.set_xlabel("Eksik Adet")
    ax.set_ylabel("Kolon")
    for i, v in enumerate(miss.values):
        ax.text(v + max(miss.values) * 0.01, i, f"{int(v)}", va="center")
    save_current_fig(os.path.join(out_dir, "01_missing_values.png"))

    plt.figure(figsize=(8, 5))
    sns.histplot(df["TedaviSuresi_num"].dropna(), bins=30, kde=True)
    plt.title("Hedef Değişken: TedaviSuresi (Histogram)")
    plt.xlabel("TedaviSuresi")
    plt.ylabel("Frekans")
    save_current_fig(os.path.join(out_dir, "02_target_hist.png"))

    num_df = df.select_dtypes(include=[np.number]).copy()
    for col in ["HastaNo"]:
        if col in num_df.columns:
            num_df = num_df.drop(columns=[col])
    if num_df.shape[1] >= 2:
        corr = num_df.corr(numeric_only=True)
        plt.figure(figsize=(8, 6))
        sns.heatmap(corr, annot=False, cmap="vlag", center=0)
        plt.title("Sayısal Korelasyon Isı Haritası")
        save_current_fig(os.path.join(out_dir, "03_numeric_corr_heatmap.png"))

    if "Yas" in df.columns:
        plt.figure(figsize=(8, 5))
        sns.scatterplot(x=df["Yas"], y=df["TedaviSuresi_num"])
        plt.title("Yas vs TedaviSuresi (Scatter)")
        plt.xlabel("Yas")
        plt.ylabel("TedaviSuresi")
        save_current_fig(os.path.join(out_dir, "04_scatter_yas_target.png"))

    if "Bolum" in df.columns:
        bar_topk(df, "Bolum", 10, os.path.join(out_dir, "cat_Bolum_top10.png"), "Bolum (Top-10)")
    if "Cinsiyet" in df.columns:
        bar_topk(df, "Cinsiyet", 2, os.path.join(out_dir, "cat_Cinsiyet_top2.png"), "Cinsiyet (Top-2)")
    if "KanGrubu" in df.columns:
        bar_topk(df, "KanGrubu", 8, os.path.join(out_dir, "cat_KanGrubu_top8.png"), "Kan Grubu (Top-8)")
    if "UygulamaSuresi" in df.columns:
        bar_topk(df, "UygulamaSuresi", 10, os.path.join(out_dir, "cat_UygulamaSuresi_top10.png"), "Uygulama Süresi (Top-10)")
    if "Uyruk" in df.columns:
        bar_topk(df, "Uyruk", 5, os.path.join(out_dir, "cat_Uyruk_top5.png"), "Uyruk (Top-5)")

    rows = []
    for c in df.columns:
        s = df[c]
        info = {
            "column": c,
            "dtype": str(s.dtype),
            "n_unique": int(s.nunique(dropna=True)),
            "n_missing": int(s.isna().sum()),
            "missing_pct": round(100.0 * s.isna().mean(), 2),
        }
        sample_vals = pd.Series(s.dropna().astype(str).unique()).head(3).tolist()
        info["samples"] = " | ".join(sample_vals)
        if pd.api.types.is_numeric_dtype(s):
            ss = pd.to_numeric(s, errors="coerce")
            info["min"] = ss.min()
            info["max"] = ss.max()
        else:
            info["min"] = None
            info["max"] = None
        rows.append(info)

    colsum = pd.DataFrame(rows)
    colsum.to_csv(os.path.join(out_dir, "column_summary.csv"), index=False)

    print(f"Görseller ve özet '{out_dir}' içine yazıldı.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=str, required=True,
                        help="Excel dosya yolu (örn. data/raw/Talent_Academy_Case_DT_2025.xlsx)")
    args = parser.parse_args()
    main(args)
