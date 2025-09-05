import numpy as np
import pandas as pd
from typing import List, Optional, Dict
import inspect
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler, RobustScaler
from sklearn.impute import SimpleImputer
from sklearn.feature_extraction.text import CountVectorizer

TARGET = "TedaviSuresi"
ID_COLS = ["HastaNo"]

SIMPLE_CATS = ["Cinsiyet", "KanGrubu", "Uyruk", "Bolum", "TedaviAdi"]
TEXT_LIKE = ["KronikHastalik", "Alerji", "Tanilar", "UygulamaYerleri"]

BILINMIYOR_COLS = ["Cinsiyet", "KanGrubu"]
BELIRTILMEMIS_COLS = ["KronikHastalik", "Alerji", "Tanilar", "UygulamaYerleri"]

USE_WINSOR = False

def to_numeric_safe(s: pd.Series) -> pd.Series:
    if pd.api.types.is_numeric_dtype(s):
        return s
    s_str = s.astype(str)
    s_num = s_str.str.replace(r"[^0-9,\.]", "", regex=True).str.replace(",", ".", regex=False)
    return pd.to_numeric(s_num, errors="coerce")


def _presence_flag(val: object) -> int:
    if pd.isna(val):
        return 0
    s = str(val).strip().lower()
    if s in {"", "belirtilmemiş", "yok", "yoktur", "na", "none", "nan"}:
        return 0
    return 1


class DomainImputer(BaseEstimator, TransformerMixin):
    """
    Veri çerçevesine alan-bazlı kurallarla eksik doldurma ve türetme uygular:
      - BILINMIYOR_COLS  -> 'Bilinmiyor'
      - BELIRTILMEMIS_COLS -> 'Belirtilmemiş'
      - Bolum -> mode
      - UygulamaSuresi -> UygulamaSuresi_num (sayısal)
      - Has_* bayrakları -> 0/1
    """
    def __init__(
        self,
        bilinmiyor_cols: Optional[List[str]] = None,
        belirtilmemis_cols: Optional[List[str]] = None,
        bolum_col: str = "Bolum",
        text_flag_cols: Optional[List[str]] = None,
        create_numeric_from: Optional[Dict[str, str]] = None,
    ):
        self.bilinmiyor_cols = bilinmiyor_cols or []
        self.belirtilmemis_cols = belirtilmemis_cols or []
        self.bolum_col = bolum_col
        self.text_flag_cols = text_flag_cols or []
        self.create_numeric_from = create_numeric_from or {}
        self._bolum_mode_ = None

    def fit(self, X, y=None):
        X_df = X if isinstance(X, pd.DataFrame) else pd.DataFrame(X)
        if self.bolum_col in X_df.columns:
            mode_series = X_df[self.bolum_col].mode(dropna=True)
            self._bolum_mode_ = mode_series.iloc[0] if not mode_series.empty else "Bilinmiyor"
        else:
            self._bolum_mode_ = "Bilinmiyor"
        return self

    def transform(self, X):
        X_df = X if isinstance(X, pd.DataFrame) else pd.DataFrame(X)
        X_out = X_df.copy()

        for c in self.bilinmiyor_cols:
            if c in X_out.columns:
                X_out[c] = X_out[c].fillna("Bilinmiyor")
        for c in self.belirtilmemis_cols:
            if c in X_out.columns:
                X_out[c] = X_out[c].fillna("Belirtilmemiş")

        if self.bolum_col in X_out.columns:
            X_out[self.bolum_col] = X_out[self.bolum_col].fillna(self._bolum_mode_)

        for src_col, dst_col in self.create_numeric_from.items():
            if src_col in X_out.columns and dst_col not in X_out.columns:
                X_out[dst_col] = to_numeric_safe(X_out[src_col])

        for c in self.text_flag_cols:
            if c in X_out.columns:
                flag_col = f"Has_{c}"
                X_out[flag_col] = X_out[c].apply(_presence_flag)

        return X_out


class RareCategoryGrouper(BaseEstimator, TransformerMixin):
    """Kategorik değişkenlerde nadir sınıfları 'Other' altında toplar."""
    def __init__(self, min_count: int = 20):
        self.min_count = min_count
        self.frequent_categories_ = {}

    def fit(self, X, y=None):
        X_df = X if isinstance(X, pd.DataFrame) else pd.DataFrame(X)
        for col in X_df.columns:
            counts = X_df[col].astype(str).value_counts(dropna=False)
            self.frequent_categories_[col] = set(counts[counts >= self.min_count].index.astype(str))
        return self

    def transform(self, X):
        X_df = X if isinstance(X, pd.DataFrame) else pd.DataFrame(X)
        X_out = X_df.copy()
        for col in X_out.columns:
            allowed = self.frequent_categories_.get(col, set())
            X_out[col] = X_out[col].astype(str).apply(lambda v: v if v in allowed else "Other")
        return X_out


class TextCombiner(BaseEstimator, TransformerMixin):
    def __init__(self, columns: Optional[List[str]] = None):
        self.columns = columns or []

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X_df = X if isinstance(X, pd.DataFrame) else pd.DataFrame(X)
        cols = [c for c in self.columns if c in X_df.columns] if self.columns else X_df.columns.tolist()
        combined = X_df[cols].fillna("").astype(str).agg(" ; ".join, axis=1)
        return combined.tolist()


class Winsorizer(BaseEstimator, TransformerMixin):
    def __init__(self, cols: Optional[List[str]] = None, q_low: float = 0.01, q_high: float = 0.99):
        self.cols = cols
        self.q_low = q_low
        self.q_high = q_high
        self.cols_ = None
        self.bounds_ = {}

    def fit(self, X, y=None):
        X_df = X if isinstance(X, pd.DataFrame) else pd.DataFrame(X)
        self.cols_ = self.cols or [c for c in X_df.columns if pd.api.types.is_numeric_dtype(X_df[c])]
        self.bounds_.clear()
        for c in self.cols_:
            x = pd.to_numeric(X_df[c], errors="coerce")
            lo, hi = x.quantile(self.q_low), x.quantile(self.q_high)
            self.bounds_[c] = (lo, hi)
        return self

    def transform(self, X):
        X_df = X if isinstance(X, pd.DataFrame) else pd.DataFrame(X)
        X_out = X_df.copy()
        for c, (lo, hi) in self.bounds_.items():
            if c in X_out.columns:
                X_out[c] = pd.to_numeric(X_out[c], errors="coerce")
                X_out[c] = X_out[c].clip(lower=lo, upper=hi)
        return X_out


# ---- Pipeline Factory ----
def make_preprocessing_pipeline(df: pd.DataFrame) -> Pipeline:
    simple_cats = [c for c in SIMPLE_CATS if c in df.columns]
    text_like = [c for c in TEXT_LIKE if c in df.columns]

    domain_imputer = DomainImputer(
        bilinmiyor_cols=[c for c in BILINMIYOR_COLS if c in df.columns],
        belirtilmemis_cols=[c for c in BELIRTILMEMIS_COLS if c in df.columns],
        bolum_col="Bolum",
        text_flag_cols=[c for c in text_like],  # Has_* bayrakları
        create_numeric_from={"UygulamaSuresi": "UygulamaSuresi_num"} if "UygulamaSuresi" in df.columns else {},
    )

    numeric_feature_cols: List[str] = []
    if "Yas" in df.columns:
        numeric_feature_cols.append("Yas")
    if "UygulamaSuresi" in df.columns or "UygulamaSuresi_num" in df.columns:
        numeric_feature_cols.append("UygulamaSuresi_num")
    for c in text_like:
        flag_col = f"Has_{c}"
        numeric_feature_cols.append(flag_col)


    numeric_steps = [("imputer", SimpleImputer(strategy="median"))]
    if USE_WINSOR:
        numeric_steps.append(("winsor", Winsorizer(cols=None, q_low=0.01, q_high=0.99)))
    numeric_steps.append(("scaler", RobustScaler() if USE_WINSOR else StandardScaler()))
    numeric_pipeline = Pipeline(steps=numeric_steps)

    def _make_ohe():
        params = {"handle_unknown": "ignore"}
        if "sparse_output" in inspect.signature(OneHotEncoder).parameters:
            params["sparse_output"] = True  # sklearn >= 1.4
        else:
            params["sparse"] = True  # sklearn < 1.4
        return OneHotEncoder(**params)

    categorical_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("rare_grouper", RareCategoryGrouper(min_count=20)),
        ("onehot", _make_ohe()),
    ])

    text_pipeline = Pipeline(steps=[
        ("combiner", TextCombiner(columns=text_like)),
        ("vector", CountVectorizer(min_df=0.01)),
    ])

    transformers = []
    if len(numeric_feature_cols) > 0:
        transformers.append(("num", numeric_pipeline, numeric_feature_cols))
    if len(simple_cats) > 0:
        transformers.append(("cat", categorical_pipeline, simple_cats))
    if len(text_like) > 0:
        # TextCombiner yalnızca text_like kolonlarını bekler
        transformers.append(("text", text_pipeline, text_like))

    features = ColumnTransformer(
        transformers=transformers,
        remainder="drop",
        sparse_threshold=0.3
    )

    full_pipeline = Pipeline(steps=[
        ("domain_imputer", domain_imputer),
        ("features", features),
    ])

    return full_pipeline
