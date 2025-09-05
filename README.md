# Pusula_Mısra_Yıldırım

**Ad Soyad:** Mısra Yıldırım  
**E-posta:** misraayildirimm@gmail.com

## Proje Özeti
Bu repo, 2235 gözlem ve 13 özelliği bulunan fiziksel tıp ve rehabilitasyon veri seti üzerinde
**keşifsel veri analizi (EDA)** ve **modellemeye hazırlık** amaçlı **veri ön işleme** (preprocessing) adımlarını içerir.  
**Hedef değişken:** `TedaviSuresi`.

> Detaylı EDA bulguları ve ön-işleme kararları **[REPORT.md](reports/REPORT.md)** dosyasındadır.

---

## Kurulum (Quickstart)

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS/Linux
# source .venv/bin/activate

pip install -r requirements.txt
```

> Gerekli paketler: `pandas`, `openpyxl`, `scikit-learn`, `matplotlib`, `seaborn`, `joblib`, `scipy`.

---

## EDA Görselleştirme

Tüm grafikler `reports/figures/` altına üretilir.

```bash
python src/visualize.py --input data/Talent_Academy_Case_DT_2025.xlsx

```

**Üretilenler (örnek):**
- `reports/figures/01_missing_values.png`
- `reports/figures/02_target_hist.png`
- `reports/figures/03_numeric_corr_heatmap.png`
- `reports/figures/04_scatter_yas_target.png`
- `reports/figures/cat_*.png`
- `reports/figures/column_summary.csv`

---

## Ön İşleme (Preprocessing) Çalıştırma

Aşağıdaki komut, alan-bazlı doldurma + kodlama + ölçekleme içeren `preprocessor.joblib` modelini üretir ve **DomainImputer sonrası önizleme CSV**’yi kaydeder.

```bash
# Winsor kapalı (EDA ile tutarlı)
python src/run_preprocessing.py   --input data/Talent_Academy_Case_DT_2025.xlsx   --out_csv data/processed/domain_imputed_preview.csv   --out_model models/preprocessor.joblib

# Winsor açık (opsiyonel; modelleme aşamasında)
python src/run_preprocessing.py   --input data/Talent_Academy_Case_DT_2025.xlsx   --out_csv data/processed/domain_imputed_preview.csv   --out_model models/preprocessor.joblib   --winsor
```

**Örnek koşu çıktısı:**
- Özellik matrisi: **CSR (2235 × 168)**  
- Model: `models/preprocessor.joblib`  
- Önizleme CSV: `data/processed/domain_imputed_preview.csv` (2235 × 17)

> Not: Özellik sayısı OHE ve metin vektörleşmesine bağlı olarak küçük farklılık gösterebilir.

---

## Pipeline Özeti (kısa)

- **DomainImputer (alan-bazlı):**  
  `Cinsiyet`, `KanGrubu` → “Bilinmiyor”;  
  `KronikHastalik`, `Alerji`, `Tanilar`, `UygulamaYerleri` → “Belirtilmemiş”;  
  `Bolum` → mod;  
  `UygulamaSuresi` → `UygulamaSuresi_num`;  
  metin alanlarına `Has_*` bayrakları (0/1).
- **Eksik veri (SimpleImputer):** sayısal=median, kategorik=most_frequent.
- **Kategorik kodlama:** `RareCategoryGrouper(min_count=20)` + `OneHotEncoder(handle_unknown="ignore")`.
- **Sayısal ölçekleme:** varsayılan `StandardScaler` (opsiyonel: `Winsorizer` + `RobustScaler`; `USE_WINSOR=False`).
- **Metin vektörleşmesi:** `TextCombiner(TEXT_LIKE)` + `CountVectorizer(min_df=0.01)`.
- **ID/Hedef:** `HastaNo` **dahil edilmez**; `TedaviSuresi` **hedef** olup özellik olarak dönüştürülmez.
- **Uygulama:** `ColumnTransformer(remainder="drop", sparse_threshold=0.3)`; picklable, CV-safe.

Detaylar ve gerekçeler için **REPORT.md**’ye bakınız.

---

## Proje Yapısı

```
├─ data/
│  ├─ (Talent_Academy_Case_DT_2025.xlsx)   # ham veri (Excel)
│  └─ processed/              # önizleme/sparse çıktılar
├─ models/
│  └─ preprocessor.joblib     # sklearn pipeline
├─ reports/
│  ├─ REPORT.md               # EDA + ön işleme raporu
│  └─ figures/                # grafikler + column_summary.csv
└─ src/
   ├─ pipeline.py             # preprocessing pipeline (DomainImputer, OHE, vb.)
   ├─ run_preprocessing.py    # komut satırı çalıştırıcısı
   └─ visualize.py            # EDA görselleştirme script'i
```

---

## Not
- **Depo adı**: `Pusula_Mısra_Yıldırım`  
