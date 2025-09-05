# EDA Raporu

**Ad Soyad:** _Mısra Yıldırım_  
**E-posta:** _misraayildirimm@gmail.com_  

## Genel Bakış
- **Toplam gözlem**: 2235
- **Toplam kolon**: 13

## Eksik Veri Durumu
- **Alerji**: 944 eksik
- **KanGrubu**: 675 eksik
- **KronikHastalik**: 611 eksik
- **UygulamaYerleri**: 221 eksik
- **Cinsiyet**: 169 eksik
- **Tanilar**: 75 eksik
- **Bolum**: 11 eksik

## Hedef Değişken
- **TedaviSuresi** sayısal yorum:
  - **count**: 2235
  - **mean**: 14.571
  - **std**: 3.725
  - **Min**: 1
  - **Max**: 37

## Kategorik Örnekler
- **Cinsiyet** top-3: Kadın=1274, Erkek=792, nan=169
- **KanGrubu** top-3: nan=675, 0 Rh+=579, A Rh+=540
- **Uyruk** top-3: Türkiye=2173, Tokelau=27, Arnavutluk=13
- **Bolum** top-3: Fiziksel Tıp Ve Rehabilitasyon,Solunum Merkezi=2045, Ortopedi Ve Travmatoloji=88, İç Hastalıkları=32
- **TedaviAdi** top-3: Dorsalji -Boyun+trapez=231, İV DİSK BOZUKLUĞU-BEL=200, Dorsalji 1=140

## Korelasyonlar
- **UygulamaSuresi_num**: 0.078
- **HastaNo**: 0.052
- **Yas**: -0.013

## Notlar
- Modelleme sürecinde metin bazlı özellikler (KronikHastalik, Alerji) birleştirilip sayısal formata dönüştürülmüştür.


## Outlier Analizi 
- Ham veriyi **değiştirmeden** IQR=1.5 ile tespit yapılmıştır.
- **Yas**: eşikler [11, 83], outlier=41 (~1.83%)
- **UygulamaSuresi_num**: eşikler [-5, 35], outlier=12 (~0.54%)
- **TedaviSuresi**: eşikler [15, 15], outlier=565 (~25.28%)
- İlgili görseller ve CSV’ler: `05_boxplot_yas.png`, `06_boxplot_uygulama.png`, `07_boxplot_tedavi.png`, `outliers_summary.csv`, `outliers_long.csv`
---

## Ön İşleme
- **Hedef / Kimlik**
  - `TARGET = "TedaviSuresi"` → hedef; özellik olarak dönüştürülmez.
  - `ID_COLS = ["HastaNo"]` → modellemeye **dahil edilmez**.

- **Alan bazlı doldurma ve türetmeler — `DomainImputer`**
  - Eksik atamaları:
    - `Cinsiyet`, `KanGrubu` → **"Bilinmiyor"**
    - `KronikHastalik`, `Alerji`, `Tanilar`, `UygulamaYerleri` → **"Belirtilmemiş"**
    - `Bolum` → **mod** (fit sırasında eğitim verisinden öğrenilir)
  - Türetmeler:
    - `UygulamaSuresi` (object/metin) → **`UygulamaSuresi_num`** (sayısal; `to_numeric_safe` ile güvenli parse)
    - Metin alanlarına **`Has_*`** bayrakları (0/1): `Has_KronikHastalik`, `Has_Alerji`, `Has_Tanilar`, `Has_UygulamaYerleri`

- **Eksik veri doldurma — `SimpleImputer`**
  - **Sayısal** (`Yas`, `UygulamaSuresi_num`, tüm `Has_*`): `strategy="median"`
  - **Kategorik** (`Cinsiyet`, `KanGrubu`, `Uyruk`, `Bolum`, `TedaviAdi`): `strategy="most_frequent"`

- **Kategorik kodlama**
  - **Nadir sınıfları birleştirme**: `RareCategoryGrouper(min_count=20)` → **"Other"**
  - **Kodlama**: `OneHotEncoder(handle_unknown="ignore", sparse=True)`

- **Sayısal ölçekleme**
  - Varsayılan: **`StandardScaler()`**
  - *(Opsiyonel outlier baskılama – toggle)*: `USE_WINSOR=False` (**EDA’da kapalı**). Modelleme aşamasında **True** yapılırsa:
    - `Winsorizer(q_low=0.01, q_high=0.99)` + **`RobustScaler()`**

- **Metin vektörleşmesi**
  - `TextCombiner(columns=[KronikHastalik, Alerji, Tanilar, UygulamaYerleri])` → tek metin akışı
  - `CountVectorizer(min_df=0.01)` (çok seyrek terimler elenir)
- **ID dışlama**: `HastaNo` öğrenmeden çıkarılır.


## Yeniden Üretim
```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python src/run_preprocessing.py   --input data/Talent_Academy_Case_DT_2025.xlsx   --out_csv data/processed/cleaned_dataset.csv   --out_model models/preprocessor.joblib
```

## Üretilen dosyalar
- `data/processed/cleaned_dataset_imputed.csv` (imputasyonlu kopya)
- `models/preprocessor.joblib` (sklearn pipeline)
- `reports/` altındaki EDA görselleri ve CSV’ler
