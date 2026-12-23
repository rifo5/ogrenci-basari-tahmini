# Öğrenci Akademik Başarı ve Okulu Bırakma Tahmini

Üniversite öğrencilerinin okulu bırakma, öğrenime devam etme veya mezun olma durumunu tahmin eden makine öğrenmesi projesi. 7 modeli karşılaştırır, tahminlerin nedenini SHAP ve LIME ile açıklar ve sonuçları bir masaüstü uygulamasında gösterir.

Kastamonu Üniversitesi Bilgisayar Mühendisliği, Makine Öğrenmesinin Temelleri dersi final projesi olarak geliştirildi.

<p align="center">
  <img src="docs/arayuz.png" alt="Masaüstü uygulamasında örnek bir öğrenci için tahmin ekranı" width="820">
</p>

**Öne çıkan sonuç:** 10 katlı çapraz doğrulamada en yüksek makro F1 değerini yapay sinir ağı verdi (0,711; doğruluk %77,9). Öznitelik sayısı 36'dan 15'e indirildiğinde başarı korundu.

![Öznitelik seçiminden önce ve sonra model başarıları](sonuclar/oznitelik_secimi/once_sonra_karsilastirma.png)

## Veri seti
UCI Machine Learning Repository – *Predict Students' Dropout and Academic Success* (id: 697)
<https://archive.ics.uci.edu/dataset/697>

- 4424 öğrenci, 36 öznitelik, 3 sınıf: **Okulu Bırakma (Dropout)**, **Öğrenime Devam (Enrolled)**, **Mezuniyet (Graduate)**
- Eksik değer yok. Sınıf dağılımı dengesiz: %49.9 Mezuniyet, %32.1 Okulu Bırakma, %17.9 Devam.

## Klasör yapısı
```
ogrenci-basari-tahmini/
├── data/data.csv                 ham veri seti
├── backend/
│   ├── features.py               değişken tanımları ve Türkçe kod karşılıkları
│   ├── data_utils.py             veri okuma, öznitelik kümeleri ve ön işleme
│   ├── models.py                 5 sınıflandırıcı + 2 topluluk modeli, YSA epoch eğitimi
│   ├── evaluation.py             metrikler, McNemar testi ve grafik fonksiyonları
│   ├── experiments.py            dışarıda tutma, çapraz doğrulama, McNemar
│   ├── feature_selection.py      öznitelik seçimi
│   ├── compare_sets.py           öznitelik seçiminden önce / sonra karşılaştırması
│   ├── ablation.py               ablasyon çalışması
│   ├── explain.py                SHAP, LIME ve "ne olurdu" hesapları (deneyler ve arayüz kullanır)
│   ├── explain_experiments.py    SHAP ve LIME deneyleri
│   ├── ai_report.py              AI raporu (Gemini) ve PDF çıktısı
│   └── tumunu_calistir.py        bütün deneyleri sırayla çalıştırır
├── frontend/
│   ├── app.py                    masaüstü arayüzü (CustomTkinter)
│   ├── charts_window.py          grafikler penceresi
│   └── report_window.py          AI raporu penceresi
├── modeller/                     eğitilmiş modeller (.joblib) + model_bilgisi.json
│   ├── 1_tum_oznitelikler/
│   └── 2_secilmis_oznitelikler/  arayüzün kullandığı modeller
├── sonuclar/
│   ├── 1_tum_oznitelikler/       36 öznitelikle sonuçlar (grafikler/, tablolar/)
│   ├── oznitelik_secimi/         sıralama, seçilen 15 öznitelik, önce / sonra karşılaştırması
│   └── 2_secilmis_oznitelikler/  15 öznitelikle sonuçlar (grafikler/, tablolar/)
├── requirements.txt
└── uygulamayi_baslat.bat
```

## Kurulum ve çalıştırma
Gereksinim: **Python 3.11 veya üzeri** (kodlar Python 3.11.9 ile denendi).

```
git clone https://github.com/rifo5/ogrenci-basari-tahmini.git
cd ogrenci-basari-tahmini
pip install -r requirements.txt
python frontend/app.py                  # masaüstü arayüzü (eğitilmiş modeller hazır)
python backend/tumunu_calistir.py 4     # bütün deneyleri 4 çekirdekle yeniden çalıştırır
```
Deneylerin tamamı bilgisayara göre yaklaşık bir saat sürebilir. Windows'ta `uygulamayi_baslat.bat` dosyasına çift tıklayarak da arayüz açılabilir.

### Grafikler
Üst çubuktaki **Grafikler** butonu deney sonuçlarını gösterir (karışıklık matrisleri, ROC, YSA eğitimi, McNemar, ablasyon, SHAP, LIME, öznitelik seçimi). Öznitelik kümesi ve deney türü pencerenin üstünden seçilir.

### AI raporu
Arayüzde tahmin yapıldıktan sonra **AI raporu** butonu tahmini ve nedensellik analizini (SHAP, LIME, "ne olurdu") hesaplar; **AI raporu oluştur** bu bilgileri Google Gemini'ye gönderip yorumlatır; sonuç **PDF olarak kaydet** ile dışa aktarılır.

Yorum için internet bağlantısı ve ücretsiz bir Gemini API anahtarı (<https://aistudio.google.com/apikey>) gerekir. Anahtar proje dosyalarında **yoktur**; arayüzdeki "API anahtarı" butonundan girilir veya `GEMINI_API_KEY` ortam değişkeninden okunur. Anahtar olmadan da tahmin ve nedensellik analizi çalışır.

## Yöntem
| Grup | Modeller |
|---|---|
| Sınıflandırıcılar | Lojistik Regresyon, K-En Yakın Komşu, Destek Vektör Makinesi, Karar Ağacı, Yapay Sinir Ağı (MLP) |
| Topluluk öğrenmesi | Rastgele Orman (bagging), Gradyan Artırma (boosting) |

- **Ön işleme:** nominal değişkenlere one-hot kodlama, diğerlerine z-skor standartlaştırma (her eğitim kümesinde yeniden uydurulur).
- **Hiperparametre seçimi:** yalnızca eğitim kümesi (%80) üzerinde 5 katlı ızgara araması, ölçüt makro F1.
- **Dışarıda tutma:** %80 eğitim / %20 test, tabakalı bölme (random_state=42).
- **k-katlı çapraz doğrulama:** 10 katlı, tabakalı.
- **YSA:** 150 epoch; her epoch sonunda kayıp ve doğruluk kaydedilir.
- **Metrikler:** doğruluk, kesinlik, duyarlılık, özgüllük, F1 (makro ortalama) ve ROC-AUC (bire karşı hepsi).
- **McNemar testi:** 21 model çifti, α = 0.05.
- **Öznitelik seçimi:** eğitim kümesinde permütasyon önemi (LR, RO, GB ortalaması) ile sıralama, "bir standart hata" kuralı ile sayı seçimi. Seçimden sonra bütün deneyler tekrarlanır.
- **Ablasyon:** öznitelik grupları ve model bileşenleri tek tek çıkarılır; dışarıda tutma ve 10 katlı çapraz doğrulama ile ayrı ayrı ölçülür.
- **SHAP ve LIME:** en iyi model (YSA) için genel ve öğrenci bazında açıklamalar (dışarıda tutma ve çapraz doğrulama ile). Bu yöntemler modelin kararını açıklar, gerçek hayattaki neden-sonuç ilişkisini kanıtlamaz.

## Özet sonuçlar (10 katlı çapraz doğrulama, ortalama)
| Model | Doğruluk (36) | Doğruluk (15) | F1 (36) | F1 (15) | AUC (36) | AUC (15) |
|---|---|---|---|---|---|---|
| Lojistik Regresyon | 0.7801 | 0.7776 | 0.7046 | 0.7047 | 0.8916 | 0.8895 |
| K-En Yakın Komşu | 0.7129 | 0.7315 | 0.6242 | 0.6472 | 0.8138 | 0.8254 |
| Destek Vektör Makinesi | 0.7792 | 0.7758 | 0.7048 | 0.7049 | 0.8618 | 0.8564 |
| Karar Ağacı | 0.7516 | 0.7541 | 0.6645 | 0.6634 | 0.8509 | 0.8548 |
| Yapay Sinir Ağı (MLP) | 0.7760 | 0.7794 | 0.7101 | 0.7110 | 0.8902 | 0.8937 |
| Rastgele Orman | 0.7751 | 0.7749 | 0.6846 | 0.6930 | 0.8897 | 0.8878 |
| Gradyan Artırma | 0.7789 | 0.7769 | 0.7083 | 0.7078 | 0.8951 | 0.8955 |

Arayüzde 15 öznitelikli modeller kullanılır. Varsayılan model, makro F1'i en yüksek olan YSA'dır; diğerleri listeden seçilebilir.

En iyi beş model (LR, DVM, YSA, RO, GB) arasındaki farklar istatistiksel olarak anlamlı değildir. En iyi modelin en çok zorlandığı sınıf "Öğrenime Devam" sınıfıdır (F1: 0,48).

## Sınırlar
Tahminler Portekiz'deki bir yükseköğretim kurumunun verisine dayanır, başka okullarda aynı başarıyı vermeyebilir. Gerçek öğrenciler hakkında tek başına karar vermek için kullanılmamalıdır. AI raporu kullanılırsa girilen öğrenci bilgileri Google Gemini'ye gönderilir.

## Veri kaynağı
Realinho, V., Vieira Martins, M., Machado, J., & Baptista, L. (2021). *Predict Students' Dropout and Academic Success*. UCI Machine Learning Repository. <https://doi.org/10.24432/C5MC89> (CC BY 4.0)

## Geliştirici
**Rıfat Talha Keşkek** · [@rifo5](https://github.com/rifo5)
