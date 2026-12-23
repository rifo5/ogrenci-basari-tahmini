"""
Veri setindeki değişkenlerin tanımları.

Kaynak: UCI Machine Learning Repository - "Predict Students' Dropout and Academic Success" (id=697)
Veri seti Portekiz'deki bir yükseköğretim kurumuna (Polytechnic Institute of Portalegre) ait
4424 öğrencinin kayıt anındaki bilgilerini ve ilk iki dönemdeki akademik performansını içerir.

Kategorik değişkenler veri setinde sayısal kodlarla tutulur. Aşağıdaki sözlükler bu kodların
Türkçe karşılıklarıdır ve arayüzdeki açılır listelerde kullanılır.
"""

TARGET = "Target"

# Hedef sınıflar. Sınıfların sayısal karşılığı bu sıraya göre verilir (data_utils.split_xy):
# 0 = Dropout, 1 = Enrolled, 2 = Graduate
CLASS_ORDER = ["Dropout", "Enrolled", "Graduate"]
CLASS_TR = {
    "Dropout": "Okulu Bırakma",
    "Enrolled": "Öğrenime Devam",
    "Graduate": "Mezuniyet",
}
# Arayüzde sonuç cümlesi için
CLASS_SENTENCE = {
    "Dropout": "okulu bırakma riski taşıyor",
    "Enrolled": "öğrenimine devam edecek (normal sürede bitiremeyecek)",
    "Graduate": "normal sürede mezun olacak",
}

MARITAL = {1: "Bekar", 2: "Evli", 3: "Dul", 4: "Boşanmış", 5: "Fiili birliktelik", 6: "Yasal olarak ayrı"}

APPLICATION_MODE = {
    1: "1. aşama - genel kontenjan",
    2: "612/93 sayılı yönetmelik",
    5: "1. aşama - özel kontenjan (Azor Adaları)",
    7: "Başka bir yükseköğretim mezunu",
    10: "854-B/99 sayılı yönetmelik",
    15: "Uluslararası öğrenci (lisans)",
    16: "1. aşama - özel kontenjan (Madeira Adası)",
    17: "2. aşama - genel kontenjan",
    18: "3. aşama - genel kontenjan",
    26: "533-A/99 b2 (farklı plan)",
    27: "533-A/99 b3 (başka kurum)",
    39: "23 yaş üstü",
    42: "Yatay geçiş",
    43: "Bölüm değişikliği",
    44: "Teknolojik uzmanlık diploması",
    51: "Kurum/bölüm değişikliği",
    53: "Kısa döngü (ön lisans) diploması",
    57: "Kurum/bölüm değişikliği (uluslararası)",
}

COURSE = {
    33: "Biyoyakıt Üretim Teknolojileri",
    171: "Animasyon ve Multimedya Tasarımı",
    8014: "Sosyal Hizmet (akşam)",
    9003: "Ziraat Mühendisliği (Agronomi)",
    9070: "İletişim Tasarımı",
    9085: "Veteriner Hemşireliği",
    9119: "Bilgisayar Mühendisliği",
    9130: "At Yetiştiriciliği",
    9147: "İşletme",
    9238: "Sosyal Hizmet",
    9254: "Turizm",
    9500: "Hemşirelik",
    9556: "Ağız ve Diş Sağlığı",
    9670: "Reklamcılık ve Pazarlama Yönetimi",
    9773: "Gazetecilik ve İletişim",
    9853: "Temel Eğitim (Öğretmenlik)",
    9991: "İşletme (akşam)",
}

QUALIFICATION = {
    1: "Ortaöğretim (12. sınıf) veya dengi",
    2: "Yükseköğretim - lisans (bachelor)",
    3: "Yükseköğretim - lisans (degree)",
    4: "Yükseköğretim - yüksek lisans",
    5: "Yükseköğretim - doktora",
    6: "Yükseköğretime devam (bitirmemiş)",
    9: "12. sınıf - tamamlanmamış",
    10: "11. sınıf - tamamlanmamış",
    11: "7. sınıf (eski sistem)",
    12: "Diğer - 11. sınıf",
    13: "Tamamlayıcı lise 2. yıl",
    14: "10. sınıf",
    15: "10. sınıf - tamamlanmamış",
    18: "Genel ticaret kursu",
    19: "Temel eğitim 3. kademe (9-11. sınıf)",
    20: "Tamamlayıcı lise kursu",
    22: "Teknik-mesleki kurs",
    25: "Tamamlayıcı lise kursu - tamamlanmamış",
    26: "7. sınıf",
    27: "Genel lise 2. döngü",
    29: "9. sınıf - tamamlanmamış",
    30: "8. sınıf",
    31: "Genel yönetim ve ticaret kursu",
    33: "Ek muhasebe ve yönetim",
    34: "Bilinmiyor",
    35: "Okuma-yazma bilmiyor",
    36: "Okuma biliyor (4. sınıf bitirmemiş)",
    37: "Temel eğitim 1. kademe (4-5. sınıf)",
    38: "Temel eğitim 2. kademe (6-8. sınıf)",
    39: "Teknolojik uzmanlık kursu",
    40: "Yükseköğretim - lisans (1. döngü)",
    41: "Uzmanlaşmış yükseköğretim kursu",
    42: "Mesleki yüksek teknik kurs",
    43: "Yükseköğretim - yüksek lisans (2. döngü)",
    44: "Yükseköğretim - doktora (3. döngü)",
}

NATIONALITY = {
    1: "Portekiz", 2: "Almanya", 6: "İspanya", 11: "İtalya", 13: "Hollanda", 14: "İngiltere",
    17: "Litvanya", 21: "Angola", 22: "Yeşil Burun Adaları", 24: "Gine", 25: "Mozambik",
    26: "São Tomé", 32: "Türkiye", 41: "Brezilya", 62: "Romanya", 100: "Moldova",
    101: "Meksika", 103: "Ukrayna", 105: "Rusya", 108: "Küba", 109: "Kolombiya",
}

OCCUPATION = {
    0: "Öğrenci",
    1: "Yasama/yürütme temsilcisi, üst düzey yönetici",
    2: "Entelektüel ve bilimsel meslekler",
    3: "Orta düzey teknisyen ve meslekler",
    4: "İdari personel",
    5: "Kişisel hizmet, güvenlik ve satış",
    6: "Çiftçi, tarım/balıkçılık/ormancılık nitelikli işçi",
    7: "Sanayi/inşaat nitelikli işçi, zanaatkâr",
    8: "Makine operatörü ve montaj işçisi",
    9: "Niteliksiz işçi",
    10: "Silahlı kuvvetler",
    90: "Diğer durum",
    99: "Boş (belirtilmemiş)",
    101: "Silahlı kuvvetler - subay",
    102: "Silahlı kuvvetler - astsubay",
    103: "Silahlı kuvvetler - diğer personel",
    112: "İdari ve ticari hizmet müdürü",
    114: "Otel, yiyecek, ticaret müdürü",
    121: "Fizik, matematik, mühendislik uzmanı",
    122: "Sağlık profesyoneli",
    123: "Öğretmen",
    124: "Finans, muhasebe, halkla ilişkiler uzmanı",
    125: "Bilgi ve iletişim teknolojileri uzmanı",
    131: "Orta düzey fen/mühendislik teknisyeni",
    132: "Orta düzey sağlık teknisyeni",
    134: "Hukuk, sosyal, spor, kültür teknisyeni",
    135: "Bilgi ve iletişim teknolojileri teknisyeni",
    141: "Büro çalışanı, sekreter, veri işleme",
    143: "Veri, muhasebe, istatistik, finans operatörü",
    144: "Diğer idari destek personeli",
    151: "Kişisel hizmet çalışanı",
    152: "Satış elemanı",
    153: "Kişisel bakım çalışanı",
    154: "Koruma ve güvenlik personeli",
    161: "Pazara yönelik çiftçi, nitelikli tarım işçisi",
    163: "Geçimlik çiftçi, hayvancı, balıkçı",
    171: "Nitelikli inşaat işçisi (elektrikçi hariç)",
    172: "Metal işleme nitelikli işçi",
    173: "Matbaa, hassas alet, kuyumculuk, zanaat",
    174: "Elektrik ve elektronik nitelikli işçi",
    175: "Gıda, ahşap, giyim sanayi işçisi",
    181: "Sabit tesis ve makine operatörü",
    182: "Montaj işçisi",
    183: "Araç sürücüsü, mobil ekipman operatörü",
    191: "Temizlik işçisi",
    192: "Niteliksiz tarım/hayvancılık işçisi",
    193: "Niteliksiz maden, inşaat, imalat, nakliye işçisi",
    194: "Yemek hazırlama yardımcısı",
    195: "Seyyar satıcı",
}

YES_NO = {0: "Hayır", 1: "Evet"}
GENDER = {0: "Kadın", 1: "Erkek"}
ATTENDANCE = {1: "Gündüz", 0: "Akşam"}

# Kategorik (nominal) değişkenler - one-hot kodlanır
NOMINAL_COLS = [
    "Marital status",
    "Application mode",
    "Course",
    "Previous qualification",
    "Nacionality",
    "Mother's qualification",
    "Father's qualification",
    "Mother's occupation",
    "Father's occupation",
]

# Arayüz alanları: (sütun, Türkçe etiket, tür, seçenekler / (min, max), sekme)
#   tür: "cat" -> açılır liste, "bin" -> evet/hayır, "int" / "float" -> sayı girişi
FIELDS = [
    # --- Kişisel bilgiler
    ("Gender", "Cinsiyet", "cat", GENDER, "Kişisel"),
    ("Age at enrollment", "Kayıt yaşı", "int", (17, 70), "Kişisel"),
    ("Marital status", "Medeni durum", "cat", MARITAL, "Kişisel"),
    ("Nacionality", "Uyruk", "cat", NATIONALITY, "Kişisel"),
    ("International", "Uluslararası öğrenci", "bin", YES_NO, "Kişisel"),
    ("Displaced", "Memleketi dışında okuyor", "bin", YES_NO, "Kişisel"),
    ("Educational special needs", "Özel eğitim ihtiyacı", "bin", YES_NO, "Kişisel"),
    # --- Başvuru / kayıt
    ("Course", "Bölüm", "cat", COURSE, "Başvuru"),
    ("Daytime/evening attendance", "Öğretim türü", "cat", ATTENDANCE, "Başvuru"),
    ("Application mode", "Başvuru şekli", "cat", APPLICATION_MODE, "Başvuru"),
    ("Application order", "Tercih sırası (0 = ilk tercih)", "int", (0, 9), "Başvuru"),
    ("Previous qualification", "Önceki eğitim düzeyi", "cat", QUALIFICATION, "Başvuru"),
    ("Previous qualification (grade)", "Önceki eğitim notu (0-200)", "float", (0, 200), "Başvuru"),
    ("Admission grade", "Giriş puanı (0-200)", "float", (0, 200), "Başvuru"),
    # --- Aile ve ekonomik durum
    ("Mother's qualification", "Annenin eğitim durumu", "cat", QUALIFICATION, "Aile / Ekonomik"),
    ("Father's qualification", "Babanın eğitim durumu", "cat", QUALIFICATION, "Aile / Ekonomik"),
    ("Mother's occupation", "Annenin mesleği", "cat", OCCUPATION, "Aile / Ekonomik"),
    ("Father's occupation", "Babanın mesleği", "cat", OCCUPATION, "Aile / Ekonomik"),
    ("Scholarship holder", "Burslu", "bin", YES_NO, "Aile / Ekonomik"),
    ("Debtor", "Borcu var", "bin", YES_NO, "Aile / Ekonomik"),
    ("Tuition fees up to date", "Harç ödemeleri güncel", "bin", YES_NO, "Aile / Ekonomik"),
    ("Unemployment rate", "İşsizlik oranı (%)", "float", (0, 30), "Aile / Ekonomik"),
    ("Inflation rate", "Enflasyon oranı (%)", "float", (-5, 30), "Aile / Ekonomik"),
    ("GDP", "GSYİH büyümesi", "float", (-10, 10), "Aile / Ekonomik"),
    # --- 1. dönem
    ("Curricular units 1st sem (credited)", "Muaf olunan ders sayısı", "int", (0, 30), "1. Dönem"),
    ("Curricular units 1st sem (enrolled)", "Kayıtlı ders sayısı", "int", (0, 30), "1. Dönem"),
    ("Curricular units 1st sem (evaluations)", "Girilen sınav/değerlendirme sayısı", "int", (0, 50), "1. Dönem"),
    ("Curricular units 1st sem (approved)", "Geçilen ders sayısı", "int", (0, 30), "1. Dönem"),
    ("Curricular units 1st sem (grade)", "Not ortalaması (0-20)", "float", (0, 20), "1. Dönem"),
    ("Curricular units 1st sem (without evaluations)", "Değerlendirmeye girilmeyen ders", "int", (0, 20), "1. Dönem"),
    # --- 2. dönem
    ("Curricular units 2nd sem (credited)", "Muaf olunan ders sayısı", "int", (0, 30), "2. Dönem"),
    ("Curricular units 2nd sem (enrolled)", "Kayıtlı ders sayısı", "int", (0, 30), "2. Dönem"),
    ("Curricular units 2nd sem (evaluations)", "Girilen sınav/değerlendirme sayısı", "int", (0, 50), "2. Dönem"),
    ("Curricular units 2nd sem (approved)", "Geçilen ders sayısı", "int", (0, 30), "2. Dönem"),
    ("Curricular units 2nd sem (grade)", "Not ortalaması (0-20)", "float", (0, 20), "2. Dönem"),
    ("Curricular units 2nd sem (without evaluations)", "Değerlendirmeye girilmeyen ders", "int", (0, 20), "2. Dönem"),
]

# Grafiklerde kullanılan kısa Türkçe değişken adları
SHORT_TR = {f[0]: f[1] for f in FIELDS}
for _c in SHORT_TR:
    if "1st sem" in _c:
        SHORT_TR[_c] = "1.Dön. " + SHORT_TR[_c]
    elif "2nd sem" in _c:
        SHORT_TR[_c] = "2.Dön. " + SHORT_TR[_c]
