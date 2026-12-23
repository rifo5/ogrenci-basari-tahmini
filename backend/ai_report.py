"""
AI raporu: modelin tahmini ile nedensellik analizi (SHAP, LIME, "ne olurdu" senaryoları)
Gemini'ye girdi olarak verilir, dönen yorum arayüzde gösterilir ve PDF olarak kaydedilir.

API anahtarı koda yazılmaz: GEMINI_API_KEY ortam değişkeninden ya da kullanıcının girdiği
anahtardan okunur. Anahtar proje klasörünün dışında, kullanıcı klasöründe saklanır.
"""
import json
import os
import urllib.error
import urllib.request
from datetime import datetime
from pathlib import Path

import matplotlib
from fpdf import FPDF

MODELS = ["gemini-3.8-flash", "gemini-flash-lite-latest"]  # ilki kota ya da yoğunluk hatası verirse ikincisi denenir
URL = "https://generativelanguage.googleapis.com/v1beta/models/{}:generateContent"
KEY_FILE = Path.home() / ".ogrenci_basari_gemini_key"

INSTRUCTION = """Sen üniversitede öğrenci danışmanlarına yardımcı olan bir veri analistisin.
Sana bir makine öğrenmesi modelinin bir öğrenci için tahmini ve bu tahminin analizi verilecek.
Türkçe, sade ve anlaşılır bir rapor yaz. Yalnızca verilen sayıları kullan, yeni sayı ya da bilgi uydurma.
Rapor tam olarak şu başlıklardan oluşsun ve her başlık '## ' ile başlasın:
## Tahminin özeti
## Tahmini etkileyen nedenler
## Neler değişirse sonuç değişir
## Öneriler
## Uyarılar
Kurallar:
- SHAP ve LIME modelin kararını açıklar, gerçek hayattaki neden-sonuç ilişkisini kanıtlamaz. Bunu Uyarılar'da belirt.
- SHAP ve LIME bir değişkende ters yönde sonuç veriyorsa bunu söyle.
- Öğrenciyi suçlayan ya da etiketleyen bir dil kullanma. Aile, uyruk ve cinsiyet bilgilerinden öneri çıkarma.
- '- ' ile madde yazabilirsin; tablo, kalın yazı ve emoji kullanma. Toplam 250-400 kelime yaz."""


class AIReportError(Exception):
    pass


# ---------------------------------------------------------------- API anahtarı
def load_key():
    key = os.environ.get("GEMINI_API_KEY", "")
    if not key and KEY_FILE.exists():
        key = KEY_FILE.read_text(encoding="utf-8")
    return key.strip()


def save_key(key):
    KEY_FILE.write_text(key.strip(), encoding="utf-8")


# ---------------------------------------------------------------- yapay zekaya giden metin
def build_prompt(info):
    """info: arayüzün hazırladığı tahmin ve analiz sözlüğü."""
    lines = ["1) MODELİN TAHMİNİ",
             f"Model: {info['model']} (10 katlı çapraz doğrulama doğruluğu %{100 * info['dogruluk']:.1f})",
             f"Tahmin: {info['tahmin']}",
             "Olasılıklar: " + ", ".join(f"{k} %{100 * v:.1f}" for k, v in info["olasiliklar"].items()),
             "", "2) NEDENSELLİK ANALİZİ",
             f"'{info['tahmin']}' tahminine katkılar (artı: destekliyor, eksi: karşı çıkıyor):"]
    for r in info["nedenler"].to_dict("records"):
        lines.append(f"- {r['Ad']} = {r['Değer']}: SHAP {100 * r['SHAP']:+.1f} puan, LIME {r['LIME']:+.3f}")
    lines.append("\nKoşullar farklı olsaydı modelin vereceği olasılıklar:")
    if len(info["senaryolar"]):
        for r in info["senaryolar"].to_dict("records"):
            probs = ", ".join(f"{k} %{100 * r[k]:.1f}" for k in info["olasiliklar"])
            lines.append(f"- {r['Senaryo']}: {probs}")
    else:
        lines.append("- Bu öğrencide değiştirilebilecek olumsuz bir koşul yok.")
    if info["uyarilar"]:
        lines.append("\nVeri setinde nadir görülen, tahmini güvenilmez yapabilecek değerler:")
        lines += [f"- {u}" for u in info["uyarilar"]]
    return "\n".join(lines)


# ---------------------------------------------------------------- Gemini
def _call(model, prompt, key, timeout):
    body = {"systemInstruction": {"parts": [{"text": INSTRUCTION}]},
            "contents": [{"role": "user", "parts": [{"text": prompt}]}]}
    req = urllib.request.Request(URL.format(model), data=json.dumps(body).encode("utf-8"),
                                 headers={"Content-Type": "application/json", "x-goog-api-key": key})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        data = json.load(r)
    try:
        parts = data["candidates"][0]["content"]["parts"]
        text = "".join(p.get("text", "") for p in parts if not p.get("thought")).strip()
    except (KeyError, IndexError):
        text = ""
    if not text:
        raise AIReportError("Yapay zeka boş cevap döndürdü. Tekrar deneyin.")
    return text


def generate(info, key, timeout=90):
    """(rapor metni, kullanılan yapay zeka modeli)"""
    prompt = build_prompt(info)
    for i, model in enumerate(MODELS):
        try:
            return _call(model, prompt, key, timeout), model
        except urllib.error.HTTPError as e:
            detail = e.read().decode("utf-8", "replace")
            if e.code in (404, 429, 500, 503) and i < len(MODELS) - 1:
                continue
            if e.code in (401, 403) or "API_KEY_INVALID" in detail or "API key" in detail:
                raise AIReportError("API anahtarı geçersiz ya da yetkisi yok. Anahtarı kontrol edin.")
            if e.code == 429:
                raise AIReportError("Ücretsiz kullanım kotası doldu. Bir süre sonra tekrar deneyin.")
            raise AIReportError(f"Yapay zeka servisi hata verdi (HTTP {e.code}).")
        except (urllib.error.URLError, TimeoutError, ConnectionError):
            raise AIReportError("Yapay zeka servisine ulaşılamadı. İnternet bağlantısını kontrol edin.")


# ---------------------------------------------------------------- PDF
def save_pdf(path, info, report, ai_model):
    fonts = Path(matplotlib.get_data_path()) / "fonts" / "ttf"  # Türkçe karakterleri destekleyen yazı tipi
    pdf = FPDF()
    pdf.add_font("DejaVu", "", str(fonts / "DejaVuSans.ttf"))
    pdf.add_font("DejaVu", "B", str(fonts / "DejaVuSans-Bold.ttf"))
    pdf.set_margins(18, 16, 18)
    pdf.set_auto_page_break(True, 16)
    pdf.add_page()

    def write(text, size=10, style="", color=(40, 40, 40), h=5.5):
        pdf.set_font("DejaVu", style, size)
        pdf.set_text_color(*color)
        pdf.multi_cell(0, h, text, align="L", new_x="LMARGIN", new_y="NEXT")

    def heading(text):
        pdf.ln(3)
        write(text, 12, "B", (31, 59, 92), 7)

    def table(header, rows, widths):
        pdf.set_font("DejaVu", "", 8)
        pdf.set_text_color(40, 40, 40)
        with pdf.table(col_widths=widths, line_height=5, text_align=["LEFT"] + ["CENTER"] * (len(header) - 1)) as t:
            for r in [header] + rows:
                row = t.row()
                for c in r:
                    row.cell(str(c))

    write("Öğrenci Başarı Tahmini - AI Raporu", 16, "B", (31, 59, 92), 9)
    write(f"Tarih: {datetime.now():%d.%m.%Y %H:%M}   |   Tahmin modeli: {info['model']}   |   Yorum: {ai_model}",
          8, color=(110, 110, 110))

    heading("Modelin tahmini")
    write(f"{info['tahmin']} (%{100 * info['olasiliklar'][info['tahmin']]:.0f} olasılık)", 11, "B")
    write("   ".join(f"{k}: %{100 * v:.1f}" for k, v in info["olasiliklar"].items()))

    heading("Nedensellik analizi")
    table(["Değişken", "Değer", "SHAP (puan)", "LIME"],
          [[r["Ad"], r["Değer"], f"{100 * r['SHAP']:+.1f}", f"{r['LIME']:+.3f}"] for r in info["nedenler"].to_dict("records")],
          (42, 32, 14, 12))
    if len(info["senaryolar"]):
        pdf.ln(3)
        names = list(info["olasiliklar"])
        table(["Koşul farklı olsaydı"] + names,
              [[r["Senaryo"]] + [f"%{100 * r[n]:.0f}" for n in names] for r in info["senaryolar"].to_dict("records")],
              (46, 18, 18, 18))

    heading("Yapay zeka yorumu")
    for line in report.splitlines():
        line = line.replace("**", "").strip()
        if line.startswith("#"):
            pdf.ln(1.5)
            write(line.lstrip("# "), 10.5, "B")
        elif line.startswith(("- ", "* ")):
            write("•  " + line[2:])
        elif line:
            write(line)
    pdf.ln(4)
    write("Bu rapordaki yorum yapay zeka tarafından otomatik üretilmiştir ve tek başına karar vermek için kullanılmamalıdır.",
          8, color=(110, 110, 110), h=4.5)
    pdf.output(str(path))
