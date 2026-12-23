"""Grafikler penceresi: deneylerde üretilen grafikleri konu konu gösterir."""
import os
from tkinter import messagebox

import customtkinter as ctk
from PIL import Image

from data_utils import ROOT, output_dirs

FONT = "Segoe UI"
BG, CARD, NAVY, PRIMARY, MUTED = "#eef2f7", "#ffffff", "#1f3b5c", "#2563eb", "#6b7280"
SETS = {"15 öznitelik": "secilmis", "36 öznitelik": "tum"}
TESTS = {"Çapraz doğrulama": "capraz_dogrulama", "Dışarıda tutma": "disarida_tutma"}

# Başlık -> [(ad, dosya, açıklama)]
# {deney} deney türüne göre doldurulur; "secim:" ve "veri:" ile başlayanlar öznitelik kümesine bağlı değildir
CHARTS = {
    "Veri seti": [
        ("Sınıf dağılımı", "veri:on_inceleme/sinif_dagilimi.png",
         "Öğrencilerin üç sınıfa dağılımı. Sınıflar dengesiz olduğu için makro F1 de kullanıldı."),
        ("Harç, burs ve borç", "veri:on_inceleme/ikili_degiskenler.png",
         "Harç, burs ve borç durumuna göre sınıf oranları."),
    ],
    "Model başarısı": [
        ("Metrik karşılaştırma", "{deney}/metrik_karsilastirma.png",
         "7 modelin doğruluk, duyarlılık, özgüllük, F1 ve diğer ölçütleri."),
        ("Karışıklık matrisleri", "{deney}/karisiklik_matrisleri.png",
         "Satırlar gerçek, sütunlar tahmin edilen sınıf. Köşegendeki sayılar doğru tahminlerdir."),
        ("ROC eğrileri", "{deney}/roc_karsilastirma.png",
         "Eğri sol üst köşeye ne kadar yakınsa model o kadar iyi ayırıyor demektir."),
        ("YSA eğitim ve kayıp", "{deney}/ysa_egitim_kayip.png",
         "Yapay sinir ağının 150 epoch boyunca kaybı ve doğruluğu."),
        ("McNemar testi", "mcnemar/mcnemar_{deney}.png",
         "p < 0.05 ise iki modelin başarısı arasında anlamlı fark vardır."),
    ],
    "Öznitelikler": [
        ("Öznitelik sıralaması", "secim:oznitelik_siralamasi.png",
         "Permütasyon önemine göre sıralama. Mavi olan 15 öznitelik seçildi."),
        ("Öznitelik sayısı", "secim:oznitelik_sayisi_f1.png",
         "Öznitelik sayısı arttıkça F1'in değişimi. Bir standart hata kuralıyla 15 seçildi."),
        ("Seçimden önce ve sonra", "secim:once_sonra_karsilastirma.png",
         "36 ve 15 öznitelikle modellerin F1 değerleri. Dikey eksen 0.50'den başlar."),
        ("Ablasyon", "ablasyon/ablasyon_{deney}.png",
         "Bir parça çıkarıldığında F1'in ne kadar değiştiği. Eksi değer başarının düştüğünü gösterir."),
    ],
    "SHAP ve LIME": [
        ("SHAP önem sırası", "shap/{deney}/shap_onem.png", "Değişkenlerin tahmine ortalama etkisi."),
        ("SHAP: okulu bırakma", "shap/{deney}/shap_ozet_Dropout.png",
         "Her nokta bir öğrenci. Sağdaki noktalar okulu bırakma olasılığını artırır."),
        ("Doğru tahmin örneği", "lime/{deney}/shap_lime_dogru_Dropout.png",
         "Okulu bırakacağı doğru tahmin edilen bir öğrenci için SHAP ve LIME."),
        ("Hatalı tahmin örneği", "lime/{deney}/shap_lime_hatali_tahmin.png",
         "Modelin yanıldığı bir öğrenci için SHAP ve LIME."),
    ],
}


def chart_path(template, kume, deney):
    if template.startswith("secim:"):
        return ROOT / "sonuclar" / "oznitelik_secimi" / template[6:]
    if template.startswith("veri:"):
        return output_dirs("tum")[0] / template[5:]
    return output_dirs(kume)[0] / template.format(deney=deney)


class ChartsWindow(ctk.CTkToplevel):
    def __init__(self, master):
        super().__init__(master)
        self.title("Grafikler")
        self.geometry("1180x740")
        self.minsize(960, 600)
        self.configure(fg_color=BG)
        self.path = self.original = None
        self.job = None
        self.grid_columnconfigure(1, weight=1)
        self.grid_rowconfigure(0, weight=1)

        # sol: grafik listesi
        side = ctk.CTkScrollableFrame(self, width=210, fg_color=CARD, corner_radius=14)
        side.grid(row=0, column=0, sticky="ns", padx=(16, 8), pady=16)
        self.buttons = {}
        for group, items in CHARTS.items():
            ctk.CTkLabel(side, text=group, font=(FONT, 13, "bold"), text_color=NAVY).pack(anchor="w", padx=6, pady=(10, 2))
            for item in items:
                b = ctk.CTkButton(side, text=item[0], font=(FONT, 13), anchor="w", height=30, fg_color="transparent",
                                  text_color="#374151", hover_color="#e0e7ff", command=lambda i=item: self.show(i))
                b.pack(fill="x", padx=2, pady=1)
                self.buttons[item[0]] = b

        # sağ: seçenekler, grafik, açıklama
        box = ctk.CTkFrame(self, fg_color=CARD, corner_radius=14)
        box.grid(row=0, column=1, sticky="nsew", padx=(8, 16), pady=16)
        box.grid_columnconfigure(0, weight=1)
        box.grid_rowconfigure(1, weight=1)
        top = ctk.CTkFrame(box, fg_color="transparent")
        top.grid(row=0, column=0, sticky="ew", padx=16, pady=(12, 6))
        self.pick_set = ctk.CTkSegmentedButton(top, values=list(SETS), font=(FONT, 13), selected_color=PRIMARY,
                                               command=lambda _: self.show(self.item))
        self.pick_set.set("15 öznitelik")
        self.pick_set.pack(side="left")
        self.pick_test = ctk.CTkSegmentedButton(top, values=list(TESTS), font=(FONT, 13), selected_color=PRIMARY,
                                                command=lambda _: self.show(self.item))
        self.pick_test.set("Çapraz doğrulama")
        self.pick_test.pack(side="left", padx=10)
        ctk.CTkButton(top, text="Tam boyut aç", width=110, font=(FONT, 13), fg_color="transparent",
                      text_color=PRIMARY, hover_color="#e0e7ff", command=self.open_file).pack(side="right")

        self.area = ctk.CTkFrame(box, fg_color="white")
        self.area.grid(row=1, column=0, sticky="nsew", padx=16)
        self.area.pack_propagate(False)
        self.picture = ctk.CTkLabel(self.area, text="")
        self.picture.pack(expand=True)
        self.note = ctk.CTkLabel(box, text="", font=(FONT, 13), text_color=MUTED, wraplength=820, justify="left")
        self.note.grid(row=2, column=0, sticky="w", padx=18, pady=(6, 14))

        self.area.bind("<Configure>", self._resized)
        self.show(CHARTS["Model başarısı"][0])
        self.after(150, self.lift)

    def show(self, item):
        self.item = item
        name, template, note = item
        for n, b in self.buttons.items():
            b.configure(fg_color="#dbeafe" if n == name else "transparent")
        # grafiği etkilemeyen seçenekler kapatılır
        self.pick_set.configure(state="disabled" if ":" in template else "normal")
        self.pick_test.configure(state="normal" if "{deney}" in template else "disabled")
        self.path = chart_path(template, SETS[self.pick_set.get()], TESTS[self.pick_test.get()])
        self.note.configure(text=note)
        try:
            with Image.open(self.path) as im:
                self.original = im.convert("RGB")
        except OSError:
            self.original = Image.new("RGB", (600, 300), "white")
            self.note.configure(text=f"Grafik bulunamadı: {self.path.name}")
        self._draw()

    def _resized(self, _):
        if self.job:
            self.after_cancel(self.job)
        self.job = self.after(80, self._draw)

    def _draw(self):
        """Grafiği oranını bozmadan alana sığdırır."""
        self.job = None
        scale = ctk.ScalingTracker.get_widget_scaling(self)
        w, h = self.area.winfo_width() / scale, self.area.winfo_height() / scale
        if self.original is None or w < 50 or h < 50:
            return
        k = min(w / self.original.width, h / self.original.height)
        size = (int(self.original.width * k), int(self.original.height * k))
        self.picture.configure(image=ctk.CTkImage(light_image=self.original, size=size))

    def open_file(self):
        try:
            os.startfile(self.path)  # Windows'un resim görüntüleyicisi
        except (AttributeError, OSError):
            messagebox.showinfo("Grafik", f"Dosya: {self.path}", parent=self)
