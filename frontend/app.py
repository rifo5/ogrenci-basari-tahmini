"""
Öğrenci Akademik Başarı Tahmin Sistemi - masaüstü arayüzü

Önce backend/experiments.py çalıştırılarak modeller/ klasörü oluşturulmalıdır.
Çalıştırma:  python frontend/app.py
"""
import json
import sys
import threading
from pathlib import Path
from tkinter import messagebox

import customtkinter as ctk
import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "backend"))

from data_utils import load_data, output_dirs  # noqa: E402
from features import CLASS_ORDER, CLASS_SENTENCE, CLASS_TR, FIELDS, SHORT_TR, TARGET  # noqa: E402

KUME = "secilmis"  # arayüzde kullanılan öznitelik kümesi: "secilmis" ya da "tum"
MODEL_DIR = output_dirs(KUME)[2]
FONT = "Segoe UI"

# renkler
BG = "#eef2f7"
CARD = "#ffffff"
NAVY = "#1f3b5c"
PRIMARY = "#2563eb"
MUTED = "#6b7280"
CLASS_COLORS = {"Dropout": "#dc2626", "Enrolled": "#d97706", "Graduate": "#2563eb"}

INFO = {col: (label, kind, opts) for col, label, kind, opts, _ in FIELDS}

# ana ekrandaki alanlar (modelin kullanmadıkları gösterilmez)
GENERAL = [
    ("Course", "Bölüm"),
    ("Age at enrollment", "Yaş"),
    ("Gender", "Cinsiyet"),
    ("Admission grade", "Giriş puanı (0-200)"),
]
ECONOMIC = [
    ("Scholarship holder", "Burslu mu?"),
    ("Tuition fees up to date", "Harçlar ödenmiş mi?"),
    ("Debtor", "Borcu var mı?"),
]
ACADEMIC_ROWS = [("enrolled", "Alınan ders"), ("approved", "Geçilen ders"),
                 ("evaluations", "Girilen sınav sayısı"), ("grade", "Not ortalaması (0-20)")]
SEMESTERS = [("1st", "1. Dönem"), ("2nd", "2. Dönem")]
CORE = {c for c, _ in GENERAL + ECONOMIC} | {
    f"Curricular units {s} sem ({r})" for s, _ in SEMESTERS for r, _ in ACADEMIC_ROWS
}


class Input:
    """Tek bir giriş alanı: açılır liste, iki seçenekli buton grubu veya sayı kutusu."""

    def __init__(self, master, col, label=None, width=200):
        self.col = col
        self.label, self.kind, self.options = INFO[col]
        if label:
            self.label = label
        if self.kind in ("cat", "bin"):
            self.to_code = {v: k for k, v in self.options.items()}
            if len(self.options) == 2:
                self.widget = ctk.CTkSegmentedButton(master, values=list(self.to_code), font=(FONT, 13),
                                                     selected_color=PRIMARY, width=width)
            else:
                self.widget = ctk.CTkOptionMenu(master, values=list(self.to_code), font=(FONT, 13),
                                                width=width, dynamic_resizing=False, fg_color="#f3f4f6",
                                                text_color="#111827", button_color="#e5e7eb",
                                                button_hover_color="#d1d5db")
        else:
            self.widget = ctk.CTkEntry(master, width=width, font=(FONT, 13), justify="center",
                                       border_color="#d1d5db", fg_color="#f9fafb")

    def set(self, value):
        if self.kind in ("cat", "bin"):
            text = self.options.get(int(value), next(iter(self.options.values())))
            self.widget.set(text)
        else:
            v = float(value)
            self.widget.delete(0, "end")
            self.widget.insert(0, str(int(v)) if self.kind == "int" else f"{v:.2f}".rstrip("0").rstrip("."))

    def get(self):
        if self.kind in ("cat", "bin"):
            return self.to_code[self.widget.get()]
        lo, hi = self.options
        try:
            v = float(self.widget.get().strip().replace(",", "."))
        except ValueError:
            raise ValueError(f"'{self.label}' alanına bir sayı girin.")
        if not lo <= v <= hi:
            raise ValueError(f"'{self.label}' {lo} ile {hi} arasında olmalı.")
        if self.kind == "int":
            if v != int(v):
                raise ValueError(f"'{self.label}' tam sayı olmalı.")
            v = int(v)
        return v


def card(master, **kw):
    return ctk.CTkFrame(master, fg_color=CARD, corner_radius=14, **kw)


def section_title(master, text):
    return ctk.CTkLabel(master, text=text, font=(FONT, 15, "bold"), text_color=NAVY, anchor="w")


class App(ctk.CTk):
    def __init__(self):
        super().__init__()
        ctk.set_appearance_mode("light")
        self.title("Öğrenci Başarı Tahmini")
        self.geometry("1210x780")
        self.minsize(1200, 740)
        self.configure(fg_color=BG)

        self.meta = json.loads((MODEL_DIR / "model_bilgisi.json").read_text(encoding="utf-8"))
        self.defaults = self.meta["varsayilanlar"]
        self.model_code = self.meta["en_iyi_model"]
        self.models = {}
        self.data = load_data()
        self._learn_ranges()
        self.inputs = {}
        self.features = self.meta["oznitelikler"]
        self.extra = {c: self.defaults[c] for c in self.features if c not in CORE}  # gelişmiş alanların değerleri
        self.extra_win = None
        self.detail_win = None
        self.charts_win = None
        self.last = None  # son tahmin (AI raporu bunu kullanır)
        self.explainers = {}

        self.grid_columnconfigure(0, weight=3, uniform="c")
        self.grid_columnconfigure(1, weight=2, uniform="c")
        self.grid_rowconfigure(1, weight=1)

        self._header()
        self._form()
        self._result()
        self.clear()

        # seçili modeli pencere açıldıktan sonra arka planda yükle
        threading.Thread(target=self._model, args=(self.model_code,), daemon=True).start()

    # ------------------------------------------------------------ ana ekran
    def _header(self):
        bar = ctk.CTkFrame(self, fg_color=NAVY, corner_radius=0)
        bar.grid(row=0, column=0, columnspan=2, sticky="ew")
        ctk.CTkButton(bar, text="Grafikler", width=130, height=40, font=(FONT, 14, "bold"), fg_color="white",
                      text_color=NAVY, hover_color="#dbeafe", command=self.open_charts).pack(side="right", padx=24)
        ctk.CTkLabel(bar, text="Öğrenci Başarı Tahmini", font=(FONT, 22, "bold"),
                     text_color="white").pack(anchor="w", padx=24, pady=(14, 0))
        ctk.CTkLabel(bar, text="Öğrencinin bilgilerini girin; sistem okulu bırakma, devam etme veya "
                               "mezun olma ihtimalini tahmin etsin.",
                     font=(FONT, 13), text_color="#c7d2fe").pack(anchor="w", padx=24, pady=(0, 14))

    def _form(self):
        box = card(self)
        box.grid(row=1, column=0, sticky="nsew", padx=(20, 10), pady=20)
        box.grid_columnconfigure((0, 1), weight=1)

        # genel bilgiler
        section_title(box, "Genel bilgiler").grid(row=0, column=0, columnspan=2, sticky="w", padx=22, pady=(18, 6))
        gen = ctk.CTkFrame(box, fg_color="transparent")
        gen.grid(row=1, column=0, columnspan=2, sticky="ew", padx=22)
        gen.grid_columnconfigure((0, 1), weight=1)
        for i, (col, label) in enumerate([g for g in GENERAL if g[0] in self.features]):
            cell = ctk.CTkFrame(gen, fg_color="transparent")
            cell.grid(row=i // 2, column=i % 2, sticky="w", pady=5)
            ctk.CTkLabel(cell, text=label, font=(FONT, 12), text_color=MUTED).pack(anchor="w")
            inp = Input(cell, col, label, width=260 if col == "Course" else 200)
            inp.widget.pack(anchor="w")
            self.inputs[col] = inp

        # ekonomik durum
        section_title(box, "Ekonomik durum").grid(row=2, column=0, sticky="w", padx=22, pady=(16, 6))
        eco = ctk.CTkFrame(box, fg_color="transparent")
        eco.grid(row=3, column=0, sticky="nw", padx=22)
        for i, (col, label) in enumerate([e for e in ECONOMIC if e[0] in self.features]):
            ctk.CTkLabel(eco, text=label, font=(FONT, 13)).grid(row=i, column=0, sticky="w", pady=5, padx=(0, 12))
            inp = Input(eco, col, label, width=130)
            inp.widget.grid(row=i, column=1, sticky="w")
            self.inputs[col] = inp

        # dönem tablosu
        section_title(box, "Ders durumu").grid(row=2, column=1, sticky="w", padx=10, pady=(16, 6))
        acd = ctk.CTkFrame(box, fg_color="transparent")
        acd.grid(row=3, column=1, sticky="nw", padx=10)
        for j, (_, sem_label) in enumerate(SEMESTERS, start=1):
            ctk.CTkLabel(acd, text=sem_label, font=(FONT, 12, "bold"), text_color=MUTED).grid(row=0, column=j, pady=(0, 2))
        for i, (key, row_label) in enumerate(ACADEMIC_ROWS, start=1):
            ctk.CTkLabel(acd, text=row_label, font=(FONT, 13)).grid(row=i, column=0, sticky="w", padx=(0, 10), pady=5)
            for j, (sem, sem_label) in enumerate(SEMESTERS, start=1):
                col = f"Curricular units {sem} sem ({key})"
                if col not in self.features:
                    ctk.CTkLabel(acd, text="–", text_color=MUTED).grid(row=i, column=j)
                    continue
                inp = Input(acd, col, f"{sem_label} - {row_label}", width=80)
                inp.widget.grid(row=i, column=j, padx=4)
                self.inputs[col] = inp

        ctk.CTkButton(box, text="Gelişmiş bilgiler (aile, başvuru vb.)  ›", font=(FONT, 13), fg_color="transparent",
                      text_color=PRIMARY, hover_color="#eef2ff", anchor="w",
                      command=self.open_extra).grid(row=4, column=0, columnspan=2, sticky="w", padx=16, pady=(14, 0))

        # butonlar
        btns = ctk.CTkFrame(box, fg_color="transparent")
        btns.grid(row=5, column=0, columnspan=2, sticky="sew", padx=22, pady=(10, 20))
        box.grid_rowconfigure(5, weight=1)
        ctk.CTkButton(btns, text="Tahmin Et", width=170, height=44, font=(FONT, 15, "bold"), fg_color=PRIMARY,
                      command=self.predict).pack(side="left")
        ctk.CTkButton(btns, text="Örnek öğrenci", width=140, height=44, font=(FONT, 13), fg_color="#e5e7eb",
                      text_color="#111827", hover_color="#d1d5db", command=self.sample).pack(side="left", padx=10)
        ctk.CTkButton(btns, text="Temizle", width=100, height=44, font=(FONT, 13), fg_color="transparent",
                      text_color=MUTED, hover_color="#f3f4f6", command=self.clear).pack(side="left")

    def _result(self):
        box = card(self)
        box.grid(row=1, column=1, sticky="nsew", padx=(10, 20), pady=20)
        box.grid_columnconfigure(0, weight=1)

        section_title(box, "Sonuç").grid(row=0, column=0, sticky="w", padx=22, pady=(18, 0))
        self.percent = ctk.CTkLabel(box, text="—", font=(FONT, 54, "bold"), text_color="#d1d5db")
        self.percent.grid(row=1, column=0, pady=(18, 0))
        self.verdict = ctk.CTkLabel(box, text="Henüz tahmin yapılmadı", font=(FONT, 20, "bold"), text_color=MUTED)
        self.verdict.grid(row=2, column=0)
        self.sentence = ctk.CTkLabel(box, text="Bilgileri girip \"Tahmin Et\" butonuna basın.", font=(FONT, 13),
                                     text_color=MUTED, wraplength=360)
        self.sentence.grid(row=3, column=0, padx=20, pady=(6, 0))
        self.truth = ctk.CTkLabel(box, text="", font=(FONT, 12, "italic"), text_color=MUTED)
        self.truth.grid(row=4, column=0, pady=(4, 0))
        self.warning = ctk.CTkLabel(box, text="", font=(FONT, 12), fg_color="#fef3c7", text_color="#92400e",
                                    corner_radius=8, justify="left", anchor="w", wraplength=380)
        self.warning.grid(row=5, column=0, sticky="ew", padx=22, pady=(10, 0), ipadx=8, ipady=6)
        self.warning.grid_remove()

        bars = ctk.CTkFrame(box, fg_color="transparent")
        bars.grid(row=6, column=0, sticky="ew", padx=26, pady=(16, 0))
        bars.grid_columnconfigure(1, weight=1)
        self.bars = {}
        for i, cls in enumerate(CLASS_ORDER):
            ctk.CTkLabel(bars, text=CLASS_TR[cls], font=(FONT, 13), width=125, anchor="w").grid(row=i, column=0, pady=6)
            bar = ctk.CTkProgressBar(bars, height=14, progress_color=CLASS_COLORS[cls], fg_color="#eef0f3")
            bar.set(0)
            bar.grid(row=i, column=1, sticky="ew", padx=8)
            val = ctk.CTkLabel(bars, text="%0", font=(FONT, 13, "bold"), width=55, anchor="e")
            val.grid(row=i, column=2)
            self.bars[cls] = (bar, val)

        self.raw = ctk.CTkLabel(box, text="", font=("Consolas", 11), text_color=MUTED, justify="left")
        self.raw.grid(row=7, column=0, sticky="w", padx=26, pady=(14, 0))

        self.btn_report = ctk.CTkButton(box, text="AI raporu", height=42, font=(FONT, 14, "bold"), fg_color=NAVY,
                                        hover_color="#16304d", state="disabled", command=self.open_report)
        self.btn_report.grid(row=8, column=0, sticky="ew", padx=26, pady=(16, 0))

        foot = ctk.CTkFrame(box, fg_color="transparent")
        foot.grid(row=9, column=0, sticky="sew", padx=22, pady=(0, 16))
        box.grid_rowconfigure(9, weight=1)
        self.model_label = ctk.CTkLabel(foot, text="", font=(FONT, 12), text_color=MUTED)
        self.model_label.pack(side="left")
        ctk.CTkButton(foot, text="Detaylar", width=90, font=(FONT, 12), fg_color="transparent", text_color=PRIMARY,
                      hover_color="#eef2ff", command=self.open_details).pack(side="right")
        self._update_model_label()

    # ------------------------------------------------------------ gelişmiş bilgiler penceresi
    def open_extra(self):
        if self.extra_win is not None:
            self.extra_win.deiconify()
            self.extra_win.lift()
            return
        win = ctk.CTkToplevel(self)
        win.title("Gelişmiş bilgiler")
        win.geometry("620x620")
        win.configure(fg_color=BG)
        win.protocol("WM_DELETE_WINDOW", self.close_extra)
        ctk.CTkLabel(win, text="Bu alanlar isteğe bağlıdır. Değiştirmezseniz veri setindeki tipik değerler kullanılır.",
                     font=(FONT, 12), text_color=MUTED, wraplength=560).pack(padx=20, pady=(14, 6), anchor="w")
        body = ctk.CTkScrollableFrame(win, fg_color=CARD, corner_radius=14)
        body.pack(fill="both", expand=True, padx=16, pady=(0, 10))
        self.extra_inputs = {}
        row, last_tab = 0, None
        for col, label, _, _, tab in FIELDS:
            if col not in self.extra:
                continue
            if tab != last_tab:
                section_title(body, tab).grid(row=row, column=0, columnspan=2, sticky="w", padx=10, pady=(12, 4))
                row, last_tab = row + 1, tab
            ctk.CTkLabel(body, text=label, font=(FONT, 13)).grid(row=row, column=0, sticky="w", padx=(10, 12), pady=4)
            inp = Input(body, col, width=280)
            inp.widget.grid(row=row, column=1, sticky="w", pady=4)
            inp.set(self.extra[col])
            self.extra_inputs[col] = inp
            row += 1
        ctk.CTkButton(win, text="Kaydet ve kapat", fg_color=PRIMARY, font=(FONT, 13),
                      command=self.close_extra).pack(pady=(0, 14))
        self.extra_win = win
        win.after(100, win.lift)

    def close_extra(self):
        try:
            for col, inp in self.extra_inputs.items():
                self.extra[col] = inp.get()
        except ValueError as e:
            messagebox.showerror("Hatalı giriş", str(e), parent=self.extra_win)
            return
        self.extra_win.withdraw()

    def _set_extra(self, values):
        for col in self.extra:
            self.extra[col] = values[col]
            if self.extra_win is not None:
                self.extra_inputs[col].set(values[col])

    # ------------------------------------------------------------ detaylar penceresi
    def open_details(self):
        if self.detail_win is None:
            win = ctk.CTkToplevel(self)
            win.title("Model detayları")
            win.geometry("560x420")
            win.configure(fg_color=BG)
            win.protocol("WM_DELETE_WINDOW", win.withdraw)
            ctk.CTkLabel(win, text="Kullanılan model", font=(FONT, 13, "bold")).pack(anchor="w", padx=20, pady=(16, 4))
            self.choices = {}
            for code, name in self.meta["model_adlari"].items():
                acc = self.meta["cv_sonuclari"][code]["Doğruluk"]
                star = "  ★" if code == self.meta["en_iyi_model"] else ""
                self.choices[f"{name}  (doğruluk %{100 * acc:.1f}){star}"] = code
            menu = ctk.CTkOptionMenu(win, values=list(self.choices), width=400, font=(FONT, 12),
                                     command=self._change_model)
            menu.set(next(k for k, v in self.choices.items() if v == self.model_code))
            menu.pack(anchor="w", padx=20)
            ctk.CTkLabel(win, text="Aynı öğrenci için tüm modellerin tahmini", font=(FONT, 13, "bold")).pack(
                anchor="w", padx=20, pady=(18, 4))
            self.table = ctk.CTkTextbox(win, font=("Consolas", 12), fg_color=CARD, corner_radius=10)
            self.table.pack(fill="both", expand=True, padx=20, pady=(0, 16))
            self.detail_win = win
        self.detail_win.deiconify()
        self.detail_win.after(100, self.detail_win.lift)
        self._fill_table()

    def _change_model(self, choice):
        self.model_code = self.choices[choice]
        self._update_model_label()
        self.predict(quiet=True)

    def _fill_table(self):
        if self.detail_win is None:
            return
        try:
            X = self._read()
        except ValueError:
            return
        lines = [f"{'Model':<26}{'Tahmin':<17}{'Olasılık':>8}", "-" * 51]
        for code, name in self.meta["model_adlari"].items():
            p = self._model(code).predict_proba(X)[0]
            k = int(np.argmax(p))
            lines.append(f"{name.split(' (')[0]:<26}{CLASS_TR[CLASS_ORDER[k]]:<17}{'%' + format(100 * p[k], '.0f'):>8}")
        self.table.configure(state="normal")
        self.table.delete("1.0", "end")
        self.table.insert("1.0", "\n".join(lines))
        self.table.configure(state="disabled")

    # ------------------------------------------------------------ işlemler
    def _model(self, code):
        if code not in self.models:
            self.models[code] = joblib.load(MODEL_DIR / f"{code}.joblib")
        return self.models[code]

    def _update_model_label(self):
        name = self.meta["model_adlari"][self.model_code].split(" (")[0]
        acc = self.meta["cv_sonuclari"][self.model_code]["Doğruluk"]
        self.model_label.configure(text=f"Model: {name}  •  doğruluk %{100 * acc:.1f}")

    def _learn_ranges(self):
        """Veri setindeki değer aralıklarını çıkarır; nadir girişleri uyarmak için kullanılır."""
        self.ranges, self.cat_counts = {}, {}
        for col, (_, kind, _) in INFO.items():
            if col not in self.meta["oznitelikler"]:
                continue
            s = self.data[col]
            if kind in ("int", "float"):
                self.ranges[col] = (s.min(), s.quantile(0.005), s.quantile(0.995), s.max())
            elif kind == "cat":
                self.cat_counts[col] = s.value_counts()

    def _rare_values(self, X):
        notes = []
        for col, v in X.iloc[0].items():
            name = SHORT_TR.get(col, col)
            if col in self.ranges:
                mn, lo, hi, mx = self.ranges[col]
                fmt = lambda x: f"{x:g}" if float(x).is_integer() else f"{x:.2f}"  # noqa: E731
                if v > mx:
                    notes.append(f"{name} = {fmt(v)} (veri setinde en fazla {fmt(mx)})")
                elif v < mn:
                    notes.append(f"{name} = {fmt(v)} (veri setinde en az {fmt(mn)})")
                elif v > hi or v < lo:
                    notes.append(f"{name} = {fmt(v)} (çok az öğrencide görülüyor)")
            elif col in self.cat_counts:
                n = int(self.cat_counts[col].get(v, 0))
                if n < 10:
                    notes.append(f"{name}: {INFO[col][2][v]} (veri setinde yalnızca {n} öğrenci)")
        return notes

    def _read(self):
        values = dict(self.extra)
        for col, inp in self.inputs.items():
            values[col] = inp.get()
        for sem, sem_label in SEMESTERS:
            if values[f"Curricular units {sem} sem (approved)"] > values[f"Curricular units {sem} sem (enrolled)"]:
                raise ValueError(f"{sem_label}: geçilen ders sayısı alınan ders sayısından fazla olamaz.")
        return pd.DataFrame([values], columns=self.features)

    def clear(self):
        for col, inp in self.inputs.items():
            inp.set(self.defaults[col])
        self._set_extra(self.defaults)
        self.truth.configure(text="")
        self.warning.grid_remove()

    def sample(self):
        row = self.data.sample(1).iloc[0]
        for col, inp in self.inputs.items():
            inp.set(row[col])
        self._set_extra(row)
        self.predict(quiet=True)
        self.truth.configure(text=f"Veri setindeki gerçek durumu: {CLASS_TR[row[TARGET]]}")

    def predict(self, quiet=False):
        try:
            X = self._read()
        except ValueError as e:
            messagebox.showerror("Hatalı giriş", str(e))
            return
        if not quiet:
            self.truth.configure(text="")

        model = self._model(self.model_code)
        pred = int(model.predict(X)[0])
        proba = model.predict_proba(X)[0]
        cls = CLASS_ORDER[pred]
        color = CLASS_COLORS[cls]

        self.percent.configure(text=f"%{100 * proba[pred]:.0f}", text_color=color)
        self.verdict.configure(text=CLASS_TR[cls], text_color=color)
        self.sentence.configure(text=f"Öğrenci %{100 * proba[pred]:.0f} olasılıkla {CLASS_SENTENCE[cls]}.",
                                text_color="#374151")
        for i, c in enumerate(CLASS_ORDER):
            bar, val = self.bars[c]
            bar.set(float(proba[i]))
            val.configure(text=f"%{100 * proba[i]:.0f}")
        self.raw.configure(text=f"predict()       → {pred} ({CLASS_TR[cls]})\n"
                                f"predict_proba() → [{', '.join(f'{p:.2f}' for p in proba)}]")

        notes = self._rare_values(X)
        self.last = (X, pred, proba, self.model_code, notes)
        self.btn_report.configure(state="normal")
        if notes:
            more = f"\n• ... ve {len(notes) - 3} değer daha" if len(notes) > 3 else ""
            self.warning.configure(text="⚠  Bazı değerler veri setinde çok nadir, tahmin güvenilir olmayabilir:\n"
                                        + "\n".join(f"• {n}" for n in notes[:3]) + more)
            self.warning.grid()
        else:
            self.warning.grid_remove()
        self._fill_table()

    # ------------------------------------------------------------ grafikler
    def open_charts(self):
        from charts_window import ChartsWindow

        if self.charts_win is None or not self.charts_win.winfo_exists():
            self.charts_win = ChartsWindow(self)
        self.charts_win.deiconify()
        self.charts_win.lift()

    # ------------------------------------------------------------ AI raporu
    def open_report(self):
        from report_window import ReportWindow

        last = self.last
        ReportWindow(self, lambda: self._report_info(*last))

    def _report_info(self, X, pred, proba, code, notes):
        """Tahmin + nedensellik analizi (arka planda çalışır; shap geç yüklendiği için burada içe aktarılır)."""
        from explain import Explainer

        if code not in self.explainers:
            self.explainers[code] = Explainer(self._model(code), self.data[self.features])
        ex, x = self.explainers[code], X.iloc[0]
        return {
            "model": self.meta["model_adlari"][code].split(" (")[0],
            "dogruluk": self.meta["cv_sonuclari"][code]["Doğruluk"],
            "tahmin": CLASS_TR[CLASS_ORDER[pred]],
            "olasiliklar": {CLASS_TR[c]: float(proba[i]) for i, c in enumerate(CLASS_ORDER)},
            "nedenler": ex.table(x, pred).head(8),
            "senaryolar": ex.what_if(x),
            "uyarilar": notes,
        }


if __name__ == "__main__":
    if not (MODEL_DIR / "model_bilgisi.json").exists():
        messagebox.showerror("Model bulunamadı", "Önce 'python backend/tumunu_calistir.py' komutunu çalıştırın.")
        sys.exit(1)
    App().mainloop()
