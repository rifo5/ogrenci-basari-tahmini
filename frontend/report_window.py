"""AI raporu penceresi: nedensellik analizi, yapay zeka yorumu ve PDF kaydı."""
import queue
import threading
from pathlib import Path
from tkinter import filedialog, messagebox

import customtkinter as ctk

FONT = "Segoe UI"
BG, CARD, NAVY, PRIMARY, MUTED = "#eef2f7", "#ffffff", "#1f3b5c", "#2563eb", "#6b7280"


class ReportWindow(ctk.CTkToplevel):
    """
    make_info: arka planda çalışan, tahmin ve analiz sözlüğünü döndüren fonksiyon.
    """

    def __init__(self, master, make_info):
        super().__init__(master)
        self.title("AI raporu")
        self.geometry("860x720")
        self.minsize(760, 600)
        self.configure(fg_color=BG)
        self.info = self.report = self.ai_model = None
        self.results = queue.Queue()  # iş parçacıkları arayüze doğrudan dokunmaz, sonucu buraya bırakır

        ctk.CTkLabel(self, text="1. Nedensellik analizi", font=(FONT, 15, "bold"), text_color=NAVY).pack(
            anchor="w", padx=20, pady=(16, 4))
        self.analysis = ctk.CTkTextbox(self, height=235, font=("Consolas", 12), fg_color=CARD, corner_radius=10, wrap="none")
        self.analysis.pack(fill="x", padx=20)

        ctk.CTkLabel(self, text="2. Yapay zeka yorumu", font=(FONT, 15, "bold"), text_color=NAVY).pack(
            anchor="w", padx=20, pady=(14, 4))
        self.text = ctk.CTkTextbox(self, font=(FONT, 14), fg_color=CARD, corner_radius=10, wrap="word")
        self.text.pack(fill="both", expand=True, padx=20)

        bar = ctk.CTkFrame(self, fg_color="transparent")
        bar.pack(fill="x", padx=20, pady=14)
        self.btn_ai = ctk.CTkButton(bar, text="AI raporu oluştur", width=160, height=40, font=(FONT, 14, "bold"),
                                    fg_color=PRIMARY, state="disabled", command=self.create_report)
        self.btn_ai.pack(side="left")
        self.btn_pdf = ctk.CTkButton(bar, text="PDF olarak kaydet", width=150, height=40, font=(FONT, 13),
                                     fg_color="#1f8f4e", hover_color="#18733e", state="disabled", command=self.save_pdf)
        self.btn_pdf.pack(side="left", padx=10)
        ctk.CTkButton(bar, text="API anahtarı", width=110, height=40, font=(FONT, 13), fg_color="transparent",
                      text_color=PRIMARY, hover_color="#e0e7ff", command=self.ask_key).pack(side="left")
        self.status = ctk.CTkLabel(bar, text="Analiz hesaplanıyor...", font=(FONT, 12), text_color=MUTED)
        self.status.pack(side="right")

        self._set(self.text, "Analiz bittikten sonra \"AI raporu oluştur\" butonuna basın.")
        self.after(150, self.lift)
        self._run("analiz", make_info)
        self.after(100, self._poll)

    # ------------------------------------------------------------ arka plan işleri
    def _run(self, kind, func, *args):
        def work():
            try:
                self.results.put((kind, func(*args), None))
            except Exception as e:  # hata arayüzde gösterilir
                self.results.put((kind, None, e))
        threading.Thread(target=work, daemon=True).start()

    def _poll(self):
        if not self.winfo_exists():
            return
        while not self.results.empty():
            kind, value, error = self.results.get()
            if kind == "analiz":
                self._analysis_done(value, error)
            else:
                self._report_done(value, error)
        self.after(100, self._poll)

    # ------------------------------------------------------------ analiz
    def _analysis_done(self, info, error):
        if error:
            self.status.configure(text="Analiz yapılamadı")
            self._set(self.analysis, f"Hata: {error}")
            return
        self.info = info
        self._set(self.analysis, format_analysis(info))
        self.status.configure(text="Analiz hazır")
        self.btn_ai.configure(state="normal")

    # ------------------------------------------------------------ yapay zeka
    def ask_key(self):
        from ai_report import save_key

        win = ctk.CTkInputDialog(title="Gemini API anahtarı",
                                 text="aistudio.google.com adresinden aldığınız anahtarı yapıştırın.\n"
                                      "Anahtar yalnızca bu bilgisayarda, proje klasörünün dışında saklanır.")
        key = (win.get_input() or "").strip()
        if key:
            save_key(key)
            self.status.configure(text="Anahtar kaydedildi")
        return key

    def create_report(self):
        from ai_report import generate, load_key

        key = load_key() or self.ask_key()
        if not key:
            return
        self.btn_ai.configure(state="disabled")
        self.btn_pdf.configure(state="disabled")
        self.status.configure(text="Yapay zeka raporu yazıyor...")
        self._run("rapor", generate, self.info, key)

    def _report_done(self, value, error):
        self.btn_ai.configure(state="normal", text="Yeniden oluştur" if value else "AI raporu oluştur")
        if error:
            self.status.configure(text="Rapor oluşturulamadı")
            if self.report:
                self.btn_pdf.configure(state="normal")  # önceki rapor hâlâ geçerli
            messagebox.showerror("AI raporu", str(error), parent=self)
            return
        self.report, self.ai_model = value
        self._set(self.text, self.report.replace("**", "").replace("## ", ""))
        self.btn_pdf.configure(state="normal")
        self.status.configure(text=f"Hazır ({self.ai_model})")

    # ------------------------------------------------------------ PDF
    def save_pdf(self):
        from ai_report import save_pdf

        path = filedialog.asksaveasfilename(parent=self, defaultextension=".pdf", filetypes=[("PDF", "*.pdf")],
                                            initialfile="ogrenci_ai_raporu.pdf")
        if not path:
            return
        try:
            save_pdf(path, self.info, self.report, self.ai_model)
        except OSError:
            messagebox.showerror("PDF", "Dosya kaydedilemedi. Aynı dosya açıksa kapatıp tekrar deneyin.", parent=self)
            return
        self.status.configure(text=f"Kaydedildi: {Path(path).name}")

    @staticmethod
    def _set(box, text):
        box.configure(state="normal")
        box.delete("1.0", "end")
        box.insert("1.0", text)
        box.configure(state="disabled")


def format_analysis(info):
    lines = [f"Tahmin: {info['tahmin']} (%{100 * info['olasiliklar'][info['tahmin']]:.0f})", "",
             f"{'Değişken':<44}{'Değer':<26}{'SHAP':>8}{'LIME':>9}", "-" * 87]
    for r in info["nedenler"].to_dict("records"):
        lines.append(f"{r['Ad'][:42]:<44}{r['Değer'][:24]:<26}{100 * r['SHAP']:>+8.1f}{r['LIME']:>+9.3f}")
    lines += ["", "SHAP: tahmin olasılığına puan katkısı. Artı destekler, eksi karşı çıkar.", "", "Koşullar farklı olsaydı:"]
    if len(info["senaryolar"]):
        for r in info["senaryolar"].to_dict("records"):
            lines.append(f"  {r['Senaryo']:<46}" + "  ".join(f"{k} %{100 * r[k]:.0f}" for k in info["olasiliklar"]))
    else:
        lines.append("  Bu öğrencide değiştirilebilecek olumsuz bir koşul yok.")
    return "\n".join(lines)
