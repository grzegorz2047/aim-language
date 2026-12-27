"""Okno przeglądu pauz. Żaden plik nie powstaje do chwili wyboru zapisu."""
from io import BytesIO
from pathlib import Path
from queue import Empty, Queue
import sys
import threading
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
import wave

if __package__:
    from .pauza import Engine, Options, analyze, demo, describe, export, header, source_arg, labels, threshold_tip
else:
    from pauza import Engine, Options, analyze, demo, describe, export, header, source_arg, labels, threshold_tip


def excerpt(source, plan, cut, edited):
    """Próbka odsłuchowa do 5 s w oryginale, 0,7 s kontekstu z każdej strony."""
    with wave.open(source_arg(source), "rb") as w:
        if header(w) != (plan.rate, plan.channels, plan.frames):
            raise ValueError("Zmieniono nagranie. Powtórz analizę.")
        around = round(.7*plan.rate)
        start = max(0, cut.start-around)
        stop = min(plan.frames, cut.stop+around)
        if stop - start - (cut.removed if edited else 0) > 5 * plan.rate:
            raise ValueError("Ten fragment przekracza 5 s. Sprawdź go w odtwarzaczu.")
        def segment(a, b):
            w.setpos(a)
            return w.readframes(b-a)
        if edited:
            raw = segment(start, cut.start+cut.left) + segment(cut.stop-cut.right, stop)
        else:
            raw = segment(start, stop)
    result = BytesIO()
    with wave.open(result, "wb") as w:
        w.setparams((plan.channels, 2, plan.rate, 0, "NONE", "not compressed"))
        w.writeframes(raw)
    return result.getvalue()


class Desk:
    def __init__(self, root):
        self.root, self.jobs = root, Queue()
        self.plan, self.path, self.busy = None, None, False
        self.skip = set()
        self.demo = demo()
        root.title("Pauza  •  AIM Lab 09")
        root.geometry("925x600")
        root.minsize(855, 530)
        root.option_add("*Font", "{Segoe UI} 10")
        root.configure(bg="#f5f4ed")
        theme = ttk.Style(root)
        theme.theme_use("clam")
        theme.configure("Treeview", rowheight=32, background="#ffffff", fieldbackground="#ffffff")
        theme.map("Treeview", background=[("selected", "#195358")])
        theme.configure("TButton", padding=(9, 6), borderwidth=0, background="#e4e9e5")
        theme.configure("Save.TButton", background="#f7be55", foreground="#17282a")
        top = tk.Frame(root, bg="#163b40", padx=20, pady=14)
        top.pack(fill="x")
        tk.Label(top, text="Pauza", font=("Segoe UI", 18, "bold"),
                 bg="#163b40", fg="white").pack(side="left")
        self.name = tk.Label(top, text="Sygnał próbny  ·  10 s stereo", bg="#163b40", fg="#d0ebe1")
        self.name.pack(side="left", padx=15)
        def button(frame, name, fn, side="left", accent=False):
            b = ttk.Button(frame, text=name, command=lambda: self.safe(fn),
                           style="Save.TButton" if accent else "TButton")
            b.pack(side=side, padx=4)
        button(top, "Otwórz WAV…", self.open, "right", True)
        button(top, "Przykład", lambda: self.load(None), "right")
        body = tk.Frame(root, padx=20, pady=18, bg="#f5f4ed")
        body.pack(fill="both", expand=True)
        self.fields = []
        bar = tk.Frame(body, bg="#f5f4ed")
        bar.pack(fill="x")
        for label, initial in (("Minimum ms", "1000"), ("Zostaw ms", "500"), ("Próg dBFS", "-48")):
            tk.Label(bar, text=label, bg="#f5f4ed").pack(side="left")
            entry = ttk.Entry(bar, width=6)
            entry.insert(0, initial)
            entry.pack(side="left", padx=(4, 12))
            self.fields.append(entry)
        self.scope = ttk.Combobox(bar, state="readonly", width=16,
                                  values=("Tylko środek", "Tylko początek", "Tylko koniec",
                                          "Oba brzegi", "Wszystkie"))
        self.scope.current(0)
        self.scope.pack(side="left")
        button(bar, "Przelicz", self.scan, "right")
        tk.Label(body, bg="#f5f4ed", fg="#334e50", anchor="w", pady=12,
                 text="Dwuklik lub spacja zmienia wybór. Cichy głos może zostać uznany za pauzę. "
                      "Sprawdź każde cięcie.").pack(fill="x")
        table = tk.Frame(body)
        table.pack(fill="both", expand=True)
        names = ("Decyzja", "Położenie", "Od [s]", "Było [s]", "Zostaje [s]", "Ubywa [s]")
        self.table = ttk.Treeview(table, columns=names, show="headings", selectmode="browse")
        for key in names:
            self.table.heading(key, text=key, anchor="w")
            self.table.column(key, width=116)
        self.table.tag_configure("skip", foreground="#687779", background="#f1f3f1")
        scroll = ttk.Scrollbar(table, command=self.table.yview)
        scroll.pack(side="right", fill="y")
        self.table.configure(yscrollcommand=scroll.set)
        self.table.pack(fill="both", expand=True)
        self.table.bind("<Double-1>", lambda e: self.safe(self.toggle) if self.table.identify_row(e.y) else None)
        self.table.bind("<space>", lambda e: self.safe(self.toggle))
        self.info = tk.Label(body, bg="#f5f4ed", fg="#163b40", anchor="w", pady=12,
                             wraplength=785, justify="left")
        self.info.pack(fill="x")
        bottom = tk.Frame(body, bg="#f5f4ed")
        bottom.pack(fill="x")
        button(bottom, "Skróć / pomiń", self.toggle)
        if sys.platform == "win32":
            button(bottom, "Posłuchaj przed", lambda: self.listen(False))
            button(bottom, "Posłuchaj po", lambda: self.listen(True))
        button(bottom, "Zapisz nowy WAV…", self.save, "right", True)
        button(bottom, "Etykiety TXT…", self.markers, "right")
        root.protocol("WM_DELETE_WINDOW", self.close)
        self.scan()

    def close(self):
        if not self.busy:
            self.root.destroy()
        else:
            self.info.config(text="Poczekaj na zakończenie operacji.")

    def safe(self, fn):
        if not self.busy:
            try:
                fn()
            except Exception as exc:
                messagebox.showerror("Pauza", str(exc) or "Sprawdź plik WAV.", parent=self.root)

    def launch(self, work, done, label):
        self.busy = True
        self.info.config(text=label)
        def run():
            try:
                self.jobs.put((done, work()))
            except Exception as exc:
                self.jobs.put((None, exc))
        threading.Thread(target=run, daemon=True).start()
        self.root.after(50, self.poll)

    def poll(self):
        try:
            done, result = self.jobs.get_nowait()
        except Empty:
            self.root.after(50, self.poll)
            return
        self.busy = False
        if done:
            self.safe(lambda: done(result))
        else:
            self.info.config(text="Operacja przerwana.")
            messagebox.showerror("Pauza", str(result) or "Sprawdź plik WAV.", parent=self.root)

    def open(self):
        path = filedialog.askopenfilename(filetypes=[("Audio WAV", "*.wav")])
        if path:
            self.load(Path(path))

    def load(self, path):
        self.path, self.plan = path, None
        self.table.delete(*self.table.get_children())
        self.name.config(text=path.name[:44] if path else "Sygnał próbny  ·  10 s stereo")
        self.scan()

    def options(self):
        try:
            values = [int(f.get()) for f in self.fields]
        except ValueError:
            raise ValueError("Wpisz liczby całkowite.") from None
        return Options(*values, ("middle", "start", "end", "edges", "all")[self.scope.current()])

    def source(self):
        return self.path or BytesIO(self.demo)

    def scan(self):
        self.used = self.options()
        self.plan = None
        self.table.delete(*self.table.get_children())
        self.launch(lambda: analyze(self.source(), self.used, Engine()), self.show, "Analizuję nagranie…")

    def show(self, plan):
        self.plan = plan
        self.skip.clear()
        for i, *row in describe(plan):
            self.table.insert("", "end", iid=str(i), values=("Skróć", *row))
        if plan.cuts:
            self.table.selection_set("1")
        self.refresh()

    def refresh(self):
        cuts = self.plan.chosen(self.skip)
        shorter = sum(c.removed for c in cuts)/self.plan.rate
        tip = threshold_tip(self.plan, self.used)
        self.info.config(text=f"Cięcia {len(cuts)} z {len(self.plan.cuts)}    ·    "
                         f"Po montażu {self.plan.frames/self.plan.rate-shorter:.3f} s    ·    "
                         f"Krócej o {shorter:.3f} s    ·    Plan przy {self.used.db} dBFS"
                         + ("\n"+tip if tip else ""))

    def check(self):
        if not self.plan or self.options() != self.used:
            raise ValueError("Najpierw wybierz Przelicz. Nowa analiza zeruje wybory.")

    def current(self):
        self.check()
        if not self.table.selection():
            raise ValueError("Zaznacz przerwę.")
        return int(self.table.selection()[0])

    def toggle(self):
        i = self.current()
        self.skip.symmetric_difference_update([i])
        self.table.set(str(i), "Decyzja", "Pomiń" if i in self.skip else "Skróć")
        self.table.item(str(i), tags=("skip",) if i in self.skip else ())
        self.refresh()

    def listen(self, edited):
        import winsound
        index = self.current() - 1
        cut = self.plan.cuts[index]
        def play():
            sample = excerpt(self.source(), self.plan, cut, edited)
            winsound.PlaySound(sample, winsound.SND_MEMORY | winsound.SND_NODEFAULT)
        self.launch(play, lambda _: self.refresh(), "Odtwarzam fragment…")

    def save(self):
        self.check()
        path = filedialog.asksaveasfilename(defaultextension=".wav", filetypes=[("WAV", "*.wav")])
        if path:
            self.launch(lambda: export(self.source(), path, self.plan, self.skip),
                        lambda _: self.info.config(text="Zapisano " + Path(path).name), "Zapisuję kopię…")

    def markers(self):
        self.check()
        path = filedialog.asksaveasfilename(defaultextension=".txt", filetypes=[("Etykiety", "*.txt")])
        if path:
            labels(path, self.plan, self.skip)
            self.info.config(text="Zapisano etykiety względem oryginału w " + Path(path).name)


if __name__ == "__main__":
    app = tk.Tk()
    Desk(app)
    app.mainloop()
