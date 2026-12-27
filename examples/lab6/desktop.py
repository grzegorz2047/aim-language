"""Okno przeglądu notatki. Żadna akcja z tekstu nie jest wykonywana automatycznie."""
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

if __package__:
    from .organizer import HERE, LABELS, filtered, markdown, read_note, warning
else:
    from organizer import HERE, LABELS, filtered, markdown, read_note, warning


INK = "#17273e"
MUTED = "#53657b"
PAPER = "#eef1f5"
WHITE = "#ffffff"
BLUE = "#254ec5"
PALE = "#e7eeff"
GREEN = "#15705c"
GOLD = "#ffe09a"
DARK = "#30445e"
COLORS = (MUTED, BLUE, GREEN, "#823893")
FONT = "Segoe UI"


def label(parent, text, size=14, bold=False, fg=INK, bg=WHITE):
    return tk.Label(parent, text=text, anchor="w", justify="left", bd=0, fg=fg, bg=bg,
                    font=(FONT, -size, "bold" if bold else "normal"))


def action(parent, text, callback, color=PAPER, ink=INK, padding=10):
    return tk.Button(parent, text=text, command=callback, bd=0, cursor="hand2", relief="flat",
                     bg=color, fg=ink, activebackground=PALE, activeforeground=INK,
                     highlightthickness=0, padx=padding, pady=7, font=(FONT, -14, "bold"))


class Review:
    def __init__(self, root, engine, text, sentences=True):
        self.engine = engine
        self.entries = []
        self.source = None
        self.saved = None
        self.kind = None
        self.root = root
        root.title("Po spotkaniu  ·  AIM")
        root.geometry("1160x760")
        root.minsize(1000, 690)
        root.configure(bg=PAPER)

        top = tk.Frame(root, bg=INK, padx=20, pady=15)
        top.pack(fill="x")
        logo = tk.Canvas(top, bg=INK, width=36, height=36, highlightthickness=0)
        logo.pack(side="left")
        logo.create_rectangle(1, 2, 33, 32, fill="#94e4cf", outline="")
        logo.create_line(8, 17, 15, 23, 27, 10, fill=INK, width=3)
        label(top, "Po spotkaniu", 24, True, WHITE, INK).pack(side="left", padx=(10, 18))
        label(top, "AIM   /   praca lokalna", 13, True, "#adc3dc", INK).pack(side="left")
        action(top, "Zapisz listę .md", self.save, GOLD).pack(side="right")
        action(top, "Kopiuj listę", self.copy, DARK, WHITE).pack(side="right", padx=10)
        action(top, "Otwórz TXT", self.open, DARK, WHITE).pack(side="right")

        footer = tk.Frame(root, bg=PAPER)
        footer.pack(side="bottom", fill="x", padx=19, pady=(0, 13))
        self.status = label(footer, "", 14, False, MUTED, PAPER)
        self.status.pack(fill="x")
        body = tk.Frame(root, bg=PAPER)
        body.pack(fill="both", expand=True, padx=16, pady=15)
        left = tk.Frame(body, bg=WHITE, padx=15, pady=15, width=365)
        left.pack(side="left", fill="y")
        left.pack_propagate(False)
        header = tk.Frame(left, bg=WHITE)
        header.pack(fill="x")
        label(header, "Notatka", 19, True).pack(side="left")
        action(header, "Przykład", self.demo, PALE, BLUE).pack(side="right")
        action(header, "Wyczyść", self.clear).pack(side="right", padx=6)
        label(left, "Wklej tekst lub zmień poniższe zdania.", 14, False, MUTED).pack(
            fill="x", pady=(8, 12))
        action(left, "Uporządkuj     Ctrl + Enter", self.process, BLUE, WHITE).pack(
            side="bottom", fill="x")
        self.sentences = tk.BooleanVar(root, sentences)
        tk.Checkbutton(left, text="Rozdzielaj zdania w wierszu", variable=self.sentences,
                       anchor="w", font=(FONT, -14), cursor="hand2", bg=WHITE, activebackground=WHITE,
                       command=self.edited).pack(side="bottom", fill="x", pady=9)
        box = tk.Frame(left, bg="#f5f7fb")
        box.pack(fill="both", expand=True)
        scroll = ttk.Scrollbar(box)
        scroll.pack(side="right", fill="y")
        self.editor = tk.Text(box, wrap="word", undo=True, bg="#f5f7fb", fg=INK, bd=0,
                              font=(FONT, -16), padx=11, pady=9, spacing3=7, insertbackground=BLUE,
                              width=1, height=1, yscrollcommand=scroll.set)
        self.editor.pack(fill="both", expand=True)
        self.editor.bind("<<Modified>>", self.edited)
        scroll.configure(command=self.editor.yview)

        right = tk.Frame(body, bg=WHITE, padx=16, pady=15)
        right.pack(side="left", fill="both", expand=True, padx=(14, 0))
        self.summary = label(right, "", 19, True)
        self.summary.pack(fill="x")
        filters = tk.Frame(right, bg=WHITE)
        filters.pack(fill="x", pady=10)
        self.filters = {}
        for kind, title in ((None, "Wszystko"), (1, "Zadania"), (2, "Decyzje"),
                            (3, "Pytania"), (0, "Tło"), ("time", "Czas")):
            button = action(filters, title, lambda k=kind: self.filter(k), padding=6)
            button.pack(side="left", padx=(0, 4))
            self.filters[kind] = (button, title)

        controls = tk.Frame(right, bg=WHITE)
        controls.pack(side="bottom", fill="x")
        self.done = tk.BooleanVar(root, False)
        self.checkbox = tk.Checkbutton(controls, text="Zrobione", command=self.complete,
                                       variable=self.done, font=(FONT, -14, "bold"),
                                       bg=WHITE, fg=GREEN, cursor="hand2", activebackground=WHITE)
        self.checkbox.pack(side="right")
        self.labels = []
        for i, title in enumerate(LABELS):
            button = action(controls, title, lambda k=i: self.change(k), padding=8)
            button.pack(side="left", padx=(0, 5))
            self.labels.append(button)
        self.detail = tk.Text(right, wrap="word", bg="#f5f7fb", fg=INK, bd=0,
                              font=(FONT, -15), padx=9, pady=5, width=1, height=3, state="disabled")
        self.detail.pack(side="bottom", fill="x", pady=(6, 9))
        self.tip = label(right, "", 14, True, MUTED)
        self.tip.pack(side="bottom", fill="x", pady=(11, 0))

        frame = tk.Frame(right, bg=WHITE)
        frame.pack(fill="both", expand=True)
        style = ttk.Style(root)
        style.theme_use("clam")
        style.configure("Notes.Treeview", background=WHITE, fieldbackground=WHITE,
                        borderwidth=0, font=(FONT, -14), rowheight=32)
        style.map("Notes.Treeview", background=[("selected", PALE)], foreground=[("selected", INK)])
        style.configure("Notes.Treeview.Heading", foreground=MUTED, background=PAPER,
                        font=(FONT, -13, "bold"), borderwidth=0, padding=4)
        bar = ttk.Scrollbar(frame)
        bar.pack(side="right", fill="y")
        self.table = ttk.Treeview(frame, columns=("line", "label", "text", "time"),
                                  yscrollcommand=bar.set, style="Notes.Treeview", show="headings",
                                  selectmode="browse", height=5)
        for k, title, width in [("line", "W.", 38), ("label", "Kategoria", 86),
                                ("text", "Treść wypowiedzi", 270), ("time", "Czas", 53)]:
            self.table.heading(k, text=title, anchor="w")
            self.table.column(k, width=width, minwidth=20, stretch=k == "text")
        for i, color in enumerate(COLORS):
            self.table.tag_configure(str(i), foreground=color)
        self.table.tag_configure("review", foreground="#903900", background="#fff2d6")
        self.table.pack(fill="both", expand=True)
        bar.configure(command=self.table.yview)
        self.table.bind("<<TreeviewSelect>>", self.select)
        root.bind("<Control-o>", lambda e: self.open())
        root.bind("<Control-s>", lambda e: self.save())
        self.editor.bind("<Control-Return>", self.process)
        root.protocol("WM_DELETE_WINDOW", self.close)
        self.replace(text)

    def inputs(self):
        return self.editor.get("1.0", "end-1c"), self.sentences.get()

    def edited(self, event=None):
        if event is not None:
            if not self.editor.edit_modified():
                return
            self.editor.edit_modified(False)
        if self.inputs() != self.source:
            self.status.configure(text="Notatka zmieniona. Kliknij Uporządkuj, aby odświeżyć wyniki.")

    def discard(self):
        if self.saved == self.snapshot() and self.inputs() == self.baseline:
            return True
        return messagebox.askyesno("Zmiana notatki", "Odrzucić niezapisane zmiany?")

    def snapshot(self):
        return [(item.label, item.done) for item in self.entries]

    def close(self):
        if self.discard():
            self.root.destroy()

    def open(self):
        name = filedialog.askopenfilename(title="Wybierz tekst UTF-8", filetypes=[("Notatki", "*.txt")])
        if name and self.discard():
            try:
                self.replace(read_note(name))
            except (OSError, ValueError) as error:
                messagebox.showerror("Nie można otworzyć pliku", str(error))

    def clear(self):
        if self.discard():
            self.replace("")
            self.editor.focus_set()

    def demo(self):
        if self.discard():
            self.replace(read_note(HERE / "piknik.txt"))

    def replace(self, text):
        entries = self.engine.process(text, self.sentences.get()) if text.strip() else []
        self.editor.delete("1.0", "end")
        self.editor.insert("1.0", text)
        self.editor.edit_reset()
        self.editor.edit_modified(False)
        self.baseline = self.source = self.inputs()
        self.entries = entries
        self.saved = self.snapshot()
        self.kind = None
        self.refresh()
        self.status.configure(text="Sprawdź każdą kategorię. Czas oznacza wzmiankę, także o przeszłości. Eksport obejmuje wszystkie wiersze.")

    def process(self, event=None):
        source = self.inputs()
        if self.saved != self.snapshot() and source != self.source and not messagebox.askyesno(
                "Ponowne porządkowanie", "Zmiana tekstu zastąpi ręczne oznaczenia. Kontynuować?"):
            return "break"
        try:
            if source != self.source or not self.entries:
                self.entries = self.engine.process(*source)
                self.source = source
                self.saved = self.snapshot()
                self.kind = None
            self.refresh()
            self.status.configure(text="Wybierz wypowiedź, by poprawić kategorię lub oznaczyć zadanie jako wykonane.")
        except ValueError as error:
            self.status.configure(text=str(error))
        return "break"

    def filter(self, kind):
        self.kind = kind
        self.refresh()

    def refresh(self, focus=None):
        tasks = filtered(self.entries, 1)
        remaining = sum(not self.entries[i].done for i in tasks)
        self.summary.configure(text=f"Wypowiedzi {len(self.entries)}     ·     Pozostałe zadania {remaining} z {len(tasks)}")
        for k, (button, title) in self.filters.items():
            button.configure(text=f"{title} {len(filtered(self.entries, k))}",
                             bg=INK if self.kind == k else PAPER, fg=WHITE if self.kind == k else INK)
        self.table.delete(*self.table.get_children())
        indices = filtered(self.entries, self.kind)
        for i in indices:
            entry = self.entries[i]
            name = "Zrobione" if entry.done else LABELS[entry.label]
            values = (entry.line, name, entry.text, "Tak" if entry.timed else "")
            self.table.insert("", "end", iid=str(i), values=values,
                              tags=("review" if warning(entry) else str(entry.label),))
        if indices:
            item = str(focus if focus in indices else indices[0])
            self.table.selection_set(item)
            self.table.see(item)
        self.select()

    def index(self):
        selected = self.table.selection()
        return int(selected[0]) if selected else None

    def select(self, event=None):
        i = self.index()
        entry = self.entries[i] if i is not None else None
        self.done.set(bool(entry and entry.done))
        self.checkbox.configure(state="normal" if entry and entry.label == 1 else "disabled")
        for k, button in enumerate(self.labels):
            active = entry and entry.label == k
            button.configure(state="normal" if entry else "disabled", bg=COLORS[k] if active else PAPER,
                             fg=WHITE if active else INK)
        hint = "Wybierz wypowiedź lub inny filtr."
        if entry:
            hint = f"Wiersz {entry.line}   ·   AIM sugeruje „{LABELS[entry.original]}”   ·   Zmień kategorię poniżej."
            if warning(entry):
                hint = "Sprawdź przeczenie. Ta wypowiedź może nie być zadaniem."
        self.tip.configure(text=hint)
        self.detail.configure(state="normal")
        self.detail.delete("1.0", "end")
        self.detail.insert("1.0", entry.text if entry else "")
        self.detail.configure(state="disabled")

    def change(self, label):
        i = self.index()
        if i is not None:
            self.entries[i].change(label)
            self.refresh(i)

    def complete(self):
        i = self.index()
        if i is not None and self.entries[i].label == 1:
            self.entries[i].done = self.done.get()
            self.refresh(i)

    def ready(self):
        if self.inputs() != self.source or not self.entries:
            self.status.configure(text="Najpierw uporządkuj bieżącą notatkę.")
            return False
        return True

    def copy(self):
        if self.ready():
            self.root.clipboard_clear()
            self.root.clipboard_append(markdown(self.entries))
            self.status.configure(text="Skopiowano pełną listę do schowka systemowego.")

    def save(self):
        if not self.ready():
            return
        name = filedialog.asksaveasfilename(title="Zapisz listę", initialfile="po-spotkaniu.md",
            filetypes=[("Markdown", "*.md")], defaultextension=".md", confirmoverwrite=True)
        if not name:
            return
        try:
            if Path(name).suffix.lower() != ".md":
                raise ValueError("Wybierz osobny plik z rozszerzeniem .md.")
            Path(name).write_text(markdown(self.entries), encoding="utf-8")
            self.saved = self.snapshot()
            self.baseline = self.source
            self.status.configure(text="Zapisano komplet wypowiedzi do pliku Markdown.")
        except (ValueError, OSError) as error:
            messagebox.showerror("Nie można zapisać listy", str(error))


def start(engine, text, sentences):
    root = tk.Tk()
    root.withdraw()
    Review(root, engine, text, sentences)
    root.deiconify()
    root.mainloop()
