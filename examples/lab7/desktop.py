"""Przegląd propozycji bez automatycznego zapisywania tekstu."""
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox, simpledialog

if __package__:
    from .ogonek import Proposal, plain, read_text, render, revise, words
else:
    from ogonek import Proposal, plain, read_text, render, revise, words


INK = "#263043"
GREEN = "#10695c"
PURPLE = "#6037af"
AMBER = "#884217"
LIGHT = "#f4efff"
GOLD = "#ffebad"
WHITE = "#ffffff"
PAPER = "#f1f2f6"
GRAY = "#556278"
FONT = "Segoe UI"


def label(parent, text, size=14, bold=False, bg=WHITE, fg=INK):
    return tk.Label(parent, text=text, anchor="w", bd=0, font=(FONT, -size, "bold" if bold else "normal"),
                    fg=fg, bg=bg)


def button(parent, text, callback, bg=PAPER, fg=INK):
    return tk.Button(parent, text=text, command=callback, bd=0, cursor="hand2", relief="flat",
                     bg=bg, fg=fg, activebackground=LIGHT, activeforeground=PURPLE,
                     highlightthickness=0, padx=10, pady=7, font=(FONT, -14, "bold"))


def area(parent):
    box = tk.Frame(parent, bg=WHITE)
    box.pack(fill="both", expand=True, pady=(13, 0))
    bar = tk.Scrollbar(box, width=12)
    bar.pack(side="right", fill="y")
    text = tk.Text(box, width=1, height=1, wrap="word", undo=True, bd=0, font=(FONT, -17),
                   fg=INK, bg=WHITE, spacing1=1, spacing3=4, padx=1, yscrollcommand=bar.set)
    text.pack(fill="both", expand=True)
    bar.configure(command=text.yview)
    return text


class Window:
    def __init__(self, root, engine, text, path=None):
        self.root, self.engine, self.path = root, engine, path
        root.title("Ogonek  ·  AIM")
        root.geometry("1140x730")
        root.minsize(975, 625)
        root.configure(bg=PAPER)

        top = tk.Frame(root, bg=INK, padx=19, pady=14)
        top.pack(fill="x")
        label(top, " ą ", 25, True, GOLD, INK).pack(side="left")
        label(top, "Ogonek", 24, True, INK, WHITE).pack(side="left", padx=(11, 20))
        label(top, "Polskie znaki   /   AIM offline", 14, False, INK, "#cecee4").pack(side="left")
        button(top, "Zapisz wynik", self.save, GOLD).pack(side="right")
        button(top, "Kopiuj", self.copy, "#424c63", WHITE).pack(side="right", padx=10)
        button(top, "Otwórz TXT", self.open, "#424c63", WHITE).pack(side="right")

        self.message = label(root, "", 14, False, PAPER, GRAY)
        self.message.pack(side="bottom", fill="x", padx=20, pady=12)
        controls = tk.Frame(root, bg=WHITE, padx=15, pady=12)
        controls.pack(side="bottom", fill="x", padx=15)
        self.selected = label(controls, "", 16, True)
        self.selected.pack(side="left")
        for title, action in [("Własny zapis", self.manual), ("Kolejny wariant", self.cycle),
                              ("Przywróć", self.revert), ("Następne", self.next)]:
            button(controls, title, action).pack(side="right", padx=(7, 0))
        body = tk.Frame(root, bg=PAPER)
        body.pack(fill="both", expand=True, padx=15, pady=14)
        body.columnconfigure((0, 1), weight=1, uniform="part")
        body.rowconfigure(0, weight=1)
        left = tk.Frame(body, bg=WHITE, padx=16, pady=14)
        left.grid(row=0, column=0, sticky="nsew", padx=(0, 7))
        right = tk.Frame(body, bg=WHITE, padx=16, pady=14)
        right.grid(row=0, column=1, sticky="nsew", padx=(7, 0))
        a = tk.Frame(left, bg=WHITE)
        a.pack(fill="x")
        label(a, "Twój tekst", 20, True).pack(side="left")
        button(a, "Przywróć znaki", self.process, PURPLE, WHITE).pack(side="right")
        button(a, "Wyczyść", self.clear).pack(side="right", padx=7)
        label(left, "Wpisz lub wklej wiadomość. Użyj Ctrl + Enter.", 14, False, WHITE, GRAY).pack(
            fill="x", pady=(10, 0))
        self.source = area(left)
        self.source.bind("<Control-Return>", self.process)
        self.source.bind("<<Modified>>", self.on_edit)
        b = tk.Frame(right, bg=WHITE)
        b.pack(fill="x")
        label(b, "Podgląd", 20, True).pack(side="left")
        self.uncertain = button(b, "Do wyboru", self.review, GOLD, AMBER)
        self.uncertain.pack(side="right")
        self.changed = label(b, "", 14, True, WHITE, PURPLE)
        self.changed.pack(side="right", padx=10)
        label(right, "Kliknij dowolny wyraz, by sprawdzić lub poprawić zapis.", 14, False, WHITE, GRAY).pack(
            fill="x", pady=(10, 0))
        self.result = area(right)
        self.result.configure(state="disabled", cursor="hand2")
        self.result.tag_configure("change", foreground=PURPLE, background=LIGHT)
        self.result.tag_configure("choice", foreground=AMBER, background=GOLD)
        self.result.tag_configure("focus", foreground=WHITE, background=GREEN)
        self.result.bind("<Button-1>", self.click)
        root.bind("<Control-o>", lambda e: self.open())
        root.bind("<Control-s>", lambda e: self.save())
        root.protocol("WM_DELETE_WINDOW", self.close)
        self.proposals = []
        self.baseline = self.original = ""
        self.saved = ""
        self.current = None
        self.replace(text)

    def inputs(self):
        return self.source.get("1.0", "end-1c")

    def on_edit(self, event=None):
        if self.source.edit_modified():
            self.source.edit_modified(False)
            if self.original != self.inputs():
                self.message.configure(text="Zmieniono tekst. Przywróć znaki ponownie przed skopiowaniem.")

    def dirty(self):
        return self.inputs() != self.baseline or self.saved != render(self.original, self.proposals)

    def discard(self):
        return not self.dirty() or messagebox.askyesno("Zmiana tekstu", "Odrzucić niezapisane zmiany?")

    def close(self):
        if self.discard():
            self.root.destroy()

    def replace(self, text):
        self.source.delete("1.0", "end")
        self.source.insert("1.0", text)
        self.source.edit_reset()
        self.source.edit_modified(False)
        self.baseline = text
        self.proposals = []
        self.saved = self.original = ""
        self.process()

    def process(self, event=None):
        text = self.inputs()
        if self.saved != render(self.original, self.proposals) and not messagebox.askyesno(
                "Ponowne obliczenie", "Zastąpić dotychczasowe wybory nowymi propozycjami?"):
            return "break"
        try:
            self.proposals = self.engine.suggestions(text)
        except ValueError as error:
            self.message.configure(text=str(error))
            return "break"
        self.original = text
        self.saved = render(text, self.proposals)
        self.current = None
        self.result.configure(state="normal")
        self.result.delete("1.0", "end")
        self.result.insert("1.0", self.saved)
        self.result.configure(state="disabled")
        for item in self.proposals:
            self.mark(item)
        self.next()
        self.message.configure(text="Fiolet oznacza zmianę, żółty możliwe warianty. Przejrzyj też pozostałe wyrazy. Model może się mylić.")
        return "break"

    def mark(self, item):
        start, end = self.range(item)
        self.result.tag_remove("choice", start, end)
        self.result.tag_remove("change", start, end)
        if item.value != item.original:
            self.result.tag_add("change", start, end)
        elif item.ambiguous:
            self.result.tag_add("choice", start, end)

    def range(self, item):
        return f"1.0+{item.start}c", f"1.0+{item.start + len(item.original)}c"

    def focus(self, item):
        self.current = item
        self.result.tag_remove("focus", "1.0", "end")
        self.changed.configure(text=f"Zmieniono {sum(p.value != p.original for p in self.proposals)}")
        self.uncertain.configure(text=f"Do wyboru {sum(p.ambiguous for p in self.proposals)}")
        if not item:
            self.selected.configure(text="Kliknij wyraz w podglądzie")
            return
        first, last = self.range(item)
        self.result.tag_add("focus", first, last)
        self.result.see(first)
        self.selected.configure(text=f"{item.original[:18]}   →   {item.value[:18]}")
        self.message.configure(text="Warianty    " + "   /   ".join(item.choices)[:100])

    def click(self, event):
        position = len(self.result.get("1.0", f"@{event.x},{event.y}"))
        for index, word in words(self.original):
            if index <= position < index + len(word):
                item = next((p for p in self.proposals if p.start == index), None)
                if not item:
                    item = Proposal(index, word, word, (word,), False, 0)
                    self.proposals.append(item)
                    self.proposals.sort(key=lambda p: p.start)
                self.focus(item)
                break
        return "break"

    def next(self, ambiguous=False):
        items = [p for p in self.proposals if p.ambiguous] if ambiguous else self.proposals
        if not items:
            self.focus(None)
            return
        start = self.current.start if self.current else -1
        self.focus(next((p for p in items if p.start > start), items[0]))

    def review(self):
        self.next(True)

    def choose(self, value):
        item = self.current
        try:
            revise(item, value)
        except ValueError as error:
            self.message.configure(text=str(error))
            return
        first, last = self.range(item)
        self.result.configure(state="normal")
        self.result.replace(first, last, value)
        self.result.configure(state="disabled")
        self.mark(item)
        self.focus(item)

    def manual(self):
        if self.current:
            value = simpledialog.askstring("Polskie znaki", "Zmień tylko znaki diakrytyczne.",
                                           initialvalue=self.current.value)
            if value is not None:
                self.choose(value)

    def cycle(self):
        if self.current:
            item = self.current
            if len(item.choices) == 1:
                return self.manual()
            self.choose(item.choices[(item.selected+1) % len(item.choices)])

    def revert(self):
        if self.current:
            self.choose(self.current.original)

    def clear(self):
        if self.discard():
            self.replace("")
            self.source.focus_set()

    def open(self):
        name = filedialog.askopenfilename(title="Wybierz tekst UTF-8", filetypes=[("Tekst", "*.txt")])
        if name and self.discard():
            try:
                with Path(name).open("rb") as file:
                    text = read_text(file)
                self.replace(text)
                self.path = Path(name)
            except (OSError, ValueError) as error:
                messagebox.showerror("Nie można otworzyć tekstu", str(error))

    def ready(self):
        if not self.original or self.inputs() != self.original:
            self.message.configure(text="Najpierw wprowadź tekst i przywróć znaki.")
            return False
        return True

    def copy(self):
        if self.ready():
            self.root.clipboard_clear()
            self.root.clipboard_append(render(self.original, self.proposals))
            self.message.configure(text="Skopiowano wynik do schowka systemowego.")

    def save(self):
        if not self.ready():
            return
        name = filedialog.asksaveasfilename(title="Zapisz jako nowy plik", defaultextension=".txt",
            initialfile="poprawiony.txt", filetypes=[("Tekst UTF-8", "*.txt")])
        if not name:
            return
        try:
            path = Path(name)
            if path.suffix.lower() != ".txt" or path.exists():
                raise ValueError("Wybierz nową nazwę pliku z rozszerzeniem .txt.")
            result = render(self.original, self.proposals)
            with path.open("xb") as file:
                file.write(result.encode("utf-8"))
            self.saved = result
            self.baseline = self.original
            self.message.configure(text="Zapisano wynik w nowym pliku.")
        except (OSError, ValueError) as error:
            messagebox.showerror("Nie można zapisać wyniku", str(error))


def start(engine, text, path):
    root = tk.Tk()
    root.withdraw()
    Window(root, engine, text, path)
    root.deiconify()
    root.mainloop()
