"""Czat z planem podróży. Lokalny prototyp AIM 9.0 na potrzeby planu rozwoju."""
import argparse
from pathlib import Path
import sys
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

PAPER = "#edf2f2"
WHITE = "#ffffff"
NAVY = "#143543"
INK = "#143440"
MUTED = "#49626c"
TEAL = "#066a62"
MINT = "#dbf4ea"
AMBER = "#ffd083"
LINE = "#d4e0df"
SOFT = "#f2f6f7"
OPTIONS = {"Wyjazd": "wyjazd", "Powrót": "powrot", "Nocleg": "nocleg", "Miejsce": "miejsce"}
QUESTIONS = ("Kiedy wyjazd do Gdańska?", "A skąd?", "Kiedy zawijamy?",
             "Kiedy zawijamy z Torunia?", "A powrót z Torunia?", "A kima?")


def font(size, bold=False):
    return "Segoe UI", -size, "bold" if bold else "normal"


def label(parent, text, size=14, bold=False, color=INK, **options):
    return tk.Label(parent, text=text, anchor="w", justify="left", bd=0, font=font(size, bold),
                    bg=parent["bg"], fg=color, **options)


def button(parent, text, handler, bg=SOFT, fg=INK, *, left=False):
    result = tk.Button(parent, text=text, command=handler, bg=bg, fg=fg, anchor="w" if left else "center",
                       font=font(14, not left), relief="flat", overrelief="flat", bd=0, cursor="hand2",
                       activebackground=MINT, activeforeground=TEAL, padx=10, pady=2 if left else 5,
                       highlightthickness=1, highlightbackground=bg, highlightcolor=TEAL)
    result.bind("<Return>", lambda event: result.invoke())
    return result


class ChatWindow:
    """The chat engine owns all semantic state, including pending and accepted weights."""

    def __init__(self, root, factory, source, demo=None):
        self.root, self.factory = root, factory
        self.source = Path(source)
        self.demo = Path(demo) if demo else self.source
        self.chat = factory(source=self.source)
        root.title("Czat z planem podróży  ·  Prototyp AIM 9.0")
        width = min(1020, max(850, root.winfo_screenwidth() - 70))
        height = min(716, max(624, root.winfo_screenheight() - 110))
        root.geometry(f"{width}x{height}")
        root.minsize(850, 624)
        root.configure(bg=PAPER)

        top = tk.Frame(root, bg=NAVY, padx=20, pady=13)
        top.pack(fill="x")
        logo = tk.Canvas(top, bg=NAVY, width=38, height=34, highlightthickness=0)
        logo.pack(side="left", padx=(0, 10))
        logo.create_line(6, 27, 16, 8, 31, 22, fill=WHITE, width=3)
        for x, y, color in [(6, 27, AMBER), (16, 8, "#84dcbe"), (31, 22, WHITE)]:
            logo.create_oval(x-5, y-5, x+5, y+5, fill=color, outline=NAVY, width=2)
        label(top, "Czat z planem podróży", 23, True, WHITE).pack(side="left")
        label(top, "PROTOTYP  ·  AIM 9.0", 12, True, AMBER).pack(side="left", padx=18)
        button(top, "Otwórz TSV…", self.open_file, AMBER).pack(side="right")
        self.demo_button = button(top, "Wróć do demo", lambda: self.replace(self.demo), "#2c5060", WHITE)

        label(root, "Tylko na tym urządzeniu   ·   Zamknięcie okna lub zmiana planu usuwa rozmowę i nauczone wagi.",
              13, False, MUTED).pack(side="bottom", padx=18, pady=(0, 10), anchor="w")
        body = tk.Frame(root, bg=PAPER)
        body.pack(fill="both", expand=True, padx=16, pady=14)
        body.columnconfigure(0, weight=1)
        body.columnconfigure(1, minsize=288)
        body.rowconfigure(0, weight=1)
        left = tk.Frame(body, bg=WHITE, padx=16, pady=12)
        left.grid(row=0, column=0, sticky="nsew", padx=(0, 14))
        right = tk.Frame(body, bg=PAPER)
        right.grid(row=0, column=1, sticky="nsew")
        self._conversation(left)
        self._controls(right)
        self.reset_view()
        root.bind("<Control-o>", lambda e: self.open_file())
        root.bind("<F1>", lambda e: self.submit("/pomoc"))
        root.protocol("WM_DELETE_WINDOW", self.close)

    def _conversation(self, parent):
        bar = tk.Frame(parent, bg=WHITE)
        bar.pack(fill="x", pady=(0, 10))
        self.source_label = label(bar, "", 15, True, TEAL)
        button(bar, "Nowy temat", lambda: self.submit("/nowa")).pack(side="right")
        button(bar, "Pomoc", lambda: self.submit("/pomoc"), WHITE, TEAL).pack(side="right", padx=6)
        self.source_label.pack(side="left", fill="x", expand=True)
        tk.Frame(parent, bg=LINE, height=1).pack(fill="x")
        area = tk.Frame(parent, bg=WHITE)
        area.pack(fill="both", expand=True)
        self.history = log = tk.Text(area, wrap="word", state="disabled", width=1, height=1, bd=0,
                                     padx=6, pady=10, font=font(16), bg=WHITE, fg=INK, cursor="arrow",
                                     highlightthickness=0, exportselection=False, spacing2=2)
        scroll = ttk.Scrollbar(area, command=log.yview)
        scroll.pack(side="right", fill="y")
        log.configure(yscrollcommand=scroll.set)
        log.pack(side="left", fill="both", expand=True)
        log.tag_configure("heading", font=font(21, True), foreground=INK, spacing1=12, spacing3=8)
        log.tag_configure("hint", font=font(15), foreground=MUTED, spacing3=8)
        log.tag_configure("you", font=font(12, True), foreground=TEAL, spacing1=12, spacing3=3)
        log.tag_configure("question", font=font(16, True), foreground=INK, spacing3=8)
        log.tag_configure("answer", font=font(16), foreground=INK, spacing3=3)
        log.tag_configure("source", font=font(13), foreground=MUTED, spacing1=2, spacing3=6)
        log.tag_configure("topic", font=font(13, True), spacing1=12, spacing3=4, foreground=TEAL)
        label(parent, "Twoje pytanie lub polecenie", 13, True, MUTED).pack(anchor="w", pady=(8, 5))
        line = tk.Frame(parent, bg=WHITE)
        line.pack(fill="x")
        self.send_button = button(line, "Wyślij", self.send_entry, TEAL, WHITE)
        self.send_button.configure(padx=18, pady=9)
        self.send_button.pack(side="right", padx=(10, 0))
        box = tk.Frame(line, bg=WHITE, highlightbackground=LINE, highlightthickness=2)
        box.pack(fill="both", expand=True)
        self.entry = field = tk.Entry(box, font=font(16), bg=WHITE, fg=INK, insertbackground=TEAL, bd=0,
                                      relief="flat", highlightthickness=0, width=1, exportselection=False)
        field.pack(fill="both", expand=True, padx=9, pady=4)
        field.bind("<FocusIn>", lambda e: box.configure(highlightbackground=TEAL))
        field.bind("<FocusOut>", lambda e: box.configure(highlightbackground=LINE))
        field.bind("<Return>", self.send_entry)
        field.bind("<KP_Enter>", self.send_entry)
        label(parent, "Enter wysyła   ·   F1 otwiera pomoc   ·   Ctrl+O zmienia plan", 12,
              color=MUTED).pack(anchor="w", pady=(5, 0))

    def _controls(self, right):
        examples = tk.Frame(right, bg=WHITE, padx=14, pady=10)
        examples.pack(fill="x")
        label(examples, "Pytania do demo", 17, True).pack(anchor="w", pady=(0, 4))
        row = tk.Frame(examples, bg=WHITE)
        self.questions = []
        for i, phrase in enumerate(QUESTIONS):
            small = i >= 4
            item = button(row if small else examples, phrase, lambda text=phrase: self.submit(text), left=True)
            if small:
                item.pack(side="left", fill="x", expand=True, padx=(4 if i == 5 else 0, 0))
            else:
                item.pack(fill="x", pady=1)
            self.questions.append(item)
        row.pack(fill="x", pady=1)

        correction = tk.Frame(right, bg=WHITE, padx=14, pady=10)
        correction.pack(fill="both", expand=True, pady=(12, 0))
        label(correction, "Naucz mnie słowa", 17, True).pack(anchor="w")
        label(correction, "Wybierz znaczenie nowego słowa.\n„Zawijamy” to powrót, „kima” to nocleg.",
              13, color=MUTED, wraplength=255).pack(anchor="w", pady=(4, 8))
        self.choice = ttk.Combobox(correction, state="readonly", values=list(OPTIONS), font=font(15), width=15)
        self.choice.pack(fill="x", ipady=3)
        self.teach = button(correction, "1.  Zgłoś znaczenie", self.propose, MINT, TEAL)
        self.teach.pack(fill="x", pady=(8, 4))
        self.accept = button(correction, "2.  Przyjmij zmianę", lambda: self.submit("/przyjmij"), TEAL, WHITE)
        self.accept.pack(fill="x")
        bar = tk.Frame(correction, bg=WHITE)
        bar.pack(fill="x", pady=(8, 0))
        self.undo = button(bar, "Cofnij", lambda: self.submit("/cofnij"))
        self.undo.pack(side="left", fill="x", expand=True, padx=(0, 3))
        self.status = button(bar, "Stan nauki", lambda: self.submit("/stan"))
        self.status.pack(side="left", fill="x", expand=True, padx=(3, 0))

    def reset_view(self):
        self.learning = self.spoken = False
        self.choice.set("Powrót")
        self.entry.delete(0, "end")
        self.source_label.configure(text="Plan  ·  " + self.source.name)
        if self.source.resolve() == self.demo.resolve():
            self.demo_button.pack_forget()
        else:
            self.demo_button.pack(side="right", padx=8)
        self.history.configure(state="normal")
        self.history.delete("1.0", "end")
        self.history.insert("end", "Zacznij od miasta\n", "heading")
        self.history.insert("end", "Zapytaj o wyjazd, powrót, nocleg lub miejsce. "
                            "Możesz dopytać o to samo miasto w kolejnej wiadomości.\n", "hint")
        if self.source == self.demo:
            self.history.insert("end", "Kiedy wyjazd do Gdańska?\nA skąd?\n", "question")
            self.history.insert("end", "Klikaj pytania po prawej. Po „Kiedy zawijamy?” "
                                "zgłoś znaczenie, przeczytaj odpowiedź i dopiero wtedy przyjmij zmianę. "
                                "Sprawdź nowe słowo na Toruniu.\n", "hint")
        self.history.insert("end", "Nowy temat usuwa kontekst i oczekujące przykłady. "
                            "Zatwierdzone wagi zostają do końca pracy z tym planem.\n", "hint")
        self.history.configure(state="disabled")
        self.entry.focus_set()

    def send_entry(self, event=None):
        if self.submit(self.entry.get()):
            self.entry.delete(0, "end")
        return "break"

    def propose(self):
        self.submit("/ucz " + OPTIONS[self.choice.get()])

    def submit(self, text):
        text = text.strip()
        if not text:
            self.entry.focus_set()
            return False
        try:
            answer = self.chat.send(text)
        except Exception as error:
            messagebox.showerror("Nie udało się odpowiedzieć", str(error), parent=self.root)
            return False
        if text.split()[0].casefold() in {"/ucz", "/przyjmij"}:
            self.learning = True
        log = self.history
        log.configure(state="normal")
        if not self.spoken:
            log.delete("1.0", "end")
            self.spoken = True
        if text == "/nowa":
            log.insert("end", "──────   Nowy temat   ──────\n", "topic")
        log.insert("end", "TY\n", "you")
        log.insert("end", text + "\n", "question")
        log.insert("end", "AIM\n", "you")
        for line in answer.splitlines():
            kind = "source" if line.lstrip().startswith("Źródło:") else "answer"
            log.insert("end", line + "\n", kind)
        log.configure(state="disabled")
        log.see("end")
        self.entry.focus_set()
        return True

    def open_file(self):
        file = filedialog.askopenfilename(parent=self.root, title="Otwórz plan podróży",
                                          filetypes=[("Plan podróży TSV", "*.tsv")])
        if file:
            self.replace(Path(file))

    def replace(self, path):
        if not messagebox.askokcancel("Zmiana planu",
                "Wczytać nowy plan? Znikną bieżąca rozmowa, szkic pytania i nauczone wagi.",
                default="cancel", parent=self.root):
            return
        try:
            candidate = self.factory(source=path)
        except Exception as error:
            messagebox.showerror("Nie udało się wczytać planu", str(error), parent=self.root)
            return
        self.source, self.chat = path, candidate
        self.reset_view()

    def close(self):
        if self.learning and not messagebox.askokcancel("Zakończyć rozmowę?",
                "Zamknięcie usunie rozmowę oraz wszystkie zmiany wag z tej sesji.",
                default="cancel", parent=self.root):
            return
        self.root.destroy()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", nargs="?", type=Path, help="Lokalny plik TSV z planem podróży")
    args = parser.parse_args()
    from examples.roadmap10.czat import Chat, HERE

    demo = HERE / "wyjazdy.tsv"
    root = tk.Tk()
    root.withdraw()
    try:
        ChatWindow(root, Chat, args.plan or demo, demo)
    except Exception as error:
        messagebox.showerror("Nie udało się uruchomić czatu", str(error), parent=root)
        root.destroy()
        return 1
    root.deiconify()
    root.mainloop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
