"""Okno porównywania zdjęć. Działa tylko w trybie odczytu plików graficznych."""
from pathlib import Path
from queue import Empty, Queue
import threading
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import numpy as np

if __package__:
    from .art import demo, resize
    from .dublety import DECISIONS, GRADES, scan, search
else:
    from art import demo, resize
    from dublety import DECISIONS, GRADES, scan, search


INK = "#18283a"
DARK = "#324456"
MUTED = "#536374"
GREEN = "#006c60"
MINT = "#d8f6e8"
GOLD = "#ffca76"
PAPER = "#edf1f4"
WHITE = "#ffffff"
BROWN = "#85411b"
FONT = "Segoe UI"


def label(frame, text, size=14, bold=False, bg=WHITE, fg=INK):
    return tk.Label(frame, text=text, anchor="w", bd=0, font=(FONT, -size, "bold" if bold else "normal"),
                    fg=fg, bg=bg)


def button(frame, text, callback, bg=PAPER, fg=INK, padding=11):
    return tk.Button(frame, text=text, command=callback, bd=0, cursor="hand2", relief="flat",
                     bg=bg, fg=fg, activebackground=MINT, activeforeground=GREEN,
                     highlightthickness=0, padx=padding, pady=8, font=(FONT, -14, "bold"))


def shorten(name, length):
    return name if len(name) <= length else name[:length//2-1]+"…"+name[-length//2:]


def details(photo):
    resolution = f"{photo.width} × {photo.height} px" if photo.width else "Rozmiar nieznany"
    size = f"{photo.size/1024:.1f} KiB" if photo.size < 1048576 else f"{photo.size/1048576:.2f} MiB"
    return f"{resolution}     ·     {size}"


def crop(image, center):
    if center is None:
        return image
    h, w = image.shape[:2]
    dx, dy = max(1, w//3), max(1, h//3)
    x = max(0, min(w-dx, round(center[0]*w)-dx//2))
    y = max(0, min(h-dy, round(center[1]*h)-dy//2))
    return image[y:y+dy, x:x+dx]


def difference(first, second):
    height, width = first.shape[:2]
    other = resize(second, width, height)
    return np.minimum(255, 4*np.abs(first.astype(np.int16)-other)).astype(np.uint8)


class Panel:
    def __init__(self, parent, index, callback):
        frame = tk.Frame(parent, bg=WHITE)
        frame.grid(row=0, column=index, sticky="nsew", padx=((0, 5) if index == 0 else (5, 0)))
        self.name = label(frame, "", 15, True)
        self.name.pack(fill="x", pady=(1, 8))
        self.info = label(frame, "", 14, False, WHITE, MUTED)
        self.info.pack(side="bottom", fill="x", pady=(7, 0))
        self.view = tk.Canvas(frame, width=1, height=1, bg=INK, borderwidth=0,
                              highlightthickness=0, cursor="crosshair")
        self.view.pack(fill="both", expand=True)
        self.view.bind("<Configure>", self.draw)
        self.view.bind("<Button-1>", self.click)
        self.callback = callback
        self.content = self.bounds = self.picture = None

    def show(self, data, name, info):
        self.content = data
        self.name.configure(text=name)
        self.info.configure(text=info)
        self.draw()

    def draw(self, event=None):
        self.view.delete("all")
        self.bounds = None
        width, height = self.view.winfo_width(), self.view.winfo_height()
        if self.content is None or min(width, height) <= 1:
            return
        h, w = self.content.shape[:2]
        ratio = min(width/w, height/h)
        w, h = max(1, int(w*ratio)), max(1, int(h*ratio))
        arr = resize(self.content, w, h)
        raw = f"P6\n{w} {h}\n255\n".encode("ascii") + arr.tobytes()
        self.picture = tk.PhotoImage(data=raw, format="PPM")
        x, y = (width-w)//2, (height-h)//2
        self.bounds = x, y, w, h
        self.view.create_image(x, y, image=self.picture, anchor="nw")

    def click(self, event):
        if self.bounds:
            x, y, w, h = self.bounds
            if x <= event.x < x+w and y <= event.y < y+h:
                self.callback(((event.x-x)/w, (event.y-y)/h))


class Reviewer:
    def __init__(self, root, engine, backend, recursive=False):
        self.root, self.engine, self.backend = root, engine, backend
        self.data = self.current = self.images = None
        self.zoom = None
        self.map_on = self.dirty = self.busy = False
        self.worker = None
        self.cancel = threading.Event()
        self.queue = Queue()
        root.title("Dublety  ·  AIM")
        root.geometry("1250x768")
        root.minsize(1060, 680)
        root.configure(bg=PAPER)

        top = tk.Frame(root, bg=INK, padx=18, pady=15)
        top.pack(fill="x")
        logo = tk.Canvas(top, bg=INK, width=46, height=38, highlightthickness=0)
        logo.pack(side="left")
        logo.create_rectangle(1, 1, 33, 27, fill="#7fe0c6", outline="")
        logo.create_rectangle(11, 9, 45, 37, fill=GOLD, outline=INK, width=2)
        logo.create_line(16, 29, 23, 21, 28, 26, 34, 18, 40, 29, fill=INK, width=2)
        label(top, "Dublety", 24, True, INK, WHITE).pack(side="left", padx=(9, 16))
        label(top, "AIM   /   zdjęcia", 13, True, INK, "#bdd2df").pack(side="left")
        button(top, "Zapisz listę", self.save, GOLD).pack(side="right")
        button(top, "Dwa foldery", lambda: self.open(True), DARK, WHITE).pack(side="right", padx=8)
        button(top, "Jeden folder", self.open, DARK, WHITE).pack(side="right")
        self.recursive = tk.BooleanVar(root, recursive)
        tk.Checkbutton(top, text="Z podfolderami", variable=self.recursive, cursor="hand2", fg=WHITE,
                       bg=INK, activebackground=INK, activeforeground=WHITE, selectcolor=DARK,
                       font=(FONT, -13)).pack(side="right", padx=8)
        button(top, "Przykład", self.example, DARK, WHITE).pack(side="right")

        footer = tk.Frame(root, bg=PAPER)
        footer.pack(side="bottom", fill="x", padx=17, pady=(0, 12))
        self.stop = button(footer, "Przerwij", self.cancel.set, GOLD)
        label(footer, backend, 13, True, PAPER, MUTED).pack(side="right")
        self.status = label(footer, "", 14, False, PAPER, MUTED)
        self.status.pack(fill="x")
        body = tk.Frame(root, bg=PAPER)
        body.pack(fill="both", expand=True, padx=14, pady=14)
        side = tk.Frame(body, bg=WHITE, width=283, padx=13, pady=14)
        side.pack(side="left", fill="y")
        side.pack_propagate(False)
        header = tk.Frame(side, bg=WHITE)
        header.pack(fill="x")
        self.heading = label(header, "Pary zdjęć", 19, True)
        self.heading.pack(side="left")
        self.progress = label(header, "", 14, True, WHITE, GREEN)
        self.progress.pack(side="right")
        self.total = label(side, "Wybierz folder ze zdjęciami.", 13, False, WHITE, MUTED)
        self.total.pack(fill="x", pady=(7, 9))
        self.close_only = tk.BooleanVar(root)
        self.pending = tk.BooleanVar(root)
        for text, value in (("Tylko bliskie pary", self.close_only), ("Tylko bez oceny", self.pending)):
            tk.Checkbutton(side, text=text, variable=value, bg=WHITE, activebackground=WHITE,
                           cursor="hand2", command=self.refresh, anchor="w",
                           font=(FONT, -14), fg=INK).pack(fill="x")
        bar = tk.Frame(side, bg=WHITE)
        bar.pack(fill="both", expand=True, pady=(12, 0))
        style = ttk.Style(root)
        style.theme_use("clam")
        style.configure("Pairs.Treeview", background=WHITE, fieldbackground=WHITE, borderwidth=0,
                        font=(FONT, -14), rowheight=51)
        style.map("Pairs.Treeview", background=[("selected", MINT)], foreground=[("selected", GREEN)])
        scroll = ttk.Scrollbar(bar)
        scroll.pack(side="right", fill="y")
        self.table = ttk.Treeview(bar, columns=("number", "files", "mark"), show="tree",
                                  yscrollcommand=scroll.set, style="Pairs.Treeview", selectmode="browse")
        self.table.column("#0", width=0, minwidth=0, stretch=False)
        self.table.column("number", width=38, minwidth=32, stretch=False, anchor="center")
        self.table.column("files", width=169, minwidth=122)
        self.table.column("mark", width=28, minwidth=22, stretch=False, anchor="center")
        self.table.tag_configure("odd", background="#f5f7f9")
        self.table.pack(fill="both", expand=True)
        scroll.configure(command=self.table.yview)
        self.table.bind("<<TreeviewSelect>>", self.select)
        button(side, "Wczytaj oceny z JSON", self.restore).pack(side="bottom", fill="x", pady=(8, 0))
        self.count = label(side, "", 13, False, WHITE, MUTED)
        self.count.pack(fill="x", pady=(9, 0))
        main = tk.Frame(body, bg=WHITE, padx=16, pady=15)
        main.pack(side="left", fill="both", expand=True, padx=(14, 0))
        actions = tk.Frame(main, bg=WHITE)
        actions.pack(fill="x")
        self.title = label(actions, "Porównanie", 21, True)
        self.title.pack(side="left")
        self.map_button = button(actions, "Mapa różnic ×4", self.toggle)
        self.map_button.pack(side="right")
        self.badge = label(actions, "", 14, True, MINT, GREEN)
        self.badge.pack(side="left", padx=13, ipady=5, ipadx=8)
        self.tip = label(main, "", 14, False, WHITE, MUTED)
        self.tip.pack(fill="x", pady=(7, 15))

        controls = tk.Frame(main, bg=WHITE)
        controls.pack(side="bottom", fill="x", pady=(12, 0))
        button(controls, "Następna  →", lambda: self.move(1), INK, WHITE).pack(side="right")
        button(controls, "←", lambda: self.move(-1)).pack(side="right", padx=7)
        self.choices = {}
        for choice, caption in [(1,"1  To samo"), (2,"2  Różne"), (3,"3  Nie wiem"), (0,"Bez oceny")]:
            control = button(controls, caption, lambda v=choice: self.choose(v), padding=9)
            control.pack(side="left", padx=(0, 6))
            self.choices[choice] = control
        self.decision = label(main, "Twoja ocena", 15, True)
        self.decision.pack(side="bottom", fill="x", pady=(15, 0))
        evidence = tk.Frame(main, bg=PAPER, padx=12, pady=9)
        evidence.pack(side="bottom", fill="x", pady=(14, 0))
        self.reason = label(evidence, "", 14, True, PAPER)
        self.reason.pack(fill="x")
        self.sub = label(evidence, "", 13, False, PAPER, MUTED)
        self.sub.pack(fill="x", pady=(5, 0))

        area = tk.Frame(main, bg=WHITE)
        area.pack(fill="both", expand=True)
        area.columnconfigure((0, 1), weight=1, uniform="views")
        area.rowconfigure(0, weight=1)
        self.panels = [Panel(area, i, self.magnify) for i in range(2)]
        for i, panel in enumerate(self.panels):
            panel.name.configure(cursor="hand2")
            panel.name.bind("<Button-1>", lambda e, i=i: self.copy_path(i))
        root.bind("<Control-s>", lambda e: self.save())
        root.bind("<Left>", lambda e: self.move(-1))
        root.bind("<Right>", lambda e: self.move(1))
        root.bind("m", lambda e: self.toggle())
        for i in range(4):
            root.bind(str(i), lambda e, k=i: self.choose(k))
        root.protocol("WM_DELETE_WINDOW", self.close)


    def confirm(self):
        return not self.dirty or messagebox.askyesno("Niezapisane oceny", "Odrzucić niezapisane oceny?")

    def close(self):
        if self.busy:
            self.cancel.set()
            self.status.configure(text="Kończę bieżący odczyt. Po zatrzymaniu zamknij okno.")
        elif self.confirm():
            self.root.destroy()

    def open(self, cross=False):
        if self.busy or not self.confirm():
            return
        a = filedialog.askdirectory(title="Wybierz folder A", mustexist=True)
        if not a:
            return
        b = filedialog.askdirectory(title="Wybierz folder B", mustexist=True) if cross else None
        if cross and not b:
            return
        self.launch(Path(a), Path(b) if b else None)

    def example(self):
        if not self.busy and self.confirm():
            self.launch()

    def launch(self, a=None, b=None):
        self.busy = True
        self.cancel.clear()
        recursive = self.recursive.get()
        self.status.configure(text="Przygotowuję porównanie…")
        self.stop.pack(side="right", padx=(8, 0))

        def worker():
            try:
                def progress(what, i, total):
                    self.queue.put(("status", f"{what}   {i} / {total}"))
                data = (search(self.engine, demo(), progress=progress, cancelled=self.cancel.is_set)
                        if a is None else scan(self.engine, a, b, recursive, progress, self.cancel.is_set))
                self.queue.put(("done", data))
            except Exception as error:
                self.queue.put(("error", str(error)))

        self.worker = threading.Thread(target=worker, daemon=False)
        self.worker.start()
        self.root.after(70, self.poll)

    def poll(self):
        while True:
            try:
                tag, detail = self.queue.get_nowait()
            except Empty:
                self.root.after(70, self.poll)
                return
            if tag == "status":
                self.status.configure(text=detail)
                continue
            self.busy = False
            self.worker.join()
            self.stop.pack_forget()
            if self.cancel.is_set():
                self.status.configure(text="Przerwano. Poprzedni wynik pozostaje dostępny.")
            elif tag == "error":
                self.status.configure(text=detail[:108])
                messagebox.showerror("Nie można porównać zdjęć", detail)
            else:
                self.set_data(detail)
            return

    def set_data(self, data):
        self.data = data
        self.current = self.images = None
        self.close_only.set(False)
        self.pending.set(False)
        self.dirty = False
        self.total.configure(text=f"{len(data.photos)} zdjęć    ·    {data.pairs} porównań")
        is_demo = not data.photos[0].path
        self.heading.configure(text="Przykład" if is_demo else ("Pary A × B" if data.cross else "Pary zdjęć"))
        warnings = []
        if is_demo:
            warnings.append("Ilustracje próbne. Zobacz, czego brakuje na drugim zdjęciu.")
        if data.skipped:
            warnings.append(f"Pominięte pliki {len(data.skipped)}.")
        if data.detected > len(data.matches):
            warnings.append(f"Pokazano {len(data.matches)} z {data.detected} wskazań.")
        warnings.append("Program nie usuwa zdjęć.")
        self.status.configure(text=" ".join(warnings))
        self.refresh(1 if is_demo and len(data.matches) > 1 else None)

    def refresh(self, focus=None):
        if not self.data:
            return
        matches = self.data.matches
        self.progress.configure(text=f"Oceniono {sum(bool(m.choice) for m in matches)}/{len(matches)}")
        self.table.delete(*self.table.get_children())
        indices = []
        for i, match in enumerate(matches):
            if (self.pending.get() and match.choice) or (self.close_only.get() and not match.close):
                continue
            names = "\n".join(shorten(self.data.photos[k].name, 20) for k in (match.a,match.b))
            self.table.insert("", "end", iid=str(i), values=(i+1, names, ("·","=","≠","?")[match.choice]),
                              tags=("odd" if len(indices)%2 else "even",))
            indices.append(i)
        self.count.configure(text=f"Widoczne {len(indices)}    ·    Wskazania {self.data.detected}")
        if indices:
            idx = focus if focus in indices else indices[0]
            self.table.selection_set(str(idx))
            self.table.see(str(idx))
        self.select()

    def select(self, event=None):
        chosen = self.table.selection()
        if not chosen:
            self.current = self.images = None
            self.title.configure(text="Brak par do pokazania")
            self.badge.configure(text="", bg=WHITE)
            for panel in self.panels:
                panel.show(None, "", "")
            self.tip.configure(text="Wyłącz filtr, wybierz nowy folder lub sprawdź przykład.")
            self.reason.configure(text="Brak wskazań nie gwarantuje braku powtórzeń.")
            self.sub.configure(text="Silne kadrowanie lub obrót mogą ukryć podobieństwo.")
            self.decision.configure(text="Wybierz parę")
            for control in self.choices.values():
                control.configure(state="disabled")
            return
        index = int(chosen[0])
        item = self.data.matches[index]
        self.decision.configure(text="Twoja ocena   ·   "+DECISIONS[item.choice])
        for k, control in self.choices.items():
            state = k == item.choice
            control.configure(state="normal", bg=GREEN if state else PAPER, fg=WHITE if state else INK)
        if index == self.current:
            return
        self.current = index
        self.map_on = False
        self.zoom = None
        self.title.configure(text=f"Para {index+1} z {len(self.data.matches)}")
        self.badge.configure(text=item.note, fg=GREEN if item.close else BROWN, bg=MINT if item.close else GOLD)
        self.reason.configure(text=f"AIM    {GRADES[item.grade]}       ·       Średnia różnica {item.average:.2f}"
                                  f"       ·       Największa {item.peak}")
        self.sub.configure(text="Wartości dla siatki 32 × 32 po wyrównaniu kolorów. Podobieństwo nie dowodzi identyczności.")
        try:
            self.images = tuple(self.data.photos[k].load() for k in (item.a,item.b))
            self.show()
        except (ValueError, OSError) as error:
            self.images = None
            for panel in self.panels:
                panel.show(None, "", "")
            self.tip.configure(text=f"Nie można wyświetlić zdjęcia. {str(error)[:72]}")

    def show(self):
        if self.images is None:
            return
        item = self.data.matches[self.current]
        left, right = [crop(img, self.zoom) for img in self.images]
        self.map_button.configure(text="Pokaż zdjęcie" if self.map_on else "Mapa różnic ×4",
                                  bg=GREEN if self.map_on else PAPER, fg=WHITE if self.map_on else INK)
        if self.map_on:
            right = difference(left, right)
            tip = "Mapa pokazuje różnice pikseli po skalowaniu. Jasne miejsca mogą wynikać także z kompresji."
        elif self.zoom:
            tip = "Powiększenie 3× w obu kadrach. Kliknij ponownie, by wrócić do całości."
        else:
            tip = "Kliknij zdjęcie, by powiększyć oba kadry. Kliknij nazwę, by skopiować ścieżkę."
        self.tip.configure(text=tip)
        for i, (k, image) in enumerate(((item.a, left), (item.b, right))):
            photo = self.data.photos[k]
            title = ("Mapa różnic ×4" if self.map_on and i else
                     (photo.side if self.data.cross else str(i+1))+"    "+shorten(photo.name, 38))
            self.panels[i].show(image, title, details(photo))

    def magnify(self, center):
        self.zoom = None if self.zoom else center
        self.show()

    def toggle(self):
        if self.images is not None:
            self.map_on = not self.map_on
            self.show()

    def move(self, step):
        keys = self.table.get_children()
        chosen = self.table.selection()
        if chosen and keys:
            pos = (keys.index(chosen[0])+step)%len(keys)
            self.table.selection_set(keys[pos])
            self.table.see(keys[pos])
            self.select()

    def choose(self, value):
        if self.busy or self.current is None:
            return
        self.data.matches[self.current].choose(value)
        self.dirty = True
        self.refresh(self.current)
        self.status.configure(text="Ocena dotyczy tylko tej pary. Zapisz listę, aby zachować decyzje. Zdjęcia pozostają bez zmian.")

    def copy_path(self, side):
        if self.current is None:
            return
        m = self.data.matches[self.current]
        photo = self.data.photos[(m.a, m.b)[side]]
        if photo.path is None:
            self.status.configure(text="Ilustracja próbna w pamięci, bez ścieżki na dysku.")
        else:
            self.root.clipboard_clear()
            self.root.clipboard_append(str(photo.path))
            self.status.configure(text="Skopiowano pełną ścieżkę do schowka systemowego.")

    def restore(self):
        if self.busy or not self.data or not self.confirm():
            return
        path = filedialog.askopenfilename(title="Wybierz zapis tej samej listy", filetypes=[("Raport JSON", "*.json")])
        if path:
            try:
                self.data.restore(path)
                self.dirty = False
                self.refresh(self.current)
                self.status.configure(text="Wczytano oceny. Sprawdź obrazy przed podjęciem decyzji.")
            except (OSError, ValueError) as error:
                messagebox.showerror("Nie można wczytać ocen", str(error))

    def save(self):
        if self.busy or not self.data:
            return
        name = filedialog.asksaveasfilename(title="Zapisz listę z nazwami plików", defaultextension=".html",
            filetypes=[("Lista HTML", "*.html"), ("Raport JSON", "*.json")], initialfile="dublety.html")
        if not name:
            return
        try:
            self.data.save(name)
            self.dirty = False
            self.status.configure(text="Zapisano listę wraz z nazwami plików i ocenami. Filtry widoku nie ograniczają raportu.")
        except FileExistsError:
            messagebox.showerror("Nie zapisano", "Wybierz nową nazwę pliku. Istniejące pliki są chronione.")
        except (OSError, ValueError) as error:
            messagebox.showerror("Nie zapisano", str(error))


def start(engine, backend, left, right, recursive):
    root = tk.Tk()
    ui = Reviewer(root, engine, backend, recursive)
    ui.launch(left, right)
    try:
        root.mainloop()
    finally:
        if ui.worker:
            ui.cancel.set()
            ui.worker.join()
