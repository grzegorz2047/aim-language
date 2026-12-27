"""Pracownia mozaiki. Przygotuj wzór z fotografii i wydrukuj listę elementów."""
import argparse
from pathlib import Path
try:
    import tkinter as tk
    from tkinter import filedialog, messagebox
except ImportError:
    tk = None  # Eksport bez okna działa również bez zainstalowanego Tk.

import numpy as np

if __package__:
    from .art import toucan
    from .images import load_photo
    from .mosaic import ALL, EDGES, HERE, RGB, SWATCHES, SYMBOLS, Matcher, Project, counts, preview, resize, sheet
else:
    from art import toucan
    from images import load_photo
    from mosaic import ALL, EDGES, HERE, RGB, SWATCHES, SYMBOLS, Matcher, Project, counts, preview, resize, sheet


DEMO = HERE / "toucan.png"
PAPER, WHITE, INK = "#f3f5f2", "#ffffff", "#193137"
MUTED, TEAL, TINT = "#526971", "#006e64", "#dbf2ea"
BORDER, PHOTO = "#dae2df", "#e7ebe7"


def open_source(model, path, edge=56, level=0, root=None):
    if path.suffix.lower() == ".mozaika":
        return Project.load(model, path)
    image = toucan() if path == DEMO else load_photo(path, root)
    return Project(model, image, edge, level)


def label(frame, text, size=14, bold=False, bg=WHITE, fg=INK):
    return tk.Label(frame, text=text, fg=fg, bg=bg, anchor="w", bd=0,
                    font=("Segoe UI", -size, "bold" if bold else "normal"))


def action(frame, text, callback, bg=WHITE, fg=INK):
    return tk.Button(frame, text=text, command=callback, bd=0, cursor="hand2", relief="flat",
                     bg=bg, fg=fg, activebackground=TINT, activeforeground=TEAL,
                     highlightthickness=0, padx=11, pady=7, font=("Segoe UI", -14, "bold"))


def highlight(button, selected):
    button.configure(bg=TEAL if selected else PAPER, fg=WHITE if selected else INK)


def segments(parent, labels, callback):
    bar = tk.Frame(parent, bg=WHITE)
    bar.pack(fill="x", pady=(5, 9))
    buttons = []
    for i, text in enumerate(labels):
        widget = action(bar, text, lambda i=i: callback(i))
        widget.configure(padx=1, pady=4)
        widget.grid(row=0, column=i, padx=1, sticky="ew")
        bar.columnconfigure(i, weight=1, uniform="part")
        buttons.append(widget)
    return buttons


class Studio:
    def __init__(self, root, model, path=DEMO, edge=56, level=0):
        self.root, self.model, self.path = root, model, path
        self.project = open_source(model, path, edge, level, root)
        self.clean = self.project.state()
        self.destination = path if path.suffix.lower() == ".mozaika" else None
        self.selected = None
        self.show_photo = False
        self.bounds = None
        root.title("Pracownia mozaiki  ·  AIM")
        root.geometry("1140x760")
        root.minsize(975, 690)
        root.configure(bg=PAPER)

        top = tk.Frame(root, bg=INK, padx=20, pady=15)
        top.pack(fill="x")
        logo = tk.Canvas(top, bg=INK, highlightthickness=0, width=38, height=38)
        logo.pack(side="left")
        for i, color in enumerate(("#7ad6bc", "#fbce62", "#ff8363", "#9dbaef")):
            x, y = 2 + i%2*18, 2 + i//2*18
            logo.create_rectangle(x, y, x+14, y+14, fill=color, outline="")
        label(top, "Pracownia mozaiki", 23, True, INK, WHITE).pack(side="left", padx=12)
        action(top, "Arkusze do druku", lambda: self.save("html"), "#f8cd67").pack(side="right")
        action(top, "Zapisz PNG", lambda: self.save("png"), "#31505a", WHITE).pack(side="right", padx=10)
        action(top, "Zapisz projekt", self.save_project, "#31505a", WHITE).pack(side="right")
        action(top, "Otwórz", self.open, "#31505a", WHITE).pack(side="right", padx=(0, 10))

        body = tk.Frame(root, bg=PAPER)
        body.pack(fill="both", expand=True, padx=15, pady=14)
        side = tk.Frame(body, bg=WHITE, width=373, padx=15, pady=12)
        side.pack(side="right", fill="y")
        side.pack_propagate(False)
        left = tk.Frame(body, bg=WHITE, padx=13, pady=11)
        left.pack(side="left", fill="both", expand=True, padx=(0, 14))
        tools = tk.Frame(left, bg=WHITE)
        tools.pack(fill="x", pady=(0, 9))
        self.name = label(tools, "", 16, True)
        self.name.pack(side="left")
        self.undo = action(tools, "Cofnij", self.undo_edit, PAPER)
        self.undo.pack(side="right", padx=(10, 0))
        self.photo = action(tools, "Zdjęcie", lambda: self.toggle(True))
        self.photo.pack(side="right")
        self.pattern = action(tools, "Mozaika", lambda: self.toggle(False))
        self.pattern.pack(side="right", padx=2)
        self.preview = tk.Canvas(left, bg=PHOTO, width=1, height=1, highlightthickness=0)
        self.preview.pack(fill="both", expand=True)
        self.summary = label(left, "", 17, True)
        self.summary.pack(fill="x", pady=(12, 4))
        self.status = label(left, "", 14, False, WHITE, MUTED)
        self.status.pack(fill="x")

        label(side, "Dłuższy bok · liczba pól", 15, True).pack(fill="x")
        self.sizes = segments(side, EDGES, lambda i: self.change(edge=EDGES[i]))
        label(side, "Przejścia tonalne", 15, True).pack(fill="x")
        self.levels = segments(side, ("Bez", "Łagodne", "Mocne"), lambda i: self.change(level=i))
        self.heading = label(side, "Paleta", 17, True)
        self.heading.pack(fill="x", pady=(5, 1))
        self.hint = label(side, "", 13, False, WHITE, MUTED)
        self.hint.pack(fill="x", pady=(0, 6))
        chips = tk.Frame(side, bg=WHITE)
        chips.pack(fill="both", expand=True)
        self.chips = []
        for i, (name, code) in enumerate(SWATCHES):
            chip = tk.Frame(chips, bg=PAPER, cursor="hand2", padx=4)
            r, c = divmod(i, 2)
            chip.grid(row=r, column=c, padx=2, pady=1, sticky="nsew")
            chips.columnconfigure(c, weight=1, uniform="color")
            chips.rowconfigure(r, weight=1, uniform="row")
            ink = WHITE if RGB[i] @ [.3, .6, .1] < 134 else "#111111"
            tag = label(chip, SYMBOLS[i], 13, True, "#" + code, ink)
            tag.configure(width=3, anchor="center", pady=1)
            tag.pack(side="left")
            title = label(chip, name, 13, False, PAPER)
            title.pack(side="left", padx=5)
            amount = label(chip, "", 13, True, PAPER)
            amount.pack(side="right", padx=2)
            self.chips.append((chip, tag, title, amount))
            for widget in self.chips[-1]:
                widget.bind("<Button-1>", lambda e, k=i: self.choose(k))
        options = tk.Frame(side, bg=WHITE)
        options.pack(fill="x", pady=(8, 0))
        action(options, "Ogranicz do 8", self.reduce, TINT, TEAL).pack(side="left", expand=True, fill="x")
        action(options, "Włącz wszystkie", lambda: self.change(allowed=ALL), PAPER).pack(
            side="left", expand=True, fill="x", padx=(5, 0))

        for event, handler in (("<Configure>", self.draw), ("<Motion>", self.hover),
                               ("<Button-1>", self.select), ("<Button-3>", self.clear)):
            self.preview.bind(event, handler)
        self.preview.bind("<Leave>", lambda e: self.tip())
        root.bind("<Control-o>", lambda e: self.open())
        root.bind("<Control-s>", lambda e: self.save("png"))
        root.bind("<Control-Shift-S>", lambda e: self.save_project())
        root.bind("<Control-p>", lambda e: self.save("html"))
        root.bind("<Control-z>", lambda e: self.undo_edit())
        root.bind("<Escape>", lambda e: self.toggle(False))
        root.protocol("WM_DELETE_WINDOW", self.close)
        self.refresh()

    def refresh(self):
        p = self.project
        self.photo.configure(text="Pola RGB" if self.path.suffix.lower() == ".mozaika" else "Zdjęcie")
        self.root.title(("• " if p.state() != self.clean else "") + "Pracownia mozaiki  ·  AIM")
        self.name.configure(text="Tukan  ·  przykład" if self.path == DEMO else self.path.stem[:22])
        self.undo.configure(state="normal" if p.history else "disabled")
        highlight(self.photo, self.show_photo)
        highlight(self.pattern, not self.show_photo)
        for value, button in zip(EDGES, self.sizes):
            highlight(button, p.edge == value)
        for value, button in enumerate(self.levels):
            highlight(button, p.level == value)
        h, w = p.ids.shape
        usage = counts(p.ids)
        self.summary.configure(text=f"{w} × {h} pól     ·     {w*h} szt.     ·     "
                                    f"Kolory {np.count_nonzero(usage)}     ·     Korekty {len(p.edits)}")
        self.heading.configure(text="Wybierz zamiennik" if self.selected else "Dostępne kolory")
        self.hint.configure(text="Kliknij kolor lub naciśnij Esc, aby anulować." if self.selected else
                            "Kliknij kolor, by go wyłączyć lub przywrócić.")
        for i, (chip, tag, title, amount) in enumerate(self.chips):
            enabled = bool(p.allowed[i])
            chip.configure(bg=PAPER if enabled else WHITE)
            tag.configure(bg="#"+SWATCHES[i][1] if enabled else BORDER,
                          text=SYMBOLS[i] if enabled else "×")
            title.configure(fg=INK if enabled else MUTED, bg=chip["bg"])
            amount.configure(text=str(usage[i]) if enabled else "—", bg=chip["bg"])
        self.draw()
        self.tip()

    def draw(self, event=None):
        p, view = self.project, self.preview
        width, height = view.winfo_width()-26, view.winfo_height()-26
        if min(width, height) <= 0:
            return
        view.delete("all")
        if self.show_photo:
            ih, iw = p.image.shape[:2]
            edge = max(1, int(max(ih, iw)*min(width/iw, height/ih)))
            image = resize(p.image, edge)
            self.bounds = None
        else:
            h, w = p.ids.shape
            scale = max(1, min(width//w, height//h))
            image = RGB[p.ids.repeat(scale, axis=0).repeat(scale, axis=1)]
            if scale >= 6:
                image[scale-1::scale, :] = (image[scale-1::scale, :].astype(np.uint16)*3 + 255)//4
                image[:, scale-1::scale] = (image[:, scale-1::scale].astype(np.uint16)*3 + 255)//4
            self.bounds = ((width-w*scale)//2 + 13, (height-h*scale)//2 + 13, scale)
        a, b = image.shape[:2]
        data = f"P6\n{b} {a}\n255\n".encode("ascii") + image.tobytes()
        self.picture = tk.PhotoImage(data=data, format="PPM")
        x, y = (width-b)//2 + 13, (height-a)//2 + 13
        view.create_image(x, y, image=self.picture, anchor="nw")
        if self.selected and self.bounds:
            row, col = self.selected
            x, y = x + col*scale, y + row*scale
            view.create_rectangle(x-2, y-2, x+scale+2, y+scale+2, outline="#111111", width=4)
            view.create_rectangle(x-2, y-2, x+scale+2, y+scale+2, outline=WHITE, width=2)

    def tip(self):
        text = "Kliknij pole, aby zmienić jego kolor. Prawy przycisk przywraca wybór AIM."
        if self.selected:
            r, c = self.selected
            text = f"Kolumna {c+1}, wiersz {r+1}. Wybierz kolor z palety po prawej."
        elif self.show_photo:
            text = ("Uśrednione kolory pól z projektu. Plik nie zawiera zdjęcia źródłowego."
                    if self.path.suffix.lower() == ".mozaika" else
                    "Oryginalny obraz. Wróć do mozaiki, aby poprawiać pojedyncze pola.")
        self.status.configure(text=text)

    def location(self, e):
        if self.bounds:
            x, y, scale = self.bounds
            r, c = (e.y-y)//scale, (e.x-x)//scale
            h, w = self.project.ids.shape
            if 0 <= r < h and 0 <= c < w:
                return r, c
        return None

    def hover(self, e):
        cell = self.location(e)
        if cell and not self.selected:
            k = self.project.ids[cell]
            self.status.configure(text=f"Kolumna {cell[1]+1}, wiersz {cell[0]+1}  ·  {SYMBOLS[k]}  "
                                       f"{SWATCHES[k][0]}  #{SWATCHES[k][1]}  ·  Kliknij, aby zmienić")
        else:
            self.tip()

    def select(self, event):
        self.selected = self.location(event)
        self.refresh()

    def clear(self, event):
        cell = self.location(event)
        if cell:
            self.project.correct(cell)
            self.toggle(False)

    def toggle(self, show_photo):
        self.selected, self.show_photo = None, show_photo
        self.refresh()

    def choose(self, i):
        if self.selected:
            if not self.project.allowed[i]:
                self.status.configure(text="Wybierz aktywny kolor. Esc zakończy korektę.")
                return
            self.project.correct(self.selected, i)
            self.toggle(False)
        else:
            mask = list(self.project.allowed)
            mask[i] = not mask[i]
            self.change(allowed=mask)

    def change(self, **args):
        try:
            self.project.configure(**args)
            self.toggle(False)
        except ValueError as error:
            self.status.configure(text=str(error))

    def undo_edit(self):
        self.project.undo()
        self.toggle(False)

    def reduce(self):
        self.project.reduce()
        self.toggle(False)

    def save_project(self):
        name = filedialog.asksaveasfilename(
            title="Zapisz projekt", defaultextension=".mozaika", confirmoverwrite=True,
            filetypes=[("Projekt mozaiki", "*.mozaika")],
            initialfile=self.destination.name if self.destination else "projekt.mozaika",
            initialdir=self.destination.parent if self.destination else None)
        if not name:
            return False
        try:
            self.project.save(name)
        except (OSError, ValueError) as error:
            messagebox.showerror("Nie można zapisać projektu", str(error))
            return False
        self.destination = Path(name)
        self.clean = self.project.state()
        self.refresh()
        self.status.configure(text="Zapisano pola, paletę i poprawki. Oryginał zdjęcia pozostaje osobno.")
        return True

    def can_leave(self):
        if self.clean == self.project.state():
            return True
        answer = messagebox.askyesnocancel("Niezapisane zmiany", "Zapisać zmiany w projekcie?")
        return answer is False or (answer is True and self.save_project())

    def close(self):
        if self.can_leave():
            self.root.destroy()

    def open(self):
        if not self.can_leave():
            return
        name = filedialog.askopenfilename(title="Wybierz zdjęcie lub projekt", filetypes=[
            ("Zdjęcia i projekty", "*.mozaika *.jpg *.jpeg *.png *.bmp *.gif"),
            ("Projekt mozaiki", "*.mozaika"), ("Wszystkie", "*.*")])
        if not name:
            return
        try:
            self.project = open_source(self.model, Path(name), self.project.edge, self.project.level, self.root)
            self.clean = self.project.state()
            self.path = Path(name)
            self.destination = self.path if self.path.suffix.lower() == ".mozaika" else None
            self.toggle(False)
        except (ValueError, OSError) as error:
            messagebox.showerror("Nie można otworzyć pliku", str(error))

    def save(self, suffix):
        name = filedialog.asksaveasfilename(title="Zapisz mozaikę", defaultextension="."+suffix,
            filetypes=[("Mozaika", "*."+suffix)], initialfile=self.path.stem+"-wzor."+suffix)
        if not name:
            return
        target = Path(name)
        try:
            if target.suffix.lower() != "."+suffix or target.resolve() == self.path.resolve():
                raise ValueError(f"Wybierz osobny plik z rozszerzeniem .{suffix}.")
            if suffix == "html":
                target.write_text(sheet(self.project.ids, self.path.stem), encoding="utf-8")
                self.status.configure(text="Zapisano arkusze. Otwórz plik HTML w przeglądarce i wybierz Drukuj.")
            else:
                target.write_bytes(preview(self.project.ids))
                self.status.configure(text="Zapisano obraz mozaiki PNG.")
        except (OSError, ValueError) as error:
            messagebox.showerror("Nie można zapisać wzoru", str(error))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("photo", nargs="?", type=Path, default=DEMO,
                        help="Zdjęcie albo projekt .mozaika z własnym rozmiarem i trybem")
    parser.add_argument("--edge", type=int, choices=EDGES, default=56)
    parser.add_argument("--level", type=int, choices=(0, 1, 2), default=0)
    parser.add_argument("--model", type=Path, default=HERE / "mosaic.onnx")
    parser.add_argument("--export", type=Path, help="Nowy katalog na PNG i wzór HTML bez okna")
    args = parser.parse_args()
    model = Matcher(args.model)
    if args.export:
        try:
            p = open_source(model, args.photo, args.edge, args.level)
            args.export.mkdir(parents=True)
            (args.export / "mozaika.png").write_bytes(preview(p.ids))
            (args.export / "arkusze.html").write_text(sheet(p.ids, args.photo.stem), encoding="utf-8")
        except (OSError, ValueError) as error:
            parser.error(str(error))
        return
    if tk is None:
        parser.error("Do otwarcia okna potrzebujesz Tk. Możesz też wybrać --export.")
    root = tk.Tk()
    try:
        Studio(root, model, args.photo, args.edge, args.level)
    except (OSError, ValueError) as error:
        root.withdraw()
        messagebox.showerror("Nie można otworzyć pliku", str(error))
        root.destroy()
        return
    root.mainloop()


if __name__ == "__main__":
    main()
