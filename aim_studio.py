"""Offline desktop review for AIM text. All inference is local, changes are explicit."""
from pathlib import Path
from aim_text import Editor
from aim_text_cli import markdown
from aim_text_profile import edits
from aim_text_tune import record

DEMO = ("Za domem rosnie sad jabloniowy.\nW tej sprawie orzekl sad okregowy.\n"
        "Zamow wode do piatku.\nNie kup kawy.\nKto odbierze klucze?")
METHODS = {"N-gramy": "ngram", "Sieć kontekstowa • eksperyment": "network",
           "Słownik": "dictionary", "Bez sąsiadów": "no_context", "Ogonek": "ogonek"}


class Review:
    def __init__(self, editor, source, method):
        self.editor = editor
        self.source = source
        self.rows = [r for r in editor.scan(source, method=method)
                     if len(r["choices"]) > 1 or r["state"] == "REVIEW"]
        self.picked = {}
        self.history = []

    def choose(self, i, replacement):
        row = self.rows[i]
        # Independent check for a manual change; offsets refer to the unmodified source.
        edits(self.source, [dict(row, replacement=replacement)])
        self.history.append((i, self.picked.get(i)))
        if replacement == row["original"]:
            self.picked.pop(i, None)
        else:
            self.picked[i] = replacement

    def undo(self):
        if self.history:
            i, previous = self.history.pop()
            if previous is None:
                self.picked.pop(i, None)
            else:
                self.picked[i] = previous

    def accepted(self):
        return edits(self.source, [dict(self.rows[i], replacement=v) for i,v in self.picked.items()])

    def export(self, path, *, tasks=False):
        result = self.accepted()
        if tasks:
            result = markdown(self.editor.tasks(result))
        with Path(path).open("xb") as f:
            f.write(result.encode("utf8"))

    def learn(self, path, consent=False):
        return record(path, self.source, self.accepted(), consent=consent)


class Studio:
    def __init__(self, root, model=None):
        import tkinter as tk
        from tkinter import ttk, filedialog, messagebox
        self.root, self.dialog, self.msg = root, filedialog, messagebox
        self.editor, self.review = Editor(model), None
        root.title("AIM   /   Notatnik • eksperymentalny")
        root.geometry("1070x730")
        root.minsize(860,610)
        root.configure(background="#f3f5f3")
        root.option_add("*Font", "{Segoe UI} 10")
        style = ttk.Style(root)
        style.theme_use("clam")
        style.configure("TButton", font=("Segoe UI", 10), padding=(10,6),
                        background="#fff", foreground="#153632", borderwidth=0)
        style.map("TButton", background=[("active","#daefe7")])
        style.configure("Accent.TButton", background="#006452", foreground="white")
        style.map("Accent.TButton", background=[("active","#005042")])
        style.configure("Treeview",rowheight=30, borderwidth=0, font=("Segoe UI",10))
        style.configure("Treeview.Heading", font=("Segoe UI",10,"bold"), padding=6)
        style.map("Treeview", background=[("selected","#c0ebdc")],foreground=[("selected","#083632")])
        root.columnconfigure(0,weight=1)
        root.rowconfigure(2,weight=2)
        root.rowconfigure(3,weight=3)
        def band(index, color="#f3f5f3", y=0):
            w = tk.Frame(root,bg=color,padx=22,pady=y)
            w.grid(row=index,column=0,sticky="nsew")
            return w
        def button(frame,title,command,side="left",accent=False):
            b = ttk.Button(frame,text=title,command=lambda:self.safe(command),
                           style="Accent.TButton" if accent else "TButton",takefocus=True)
            b.pack(side=side,padx=3)
            return b
        header = band(0,"#133d37",14)
        tk.Label(header,text="AIM    /    Notatnik    ·    eksperymentalny",font=("Segoe UI",15,"bold"),
                 bg="#133d37",fg="white").pack(side="left")
        tk.Label(header,text=("Model z pliku" if model else "Model demonstracyjny") + "    •    Praca lokalna",
                 bg="#133d37",fg="#b4e8d6").pack(side="right")
        bar = band(1,y=12)
        button(bar,"Otwórz TXT",self.open)
        button(bar,"Przykład",lambda:self.set_text(DEMO))
        button(bar,"Wyczyść",lambda:self.set_text(""))
        button(bar,"Sprawdź   Ctrl+Enter",self.scan,"right",True)
        self.method = ttk.Combobox(bar,values=list(METHODS),width=30,state="readonly")
        self.method.current(0)
        self.method.pack(side="right",padx=8)
        self.method.bind("<<ComboboxSelected>>",lambda e:self.invalidate())
        body = band(2)
        body.columnconfigure((0,1), weight=1, uniform="column")
        body.rowconfigure(1,weight=1)
        for i, caption in enumerate(("Oryginał","Po Twoich poprawkach")):
            tk.Label(body, text=caption,font=("Segoe UI",11,"bold"),bg="#f3f5f3",fg="#1b433e").grid(
                row=0,column=i,sticky="w",pady=(0,6))
            box = tk.Text(body,height=6,width=30,padx=12,pady=10,wrap="word",undo=i==0,
                          font=("Segoe UI",12),borderwidth=0,spacing3=4,fg="#182e2b")
            box.grid(row=1,column=i,sticky="nsew",padx=(0,6) if not i else (6,0))
            if i:
                self.preview=box
            else:
                self.original=box
                box.tag_configure("focus",background="#ffdd99")
                box.bind("<<Modified>>",self.modified)
        table = band(3,y=12)
        self.table = ttk.Treeview(table,columns=("before","guess","state","chosen"),
                                  selectmode="browse",show="headings",height=5)
        for name, caption in zip(self.table["columns"],("W tekście","Propozycja","Ocena","Twój wybór")):
            self.table.heading(name,text=caption,anchor="w")
            self.table.column(name,width=135)
        scroll = ttk.Scrollbar(table,orient="vertical",command=self.table.yview)
        scroll.pack(side="right",fill="y")
        self.table.configure(yscrollcommand=scroll.set)
        self.table.pack(fill="both",expand=True)
        self.table.bind("<<TreeviewSelect>>",lambda e:self.focus())
        decide = band(4)
        self.choice=ttk.Combobox(decide,width=22)
        self.choice.pack(side="left",padx=(0,7))
        button(decide,"Wybierz",self.choose,accent=True)
        button(decide,"Zostaw oryginał",lambda:self.choose(True))
        button(decide,"Cofnij",self.undo)
        button(decide,"Użyj do nauki…",self.learn,"right")
        bottom = band(5,y=12)
        button(bottom,"Zapisz listę zadań",lambda:self.save(True),"right",True)
        button(bottom,"Zapisz TXT",lambda:self.save(False),"right")
        self.status=tk.StringVar()
        tk.Label(bottom,textvariable=self.status,fg="#265a51",bg="#f3f5f3",anchor="w",
                 justify="left",wraplength=460).pack(side="left",fill="x",expand=True)
        root.bind("<Control-Return>",lambda e:self.safe(self.scan))
        self.set_text(DEMO)
        self.scan()

    def safe(self, fn):
        try:
            fn()
        except (ValueError, KeyError, OSError, IndexError) as exc:
            self.msg.showerror("AIM • Sprawdź dane",str(exc),parent=self.root)

    def set_text(self, text):
        self.original.delete("1.0","end")
        self.original.insert("1.0",text)
        self.original.edit_modified(False)
        self.invalidate()

    def invalidate(self):
        self.review=None
        self.table.delete(*self.table.get_children())
        self.original.tag_remove("focus","1.0","end")
        self.choice.set("")
        self.choice.configure(values=())
        self.show("")
        self.status.set("Wklej notatkę i wybierz Sprawdź. Nie zmieniamy tekstu automatycznie.")

    def modified(self, event):
        if self.original.edit_modified():
            self.original.edit_modified(False)
            self.invalidate()

    def open(self):
        path=self.dialog.askopenfilename(filetypes=[("Tekst","*.txt")])
        if path:
            if Path(path).stat().st_size>400000:
                raise ValueError("Użyj pliku do 100 000 znaków lub kolejki aim text queue.")
            self.set_text(Path(path).read_text("utf-8-sig"))

    def scan(self):
        self.invalidate()
        text=self.original.get("1.0","end-1c")
        if not text.strip():
            return
        self.review=Review(self.editor,text,METHODS[self.method.get()])
        for i,row in enumerate(self.review.rows):
            self.table.insert("","end",iid=str(i),values=(row["original"],
                row["suggestion"] if row["state"]=="SUGGEST" else "—",
                {"KEEP":"Zachowaj","REVIEW":"Sprawdź","SUGGEST":"Sugestia"}[row["state"]],
                row["original"]))
        self.refresh()
        if self.review.rows:
            self.table.selection_set("0")

    def current(self):
        if not self.review or not self.table.selection():
            raise ValueError("Najpierw wybierz wiersz.")
        return int(self.table.selection()[0])

    def checked(self):
        if not self.review or self.review.source != self.original.get("1.0","end-1c"):
            raise ValueError("Najpierw sprawdź tekst.")
        return self.review

    def focus(self):
        if not self.table.selection() or not self.review:
            return
        i=self.current()
        row=self.review.rows[i]
        self.choice.configure(values=row["choices"])
        self.choice.set(self.review.picked.get(i,row["suggestion"]))
        prefix=self.review.source.encode()[:row["start"]].decode()
        start="1.0 + %d chars" % len(prefix)
        self.original.tag_remove("focus","1.0","end")
        self.original.tag_add("focus", start, start+" + %d chars" % len(row["original"]))
        self.original.see(start)

    def choose(self, original=False):
        i=self.current()
        r=self.checked()
        r.choose(i, r.rows[i]["original"] if original else self.choice.get())
        self.refresh()
        if i+1<len(r.rows):
            self.table.selection_set(str(i+1))
            self.table.see(str(i+1))
        self.focus()

    def undo(self):
        self.checked().undo()
        self.refresh()
        self.focus()

    def show(self, text):
        self.preview.configure(state="normal")
        self.preview.delete("1.0","end")
        self.preview.insert("1.0",text)
        self.preview.configure(state="disabled")

    def refresh(self):
        r=self.checked()
        self.show(r.accepted())
        for i,row in enumerate(r.rows):
            self.table.set(str(i),"chosen",r.picked.get(i,row["original"]))
        self.status.set(f"Słowa z wariantami: {len(r.rows)}    •    Twoje zmiany: {len(r.picked)}")

    def save(self, tasks):
        review=self.checked()
        if tasks and not self.msg.askyesno("Zatwierdź tekst","Utworzyć listę z tekstu po prawej?"):
            return
        path=self.dialog.asksaveasfilename(defaultextension=".md" if tasks else ".txt")
        if path:
            review.export(path,tasks=tasks)
            self.status.set("Zapisano "+Path(path).name)

    def learn(self):
        r=self.checked()
        if not self.msg.askyesno("Zgoda dotyczy jednej pary",
            "Zapisać cały oryginał i zaakceptowany tekst jawnie w lokalnym pliku JSONL? "
            "Plik służy do późniejszego, osobnego treningu."):
            return
        path=self.dialog.asksaveasfilename(defaultextension=".jsonl",confirmoverwrite=False,
                                          title="Nowy dziennik lub dopisz do dziennika AIM")
        if path:
            if Path(path).suffix.lower() != ".jsonl":
                raise ValueError("Wybierz dziennik .jsonl.")
            n=r.learn(path,consent=True)
            self.status.set(f"Zapisano przykład nr {n}. Wagi pozostały bez zmian.")


def main(argv):
    import argparse
    import tkinter as tk
    parser=argparse.ArgumentParser(prog="aim text studio")
    parser.add_argument("--model",type=Path)
    args=parser.parse_args(argv)
    try:
        app=tk.Tk()
    except tk.TclError as exc:
        raise ValueError("Notatnik wymaga środowiska graficznego Tk.") from exc
    try:
        Studio(app,args.model)
        app.mainloop()
    except (ValueError, OSError) as exc:
        app.destroy()
        parser.error(str(exc))
    return 0
