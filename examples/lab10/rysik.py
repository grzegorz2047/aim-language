"""Papier do szkicowania. Jeden wielośladowy szkic → propozycja AIM → jawna akceptacja."""
import argparse
from contextlib import ExitStack
from dataclasses import dataclass
import json
from pathlib import Path
import sys

import numpy as np

if not __package__:
    sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from examples.lab10.strokes import HERE, NAMES, UNKNOWN, F, bbox, place, raster, shape, sketch
from aim_lang.frames.program import FrameProgram, ort_session


W,H = 760,520
COLORS = ("#155958","#3568a2","#b1542a","#814e95")
MODES = ("onnx","safetensors","integer","lowered4")


class Engine:
    """Wszystkie metody mają te same trzy wyjścia i wspólną walidację po stronie aplikacji."""
    def __init__(self, mode="onnx", *, native=None):
        self.mode = mode
        if mode in ("onnx","safetensors"):
            self.program = FrameProgram.open(HERE / ("rysik."+mode))
            self.execute = self.program.run
        elif mode=="integer":
            self.program = ort_session((HERE/"integer.onnx").read_bytes())
            self.execute = lambda data:self.program.run(None,{"input":data})
        elif native and mode in native.methods:
            def call(data):
                out = buffers(len(data))
                return native.bind(mode,data,out)()
            self.execute = call
        else:
            raise ValueError("Wybrana metoda wymaga GCC i AVX2.")

    def predict(self, data):
        if (data.dtype!=np.uint8 or data.shape!=(len(data),F)
                or not data.flags.c_contiguous or not 1<=len(data)<=16480):
            raise ValueError("Wymagana tablica uint8[B,256], 1…16480 wierszy.")
        y,length,status = self.execute(data)
        if (y.shape!=(len(data),1) or length.shape!=(len(data),) or status.shape!=(len(data),)
                or y.dtype!=np.uint8 or length.dtype!=np.int64 or status.dtype!=np.int64
                or np.any(length!=1) or np.any(status) or np.any(y>UNKNOWN)):
            raise ValueError("Niepoprawne wyjście programu.")
        return y[:,0]


def buffers(n):
    return np.empty((n,1),np.uint8),np.empty(n,np.int64),np.empty(n,np.int64)


@dataclass(frozen=True)
class Symbol:
    label: int
    box: tuple
    color: int = 0

    def paths(self):
        x,y,w,h = self.box
        if self.label==0:
            diameter = min(w,h)
            x,y = x+(w-diameter)/2,y+(h-diameter)/2
            w=h=diameter
        return place(shape(self.label),x,y,w,h)


def symbol(paths,label,color=0):
    if not 0<=label<UNKNOWN or not 0<=color<len(COLORS):
        raise ValueError("Wybierz rozpoznany symbol lub wskaż poprawkę.")
    a,b = bbox(paths)
    if np.max(b-a)<8:
        raise ValueError("Narysuj większy znak.")
    if np.min(a)<0 or b[0]>W or b[1]>H:
        raise ValueError("Znak wystaje poza obszar papieru.")
    return Symbol(int(label),(*a,*np.maximum(2,b-a)),int(color))


def svg(symbols):
    lines = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
             '  <g fill="none" stroke-width="4" stroke-linecap="round" stroke-linejoin="round">']
    for s in symbols:
        paths = s.paths()
        lines.append(f'    <g stroke="{COLORS[s.color]}"><title>{NAMES[s.label]}</title>')
        if s.label==0:
            x,y,w,h = s.box
            lines.append(f'      <circle cx="{x+w/2:.2f}" cy="{y+h/2:.2f}" r="{min(w,h)/2:.2f}"/>')
        else:
            for path in paths:
                points = " ".join(f"{x:.2f},{y:.2f}" for x,y in path)
                lines.append(f'      <polyline points="{points}"/>')
        lines.append("    </g>")
    return ("\n".join(lines+["  </g>","</svg>"])+"\n").encode()


def save(path, symbols):
    if not symbols or Path(path).suffix.lower()!=".svg":
        raise ValueError("Zatwierdź co najmniej jeden znak i podaj nowy plik .svg.")
    value = svg(symbols)
    with Path(path).open("xb") as file:
        file.write(value)


def demo_page(seed=107):
    rng = np.random.default_rng(seed)
    labels = [1,5,3,5,0,6,6,11,5,10,7,2]
    targets = [(45,75,157,92),(233,97,64,46),(321,58,122,126),(476,97,62,46),
               (570,61,126,126),(354,207,54,76),(609,209,50,73),
               (65,316,117,127),(224,352,76,45),(330,338,96,79),
               (462,352,76,45),(572,317,125,124)]
    page = []
    for label, (x,y,w,h) in zip(labels,targets):
        paths = sketch(rng,label)
        a,b = bbox(paths)
        page.append([(stroke-a)/(b-a)*(w,h)+(x,y) for stroke in paths])
    return page


def recognize(page, engine):
    data = np.stack([raster(paths) for paths in page])
    labels = engine.predict(data)
    if UNKNOWN in labels:
        raise ValueError("Model odmówił. Sprawdź każdy szkic w oknie Rysika.")
    return [symbol(paths,label,i%4) for i,(paths,label) in enumerate(zip(page,labels))]


def process(source, engine, output):
    """JSON zawiera listę znaków, każdy jest listą śladów z punktami [x,y]."""
    with Path(source).open("rb") as f:
        raw = f.read(1048577)
    if len(raw)>1048576:
        raise ValueError("Wybierz opis do 1 MiB.")
    page = json.loads(raw)
    if not isinstance(page,list) or not 1<=len(page)<=256:
        raise ValueError("Podaj od 1 do 256 znaków.")
    try:
        for glyph in page:
            if not isinstance(glyph,list) or not glyph:
                raise ValueError("Znak wymaga śladów.")
            for path in glyph:
                if not isinstance(path,list) or not path or any(
                    not isinstance(point,list) or len(point)!=2 or
                    any(type(v) not in (int,float) or not 0<=v<=limit for v,limit in zip(point,(W,H)))
                    for point in path):
                    raise ValueError("Podaj ślady z punktami [x,y] wewnątrz papieru 760 × 520.")
        symbols = recognize(page,engine)
    except (TypeError, OverflowError) as exc:
        raise ValueError("Sprawdź współrzędne punktów.") from exc
    save(output,symbols)
    return [s.label for s in symbols]


class Desk:
    def __init__(self,root,engine):
        import tkinter as tk
        from tkinter import filedialog, messagebox, ttk

        self.root,self.engine = root,engine
        self.dialog,self.msg = filedialog,messagebox
        self.strokes,self.symbols = [],[]
        self.color = 0
        self.selected = None
        self.drawing = False
        root.title("Rysik   /   AIM Lab 10")
        root.option_add("*Font","{Segoe UI} 10")
        root.configure(bg="#f5f4ed")
        root.resizable(False,False)
        head = tk.Frame(root,bg="#163e39",padx=20,pady=14)
        head.pack(fill="x")
        tk.Label(head,text="Rysik    /    AIM",font=("Segoe UI",15,"bold"),
                 bg="#163e39",fg="white").pack(side="left")
        tk.Label(head,text="16 × 16    •    "+engine.mode+"    •    lokalnie",
                 bg="#163e39",fg="#b7e7d8").pack(side="right")
        body = tk.Frame(root,bg="#f5f4ed",padx=16,pady=16)
        body.pack()
        self.board = tk.Canvas(body,width=W,height=H,bg="white",highlightthickness=1,
                               highlightbackground="#d2dbd4",cursor="crosshair")
        self.board.grid(row=0,column=0)
        self.board.bind("<Button-1>",self.press)
        self.board.bind("<B1-Motion>",self.move)
        self.board.bind("<ButtonRelease-1>",self.up)
        side = tk.Frame(body,bg="#f5f4ed",width=240)
        side.grid(row=0,column=1,sticky="nsew",padx=(16,0))
        def title(text):
            tk.Label(side,text=text,bg="#f5f4ed",fg="#163e39",anchor="w",
                     font=("Segoe UI",11,"bold")).pack(fill="x",pady=(4,4))
        def button(text,action,accent=False):
            tk.Button(side,text=text,command=action,bg="#096a59" if accent else "white",
                      fg="white" if accent else "#163e39",padx=12,pady=6,bd=0).pack(fill="x",pady=3)
        title("1   Narysuj jeden znak")
        tk.Label(side,text="Koło, prostokąt, trójkąt, romb,\nstrzałka, plus, krzyżyk, haczyk\nlub pięcioramienna gwiazda.",
                 bg="#f5f4ed",fg="#47605b",justify="left").pack(anchor="w",pady=(0,8))
        button("Rozpoznaj   /   Enter",self.guess,True)
        button("Cofnij kreskę",self.erase)
        button("Porzuć szkic   /   Esc",self.reset)
        title("2   Sprawdź propozycję")
        self.selection = ttk.Combobox(side,values=NAMES[:-1],state="readonly",width=25)
        self.selection.pack(fill="x",pady=(0,6))
        self.selection.bind("<<ComboboxSelected>>",lambda e:self.preview())
        self.ink = ttk.Combobox(side,values=["Zieleń","Granat","Cegła","Fiolet"],state="readonly")
        self.ink.current(0)
        self.ink.pack(fill="x",pady=(0,6))
        self.ink.bind("<<ComboboxSelected>>",lambda e:self.preview())
        button("Wstaw znak",self.accept,True)
        button("Cofnij ostatni znak",self.undo)
        title("3   Zapisz rysunek")
        button("Nowy plik SVG…",self.write)
        self.info = tk.StringVar(value="Rysuj myszą. Możesz podnieść pisak. Enter pokaże podgląd, a Wstaw znak zatwierdzi wybór.")
        tk.Label(root,textvariable=self.info,bg="#f5f4ed",fg="#163e39",anchor="w",
                 wraplength=950,padx=16,pady=10).pack(fill="x")
        root.bind("<Return>",lambda e:self.guess())
        root.bind("<Escape>",lambda e:self.reset())
        root.protocol("WM_DELETE_WINDOW",self.close)
        self.dirty = False
        self.redraw()

    def close(self):
        if (not self.dirty and not self.strokes) or self.msg.askyesno("Rysik","Zamknąć bez zapisywania zmian?"):
            self.root.destroy()

    def press(self,event):
        self.drawing=True
        self.selected=None
        self.selection.set("")
        self.strokes.append([])
        self.redraw()
        self.move(event)

    def move(self,event):
        if not self.drawing:
            return
        stroke=self.strokes[-1]
        point=(min(W-3,max(3,event.x)),min(H-3,max(3,event.y)))
        if stroke and stroke[-1]==point:
            return
        if stroke:
            self.board.create_line(*stroke[-1],*point,width=3,fill="#304345",capstyle="round")
        stroke.append(point)

    def up(self,event):
        self.move(event)
        self.drawing=False

    def redraw(self):
        self.board.delete("all")
        for i in range(20,W,20):
            self.board.create_line(i,0,i,H,fill="#f1f3f1")
        for j in range(20,H,20):
            self.board.create_line(0,j,W,j,fill="#f1f3f1")
        for obj in self.symbols:
            self.draw(obj)
        for stroke in self.strokes:
            if len(stroke)>1:
                self.board.create_line(*stroke,width=3,fill="#788886",capstyle="round")
        if self.selected:
            self.draw(self.selected)

    def draw(self,obj):
        for path in obj.paths():
            self.board.create_line(*path.ravel().tolist(),width=4,fill=COLORS[obj.color],
                                   capstyle="round",joinstyle="round")

    def guess(self):
        try:
            if not self.strokes:
                raise ValueError("Najpierw narysuj znak.")
            code=int(self.engine.predict(raster(self.strokes)[None,:])[0])
            self.selection.set("" if code==UNKNOWN else NAMES[code])
            self.preview()
            if code!=UNKNOWN and self.selected is None:
                return
            self.info.set(("Model nie rozpoznał szkicu. Wybierz znak z listy." if code==UNKNOWN else
                           NAMES[code]+". Sprawdź kształt i kliknij Wstaw znak albo popraw wybór."))
        except ValueError as exc:
            self.info.set(str(exc))

    def preview(self):
        self.selected=None
        if self.selection.current()>=0 and self.strokes:
            try:
                self.selected=symbol(self.strokes,self.selection.current(),self.ink.current())
            except ValueError as exc:
                self.info.set(str(exc))
        self.redraw()

    def erase(self):
        if self.strokes:
            self.strokes.pop()
        self.selection.set("")
        self.drawing=False
        self.preview()

    def reset(self):
        self.strokes.clear()
        self.erase()
        self.info.set("Narysuj kolejny znak i wciśnij Enter.")

    def accept(self):
        if self.selected is None:
            self.info.set("Narysuj znak, potem wybierz propozycję lub wskaż własny kształt.")
            return
        self.symbols.append(self.selected)
        self.dirty=True
        self.reset()

    def undo(self):
        if self.symbols:
            self.symbols.pop()
            self.dirty=True
            self.redraw()

    def write(self):
        if self.strokes or not self.symbols:
            self.info.set("Zatwierdź rysunek przyciskiem Wstaw znak lub porzuć ostatni szkic.")
            return
        path=self.dialog.asksaveasfilename(defaultextension=".svg",filetypes=[("Grafika SVG","*.svg")])
        if path:
            try:
                save(path,self.symbols)
                self.dirty=False
                self.info.set("Zapisano "+Path(path).name)
            except (OSError,ValueError) as exc:
                self.msg.showerror("Nie udało się zapisać. Wybierz nową nazwę.",str(exc))


def main(argv=None):
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--engine",choices=MODES,default="onnx")
    cli.add_argument("--input",type=Path,help="lista znaków w JSON")
    cli.add_argument("-o","--output",type=Path,help="nowy SVG z JSON lub z przykładu")
    args=cli.parse_args(argv)
    if args.input and not args.output:
        cli.error("Wybierz nazwę wyniku przez -o.")
    try:
        with ExitStack() as stack:
            native=None
            if args.engine=="lowered4":
                from examples.lab10.native import Native
                native=stack.enter_context(Native())
            engine=Engine(args.engine,native=native)
            if args.output:
                labels=process(args.input or HERE/"szkic.json",engine,args.output)
                print("Utworzono",args.output, "·",", ".join(NAMES[i] for i in labels))
            else:
                import tkinter as tk
                root=tk.Tk()
                Desk(root,engine)
                root.mainloop()
        return 0
    except (OSError,ValueError) as exc:
        cli.error(str(exc))


if __name__=="__main__":
    raise SystemExit(main())
