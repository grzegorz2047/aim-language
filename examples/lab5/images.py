"""Lokalny odczyt zdjęć. W Windows używamy systemowego dekodera GDI+."""
import ctypes as ct
from pathlib import Path
import sys

import numpy as np


MAX_EDGE = 2200
MAX_PIXELS = 65_000_000


def validate_size(width, height):
    if min(width, height) < 1 or width*height > MAX_PIXELS:
        raise ValueError("Wybierz obraz o rozdzielczości do 65 megapikseli.")


def _windows(path):
    class Setup(ct.Structure):
        _fields_ = [("version", ct.c_uint), ("debug", ct.c_void_p),
                    ("no_thread", ct.c_int), ("no_codecs", ct.c_int)]

    class Property(ct.Structure):
        _fields_ = [("id", ct.c_uint), ("length", ct.c_uint),
                    ("type", ct.c_ushort), ("value", ct.c_void_p)]

    lib = ct.WinDLL("gdiplus")
    token, src, dest, painter = (ct.c_void_p() for _ in range(4))

    def check(code):
        if code:
            raise ValueError(f"Nie udało się odczytać obrazu. Kod GDI+ {code}.")

    check(lib.GdiplusStartup(ct.byref(token), ct.byref(Setup(1, None, 0, 1)), None))
    try:
        check(lib.GdipLoadImageFromFile(ct.c_wchar_p(str(path.resolve())), ct.byref(src)))
        w, h = ct.c_uint(), ct.c_uint()
        check(lib.GdipGetImageWidth(src, ct.byref(w)))
        check(lib.GdipGetImageHeight(src, ct.byref(h)))
        width, height = w.value, h.value
        validate_size(width, height)
        # Kierunek zdjęcia z aparatu. Zwolnij pamięć obrazu przed zwróceniem tablicy.
        size = ct.c_uint()
        if lib.GdipGetPropertyItemSize(src, 274, ct.byref(size)) == 0 and 0 < size.value < 4096:
            buf = ct.create_string_buffer(size.value)
            if lib.GdipGetPropertyItem(src, 274, size, buf) == 0:
                prop = Property.from_buffer(buf)
                if prop.type == 3 and prop.length == 2 and prop.value:
                    orientation = ct.c_ushort.from_address(prop.value).value
                    if 2 <= orientation <= 8:
                        check(lib.GdipImageRotateFlip(src, [0, 0, 4, 2, 6, 5, 1, 7, 3][orientation]))
                        if orientation >= 5:
                            width, height = height, width
        factor = min(1., MAX_EDGE / max(width, height))
        width, height = max(1, round(width*factor)), max(1, round(height*factor))
        pixels = np.full((height, width, 4), 255, np.uint8)
        check(lib.GdipCreateBitmapFromScan0(width, height, 4*width, 0x26200A,
                                           ct.c_void_p(pixels.ctypes.data), ct.byref(dest)))
        check(lib.GdipGetImageGraphicsContext(dest, ct.byref(painter)))
        check(lib.GdipSetInterpolationMode(painter, 7))
        check(lib.GdipDrawImageRectI(painter, src, 0, 0, width, height))
    finally:
        if painter.value:
            lib.GdipDeleteGraphics(painter)
        if dest.value:
            lib.GdipDisposeImage(dest)
        if src.value:
            lib.GdipDisposeImage(src)
        lib.GdiplusShutdown(token)
    return pixels[:, :, 2::-1].copy()


def load_photo(path, root=None):
    path = Path(path)
    if not path.is_file():
        raise ValueError("Nie znaleziono pliku ze zdjęciem.")
    if sys.platform == "win32":
        return _windows(path)
    try:
        from PIL import Image, ImageOps
    except ImportError:
        if root is None or path.suffix.lower() not in (".gif", ".png", ".ppm", ".pgm"):
            raise ValueError("Do tego formatu potrzebna jest biblioteka Pillow.") from None
        import tkinter as tk

        try:
            photo = tk.PhotoImage(master=root, file=str(path))
            w, h = photo.width(), photo.height()
            validate_size(w, h)
            canvas = tk.PhotoImage(master=root, width=w, height=h)
            canvas.put("white", to=(0, 0, w, h))
            root.tk.call(canvas, "copy", photo)
            ppm = root.tk.call(canvas, "data", "-format", "ppm")
            pixels = np.frombuffer(ppm, dtype=np.uint8, offset=len(ppm)-w*h*3)
            return pixels.reshape(h, w, 3)
        except tk.TclError as error:
            raise ValueError("Tk nie odczytał tego obrazu.") from error
    with Image.open(path) as source:
        validate_size(*source.size)
        image = ImageOps.exif_transpose(source)
        image.thumbnail((MAX_EDGE, MAX_EDGE))
        rgb = Image.new("RGB", image.size, "white")
        rgba = image.convert("RGBA")
        rgb.paste(rgba, mask=rgba.getchannel("A"))
        return np.asarray(rgb)
