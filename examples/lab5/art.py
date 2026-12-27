"""Oryginalny rysunek do wypróbowania programu bez prywatnych zdjęć."""
import numpy as np


def toucan():
    y, x = np.mgrid[:480, :640].astype(np.float32)
    image = np.empty((480, 640, 3), np.float32)

    def rgb(value):
        return np.array(list(bytes.fromhex(value)), dtype=np.float32)

    def paint(mask, color):
        image[mask] = rgb(color)

    def oval(cx, cy, w, h, color, angle=0):
        c, s = np.cos(angle), np.sin(angle)
        u = (x-cx)*c + (y-cy)*s
        v = (y-cy)*c - (x-cx)*s
        paint((u/w)**2 + (v/h)**2 <= 1, color)

    def poly(color, *pts):
        inside = np.zeros(x.shape, dtype=bool)
        for (ax, ay), (bx, by) in zip(pts, pts[1:] + pts[:1]):
            if ay != by:
                inside ^= ((y > ay) != (y > by)) & (x < ax + (y-ay)*(bx-ax)/(by-ay))
        paint(inside, color)

    mix = (y/480)[:, :, None]
    image[:] = (1-mix)*rgb("46C9C4") + mix*rgb("C5E9A9")
    oval(474, 152, 100, 100, "FFE28A")
    for x0, y0, a in [(27, 316, -.2), (125, 400, -.7), (570, 360, .7), (628, 250, -.3)]:
        oval(x0, y0, 68, 155, "39A985", a)
    for i in range(6):
        oval(30+28*i, 65-19*i, 25, 100, "19796A", -.73+.27*i)
        oval(610-26*i, 20-10*i, 24, 78, "215856", .4-.25*i)
        oval(608-30*i, 480-9*i, 36, 119-8*i, "246F64", -.1-.2*i)
    poly("174B4B", (0, 150), (68, 215), (116, 378), (160, 475), (0, 480))
    poly("713628", (0,390), (640,295), (640,341), (0,453))
    poly("C16E39", (0,390), (640,295), (640,310), (0,417))
    poly("121F3B", (211,273), (298,276), (163,480), (97,480))
    for pos in (242, 306):
        oval(pos, 348, 10, 30, "FD9C32", .14)
        oval(pos, 362, 27, 10, "FD9C32", -.18)
    oval(268, 236, 107, 121, "101F36", .42)
    oval(295, 154, 95, 98, "101F36")
    oval(319, 194, 62, 101, "FFF2CC", -.17)
    oval(341, 265, 26, 34, "F24640", .25)
    oval(222, 243, 51, 92, "1A4576", .58)
    oval(214, 231, 43, 74, "235984", .55)
    oval(215, 213, 30, 52, "2B6D8C", .61)
    oval(300, 137, 35, 38, "40BB9A")
    oval(302, 136, 23, 24, "122440")
    oval(307, 129, 9, 9, "FFFFFF")
    # Zakrzywiony dziób w trzech odcieniach.
    beak = (x >= 350) & (y >= 91 + .0021*(x-404)**2) & (y <= 186 + .0013*(x-402)**2)
    beak &= (x-425)**2/151**2 + (y-194)**2/103**2 < 1
    paint(beak, "FFD52C")
    paint(beak & (y > 116 + .0022*(x-412)**2), "FF901D")
    paint(beak & (y > 153 + .0015*(x-412)**2), "DE4142")
    paint(beak & (x > 526 - .004*(y-129)**2), "251D42")
    paint(beak & (abs(y - 156 - .0015*(x-412)**2) < 3.8), "533040")
    oval(363, 112, 6, 6, "6C3925")
    for i in range(5):
        oval(15+19*i, 405+18*i, 24, 100-i*6, "25815A", .57+i*.2)
        oval(533+27*i, 410+26*i, 17, 100, "163D42", .55+i*.26)
    for x0, y0 in [(565, 347), (486, 386), (93, 310)]:
        for i in range(5):
            angle = 2*np.pi*i/5
            oval(x0+19*np.cos(angle), y0+19*np.sin(angle), 24, 12, "F34B53", angle)
        oval(x0, y0, 11, 11, "FFCC26")
    return image.astype(np.uint8)


if __name__ == "__main__":
    from mosaic import HERE, png

    (HERE / "toucan.png").write_bytes(png(toucan()))
