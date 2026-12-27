"""Autorskie ilustracje do demonstracji i prób bez dostępu do prywatnych folderów."""
from pathlib import Path
import numpy as np

if __package__:
    from .dublety import Photo, grid, root_imports
else:
    from dublety import Photo, grid, root_imports


def color(code):
    return np.array(list(bytes.fromhex(code)), np.float32)


def harbor(width=800, height=520, seed=3, boat=True):
    """Przystań o świcie. Współrzędne względne dają niezależność od rozdzielczości."""
    rng = np.random.default_rng(seed)
    y, x = np.indices((height, width), dtype=np.float32)
    x = (x+.5)/width
    y = (y+.5)/height
    sky = np.clip(y/.64, 0, 1)[...,None]
    image = color("353467")*(1-sky) + color("ffb064")*sky
    light = np.exp(-((x-.69)**2 + (y-.36)**2)*7)[...,None]
    image = image*(1-light*.65) + color("ff9372")*light*.65
    for _ in range(10):
        cx, cy = rng.uniform(.0, 1.), rng.uniform(.05, .34)
        sx, sy = rng.uniform(.03, .15), rng.uniform(.002, .008)
        opacity = np.exp(-((x-cx)/sx)**2-((y-cy)/sy)**2)[...,None]*.37
        image = image*(1-opacity)+color("ffdbad")*opacity

    def fill(where, code):
        image[where] = color(code)

    def disk(a,b,r,code):
        fill(((x-a)*width/height)**2+(y-b)**2 <= r*r, code)

    def line(a,b,c,d,thickness,code):
        t = np.clip(((x-a)*(c-a)+(y-b)*(d-b))/((c-a)**2+(d-b)**2),0,1)
        fill(((x-a-t*(c-a))*width/height)**2+(y-b-t*(d-b))**2<=thickness**2,code)

    disk(.69,.355,.105,"ffe9a8")
    for k, code in enumerate(("9c5870","784775","4d3e6d","333962")):
        offset = .30+.085*k
        shape = np.interp(x, np.linspace(0,1,18), rng.uniform(-.067,.06,18))
        ridge = offset+shape+.10*np.sin((x-.44)*4.6) + .008*np.sin(134*x+k)
        fill(y>=ridge,code)
    depth = np.clip((y-.62)/.38,0,1)[...,None]
    water = color("ed8a79")*(1-depth) + color("264677")*depth
    sparkle = np.exp(-((x-.69+.018*np.sin(y*116))**2)*60)[...,None]
    water = water*(1-.65*sparkle)+color("ffc06f")*.65*sparkle
    image[y>=.62]=water[y>=.62]
    for _ in range(440):
        cx,cy = rng.uniform(0,1),rng.uniform(.622,.999)
        length = rng.uniform(.003,.044)
        i,j=int(cy*height),int(cx*width)
        tint = "ffe59e" if abs(cx-.69)<.1 else ("e88585" if cy<.76 else "6271a3")
        image[i:i+max(1,height//350),j:j+int(length*width)]=color(tint)

    # Brzeg, wieża i ciepłe światło latarni.
    fill((y>.59+.05*np.sin(x*11)+.24*x) & (x<.45),"272b52")
    fill((y>.72+.1*x+.04*np.cos(10*x)) & (x<.34),"171e3f")
    fill((y>.64+.4*x+.04*np.sin(18*x)) & (x<.6),"191f40")
    center = .269
    tower = (np.abs(x-center) < .02+.041*(y-.295)) & (y>.292)&(y<.645)
    fill(tower, "ffe0b0")
    fill(tower & (x<center-.005),"c98681")
    for base in (.347,.48):
        fill(tower & (y>base)&(y<base+.066),"e65143")
        fill(tower & (x<center-.005)&(y>base)&(y<base+.066),"a3364c")
    for base in (.425,.57):
        fill((np.abs(x-center)<.005)&(y>base)&(y<base+.026),"3d3053")
    fill((np.abs(x-center)<.032)&(y>.28)&(y<.303),"1b2246")
    fill((np.abs(x-center)<.023)&(y>.22)&(y<.285),"26294e")
    fill((np.abs(x-center)<.017)&(y>.236)&(y<.273),"ffe797")
    fill((np.abs(x-center)<.032)&(y>.182+1.35*np.abs(x-center))&(y<.229),"9d3448")
    line(center,.167,center,.195,.003,"1a2348")
    disk(center,.165,.006,"f8c965")
    for j in (-1,1):
        for i in range(1,3):
            off = .032+i*.008
            line(center+j*off,.255,center+j*(off+.012),.255,.002,"ffdf9a")
    if boat:
        line(.616,.586,.616,.732,.002,"4b2d42")
        fill((x>.620)&(x<.682)&(y>.602+1.75*(x-.62))&(y<.715),"fff3d4")
        fill((x<.610)&(x>.566)&(y>.636+1.84*(.61-x))&(y<.715),"f1ba9c")
        fill((y>.725)&(y<.75)&(np.abs(x-.623)<.071-.65*(y-.725)),"2e274b")
        line(.557,.724,.69,.724,.003,"f57554")
    for i in range(10):
        a,b = rng.uniform(.39,.91),rng.uniform(.083,.24)
        line(a-.011,b-.009,a,b,.0023,"3e3459")
        line(a,b,a+.011,b-.006,.0023,"3e3459")
    for i in range(19):
        a=rng.uniform(-.02,.18)
        high=rng.uniform(.25,.62)
        wide=rng.uniform(.016,.043)
        for j in range(4):
            t=high+.069*j
            fill((y>t)&(y<t+.137)&(np.abs(x-a)<(y-t)*wide*7.3),"161f42")
        fill((np.abs(x-a)<.003)&(y>high+.06),"161f42")
    return np.clip(np.rint(image),0,255).astype(np.uint8)


def resize(image, width, height):
    """Próbkowanie środka piksela na potrzeby przykładu i podglądu."""
    h, w = image.shape[:2]
    y = (np.arange(height)*2+1)*h//(2*height)
    x = (np.arange(width)*2+1)*w//(2*width)
    return image[y[:,None],x]


def demo_images():
    root_imports()
    from examples.lab5.art import toucan

    photo = harbor()
    bird = toucan()
    return [
        ("Latarnia.png", photo),
        ("Widok-z-telefonu.png", resize(photo, 400,260)),
        ("Port-bez-zaglowki.png", harbor(480,312,boat=False)),
        ("Tukan.png", bird),
        ("Pocztowka.png", np.clip(resize(bird, 320,240).astype(int)+13, 0, 255).astype(np.uint8)),
        ("Inny-brzeg.png", harbor(520,338,seed=51)),
    ]


def demo():
    root_imports()
    from examples.lab5.mosaic import png

    return [Photo(name, "A", data.shape[1], data.shape[0], len(png(data)), grid(data), demo=data, detail=grid(data, 32))
            for name, data in demo_images()]


def write_demo(folder):
    root_imports()
    from examples.lab5.mosaic import png

    dest = Path(folder)
    dest.mkdir(parents=True, exist_ok=False)
    for name, data in demo_images():
        (dest / name).write_bytes(png(data))
