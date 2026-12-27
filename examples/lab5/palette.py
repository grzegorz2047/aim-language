"""Autorska paleta referencyjna. Symbole pozostają stałe po wyłączeniu koloru."""
import numpy as np


SWATCHES = (
    ("Północ", "152139"), ("Grafit", "465064"), ("Kamień", "969BAC"), ("Śnieg", "F8F9F4"),
    ("Kawa", "683E33"), ("Karmel", "B67149"), ("Piasek", "E7B880"), ("Wanilia", "FFEBC2"),
    ("Wiśnia", "931F49"), ("Mak", "DF4041"), ("Koral", "FF856C"), ("Piwonia", "F5A7CD"),
    ("Mandarynka", "EB7024"), ("Miód", "F9AA27"), ("Cytryna", "FFDC45"), ("Limonka", "AED353"),
    ("Sosna", "13504D"), ("Mech", "318460"), ("Mięta", "60CC9D"), ("Turkus", "27ABBC"),
    ("Morze", "24649D"), ("Niebo", "81D6EF"), ("Śliwka", "674280"), ("Lawenda", "AE96EC"),
)
SYMBOLS = "ABCDEFGHJKLMNPRSTUVWXYZ2"
RGB = np.array([list(bytes.fromhex(code)) for _, code in SWATCHES], dtype=np.uint8)
