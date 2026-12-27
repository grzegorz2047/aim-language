/* Północ. Ta sama arytmetyka całkowita i pierwszeństwo masek co w north.aim.
   Wymagany porządek rastra dla funkcji raster: wiersze y, kolumny x,
   jedna faza i jedno ziarno dla całego ekranu. direct obsługuje dowolne piksele. */
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#define API __declspec(dllexport)
#else
#define API
#endif

enum { W = 192, H = 108, N = W * H };

static inline int min2(int a, int b) { return a < b ? a : b; }

static inline int water(int x, int y, int t, int s, int mx) {
    const int wind = ((y % 15) * (y % 13) + t % 32 + s % 11) % 32;
    const int shine = 2*x + wind - 2*mx;
    const int wave = (x/4 + y % 64 + t/4 + s % 11) % 64;
    const int ripple = (x/5 + wind + y % 23) % 17;
    return (shine > -3 && shine < 34 && ripple < 10) ? 88
         : (wave < 12 || ripple < 3 ? 60 : 50) + (y % 78) % 30 / 3;
}

static inline int crest(int x, int t, int s) {
    const int u = (x/4 + t/4 + s % 64) % 64 / 4;
    const int v = (x % 64 + t % 64 + s % 37) % 64 / 4;
    return 16 + u*(15-u)/3 + v*(15-v)/7;
}

static inline int height(int x, int t, int s) {
    const int w = (x % 32 + t/8 + s % 31) % 32 / 2;
    return w*(15-w)/5 + x%3;
}

static inline int pixel(int x, int y, int t, int s) {
    const int mx = 116 + s % 55, my = 17 + s % 8;
    const int hut = 30 + s % 19;
    if (y >= 60) {
        const int tip = 52 + (x/13 + s%7) % 6;
        const int tree = x%13;
        const int grove = x < hut - 7 || (x > hut + 7 && x < 76);
        if ((x < 82 && y >= 75 + x/22 && y < 84 - x/18)
            || (grove && y < 79 && y >= tip + tree*2 && y >= tip + (12-tree)*2))
            return 90;
        if (abs(x - hut) <= 6 && y >= 68 && y <= 76) {
            const int dx = x - hut;
            return y >= 70 && y <= 73 && (dx == -3 || dx == -2 || dx == 3 || dx == 4)
                 ? 89 : 91;
        }
        if (y <= 68 && y >= 60 + abs(x - hut)) return 92;
        if (y >= 78) return water(x, y, t, s, mx);
    }
    if (y >= 42) {
        const int rock = ((x % 7)*(x % 11) + s % 17) % 4;
        const int q = (x%89 + s%37) % 89, r = (x%62 + s%62) % 62;
        if (y >= 55 + rock + min2(q, 88-q)/3) return 75;
        if (y >= 42 + rock + min2(r, 61-r)/2) return y < 51 + rock ? 72 : 71;
    }
    const int d = (x-mx)*(x-mx) + (y-my)*(y-my);
    if (d <= 81) return 80;
    if (d < 130) return 81;
    if (((x%15)*(y%13) + x%17 + y%29 + s%31) % 159 == 0) return 82;
    const int c = crest(x, t, s), h = height(x, t, s);
    if (y <= c && y + 3 >= c) return 40 + h%10;
    if (y < c && y + 8 + h >= c) return 30 + h%10;
    return 10 + y/4;
}

static inline void ascii(uint8_t *p, int value) {
    p[0] = (uint8_t)('0' + value/10);
    p[1] = (uint8_t)('0' + value%10);
}

static inline void metadata(int64_t *restrict length, int64_t *restrict status, size_t n) {
    for (size_t i = 0; i < n; ++i) length[i] = 2;
    memset(status, 0, n*sizeof(int64_t));
}

API void direct(const uint8_t *restrict input, uint8_t *restrict out,
                int64_t *restrict length, int64_t *restrict status, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        const uint8_t *p = input + 4*i;
        ascii(out + 2*i, pixel(p[0], p[1], p[2], p[3]));
    }
    metadata(length, status, n);
}

/* Wartości zależne tylko od kolumny oblicz raz. Rozdziel niebo, góry
   i wodę, by kompilator mógł wektoryzować zapis całymi wierszami. */
static inline void store(uint8_t *out, int offset, int color, int indices) {
    if (indices) out[offset] = (uint8_t)color;
    else ascii(out + 2*offset, color);
}

static inline __attribute__((always_inline))
void render(int t, int s, uint8_t *restrict out, int indices) {
    const int mx = 116 + s % 55, my = 17 + s % 8;
    int near[W], far[W], snow[W], top[W], edge[W], tint[W];
    for (int x = 0; x < W; ++x) {
        const int r = (x % 62 + s % 62) % 62, q = (x % 89 + s % 37) % 89;
        const int rock = ((x % 7)*(x % 11) + s % 17) % 4;
        near[x] = 55 + rock + min2(q, 88-q)/3;
        far[x] = 42 + rock + min2(r, 61-r)/2;
        snow[x] = 51 + rock;
        const int h = height(x, t, s);
        top[x] = crest(x, t, s);
        edge[x] = top[x] - 8 - h;
        tint[x] = h%10;
    }
    /* Najniższy możliwy początek dachu to wiersz 60. */
    for (int y = 0; y < 60; ++y) {
        for (int x = 0; x < W; ++x) {
            const int d = (x-mx)*(x-mx) + (y-my)*(y-my);
            const int star = ((x%15)*(y%13) + x%17 + y%29 + s%31) % 159;
            int color = 10 + y/4;
            color = (y <= top[x] && y >= edge[x])
                  ? (y + 3 >= top[x] ? 40 : 30) + tint[x] : color;
            color = star == 0 ? 82 : color;
            color = d < 130 ? (d <= 81 ? 80 : 81) : color;
            color = y >= far[x] ? (y < snow[x] ? 72 : 71) : color;
            color = y >= near[x] ? 75 : color;
            store(out, W*y+x, color, indices);
        }
    }
    for (int y = 60; y < 84; ++y) {
        const int end = y >= 78 ? 82 : 83;
        for (int x = 0; x < end; ++x)
            store(out, W*y+x, pixel(x, y, t, s), indices);
        if (y >= 78) continue;
        for (int x = end; x < W; ++x)
            store(out, W*y+x, y >= near[x] ? 75 : 71, indices);
    }
    /* Zaczynając od wiersza 84, woda zajmuje już całą szerokość obrazu. */
    for (int y = 78; y < H; ++y)
        for (int x = y < 84 ? 82 : 0; x < W; ++x)
            store(out, W*y+x, water(x, y, t, s, mx), indices);
}

API void raster(const uint8_t *restrict input, uint8_t *restrict out,
                int64_t *restrict length, int64_t *restrict status, size_t n) {
    if (n != N) {
        direct(input, out, length, status, n);
        return;
    }
    render(input[2], input[3], out, 0);
    metadata(length, status, n);
}

API void indexed(const uint8_t *restrict input, uint8_t *restrict out) {
    render(input[0], input[1], out, 1);
}

API void indexed_sequence(const uint8_t *restrict input, uint8_t *restrict out, size_t frames) {
    for (size_t i = 0; i < frames; ++i) indexed(input + 2*i, out + N*i);
}

#define SEQUENCE(kernel) \
    API void kernel##_sequence(const uint8_t *input, uint8_t *output, \
                               int64_t *length, int64_t *status, size_t frames) { \
        for (size_t k = 0; k < frames; ++k) \
            kernel(input + 4*N*k, output + 2*N*k, length, status, N); \
    }

SEQUENCE(direct)
SEQUENCE(raster)

/* Dodatkowy wariant. Tablica wszystkich 256 nieruchomych teł.
   Nie zapamiętujemy żadnej gotowej klatki z zorzą lub falami. */
static uint8_t backgrounds[256][H][W];

API void prepare_backgrounds(void) {
    for (int seed = 0; seed < 256; ++seed) {
        uint8_t (*base)[W] = backgrounds[seed];
        render(0, seed, (uint8_t *)base, 1);
        for (int y = 0; y < 43; ++y) {
            for (int x = 0; x < W; ++x) {
                if (base[y][x] >= 30 && base[y][x] < 50)
                    base[y][x] = (uint8_t)(10 + y/4);
            }
        }
        for (int y = 78; y < H; ++y)
            for (int x = 0; x < W; ++x)
                if (base[y][x] != 90) base[y][x] = 0;
    }
}

API void layered(const uint8_t *restrict input, uint8_t *restrict out) {
    const int t = input[0], s = input[1], mx = 116 + s % 55;
    const uint8_t (*base)[W] = backgrounds[s];
    uint8_t top[W], edge[W], tint[W];
    for (int x = 0; x < W; ++x) {
        const int c = crest(x, t, s), h = height(x, t, s);
        top[x] = (uint8_t)c;
        edge[x] = (uint8_t)(c > 8+h ? c-8-h : 0);
        tint[x] = (uint8_t)(30 + h%10);
    }
    for (int y = 0; y < 43; ++y) {
        for (int x = 0; x < W; ++x) {
            const uint8_t bg = base[y][x];
            const uint8_t band = tint[x] + (top[x] <= y+3 ? 10 : 0);
            out[W*y+x] = (bg < 30 && y <= top[x] && y >= edge[x]) ? band : bg;
        }
    }
    memcpy(out + W*43, base + 43, W*(78-43));
    for (int y = 78; y < H; ++y)
        for (int x = 0; x < W; ++x)
            out[W*y+x] = base[y][x] ? 90 : (uint8_t)water(x, y, t, s, mx);
}

API void layered_sequence(const uint8_t *restrict input, uint8_t *restrict out, size_t frames) {
    for (size_t i = 0; i < frames; ++i) layered(input + 2*i, out + N*i);
}
