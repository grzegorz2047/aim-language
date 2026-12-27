/* Wyspecjalizowany odpowiednik notice.aim dla prawidłowych wag i limitu 128.
   Każda kombinacja mieści się w buforze. Pętlę woła study.py. */
#include <stdint.h>
#include <stddef.h>
#include <string.h>

#ifdef _WIN32
#define API __declspec(dllexport)
#else
#define API
#endif

static const char *const phrases[] = {
    "", "Potwierdzamy zlecenie ", "Przyjęliśmy zlecenie ", "Zaplanowano zlecenie ",
    ". Czas pracy ", ". Druk potrwa ", ". Planowany czas druku ",
    " Zachowaj numer.", " Zapisz numer zlecenia.", " Zachowaj potwierdzenie."
};

/* [10,12], [4,12], [3,12], [12,10], [10]. Każdy współczynnik należy do −127…127. */
static inline void choices(const int32_t *restrict w, int topic, uint32_t state, uint8_t *ids) {
    int prev = 0;
    for (int step = 0; step < 3; ++step) {
        const int base = 1 + 3*step;
        int logits[3] = {w[324+base], w[325+base], w[326+base]};
        for (int k = 0; k < 12; ++k) {
            int v = w[12*prev+k] + w[120+12*topic+k] + w[168+12*step+k];
            int h = v > 0 ? v : 0;
            for (int j = 0; j < 3; ++j)
                logits[j] += h * w[204 + 10*k + base+j];
        }
        int peak = logits[0];
        for (int j = 1; j < 3; ++j)
            if (logits[j] > peak) peak = logits[j];
        unsigned total = 0, cdf[3];
        for (int j = 0; j < 3; ++j) {
            int mass = logits[j] - peak + 4096;
            total += (unsigned)(mass > 128 ? mass : 128);
            cdf[j] = total;
        }
        state = (state * 25173 + 13849) & 65535;
        const unsigned target = total * state >> 16;
        prev = base + (target >= cdf[0]) + (target >= cdf[1]);
        ids[step] = (uint8_t)prev;
    }
}

API void precompute(const int32_t *weights, uint8_t *table) {
    for (int topic = 0; topic < 4; ++topic)
        for (int state = 0; state < 256; ++state)
            choices(weights, topic, state, table + 3*(256*topic+state));
}

static inline uint8_t *append(uint8_t *p, const char *text) {
    size_t n = strlen(text);
    memcpy(p, text, n);
    return p + n;
}

API void notice(const uint8_t *restrict data, size_t n, const int32_t *weights,
                const uint8_t *table, int mode, uint8_t *restrict output,
                int64_t *restrict length, int64_t *restrict status, int64_t *restrict path) {
    for (size_t i = 0; i < n; ++i, data += 9, output += 128) {
        unsigned bad = 0;
        for (int j = 0; j < 6; ++j) bad |= (unsigned)(data[j]-48) > 9;
        memset(output, 0, 128);
        status[i] = bad;
        length[i] = path[i] = 0;
        if (bad) continue;
        unsigned minutes = data[6] + 256*data[7];
        int topic = (minutes>0)+(minutes>60)+(minutes>240);
        uint8_t ids[3] = {1, 4, 7};
        if (mode == 0) choices(weights, topic, data[8], ids);
        if (mode == 1) memcpy(ids, table + 3*(256*topic + data[8]), 3);
        if (mode == 2) memcpy(ids, table + 3*topic, 3);
        path[i] = mode == 3 ? 2 : 1;
        uint8_t *p = append(output, phrases[ids[0]]);
        memcpy(p, data, 6);
        p = append(p + 6, phrases[ids[1]]);
        uint8_t digits[5];
        int k = 5;
        do {
            digits[--k] = (uint8_t)(48 + minutes%10);
            minutes /= 10;
        } while (minutes);
        while (k < 5) *p++ = digits[k++];
        p = append(p, " min.");
        p = append(p, phrases[ids[2]]);
        length[i] = p - output;
    }
}
