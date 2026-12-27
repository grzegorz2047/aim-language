#ifndef _WIN32
#define _POSIX_C_SOURCE 200809L
#endif
/* Dokładny solver odniesienia dla examples/decisions/crate.aim (AIM 6, etap 5.9).
 *
 * Format rekordu uint8[28]:
 *   [0]      kg       (u8)
 *   [1]      litres   (u8)
 *   [2..3]   minimum  (u16le)
 *   [4..11]  mass[8]  (u8; 0 oznacza brak przedmiotu)
 *   [12..19] size[8]  (u8)
 *   [20..27] points[8](u8)
 *
 * Wyjście:
 *   output[3*r + 0]: 2 (OPTIMAL) lub 3 (INFEASIBLE)
 *   output[3*r + 1]: najlepsza maska bitowa 0..255 (przy remisie najmniejsza)
 *   output[3*r + 2]: suma punktów najlepszego wyboru (0 przy INFEASIBLE)
 *   status[r]:       zawsze 0
 */

#include <stdint.h>
#include <stddef.h>

#if defined(_WIN32)
#  define WIN32_LEAN_AND_MEAN
#  include <windows.h>
#  define AIM_EXPORT __declspec(dllexport)
#else
#  include <time.h>
#  define AIM_EXPORT __attribute__((visibility("default")))
#endif

static inline int64_t monotonic_ns(void) {
#if defined(_WIN32)
    static LARGE_INTEGER freq = {0};
    LARGE_INTEGER now;
    if (freq.QuadPart == 0) {
        QueryPerformanceFrequency(&freq);
    }
    QueryPerformanceCounter(&now);
    /* Bezpieczne przeliczenie na nanosekundy bez przepełnienia dla dużych liczników. */
    long double seconds = (long double)now.QuadPart / (long double)freq.QuadPart;
    return (int64_t)(seconds * 1e9L);
#else
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (int64_t)ts.tv_sec * 1000000000LL + (int64_t)ts.tv_nsec;
#endif
}

static inline void solve_one(const uint8_t *row, int64_t *out3) {
    const uint32_t kg = row[0];
    const uint32_t litres = row[1];
    const uint32_t minimum = (uint32_t)row[2] | ((uint32_t)row[3] << 8);

    uint32_t m_arr[8];
    uint32_t s_arr[8];
    uint32_t p_arr[8];
    uint32_t bit_arr[8];
    uint32_t count = 0;

    for (uint32_t i = 0; i < 8; ++i) {
        uint32_t mass = row[4 + i];
        if (mass != 0) {
            m_arr[count] = mass;
            s_arr[count] = row[12 + i];
            p_arr[count] = row[20 + i];
            bit_arr[count] = 1u << i;
            ++count;
        }
    }

    const uint32_t combos = 1u << count;
    int found = 0;
    uint32_t best_mask = 0;
    uint32_t best_pts = 0;

    /* Rekurencja iteracyjna przez sumy przyrostowe (lub prosty przegląd podzbiorów obecnych pozycji). */
    for (uint32_t sub = 0; sub < combos; ++sub) {
        uint32_t mass_sum = 0;
        uint32_t size_sum = 0;
        uint32_t pts_sum = 0;
        uint32_t mask = 0;
        uint32_t tmp = sub;
        while (tmp != 0) {
            uint32_t idx = (uint32_t)__builtin_ctz(tmp);
            tmp &= tmp - 1u;
            mass_sum += m_arr[idx];
            size_sum += s_arr[idx];
            pts_sum += p_arr[idx];
            mask |= bit_arr[idx];
        }
        if (mass_sum <= kg && size_sum <= litres && pts_sum >= minimum) {
            if (!found || pts_sum > best_pts || (pts_sum == best_pts && mask < best_mask)) {
                found = 1;
                best_mask = mask;
                best_pts = pts_sum;
            }
        }
    }

    if (found) {
        out3[0] = 2; /* OPTIMAL */
        out3[1] = (int64_t)best_mask;
        out3[2] = (int64_t)best_pts;
    } else {
        out3[0] = 3; /* INFEASIBLE */
        out3[1] = 0;
        out3[2] = 0;
    }
}

AIM_EXPORT void solve_batch(
    const uint8_t *rows,
    int64_t count,
    int64_t *out,
    int64_t *status
) {
    for (int64_t r = 0; r < count; ++r) {
        solve_one(rows + r * 28, out + r * 3);
        status[r] = 0;
    }
}

AIM_EXPORT void solve_schedule_timed(
    const uint8_t *dataset,
    int64_t total_rows,
    int64_t batch,
    const int64_t *chunk_indices,
    int64_t calls,
    int64_t inner_repeats,
    int64_t *out,
    int64_t *status,
    double *samples_us
) {
    const int64_t stride = batch * 28;
    const int64_t num_chunks = total_rows / batch;
    if (num_chunks <= 0 || inner_repeats <= 0) {
        return;
    }
    for (int64_t i = 0; i < calls; ++i) {
        int64_t idx = chunk_indices[i] % num_chunks;
        const uint8_t *ptr = dataset + idx * stride;
        int64_t t0 = monotonic_ns();
        for (int64_t rep = 0; rep < inner_repeats; ++rep) {
            solve_batch(ptr, batch, out, status);
        }
        int64_t t1 = monotonic_ns();
        samples_us[i] = ((double)(t1 - t0) / 1000.0) / (double)inner_repeats;
    }
}
