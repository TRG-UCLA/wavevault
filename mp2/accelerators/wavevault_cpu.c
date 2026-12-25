// SPDX-License-Identifier: GPL-3.0-only
// Adapted from the Hercules GPU WaveVault postprocessor for MP2, 2026-12-25.
/* Optional OpenMP force assembly. See the MP2 build instructions. */
#include <math.h>
#include <stddef.h>
#include <stdint.h>

#ifndef _OPENMP
#error "Compile the WaveVault CPU library with OpenMP enabled."
#endif

/* All rows are independent. Keep the original CSR accumulation order within
 * each row, including when identical coefficients share a dictionary slot. */
static inline double
row_product(int begin, int end, int bits, int fused,
            const uint32_t *entries, const double *values, const double *x)
{
    double sum = 0.0;
    if (bits) {
        const uint32_t mask = (1u << bits) - 1;
        for (int j = begin; j < end; ++j) {
            uint32_t word = entries[j];
            double a = values[word & mask], b = x[word >> bits];
            sum = fused ? fma(a, b, sum) : sum + a*b;
        }
    } else {
        for (int j = begin; j < end; ++j) {
            double a = values[j], b = x[entries[j]];
            sum = fused ? fma(a, b, sum) : sum + a*b;
        }
    }
    return sum;
}

/* WV1 uses just the final product. For WV2 each independent work item
 * represents one (corner, attenuation spectrum) pair. Each spectrum has
 * one velocity coefficient followed by four coefficients per mechanism. */
void
wavevault_force_v1(int rows, int bits, int fused_product, int fused_memory,
                   int corners, int mechanisms,
                   const int32_t *row, const uint32_t *entry, const double *value,
                   const int32_t *profile, const double *coeff,
                   const int32_t *offset, const int32_t *anchor, const double *weight,
                   double *previous, double *memory, double *filtered,
                   double *force, const double *state)
{
    #pragma omp parallel
    {
        if (corners) {
            #pragma omp for schedule(static)
            for (int i = 0; i < corners; ++i) {
                const double *p = coeff + (size_t)profile[i]*(1 + 4*mechanisms);
                for (int d = 0; d < 3; ++d) {
                    int k = 3*i + d;
                    double u = 0.0;
                    for (int j = offset[i]; j < offset[i+1]; ++j)
                        u += weight[j]*state[3*anchor[j]+d];

                    double old = previous[k], sum = 0.0;
                    for (int l = 0; l < mechanisms; ++l) {
                        const double *v = p + 1 + 4*l;
                        double *h = memory + (size_t)l*3*corners + k;
                        *h = (v[0]*u + v[1]*old) + v[2]*(*h);
                        sum = fused_memory ? fma(v[3], *h, sum) : sum + v[3]*(*h);
                    }
                    previous[k] = u;
                    filtered[k] = u + p[0]*(u-old) - sum;
                }
            }
            /* The implicit barrier publishes all filtered values. */
        }
        const double *x = corners ? filtered : state;
        #pragma omp for schedule(static)
        for (int i = 0; i < rows; ++i)
            force[i] = row_product(row[i], row[i+1], bits, fused_product,
                                   entry, value, x);
    }
}
