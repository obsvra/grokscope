#ifdef __APPLE__
#include <Accelerate/Accelerate.h>
#else
#include <cblas.h>
#endif
#include <assert.h>
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

#define PRIME_P 59
#define PRIMITIVE_ROOT 2
#define HIDDEN_DIM 128
#define MAX_V 59
#define MAX_K (MAX_V / 2)
#define MAX_SNAPS 40
#define MAX_TRAJ 1000
#define N_RANDOM_SUBSETS 20

typedef enum {
    MODE_ADD = 0,
    MODE_MUL = 1
} GroupMode;

typedef enum {
    OPT_ADAMW = 0,
    OPT_SGD_MOM = 1
} OptMode;

typedef enum {
    ACT_RELU = 0,
    ACT_QUAD = 1
} ActMode;

/* ---------- Deterministic PRNG (xoshiro256** + splitmix64) ---------- */

typedef struct {
    uint64_t s[4];
} Rng;

static uint64_t splitmix64(uint64_t *x) {
    uint64_t z = (*x += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static void rng_seed(Rng *r, uint64_t seed) {
    uint64_t x = seed;
    for (int i = 0; i < 4; i++) {
        r->s[i] = splitmix64(&x);
    }
}

static uint64_t rotl64(uint64_t x, int k) {
    return (x << k) | (x >> (64 - k));
}

static uint64_t rng_next(Rng *r) {
    uint64_t result = rotl64(r->s[1] * 5ULL, 7) * 9ULL;
    uint64_t t = r->s[1] << 17;
    r->s[2] ^= r->s[0];
    r->s[3] ^= r->s[1];
    r->s[1] ^= r->s[2];
    r->s[0] ^= r->s[3];
    r->s[2] ^= t;
    r->s[3] = rotl64(r->s[3], 45);
    return result;
}

static double rng_uniform(Rng *r) {
    return (double)(rng_next(r) >> 11) * (1.0 / 9007199254740992.0);
}

static float rng_uniform_range(Rng *r, float lo, float hi) {
    return (float)(lo + (hi - lo) * rng_uniform(r));
}

/* ---------- Timing helper ---------- */

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

/* ---------- Group & DFT Basis ---------- */

typedef struct {
    GroupMode mode;
    int V;
    int K_max;
    int has_nyquist;
    int linear_order[MAX_V];
    int dlog_order[MAX_V];
    int dlog_of[MAX_V];
    /* Orthonormal real DFT basis: cos_b[k * V + t], sin_b[k * V + t] */
    double cos_b[(MAX_K + 1) * MAX_V];
    double sin_b[(MAX_K + 1) * MAX_V];
} GroupDFT;

static void init_group_dft(GroupDFT *g, GroupMode mode) {
    memset(g, 0, sizeof(*g));
    g->mode = mode;
    if (mode == MODE_ADD) {
        g->V = PRIME_P;
        g->K_max = g->V / 2;
        g->has_nyquist = (g->V % 2 == 0);
        for (int t = 0; t < g->V; t++) {
            g->linear_order[t] = t;
            g->dlog_order[t] = t;
            g->dlog_of[t] = t;
        }
    } else {
        g->V = PRIME_P - 1;
        g->K_max = g->V / 2;
        g->has_nyquist = (g->V % 2 == 0);
        int seen[MAX_V];
        memset(seen, 0, sizeof(seen));
        int val = 1;
        for (int t = 0; t < g->V; t++) {
            int idx = val - 1;
            assert(idx >= 0 && idx < g->V);
            assert(!seen[idx]);
            seen[idx] = 1;
            g->linear_order[t] = t;
            g->dlog_order[t] = idx;
            g->dlog_of[idx] = t;
            val = (val * PRIMITIVE_ROOT) % PRIME_P;
        }
        assert(val == 1);
    }

    int V = g->V;
    double inv_sqrt_v = 1.0 / sqrt((double)V);
    double sqrt_2_v = sqrt(2.0 / (double)V);

    /* k = 0 (DC) */
    for (int t = 0; t < V; t++) {
        g->cos_b[0 * V + t] = inv_sqrt_v;
        g->sin_b[0 * V + t] = 0.0;
    }
    /* 1 <= k < V/2 */
    int k_pairs = (V - 1) / 2;
    for (int k = 1; k <= k_pairs; k++) {
        for (int t = 0; t < V; t++) {
            double ang = 2.0 * M_PI * (double)k * (double)t / (double)V;
            g->cos_b[k * V + t] = sqrt_2_v * cos(ang);
            g->sin_b[k * V + t] = sqrt_2_v * sin(ang);
        }
    }
    /* Nyquist if V even */
    if (g->has_nyquist) {
        int k = g->K_max;
        for (int t = 0; t < V; t++) {
            g->cos_b[k * V + t] = (t % 2 == 0) ? inv_sqrt_v : -inv_sqrt_v;
            g->sin_b[k * V + t] = 0.0;
        }
    }
}

/* Compute per-frequency power of M along the V-axis indexed by order[].
 * If transpose_M == 0, M is (V, H) row-major.
 * If transpose_M == 1, M is (H, V) row-major.
 * power_out[0..K_max] receives power summed across all H neurons.
 * If per_neuron_out != NULL, it has shape (H, K_max + 1) row-major.
 */
static void compute_spectrum(const GroupDFT *g, const float *M, int H, int transpose_M,
                             const int *order, double *power_out, double *per_neuron_out) {
    int V = g->V;
    int K_max = g->K_max;
    int k_pairs = (V - 1) / 2;
    double x[MAX_V];

    for (int k = 0; k <= K_max; k++) {
        power_out[k] = 0.0;
    }

    for (int j = 0; j < H; j++) {
        if (!transpose_M) {
            for (int t = 0; t < V; t++) {
                int idx = order ? order[t] : t;
                x[t] = (double)M[idx * H + j];
            }
        } else {
            const float *row = M + j * V;
            for (int t = 0; t < V; t++) {
                int idx = order ? order[t] : t;
                x[t] = (double)row[idx];
            }
        }

        for (int k = 0; k <= K_max; k++) {
            const double *cb = g->cos_b + k * V;
            double c = 0.0;
            for (int t = 0; t < V; t++) c += cb[t] * x[t];
            double p = c * c;
            if (k >= 1 && k <= k_pairs) {
                const double *sb = g->sin_b + k * V;
                double s = 0.0;
                for (int t = 0; t < V; t++) s += sb[t] * x[t];
                p += s * s;
            }
            power_out[k] += p;
            if (per_neuron_out) {
                per_neuron_out[j * (K_max + 1) + k] = p;
            }
        }
    }
}

/* Project matrix M onto frequencies where keep[k] != 0 along order[], writing to M_out. */
static void project_matrix_frequencies(const GroupDFT *g, const float *M, int H, int transpose_M,
                                       const int *order, const int *keep, float *M_out) {
    int V = g->V;
    int K_max = g->K_max;
    int k_pairs = (V - 1) / 2;
    double x[MAX_V];
    double xrec[MAX_V];

    for (int j = 0; j < H; j++) {
        if (!transpose_M) {
            for (int t = 0; t < V; t++) {
                int idx = order ? order[t] : t;
                x[t] = (double)M[idx * H + j];
                xrec[t] = 0.0;
            }
        } else {
            const float *row = M + j * V;
            for (int t = 0; t < V; t++) {
                int idx = order ? order[t] : t;
                x[t] = (double)row[idx];
                xrec[t] = 0.0;
            }
        }

        for (int k = 0; k <= K_max; k++) {
            if (!keep[k]) continue;
            const double *cb = g->cos_b + k * V;
            double c = 0.0;
            for (int t = 0; t < V; t++) c += cb[t] * x[t];
            for (int t = 0; t < V; t++) xrec[t] += c * cb[t];
            if (k >= 1 && k <= k_pairs) {
                const double *sb = g->sin_b + k * V;
                double s = 0.0;
                for (int t = 0; t < V; t++) s += sb[t] * x[t];
                for (int t = 0; t < V; t++) xrec[t] += s * sb[t];
            }
        }

        if (!transpose_M) {
            for (int t = 0; t < V; t++) {
                int idx = order ? order[t] : t;
                M_out[idx * H + j] = (float)xrec[t];
            }
        } else {
            float *row = M_out + j * V;
            for (int t = 0; t < V; t++) {
                int idx = order ? order[t] : t;
                row[idx] = (float)xrec[t];
            }
        }
    }
}

static void self_check_dft(GroupMode mode) {
    GroupDFT g;
    init_group_dft(&g, mode);
    int V = g.V;
    int H = 16;
    Rng rng;
    rng_seed(&rng, mode == MODE_ADD ? 12345ULL : 67890ULL);

    float *M = malloc((size_t)V * H * sizeof(float));
    float *Mrec = malloc((size_t)V * H * sizeof(float));
    double power[MAX_K + 1];
    int keep_all[MAX_K + 1];
    for (int k = 0; k <= g.K_max; k++) keep_all[k] = 1;

    double frob2 = 0.0;
    for (int i = 0; i < V * H; i++) {
        M[i] = rng_uniform_range(&rng, -1.0f, 1.0f);
        frob2 += (double)M[i] * (double)M[i];
    }

    const int *ord = (mode == MODE_MUL) ? g.dlog_order : NULL;
    compute_spectrum(&g, M, H, 0, ord, power, NULL);
    double psum = 0.0;
    for (int k = 0; k <= g.K_max; k++) psum += power[k];
    double rel_err = fabs(psum - frob2) / frob2;
    assert(rel_err < 1e-4);

    project_matrix_frequencies(&g, M, H, 0, ord, keep_all, Mrec);
    double max_err = 0.0;
    for (int i = 0; i < V * H; i++) {
        double e = fabs((double)Mrec[i] - (double)M[i]);
        if (e > max_err) max_err = e;
    }
    assert(max_err < 1e-4);

    /* Also check transpose_M == 1 */
    compute_spectrum(&g, M, H, 1, ord, power, NULL);
    psum = 0.0;
    for (int k = 0; k <= g.K_max; k++) psum += power[k];
    rel_err = fabs(psum - frob2) / frob2;
    assert(rel_err < 1e-4);

    project_matrix_frequencies(&g, M, H, 1, ord, keep_all, Mrec);
    max_err = 0.0;
    for (int i = 0; i < V * H; i++) {
        double e = fabs((double)Mrec[i] - (double)M[i]);
        if (e > max_err) max_err = e;
    }
    assert(max_err < 1e-4);

    free(M);
    free(Mrec);
}

/* ---------- Spectral Summary Metrics ---------- */

typedef struct {
    double top5_energy;
    double gini;
    double n_eff;
    double total_ac_power;
    double norm_power[MAX_K + 1]; /* normalized over k = 1..K_max */
} SpecMetrics;

static int cmp_double_desc(const void *a, const void *b) {
    double da = *(const double *)a;
    double db = *(const double *)b;
    return (da < db) ? 1 : ((da > db) ? -1 : 0);
}

static int cmp_double_asc(const void *a, const void *b) {
    double da = *(const double *)a;
    double db = *(const double *)b;
    return (da > db) ? 1 : ((da < db) ? -1 : 0);
}

static void summarize_spectrum(const double *power, int K_max, SpecMetrics *out) {
    double ac_vals[MAX_K];
    double total_ac = 0.0;
    for (int k = 1; k <= K_max; k++) {
        ac_vals[k - 1] = power[k];
        total_ac += power[k];
    }
    out->total_ac_power = total_ac;
    out->norm_power[0] = 0.0;
    if (total_ac <= 1e-30) {
        out->top5_energy = 0.0;
        out->gini = 0.0;
        out->n_eff = (double)K_max;
        for (int k = 1; k <= K_max; k++) out->norm_power[k] = 1.0 / (double)K_max;
        return;
    }

    double ent = 0.0;
    for (int k = 1; k <= K_max; k++) {
        double p = power[k] / total_ac;
        out->norm_power[k] = p;
        if (p > 1e-30) ent -= p * log(p);
    }
    out->n_eff = exp(ent);

    double sorted_desc[MAX_K];
    memcpy(sorted_desc, ac_vals, (size_t)K_max * sizeof(double));
    qsort(sorted_desc, (size_t)K_max, sizeof(double), cmp_double_desc);
    double top5 = 0.0;
    int lim = (K_max < 5) ? K_max : 5;
    for (int i = 0; i < lim; i++) top5 += sorted_desc[i];
    out->top5_energy = top5 / total_ac;

    double sorted_asc[MAX_K];
    memcpy(sorted_asc, ac_vals, (size_t)K_max * sizeof(double));
    qsort(sorted_asc, (size_t)K_max, sizeof(double), cmp_double_asc);
    double weighted_sum = 0.0;
    for (int i = 0; i < K_max; i++) {
        weighted_sum += (double)(i + 1) * sorted_asc[i];
    }
    out->gini = (2.0 * weighted_sum) / ((double)K_max * total_ac) - ((double)(K_max + 1) / (double)K_max);
}

/* ---------- Dataset ---------- */

typedef struct {
    int V;
    int N_total;
    int N_train;
    int N_test;
    int *a_all, *b_all, *y_all;
    int *a_train, *b_train, *y_train;
    int *a_test, *b_test, *y_test;
} Dataset;

static void init_dataset(Dataset *ds, const GroupDFT *g, double alpha, uint64_t seed) {
    int V = g->V;
    ds->V = V;
    ds->N_total = V * V;
    ds->N_train = (int)llround(alpha * (double)ds->N_total);
    if (ds->N_train < 1) ds->N_train = 1;
    if (ds->N_train >= ds->N_total) ds->N_train = ds->N_total - 1;
    ds->N_test = ds->N_total - ds->N_train;

    int *perm = malloc((size_t)ds->N_total * sizeof(int));
    ds->a_all = malloc((size_t)ds->N_total * sizeof(int));
    ds->b_all = malloc((size_t)ds->N_total * sizeof(int));
    ds->y_all = malloc((size_t)ds->N_total * sizeof(int));

    int idx = 0;
    for (int a = 0; a < V; a++) {
        for (int b = 0; b < V; b++) {
            ds->a_all[idx] = a;
            ds->b_all[idx] = b;
            if (g->mode == MODE_ADD) {
                ds->y_all[idx] = (a + b) % V;
            } else {
                ds->y_all[idx] = (((a + 1) * (b + 1)) % PRIME_P) - 1;
            }
            perm[idx] = idx;
            idx++;
        }
    }

    Rng rng;
    rng_seed(&rng, seed + 1000003ULL);
    for (int i = ds->N_total - 1; i > 0; i--) {
        int j = (int)(rng_next(&rng) % (uint64_t)(i + 1));
        int tmp = perm[i];
        perm[i] = perm[j];
        perm[j] = tmp;
    }

    ds->a_train = malloc((size_t)ds->N_train * sizeof(int));
    ds->b_train = malloc((size_t)ds->N_train * sizeof(int));
    ds->y_train = malloc((size_t)ds->N_train * sizeof(int));
    ds->a_test = malloc((size_t)ds->N_test * sizeof(int));
    ds->b_test = malloc((size_t)ds->N_test * sizeof(int));
    ds->y_test = malloc((size_t)ds->N_test * sizeof(int));

    for (int i = 0; i < ds->N_train; i++) {
        int p = perm[i];
        ds->a_train[i] = ds->a_all[p];
        ds->b_train[i] = ds->b_all[p];
        ds->y_train[i] = ds->y_all[p];
    }
    for (int i = 0; i < ds->N_test; i++) {
        int p = perm[ds->N_train + i];
        ds->a_test[i] = ds->a_all[p];
        ds->b_test[i] = ds->b_all[p];
        ds->y_test[i] = ds->y_all[p];
    }
    free(perm);
}

static void free_dataset(Dataset *ds) {
    free(ds->a_all); free(ds->b_all); free(ds->y_all);
    free(ds->a_train); free(ds->b_train); free(ds->y_train);
    free(ds->a_test); free(ds->b_test); free(ds->y_test);
}

/* ---------- 1-Hidden-Layer ReLU MLP ---------- */

typedef struct {
    int V, H, n_params;
    float *Wa, *Wb, *Wout;
    float *dWa, *dWb, *dWout;
    double *mWa, *mWb, *mWout;
    double *vWa, *vWb, *vWout;
    /* Scratch buffers sized to max_N */
    int max_N;
    float *Z, *Hact, *Logits, *dLogits, *dH;
} MLP;

static void init_mlp(MLP *m, int V, int H, int max_N, uint64_t seed) {
    m->V = V;
    m->H = H;
    m->max_N = max_N;
    size_t sz_emb = (size_t)V * H;
    m->n_params = 2 * V * H + H * V;

    m->Wa = malloc(sz_emb * sizeof(float));
    m->Wb = malloc(sz_emb * sizeof(float));
    m->Wout = malloc(sz_emb * sizeof(float));
    m->dWa = malloc(sz_emb * sizeof(float));
    m->dWb = malloc(sz_emb * sizeof(float));
    m->dWout = malloc(sz_emb * sizeof(float));
    m->mWa = calloc(sz_emb, sizeof(double));
    m->mWb = calloc(sz_emb, sizeof(double));
    m->mWout = calloc(sz_emb, sizeof(double));
    m->vWa = calloc(sz_emb, sizeof(double));
    m->vWb = calloc(sz_emb, sizeof(double));
    m->vWout = calloc(sz_emb, sizeof(double));

    m->Z = malloc((size_t)max_N * H * sizeof(float));
    m->Hact = malloc((size_t)max_N * H * sizeof(float));
    m->Logits = malloc((size_t)max_N * V * sizeof(float));
    m->dLogits = malloc((size_t)max_N * V * sizeof(float));
    m->dH = malloc((size_t)max_N * H * sizeof(float));

    Rng rng;
    rng_seed(&rng, seed);
    float lim_emb = 1.0f / sqrtf(2.0f * (float)V);
    float lim_out = 1.0f / sqrtf((float)H);
    for (size_t i = 0; i < sz_emb; i++) {
        m->Wa[i] = rng_uniform_range(&rng, -lim_emb, lim_emb);
        m->Wb[i] = rng_uniform_range(&rng, -lim_emb, lim_emb);
        m->Wout[i] = rng_uniform_range(&rng, -lim_out, lim_out);
    }
}

static void free_mlp(MLP *m) {
    free(m->Wa); free(m->Wb); free(m->Wout);
    free(m->dWa); free(m->dWb); free(m->dWout);
    free(m->mWa); free(m->mWb); free(m->mWout);
    free(m->vWa); free(m->vWb); free(m->vWout);
    free(m->Z); free(m->Hact); free(m->Logits);
    free(m->dLogits); free(m->dH);
}

static void forward_eval(MLP *m, ActMode act, const float *Wa, const float *Wb, const float *Wout,
                         const int *a, const int *b, const int *y, int N,
                         int compute_grad, double *loss_out, double *acc_out) {
    int V = m->V;
    int H = m->H;
    float *Z = m->Z;
    float *Hact = m->Hact;
    float *Logits = m->Logits;

    for (int n = 0; n < N; n++) {
        const float *wa = Wa + (size_t)a[n] * H;
        const float *wb = Wb + (size_t)b[n] * H;
        float *z = Z + (size_t)n * H;
        float *h = Hact + (size_t)n * H;
        for (int j = 0; j < H; j++) {
            float v = wa[j] + wb[j];
            z[j] = v;
            h[j] = (act == ACT_QUAD) ? (v * v) : ((v > 0.0f) ? v : 0.0f);
        }
    }

    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                N, V, H, 1.0f, Hact, H, Wout, V, 0.0f, Logits, V);

    double total_loss = 0.0;
    int correct = 0;
    double inv_N = 1.0 / (double)N;

    for (int n = 0; n < N; n++) {
        const float *row = Logits + (size_t)n * V;
        double mx = (double)row[0];
        int argmx = 0;
        for (int c = 1; c < V; c++) {
            double v = (double)row[c];
            if (v > mx) {
                mx = v;
                argmx = c;
            }
        }
        if (argmx == y[n]) correct++;

        double sum_exp = 0.0;
        double exps[MAX_V];
        for (int c = 0; c < V; c++) {
            double e = exp((double)row[c] - mx);
            exps[c] = e;
            sum_exp += e;
        }
        double inv_sum = 1.0 / sum_exp;
        double p_true = exps[y[n]] * inv_sum;
        total_loss += -log(p_true > 1e-30 ? p_true : 1e-30);

        if (compute_grad) {
            float *drow = m->dLogits + (size_t)n * V;
            for (int c = 0; c < V; c++) {
                double p = exps[c] * inv_sum;
                double target = (c == y[n]) ? 1.0 : 0.0;
                drow[c] = (float)((p - target) * inv_N);
            }
        }
    }

    *loss_out = total_loss * inv_N;
    *acc_out = (double)correct * inv_N;
}

static void backward_and_step(MLP *m, ActMode act, const int *a, const int *b, int N,
                              int step, double lr, double wd, OptMode opt) {
    int V = m->V;
    int H = m->H;
    size_t sz = (size_t)V * H;

    /* dWout = Hact^T * dLogits */
    cblas_sgemm(CblasRowMajor, CblasTrans, CblasNoTrans,
                H, V, N, 1.0f, m->Hact, H, m->dLogits, V, 0.0f, m->dWout, V);

    /* dH = dLogits * Wout^T */
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans,
                N, H, V, 1.0f, m->dLogits, V, m->Wout, V, 0.0f, m->dH, H);

    /* Zero dWa, dWb and scatter-add masked dH */
    memset(m->dWa, 0, sz * sizeof(float));
    memset(m->dWb, 0, sz * sizeof(float));

    for (int n = 0; n < N; n++) {
        const float *z = m->Z + (size_t)n * H;
        const float *dh = m->dH + (size_t)n * H;
        float *dwa = m->dWa + (size_t)a[n] * H;
        float *dwb = m->dWb + (size_t)b[n] * H;
        for (int j = 0; j < H; j++) {
            float dz = (act == ACT_QUAD) ? (2.0f * z[j] * dh[j]) : ((z[j] > 0.0f) ? dh[j] : 0.0f);
            dwa[j] += dz;
            dwb[j] += dz;
        }
    }

    float *params[3] = {m->Wa, m->Wb, m->Wout};
    const float *grads[3] = {m->dWa, m->dWb, m->dWout};
    double *ms[3] = {m->mWa, m->mWb, m->mWout};
    double *vs[3] = {m->vWa, m->vWb, m->vWout};

    if (opt == OPT_SGD_MOM) {
        const double mu = 0.9;
        for (int p = 0; p < 3; p++) {
            float *W = params[p];
            const float *G = grads[p];
            double *M = ms[p];
            for (size_t i = 0; i < sz; i++) {
                double gval = (double)G[i] + wd * (double)W[i];
                double vel = mu * M[i] + gval;
                M[i] = vel;
                W[i] = (float)((double)W[i] - lr * vel);
            }
        }
    } else {
        /* Full-batch Decoupled AdamW */
        const double beta1 = 0.9;
        const double beta2 = 0.98;
        const double eps = 1e-8;
        double bc1 = 1.0 - pow(beta1, (double)step);
        double bc2 = 1.0 - pow(beta2, (double)step);
        double decay = 1.0 - lr * wd;

        for (int p = 0; p < 3; p++) {
            float *W = params[p];
            const float *G = grads[p];
            double *M = ms[p];
            double *VV = vs[p];
            for (size_t i = 0; i < sz; i++) {
                double gval = (double)G[i];
                double mi = beta1 * M[i] + (1.0 - beta1) * gval;
                double vi = beta2 * VV[i] + (1.0 - beta2) * gval * gval;
                M[i] = mi;
                VV[i] = vi;
                double mhat = mi / bc1;
                double vhat = vi / bc2;
                double w = (double)W[i] * decay - lr * mhat / (sqrt(vhat) + eps);
                W[i] = (float)w;
            }
        }
    }
}

static double weight_l2_norm(const MLP *m) {
    size_t sz = (size_t)m->V * m->H;
    double s = 0.0;
    for (size_t i = 0; i < sz; i++) {
        double a = m->Wa[i], b = m->Wb[i], o = m->Wout[i];
        s += a * a + b * b + o * o;
    }
    return sqrt(s);
}

static void compute_combined_spectrum(const GroupDFT *g, const MLP *m, const int *order,
                                      SpecMetrics *out_comb, double *per_neuron_wa) {
    double pa[MAX_K + 1], pb[MAX_K + 1], po[MAX_K + 1];
    SpecMetrics sa, sb, so;
    compute_spectrum(g, m->Wa, m->H, 0, order, pa, per_neuron_wa);
    compute_spectrum(g, m->Wb, m->H, 0, order, pb, NULL);
    compute_spectrum(g, m->Wout, m->H, 1, order, po, NULL);
    summarize_spectrum(pa, g->K_max, &sa);
    summarize_spectrum(pb, g->K_max, &sb);
    summarize_spectrum(po, g->K_max, &so);

    double comb[MAX_K + 1];
    comb[0] = 0.0;
    for (int k = 1; k <= g->K_max; k++) {
        comb[k] = (sa.norm_power[k] + sb.norm_power[k] + so.norm_power[k]) / 3.0;
    }
    summarize_spectrum(comb, g->K_max, out_comb);
}

/* ---------- Experiment Recording Structures ---------- */

typedef struct {
    int epoch;
    double train_loss, test_loss;
    double train_acc, test_acc;
    double weight_norm;
    double top5_energy, gini, n_eff;
    double dlog_top5_energy; /* used in MODE_MUL */
    double lin_purity, dlog_purity;
} TrajPoint;

typedef struct {
    int epoch;
    double spectrum[MAX_K + 1];
} SpecSnap;

typedef struct {
    int neuron_idx;
    int dom_freq;
    double purity;
    double norm;
    float weights[MAX_V];
} NeuronInfo;

typedef struct {
    int ranked_freqs[MAX_K]; /* length K_max, 1-indexed freqs sorted desc by combined power */
    double keep_top_k_acc[MAX_K + 1];
    double keep_top_k_loss[MAX_K + 1];
    double drop_top_k_acc[MAX_K + 1];
    double drop_top_k_loss[MAX_K + 1];
    double rand_keep_k_acc[13]; /* 1..12 */
    double rand_keep_k_loss[13];
    double loo_acc[MAX_K + 1];  /* 1..K_max */
    double loo_loss[MAX_K + 1];
} AblationResult;

typedef struct {
    int epoch_count;
    int t_mem, t_spec50, t_pur50, t_grok50, t_grok95;
    double final_train_acc, final_test_acc;
    double final_top5_energy, final_dlog_top5_energy;
    double final_lin_purity, final_dlog_purity;
    double final_weight_norm;
    int n_traj;
    TrajPoint traj[MAX_TRAJ];
    int n_snaps;
    SpecSnap snaps[MAX_SNAPS];
    SpecMetrics final_spec;
    SpecMetrics final_dlog_spec;
    AblationResult abl;
    double logit_profile[MAX_V];
    double logit_amp[MAX_K + 1];
    NeuronInfo top_neurons[3];
    double mean_neuron_purity;
    int dom_freq_counts[MAX_K + 1];
} ExpResult;

static void sort_freqs_desc(int *freqs, int K_max, const double *scores) {
    for (int i = 0; i < K_max; i++) freqs[i] = i + 1;
    for (int i = 1; i < K_max; i++) {
        int key = freqs[i];
        double ks = scores[key];
        int j = i - 1;
        while (j >= 0 && (scores[freqs[j]] < ks || (scores[freqs[j]] == ks && freqs[j] > key))) {
            freqs[j + 1] = freqs[j];
            j--;
        }
        freqs[j + 1] = key;
    }
}

static void run_ablation(const GroupDFT *g, MLP *m, ActMode act, const Dataset *ds, const int *order,
                         const double *comb_power, AblationResult *res) {
    int V = g->V, H = m->H, K_max = g->K_max;
    size_t sz = (size_t)V * H;
    float *Wa_p = malloc(sz * sizeof(float));
    float *Wb_p = malloc(sz * sizeof(float));
    float *Wo_p = malloc(sz * sizeof(float));

    sort_freqs_desc(res->ranked_freqs, K_max, comb_power);

    int keep[MAX_K + 1];
    double loss, acc;

    /* 1. keep_top_k[0..K_max] */
    for (int K = 0; K <= K_max; K++) {
        memset(keep, 0, sizeof(keep));
        keep[0] = 1;
        for (int i = 0; i < K; i++) keep[res->ranked_freqs[i]] = 1;
        project_matrix_frequencies(g, m->Wa, H, 0, order, keep, Wa_p);
        project_matrix_frequencies(g, m->Wb, H, 0, order, keep, Wb_p);
        project_matrix_frequencies(g, m->Wout, H, 1, order, keep, Wo_p);
        forward_eval(m, act, Wa_p, Wb_p, Wo_p, ds->a_test, ds->b_test, ds->y_test, ds->N_test, 0, &loss, &acc);
        res->keep_top_k_acc[K] = acc;
        res->keep_top_k_loss[K] = loss;
    }

    /* 2. drop_top_k[0..K_max] */
    for (int K = 0; K <= K_max; K++) {
        for (int k = 0; k <= K_max; k++) keep[k] = 1;
        for (int i = 0; i < K; i++) keep[res->ranked_freqs[i]] = 0;
        project_matrix_frequencies(g, m->Wa, H, 0, order, keep, Wa_p);
        project_matrix_frequencies(g, m->Wb, H, 0, order, keep, Wb_p);
        project_matrix_frequencies(g, m->Wout, H, 1, order, keep, Wo_p);
        forward_eval(m, act, Wa_p, Wb_p, Wo_p, ds->a_test, ds->b_test, ds->y_test, ds->N_test, 0, &loss, &acc);
        res->drop_top_k_acc[K] = acc;
        res->drop_top_k_loss[K] = loss;
    }

    /* 3. random_keep_k[1..12] (mean over N_RANDOM_SUBSETS) */
    Rng rng;
    rng_seed(&rng, 987654321ULL + (uint64_t)g->mode * 997ULL);
    int pool[MAX_K];
    res->rand_keep_k_acc[0] = res->keep_top_k_acc[0];
    res->rand_keep_k_loss[0] = res->keep_top_k_loss[0];
    for (int K = 1; K <= 12; K++) {
        double sum_acc = 0.0, sum_loss = 0.0;
        for (int r = 0; r < N_RANDOM_SUBSETS; r++) {
            for (int i = 0; i < K_max; i++) pool[i] = i + 1;
            for (int i = 0; i < K; i++) {
                int j = i + (int)(rng_next(&rng) % (uint64_t)(K_max - i));
                int tmp = pool[i]; pool[i] = pool[j]; pool[j] = tmp;
            }
            memset(keep, 0, sizeof(keep));
            keep[0] = 1;
            for (int i = 0; i < K; i++) keep[pool[i]] = 1;
            project_matrix_frequencies(g, m->Wa, H, 0, order, keep, Wa_p);
            project_matrix_frequencies(g, m->Wb, H, 0, order, keep, Wb_p);
            project_matrix_frequencies(g, m->Wout, H, 1, order, keep, Wo_p);
            forward_eval(m, act, Wa_p, Wb_p, Wo_p, ds->a_test, ds->b_test, ds->y_test, ds->N_test, 0, &loss, &acc);
            sum_acc += acc;
            sum_loss += loss;
        }
        res->rand_keep_k_acc[K] = sum_acc / (double)N_RANDOM_SUBSETS;
        res->rand_keep_k_loss[K] = sum_loss / (double)N_RANDOM_SUBSETS;
    }

    /* 4. leave_one_out[1..K_max] */
    res->loo_acc[0] = res->keep_top_k_acc[K_max];
    res->loo_loss[0] = res->keep_top_k_loss[K_max];
    for (int fk = 1; fk <= K_max; fk++) {
        for (int k = 0; k <= K_max; k++) keep[k] = 1;
        keep[fk] = 0;
        project_matrix_frequencies(g, m->Wa, H, 0, order, keep, Wa_p);
        project_matrix_frequencies(g, m->Wb, H, 0, order, keep, Wb_p);
        project_matrix_frequencies(g, m->Wout, H, 1, order, keep, Wo_p);
        forward_eval(m, act, Wa_p, Wb_p, Wo_p, ds->a_test, ds->b_test, ds->y_test, ds->N_test, 0, &loss, &acc);
        res->loo_acc[fk] = acc;
        res->loo_loss[fk] = loss;
    }

    free(Wa_p);
    free(Wb_p);
    free(Wo_p);
}

static void compute_logit_interference(const GroupDFT *g, MLP *m, ActMode act, const Dataset *ds,
                                       double *profile_out, double *amp_out) {
    int V = g->V;
    int N = ds->N_total;
    double loss, acc;
    forward_eval(m, act, m->Wa, m->Wb, m->Wout, ds->a_all, ds->b_all, ds->y_all, N, 0, &loss, &acc);

    for (int d = 0; d < V; d++) profile_out[d] = 0.0;
    for (int n = 0; n < N; n++) {
        int py = g->dlog_of[ds->y_all[n]];
        const float *row = m->Logits + (size_t)n * V;
        for (int c = 0; c < V; c++) {
            int pc = g->dlog_of[c];
            int delta = (pc - py + V) % V;
            profile_out[delta] += (double)row[c];
        }
    }
    double inv_N = 1.0 / (double)N;
    for (int d = 0; d < V; d++) profile_out[d] *= inv_N;

    /* 1D cosine DFT so L(d) = sum_{k=0}^{K_max} A[k] * cos(2*pi*k*d/V) */
    int K_max = g->K_max;
    int k_pairs = (V - 1) / 2;
    double sum0 = 0.0;
    for (int d = 0; d < V; d++) sum0 += profile_out[d];
    amp_out[0] = sum0 / (double)V;
    for (int k = 1; k <= k_pairs; k++) {
        double s = 0.0;
        for (int d = 0; d < V; d++) {
            s += profile_out[d] * cos(2.0 * M_PI * (double)k * (double)d / (double)V);
        }
        amp_out[k] = (2.0 / (double)V) * s;
    }
    if (g->has_nyquist) {
        double s = 0.0;
        for (int d = 0; d < V; d++) {
            s += profile_out[d] * ((d % 2 == 0) ? 1.0 : -1.0);
        }
        amp_out[K_max] = s / (double)V;
    }
}

static double extract_top_neurons(const GroupDFT *g, const MLP *m, const double *per_neuron_wa,
                                  NeuronInfo top_out[3], int dom_counts[MAX_K + 1]) {
    int V = g->V, H = m->H, K_max = g->K_max;
    memset(dom_counts, 0, (MAX_K + 1) * sizeof(int));

    double score[HIDDEN_DIM];
    double purity[HIDDEN_DIM];
    double norms[HIDDEN_DIM];
    int dom_f[HIDDEN_DIM];
    int used[HIDDEN_DIM];
    memset(used, 0, sizeof(used));

    double max_norm = 0.0;
    for (int j = 0; j < H; j++) {
        const double *row = per_neuron_wa + j * (K_max + 1);
        double ac_sum = 0.0, best_p = -1.0;
        int best_k = 1;
        for (int k = 1; k <= K_max; k++) {
            ac_sum += row[k];
            if (row[k] > best_p) {
                best_p = row[k];
                best_k = k;
            }
        }
        double nrm = sqrt(ac_sum);
        double pur = (ac_sum > 1e-18) ? (best_p / ac_sum) : 0.0;
        norms[j] = nrm;
        if (nrm > max_norm) max_norm = nrm;
        purity[j] = pur;
        dom_f[j] = best_k;
        score[j] = pur * nrm;
        dom_counts[best_k]++;
    }

    double pur_sum = 0.0;
    int active_cnt = 0;
    double thresh = 0.01 * max_norm;
    for (int j = 0; j < H; j++) {
        if (norms[j] > thresh) {
            pur_sum += purity[j];
            active_cnt++;
        }
    }
    double mean_pur = (active_cnt > 0) ? (pur_sum / (double)active_cnt) : 0.0;

    for (int r = 0; r < 3; r++) {
        int best_j = 0;
        double best_sc = -1.0;
        for (int j = 0; j < H; j++) {
            if (used[j]) continue;
            if (score[j] > best_sc) {
                best_sc = score[j];
                best_j = j;
            }
        }
        used[best_j] = 1;
        top_out[r].neuron_idx = best_j;
        top_out[r].dom_freq = dom_f[best_j];
        top_out[r].purity = purity[best_j];
        top_out[r].norm = norms[best_j];
        /* Always export exact linear-order weights; UI can permute via dlog_order */
        for (int t = 0; t < V; t++) {
            top_out[r].weights[t] = m->Wa[t * H + best_j];
        }
    }
    return mean_pur;
}

static double compute_mean_purity_from_buf(const double *per_neuron_wa, int H, int K_max) {
    double norms[HIDDEN_DIM];
    double purity[HIDDEN_DIM];
    double max_norm = 0.0;
    for (int j = 0; j < H; j++) {
        const double *row = per_neuron_wa + j * (K_max + 1);
        double ac_sum = 0.0, best_p = -1.0;
        for (int k = 1; k <= K_max; k++) {
            ac_sum += row[k];
            if (row[k] > best_p) best_p = row[k];
        }
        double nrm = sqrt(ac_sum);
        norms[j] = nrm;
        if (nrm > max_norm) max_norm = nrm;
        purity[j] = (ac_sum > 1e-18) ? (best_p / ac_sum) : 0.0;
    }
    double pur_sum = 0.0;
    int active_cnt = 0;
    double thresh = 0.01 * max_norm;
    for (int j = 0; j < H; j++) {
        if (norms[j] > thresh) {
            pur_sum += purity[j];
            active_cnt++;
        }
    }
    return (active_cnt > 0) ? (pur_sum / (double)active_cnt) : 0.0;
}

static double compute_mean_purity(const GroupDFT *g, const MLP *m, const int *order) {
    double tmp_p[MAX_K + 1];
    double per_neuron_buf[HIDDEN_DIM * (MAX_K + 1)];
    compute_spectrum(g, m->Wa, m->H, 0, order, tmp_p, per_neuron_buf);
    return compute_mean_purity_from_buf(per_neuron_buf, m->H, g->K_max);
}

/* ---------- Full Experiment Runner ---------- */

static void run_experiment(GroupMode mode, ActMode act, OptMode opt, double alpha, double wd, double lr, int epochs,
                           uint64_t seed, int log_every, int record_details, ExpResult *res) {
    memset(res, 0, sizeof(*res));
    res->t_mem = -1;
    res->t_spec50 = -1;
    res->t_pur50 = -1;
    res->t_grok50 = -1;
    res->t_grok95 = -1;
    res->epoch_count = epochs;

    GroupDFT g;
    init_group_dft(&g, mode);
    Dataset ds;
    init_dataset(&ds, &g, alpha, seed);
    MLP m;
    init_mlp(&m, g.V, HIDDEN_DIM, ds.N_total, seed);

    const int *main_order = (mode == MODE_MUL) ? g.dlog_order : NULL;
    double *per_neuron_wa = record_details ? malloc((size_t)HIDDEN_DIM * (g.K_max + 1) * sizeof(double)) : NULL;

    /* Select ~30 evenly spaced snapshot epochs */
    int target_snaps = 30;
    int snap_interval = epochs / target_snaps;
    if (snap_interval < log_every) snap_interval = log_every;

    for (int ep = 0; ep <= epochs; ep++) {
        int do_log = (ep % log_every == 0) || (ep == epochs);
        double tr_loss = 0.0, tr_acc = 0.0;

        if (ep < epochs) {
            forward_eval(&m, act, m.Wa, m.Wb, m.Wout, ds.a_train, ds.b_train, ds.y_train,
                         ds.N_train, 1, &tr_loss, &tr_acc);
        } else {
            forward_eval(&m, act, m.Wa, m.Wb, m.Wout, ds.a_train, ds.b_train, ds.y_train,
                         ds.N_train, 0, &tr_loss, &tr_acc);
        }

        if (do_log) {
            double te_loss = 0.0, te_acc = 0.0;
            forward_eval(&m, act, m.Wa, m.Wb, m.Wout, ds.a_test, ds.b_test, ds.y_test,
                         ds.N_test, 0, &te_loss, &te_acc);
            double wnorm = weight_l2_norm(&m);
            SpecMetrics sm_lin, sm_dlog;
            compute_combined_spectrum(&g, &m, NULL, &sm_lin, NULL);
            double lin_pur = compute_mean_purity(&g, &m, NULL);
            double dlog_pur = lin_pur;
            if (mode == MODE_MUL) {
                compute_combined_spectrum(&g, &m, g.dlog_order, &sm_dlog, NULL);
                dlog_pur = compute_mean_purity(&g, &m, g.dlog_order);
            } else {
                sm_dlog = sm_lin;
            }

            SpecMetrics *sm_main = (mode == MODE_MUL) ? &sm_dlog : &sm_lin;
            double main_pur = (mode == MODE_MUL) ? dlog_pur : lin_pur;
            if (res->t_mem < 0 && tr_acc >= 0.99) res->t_mem = ep;
            if (res->t_spec50 < 0 && sm_main->top5_energy >= 0.50) res->t_spec50 = ep;
            if (res->t_pur50 < 0 && main_pur >= 0.50) res->t_pur50 = ep;
            if (res->t_grok50 < 0 && te_acc >= 0.50) res->t_grok50 = ep;
            if (res->t_grok95 < 0 && te_acc >= 0.95) res->t_grok95 = ep;

            if (record_details && res->n_traj < MAX_TRAJ) {
                TrajPoint *tp = &res->traj[res->n_traj++];
                tp->epoch = ep;
                tp->train_loss = tr_loss;
                tp->test_loss = te_loss;
                tp->train_acc = tr_acc;
                tp->test_acc = te_acc;
                tp->weight_norm = wnorm;
                tp->top5_energy = sm_lin.top5_energy;
                tp->gini = sm_main->gini;
                tp->n_eff = sm_main->n_eff;
                tp->dlog_top5_energy = sm_dlog.top5_energy;
                tp->lin_purity = lin_pur;
                tp->dlog_purity = dlog_pur;
            }

            if (record_details && res->n_snaps < MAX_SNAPS &&
                (ep == 0 || ep == epochs || (ep % snap_interval == 0))) {
                SpecSnap *sn = &res->snaps[res->n_snaps++];
                sn->epoch = ep;
                for (int k = 0; k <= g.K_max; k++) {
                    sn->spectrum[k] = sm_main->norm_power[k];
                }
            }

            res->final_train_acc = tr_acc;
            res->final_test_acc = te_acc;
            res->final_top5_energy = sm_lin.top5_energy;
            res->final_dlog_top5_energy = sm_dlog.top5_energy;
            res->final_lin_purity = lin_pur;
            res->final_dlog_purity = dlog_pur;
            res->mean_neuron_purity = main_pur;
            res->final_weight_norm = wnorm;
        }

        if (ep < epochs) {
            backward_and_step(&m, act, ds.a_train, ds.b_train, ds.N_train, ep + 1, lr, wd, opt);
        }
    }

    if (record_details) {
        compute_combined_spectrum(&g, &m, NULL, &res->final_spec,
                                  mode == MODE_ADD ? per_neuron_wa : NULL);
        if (mode == MODE_MUL) {
            compute_combined_spectrum(&g, &m, g.dlog_order, &res->final_dlog_spec, per_neuron_wa);
        } else {
            res->final_dlog_spec = res->final_spec;
        }
        const double *abl_spec = (mode == MODE_MUL) ? res->final_dlog_spec.norm_power : res->final_spec.norm_power;
        run_ablation(&g, &m, act, &ds, main_order, abl_spec, &res->abl);
        compute_logit_interference(&g, &m, act, &ds, res->logit_profile, res->logit_amp);
        res->mean_neuron_purity = extract_top_neurons(&g, &m, per_neuron_wa, res->top_neurons, res->dom_freq_counts);
        free(per_neuron_wa);
    }

    free_mlp(&m);
    free_dataset(&ds);
}

/* ---------- JSON Serialization ---------- */

static void write_double_arr(FILE *f, const double *arr, int start, int end, int prec) {
    fprintf(f, "[");
    for (int i = start; i <= end; i++) {
        if (i > start) fprintf(f, ",");
        double v = arr[i];
        if (!isfinite(v)) v = 0.0;
        fprintf(f, "%.*f", prec, v);
    }
    fprintf(f, "]");
}

static void write_int_arr(FILE *f, const int *arr, int start, int end) {
    fprintf(f, "[");
    for (int i = start; i <= end; i++) {
        if (i > start) fprintf(f, ",");
        fprintf(f, "%d", arr[i]);
    }
    fprintf(f, "]");
}

static void write_ablation_json(FILE *f, const AblationResult *a, int K_max) {
    fprintf(f, "{\n");
    fprintf(f, "      \"ranked_freqs\": ");
    write_int_arr(f, a->ranked_freqs, 0, K_max - 1);
    fprintf(f, ",\n      \"keep_top_k_acc\": ");
    write_double_arr(f, a->keep_top_k_acc, 0, K_max, 4);
    fprintf(f, ",\n      \"keep_top_k_loss\": ");
    write_double_arr(f, a->keep_top_k_loss, 0, K_max, 4);
    fprintf(f, ",\n      \"drop_top_k_acc\": ");
    write_double_arr(f, a->drop_top_k_acc, 0, K_max, 4);
    fprintf(f, ",\n      \"drop_top_k_loss\": ");
    write_double_arr(f, a->drop_top_k_loss, 0, K_max, 4);
    fprintf(f, ",\n      \"rand_keep_k_acc\": ");
    write_double_arr(f, a->rand_keep_k_acc, 0, 12, 4);
    fprintf(f, ",\n      \"rand_keep_k_loss\": ");
    write_double_arr(f, a->rand_keep_k_loss, 0, 12, 4);
    fprintf(f, ",\n      \"loo_acc\": ");
    write_double_arr(f, a->loo_acc, 1, K_max, 4);
    fprintf(f, ",\n      \"loo_loss\": ");
    write_double_arr(f, a->loo_loss, 1, K_max, 4);
    fprintf(f, "\n    }");
}

static void write_neurons_json(FILE *f, const NeuronInfo top[3], int V) {
    fprintf(f, "[");
    for (int r = 0; r < 3; r++) {
        if (r > 0) fprintf(f, ",");
        fprintf(f, "{\"idx\":%d,\"dom_freq\":%d,\"purity\":%.4f,\"norm\":%.4f,\"weights\":[",
                top[r].neuron_idx, top[r].dom_freq, top[r].purity, top[r].norm);
        for (int t = 0; t < V; t++) {
            if (t > 0) fprintf(f, ",");
            fprintf(f, "%.4f", (double)top[r].weights[t]);
        }
        fprintf(f, "]}");
    }
    fprintf(f, "]");
}

static void write_exp_details(FILE *f, const ExpResult *r, const GroupDFT *g, int is_mul) {
    int K_max = g->K_max;
    fprintf(f, "    \"V\": %d, \"K_max\": %d, \"epochs\": %d,\n", g->V, K_max, r->epoch_count);
    fprintf(f, "    \"t_mem\": %d, \"t_spec50\": %d, \"t_pur50\": %d, \"t_grok50\": %d, \"t_grok95\": %d,\n",
            r->t_mem, r->t_spec50, r->t_pur50, r->t_grok50, r->t_grok95);
    fprintf(f, "    \"lead_time\": %d,\n",
            (r->t_grok50 >= 0 && r->t_pur50 >= 0) ? (r->t_grok50 - r->t_pur50) : -99999);
    fprintf(f, "    \"final_train_acc\": %.4f, \"final_test_acc\": %.4f,\n",
            r->final_train_acc, r->final_test_acc);
    fprintf(f, "    \"final_weight_norm\": %.4f,\n", r->final_weight_norm);
    fprintf(f, "    \"final_top5_energy\": %.4f, \"final_dlog_top5_energy\": %.4f,\n",
            r->final_top5_energy, r->final_dlog_top5_energy);
    fprintf(f, "    \"final_lin_purity\": %.4f, \"final_dlog_purity\": %.4f,\n",
            r->final_lin_purity, r->final_dlog_purity);
    fprintf(f, "    \"mean_neuron_purity\": %.4f,\n", r->mean_neuron_purity);

    /* Trajectory arrays (compact columnar format) */
    fprintf(f, "    \"traj\": {\n");
    fprintf(f, "      \"epoch\": [");
    for (int i = 0; i < r->n_traj; i++) fprintf(f, "%s%d", i ? "," : "", r->traj[i].epoch);
    fprintf(f, "],\n      \"train_acc\": [");
    for (int i = 0; i < r->n_traj; i++) fprintf(f, "%s%.4f", i ? "," : "", r->traj[i].train_acc);
    fprintf(f, "],\n      \"test_acc\": [");
    for (int i = 0; i < r->n_traj; i++) fprintf(f, "%s%.4f", i ? "," : "", r->traj[i].test_acc);
    fprintf(f, "],\n      \"train_loss\": [");
    for (int i = 0; i < r->n_traj; i++) fprintf(f, "%s%.4f", i ? "," : "", r->traj[i].train_loss);
    fprintf(f, "],\n      \"test_loss\": [");
    for (int i = 0; i < r->n_traj; i++) fprintf(f, "%s%.4f", i ? "," : "", r->traj[i].test_loss);
    fprintf(f, "],\n      \"weight_norm\": [");
    for (int i = 0; i < r->n_traj; i++) fprintf(f, "%s%.4f", i ? "," : "", r->traj[i].weight_norm);
    fprintf(f, "],\n      \"top5_energy\": [");
    for (int i = 0; i < r->n_traj; i++) fprintf(f, "%s%.4f", i ? "," : "", r->traj[i].top5_energy);
    fprintf(f, "],\n      \"lin_purity\": [");
    for (int i = 0; i < r->n_traj; i++) fprintf(f, "%s%.4f", i ? "," : "", r->traj[i].lin_purity);
    if (is_mul) {
        fprintf(f, "],\n      \"dlog_top5_energy\": [");
        for (int i = 0; i < r->n_traj; i++) fprintf(f, "%s%.4f", i ? "," : "", r->traj[i].dlog_top5_energy);
        fprintf(f, "],\n      \"dlog_purity\": [");
        for (int i = 0; i < r->n_traj; i++) fprintf(f, "%s%.4f", i ? "," : "", r->traj[i].dlog_purity);
    }
    fprintf(f, "],\n      \"gini\": [");
    for (int i = 0; i < r->n_traj; i++) fprintf(f, "%s%.4f", i ? "," : "", r->traj[i].gini);
    fprintf(f, "],\n      \"n_eff\": [");
    for (int i = 0; i < r->n_traj; i++) fprintf(f, "%s%.3f", i ? "," : "", r->traj[i].n_eff);
    fprintf(f, "]\n    },\n");

    /* Spectrum snapshots */
    fprintf(f, "    \"snaps\": [");
    for (int s = 0; s < r->n_snaps; s++) {
        if (s > 0) fprintf(f, ",");
        fprintf(f, "{\"ep\":%d,\"p\":", r->snaps[s].epoch);
        write_double_arr(f, r->snaps[s].spectrum, 1, K_max, 4);
        fprintf(f, "}");
    }
    fprintf(f, "],\n");

    fprintf(f, "    \"final_spectrum\": ");
    write_double_arr(f, r->final_spec.norm_power, 1, K_max, 4);
    if (is_mul) {
        fprintf(f, ",\n    \"final_dlog_spectrum\": ");
        write_double_arr(f, r->final_dlog_spec.norm_power, 1, K_max, 4);
        fprintf(f, ",\n    \"dlog_order\": ");
        write_int_arr(f, g->dlog_order, 0, g->V - 1);
    }
    fprintf(f, ",\n    \"logit_profile\": ");
    write_double_arr(f, r->logit_profile, 0, g->V - 1, 4);
    fprintf(f, ",\n    \"logit_amp\": ");
    write_double_arr(f, r->logit_amp, 0, K_max, 4);
    fprintf(f, ",\n    \"dom_freq_counts\": ");
    write_int_arr(f, r->dom_freq_counts, 1, K_max);
    fprintf(f, ",\n    \"top_neurons\": ");
    write_neurons_json(f, r->top_neurons, g->V);
    fprintf(f, ",\n    \"ablation\": ");
    write_ablation_json(f, &r->abl, K_max);
    fprintf(f, "\n");
}

/* ---------- Threaded Job Execution ---------- */

typedef struct {
    GroupMode mode;
    ActMode act;
    OptMode opt;
    double alpha;
    double wd;
    double lr;
    int epochs;
    uint64_t seed;
    int log_every;
    int record_details;
    ExpResult *out;
} JobArgs;

static void *job_worker(void *arg) {
    JobArgs *j = (JobArgs *)arg;
    run_experiment(j->mode, j->act, j->opt, j->alpha, j->wd, j->lr, j->epochs, j->seed,
                   j->log_every, j->record_details, j->out);
    return NULL;
}

/* ---------- Main ---------- */

int main(int argc, char **argv) {
    /* Verify DFT & group bijection invariants at startup */
    self_check_dft(MODE_ADD);
    self_check_dft(MODE_MUL);
    printf("[ok] Parseval, inverse-DFT, and primitive-root (g=%d mod %d) self-checks passed.\n",
           PRIMITIVE_ROOT, PRIME_P);

    if (argc >= 2 && strcmp(argv[1], "--probe-compare") == 0) {
        typedef struct {
            const char *name;
            ActMode act;
            OptMode opt;
            double lr;
            int epochs;
            double wd;
        } Cfg;
        const Cfg cfgs[12] = {
            {"RELU+AW wd=0.5",  ACT_RELU, OPT_ADAMW,   0.01, 6000, 0.5},
            {"RELU+AW wd=0.8",  ACT_RELU, OPT_ADAMW,   0.01, 6000, 0.8},
            {"RELU+AW wd=1.0",  ACT_RELU, OPT_ADAMW,   0.01, 6000, 1.0},
            {"RELU+AW wd=1.2",  ACT_RELU, OPT_ADAMW,   0.01, 6000, 1.2},
            {"QUAD+AW wd=0.5",  ACT_QUAD, OPT_ADAMW,   0.01, 4000, 0.5},
            {"QUAD+AW wd=1.0",  ACT_QUAD, OPT_ADAMW,   0.01, 4000, 1.0},
            {"QUAD+AW wd=1.5",  ACT_QUAD, OPT_ADAMW,   0.01, 4000, 1.5},
            {"QUAD+AW wd=2.0",  ACT_QUAD, OPT_ADAMW,   0.01, 4000, 2.0},
            {"QUAD+SG wd=5e-4", ACT_QUAD, OPT_SGD_MOM, 0.2,  4000, 5e-4},
            {"QUAD+SG wd=2e-3", ACT_QUAD, OPT_SGD_MOM, 0.2,  4000, 2e-3},
            {"QUAD+SG wd=5e-3", ACT_QUAD, OPT_SGD_MOM, 0.2,  4000, 5e-3},
            {"QUAD+SG wd=1e-2", ACT_QUAD, OPT_SGD_MOM, 0.2,  4000, 1e-2},
        };
        double t0 = now_sec();
        JobArgs args[24];
        pthread_t th[24];
        for (int i = 0; i < 12; i++) {
            args[i]      = (JobArgs){MODE_ADD, cfgs[i].act, cfgs[i].opt, 0.40, cfgs[i].wd, cfgs[i].lr, cfgs[i].epochs, 42ULL, 25, 1, calloc(1, sizeof(ExpResult))};
            args[12 + i] = (JobArgs){MODE_MUL, cfgs[i].act, cfgs[i].opt, 0.40, cfgs[i].wd, cfgs[i].lr, cfgs[i].epochs, 42ULL, 25, 1, calloc(1, sizeof(ExpResult))};
        }
        for (int base = 0; base < 24; base += 8) {
            int cnt = (base + 8 <= 24) ? 8 : (24 - base);
            for (int t = 0; t < cnt; t++) pthread_create(&th[base + t], NULL, job_worker, &args[base + t]);
            for (int t = 0; t < cnt; t++) pthread_join(th[base + t], NULL);
        }
        printf("\n[probe-compare] 12 configs x {ADD, MUL} alpha=0.40 (total %.2fs)\n", now_sec() - t0);
        printf("%-16s | ADD test  Tmem  Tp50  Tg95  top5   pur keep5 drop5 | MUL test  Tg95 l_pur d_pur l_t5  d_t5\n", "config");
        for (int i = 0; i < 12; i++) {
            ExpResult *a = args[i].out;
            ExpResult *m = args[12 + i].out;
            printf("%-16s | %6.4f %5d %5d %5d %5.3f %5.3f %5.3f %5.3f | %6.4f %5d %5.3f %5.3f %5.3f %5.3f\n",
                   cfgs[i].name,
                   a->final_test_acc, a->t_mem, a->t_pur50, a->t_grok95,
                   a->final_top5_energy, a->final_lin_purity,
                   a->abl.keep_top_k_acc[5], a->abl.drop_top_k_acc[5],
                   m->final_test_acc, m->t_grok95,
                   m->final_lin_purity, m->final_dlog_purity,
                   m->final_top5_energy, m->final_dlog_top5_energy);
        }
        for (int i = 0; i < 24; i++) free(args[i].out);
        return 0;
    }

    if (argc >= 2 && strcmp(argv[1], "--run-all") == 0) {
        if (argc < 7) {
            printf("Usage: %s --run-all <relu|quad> <adamw|sgd> <lr> <epochs> <wd>\n", argv[0]);
            return 1;
        }
        ActMode act_main = (strcmp(argv[2], "quad") == 0) ? ACT_QUAD : ACT_RELU;
        OptMode opt_main = (strcmp(argv[3], "sgd") == 0) ? OPT_SGD_MOM : OPT_ADAMW;
        double lr = atof(argv[4]);
        int epochs = atoi(argv[5]);
        double wd_main = atof(argv[6]);
        const char *act_str = (act_main == ACT_QUAD) ? "quad" : "relu";
        const char *opt_str = (opt_main == OPT_SGD_MOM) ? "sgd_mom_l2" : "adamw";
        const char *out_path = "results.json";
        double t_start = now_sec();

        GroupDFT g_add, g_mul;
        init_group_dft(&g_add, MODE_ADD);
        init_group_dft(&g_mul, MODE_MUL);

        /* Companion reference run with the opposite activation (best from --probe-compare) */
        ActMode alt_act = (act_main == ACT_QUAD) ? ACT_RELU : ACT_QUAD;
        OptMode alt_opt = OPT_ADAMW;
        double alt_lr = 0.01;
        int alt_epochs = (alt_act == ACT_QUAD) ? 1500 : 6000;
        double alt_wd = (alt_act == ACT_QUAD) ? 1.0 : 0.8;

        printf("[1/2] Running Exp 1/2 (ADD), Exp 4 (MUL) [%s+%s wd=%.5g lr=%.4g ep=%d], + alt_ref...\n",
               act_str, opt_str, wd_main, lr, epochs);
        double t0 = now_sec();
        ExpResult *exp_add = calloc(1, sizeof(ExpResult));
        ExpResult *exp_mul = calloc(1, sizeof(ExpResult));
        ExpResult *alt_ref = calloc(1, sizeof(ExpResult));
        int log_main = (epochs <= 2000) ? 10 : 25;
        JobArgs j_add = {MODE_ADD, act_main, opt_main, 0.40, wd_main, lr, epochs, 42ULL, log_main, 1, exp_add};
        JobArgs j_mul = {MODE_MUL, act_main, opt_main, 0.40, wd_main, lr, epochs, 42ULL, log_main, 1, exp_mul};
        JobArgs j_alt = {MODE_ADD, alt_act, alt_opt, 0.40, alt_wd, alt_lr, alt_epochs, 42ULL, 50, 1, alt_ref};
        pthread_t th_add, th_mul, th_alt;
        pthread_create(&th_add, NULL, job_worker, &j_add);
        pthread_create(&th_mul, NULL, job_worker, &j_mul);
        pthread_create(&th_alt, NULL, job_worker, &j_alt);
        pthread_join(th_add, NULL);
        pthread_join(th_mul, NULL);
        pthread_join(th_alt, NULL);
        printf("      ADD done | T_mem=%d T_p50=%d T_g50=%d T_g95=%d test=%.4f top5=%.4f pur=%.4f\n",
               exp_add->t_mem, exp_add->t_pur50, exp_add->t_grok50,
               exp_add->t_grok95, exp_add->final_test_acc, exp_add->final_top5_energy,
               exp_add->final_lin_purity);
        printf("      MUL done | T_mem=%d T_p50(dlog)=%d T_g95=%d test=%.4f lin_p=%.4f dlog_p=%.4f lin_t5=%.4f dlog_t5=%.4f\n",
               exp_mul->t_mem, exp_mul->t_pur50, exp_mul->t_grok95,
               exp_mul->final_test_acc, exp_mul->final_lin_purity, exp_mul->final_dlog_purity,
               exp_mul->final_top5_energy, exp_mul->final_dlog_top5_energy);
        printf("      alt_ref (%s) | test=%.4f top5=%.4f n_eff=%.2f pur=%.4f keep5=%.4f drop5=%.4f (%.2fs)\n",
               alt_act == ACT_QUAD ? "quad" : "relu",
               alt_ref->final_test_acc, alt_ref->final_top5_energy, alt_ref->final_spec.n_eff,
               alt_ref->final_lin_purity, alt_ref->abl.keep_top_k_acc[5], alt_ref->abl.drop_top_k_acc[5],
               now_sec() - t0);

        /* Exp 3: Phase Diagram Sweep (8 alphas x 7 wds = 56 runs, 8 threads) */
        const double alphas[8] = {0.20, 0.25, 0.30, 0.35, 0.40, 0.50, 0.60, 0.70};
        const double wds[7] = {0.0, 0.1, 0.25, 0.5, 1.0, 1.5, 2.5};
        ExpResult *grid_res[8][7];
        printf("[2/2] Running Exp 3 (8x7 phase diagram, 56 runs, 8 threads, epochs=%d)...\n", epochs);
        t0 = now_sec();
        JobArgs jobs[56];
        pthread_t threads[56];
        for (int ia = 0; ia < 8; ia++) {
            for (int iw = 0; iw < 7; iw++) {
                int k = ia * 7 + iw;
                grid_res[ia][iw] = calloc(1, sizeof(ExpResult));
                jobs[k] = (JobArgs){MODE_ADD, act_main, opt_main, alphas[ia], wds[iw], lr, epochs, 42ULL, 25, 0, grid_res[ia][iw]};
            }
        }
        for (int base = 0; base < 56; base += 8) {
            int count = (base + 8 <= 56) ? 8 : (56 - base);
            for (int t = 0; t < count; t++) pthread_create(&threads[base + t], NULL, job_worker, &jobs[base + t]);
            for (int t = 0; t < count; t++) pthread_join(threads[base + t], NULL);
            printf("      batch %d/%d done (elapsed %.1fs)\n", base + count, 56, now_sec() - t0);
        }

        /* Write JSON */
        FILE *f = fopen(out_path, "w");
        assert(f != NULL);
        fprintf(f, "{\n");
        fprintf(f, "  \"meta\": {\"prime\":%d,\"primitive_root\":%d,\"hidden_dim\":%d,\"act\":\"%s\",\"optimizer\":\"%s\",\"lr\":%.6g,\"wd\":%.6g,\"alpha\":0.40,\"epochs\":%d,\"seed\":42,\"elapsed_sec\":%.2f},\n",
                PRIME_P, PRIMITIVE_ROOT, HIDDEN_DIM, act_str, opt_str, lr, wd_main, epochs, now_sec() - t_start);
        fprintf(f, "  \"alt_ref\": {\"act\":\"%s\",\"optimizer\":\"%s\",\"lr\":%.6g,\"wd\":%.6g,\"epochs\":%d,\"final_test_acc\":%.4f,\"final_top5_energy\":%.4f,\"n_eff\":%.2f,\"mean_neuron_purity\":%.4f,\"final_weight_norm\":%.3f,\"keep_top5_acc\":%.4f,\"drop_top5_acc\":%.4f},\n",
                alt_act == ACT_QUAD ? "quad" : "relu",
                alt_opt == OPT_SGD_MOM ? "sgd_mom_l2" : "adamw",
                alt_lr, alt_wd, alt_epochs,
                alt_ref->final_test_acc, alt_ref->final_top5_energy, alt_ref->final_spec.n_eff,
                alt_ref->final_lin_purity, alt_ref->final_weight_norm,
                alt_ref->abl.keep_top_k_acc[5], alt_ref->abl.drop_top_k_acc[5]);
        fprintf(f, "  \"exp1_add\": {\n");
        write_exp_details(f, exp_add, &g_add, 0);
        fprintf(f, "  },\n");
        fprintf(f, "  \"exp4_mul\": {\n");
        write_exp_details(f, exp_mul, &g_mul, 1);
        fprintf(f, "  },\n");
        fprintf(f, "  \"exp3_phase\": {\n");
        fprintf(f, "    \"alphas\": [0.20,0.25,0.30,0.35,0.40,0.50,0.60,0.70],\n");
        fprintf(f, "    \"wds\": [");
        for (int iw = 0; iw < 7; iw++) fprintf(f, "%s%.6g", iw ? "," : "", wds[iw]);
        fprintf(f, "],\n    \"epochs\": %d,\n", epochs);
        fprintf(f, "    \"cells\": [\n");
        for (int ia = 0; ia < 8; ia++) {
            fprintf(f, "      [");
            for (int iw = 0; iw < 7; iw++) {
                ExpResult *cr = grid_res[ia][iw];
                int delay = (cr->t_grok95 >= 0 && cr->t_mem >= 0) ? (cr->t_grok95 - cr->t_mem) : -1;
                if (iw > 0) fprintf(f, ",");
                fprintf(f, "{\"tr\":%.4f,\"te\":%.4f,\"tm\":%d,\"tg\":%d,\"d\":%d,\"t5\":%.4f,\"pur\":%.4f,\"wn\":%.3f}",
                        cr->final_train_acc, cr->final_test_acc, cr->t_mem, cr->t_grok95,
                        delay, cr->final_top5_energy, cr->final_lin_purity, cr->final_weight_norm);
                free(cr);
            }
            fprintf(f, "]%s\n", (ia < 7) ? "," : "");
        }
        fprintf(f, "    ]\n");
        fprintf(f, "  }\n");
        fprintf(f, "}\n");
        fclose(f);
        free(exp_add);
        free(exp_mul);
        free(alt_ref);
        printf("[ok] Wrote %s in %.2fs total.\n", out_path, now_sec() - t_start);
        return 0;
    }

    printf("Usage: %s --probe-compare | --run-all <relu|quad> <adamw|sgd> <lr> <epochs> <wd>\n", argv[0]);
    return 1;
}
