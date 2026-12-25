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
#define K_MAX (PRIME_P / 2)
#define MAX_H 256

typedef enum {
    ACT_RELU = 0,
    ACT_QUAD = 1
} ActMode;

/* ---------- Deterministic PRNG (xoshiro256** + splitmix64) ---------- */

typedef struct { uint64_t s[4]; } Rng;

static uint64_t splitmix64(uint64_t *x) {
    uint64_t z = (*x += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static void rng_seed(Rng *r, uint64_t seed) {
    uint64_t x = seed;
    for (int i = 0; i < 4; i++) r->s[i] = splitmix64(&x);
}

static uint64_t rotl64(uint64_t x, int k) { return (x << k) | (x >> (64 - k)); }

static uint64_t rng_next(Rng *r) {
    uint64_t res = rotl64(r->s[1] * 5ULL, 7) * 9ULL;
    uint64_t t = r->s[1] << 17;
    r->s[2] ^= r->s[0]; r->s[3] ^= r->s[1];
    r->s[1] ^= r->s[2]; r->s[0] ^= r->s[3];
    r->s[2] ^= t;       r->s[3] = rotl64(r->s[3], 45);
    return res;
}

static double rng_uniform(Rng *r) {
    return (double)(rng_next(r) >> 11) * (1.0 / 9007199254740992.0);
}

static float rng_uniform_range(Rng *r, float lo, float hi) {
    return (float)(lo + (hi - lo) * rng_uniform(r));
}

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static double wrap_pi(double x) {
    while (x <= -M_PI) x += 2.0 * M_PI;
    while (x > M_PI) x -= 2.0 * M_PI;
    return x;
}

/* ---------- Orthonormal Real DFT Basis (V = 59) ---------- */

typedef struct {
    int V, K_max;
    double cos_b[(K_MAX + 1) * PRIME_P];
    double sin_b[(K_MAX + 1) * PRIME_P];
} DFTBasis;

static void init_dft(DFTBasis *d) {
    d->V = PRIME_P;
    d->K_max = K_MAX;
    double inv_sqrt_v = 1.0 / sqrt((double)PRIME_P);
    double sqrt_2_v = sqrt(2.0 / (double)PRIME_P);
    for (int t = 0; t < PRIME_P; t++) {
        d->cos_b[t] = inv_sqrt_v;
        d->sin_b[t] = 0.0;
    }
    for (int k = 1; k <= K_MAX; k++) {
        for (int t = 0; t < PRIME_P; t++) {
            double ang = 2.0 * M_PI * (double)k * (double)t / (double)PRIME_P;
            d->cos_b[k * PRIME_P + t] = sqrt_2_v * cos(ang);
            d->sin_b[k * PRIME_P + t] = sqrt_2_v * sin(ang);
        }
    }
}

/* Compute per-frequency power & optional (c, s) coefficients.
 * transpose_M == 0 => M is (V, H); transpose_M == 1 => M is (H, V).
 */
static void compute_spectrum_cs(const DFTBasis *d, const float *M, int H, int transpose_M,
                                double *power_out, double *per_neuron_power,
                                double *c_out, double *s_out) {
    int V = d->V;
    double x[PRIME_P];
    for (int k = 0; k <= K_MAX; k++) power_out[k] = 0.0;

    for (int j = 0; j < H; j++) {
        if (!transpose_M) {
            for (int t = 0; t < V; t++) x[t] = (double)M[t * H + j];
        } else {
            const float *row = M + j * V;
            for (int t = 0; t < V; t++) x[t] = (double)row[t];
        }
        for (int k = 0; k <= K_MAX; k++) {
            const double *cb = d->cos_b + k * V;
            double c = 0.0, s = 0.0;
            for (int t = 0; t < V; t++) c += cb[t] * x[t];
            if (k >= 1) {
                const double *sb = d->sin_b + k * V;
                for (int t = 0; t < V; t++) s += sb[t] * x[t];
            }
            double p = c * c + s * s;
            power_out[k] += p;
            if (per_neuron_power) per_neuron_power[j * (K_MAX + 1) + k] = p;
            if (c_out) c_out[j * (K_MAX + 1) + k] = c;
            if (s_out) s_out[j * (K_MAX + 1) + k] = s;
        }
    }
}

static void project_freqs(const DFTBasis *d, const float *M, int H, int transpose_M,
                          const int *keep, float *M_out) {
    int V = d->V;
    double x[PRIME_P], xrec[PRIME_P];
    for (int j = 0; j < H; j++) {
        if (!transpose_M) {
            for (int t = 0; t < V; t++) { x[t] = (double)M[t * H + j]; xrec[t] = 0.0; }
        } else {
            const float *row = M + j * V;
            for (int t = 0; t < V; t++) { x[t] = (double)row[t]; xrec[t] = 0.0; }
        }
        for (int k = 0; k <= K_MAX; k++) {
            if (!keep[k]) continue;
            const double *cb = d->cos_b + k * V;
            double c = 0.0;
            for (int t = 0; t < V; t++) c += cb[t] * x[t];
            for (int t = 0; t < V; t++) xrec[t] += c * cb[t];
            if (k >= 1) {
                const double *sb = d->sin_b + k * V;
                double s = 0.0;
                for (int t = 0; t < V; t++) s += sb[t] * x[t];
                for (int t = 0; t < V; t++) xrec[t] += s * sb[t];
            }
        }
        if (!transpose_M) {
            for (int t = 0; t < V; t++) M_out[t * H + j] = (float)xrec[t];
        } else {
            float *row = M_out + j * V;
            for (int t = 0; t < V; t++) row[t] = (float)xrec[t];
        }
    }
}

static void self_check_dft(const DFTBasis *d) {
    int V = d->V, H = 12;
    Rng rng; rng_seed(&rng, 424242ULL);
    float M[PRIME_P * 12], Mrec[PRIME_P * 12];
    double frob2 = 0.0;
    for (int i = 0; i < V * H; i++) {
        M[i] = rng_uniform_range(&rng, -1.0f, 1.0f);
        frob2 += (double)M[i] * (double)M[i];
    }
    double p[K_MAX + 1];
    compute_spectrum_cs(d, M, H, 0, p, NULL, NULL, NULL);
    double psum = 0.0;
    for (int k = 0; k <= K_MAX; k++) psum += p[k];
    assert(fabs(psum - frob2) / frob2 < 1e-4);

    int keep_all[K_MAX + 1];
    for (int k = 0; k <= K_MAX; k++) keep_all[k] = 1;
    project_freqs(d, M, H, 0, keep_all, Mrec);
    double max_err = 0.0;
    for (int i = 0; i < V * H; i++) {
        double e = fabs((double)Mrec[i] - (double)M[i]);
        if (e > max_err) max_err = e;
    }
    assert(max_err < 1e-4);

    /* Phase recovery self-check: x(t) = cos(2*pi*k0*t/59 - phi0) => atan2(s_k0, c_k0) == phi0 */
    int k0 = 7;
    double phi0 = 1.2345;
    float sig[PRIME_P];
    for (int t = 0; t < V; t++) {
        sig[t] = (float)cos(2.0 * M_PI * (double)k0 * (double)t / (double)V - phi0);
    }
    double c_buf[K_MAX + 1], s_buf[K_MAX + 1];
    compute_spectrum_cs(d, sig, 1, 0, p, NULL, c_buf, s_buf);
    double phi_hat = atan2(s_buf[k0], c_buf[k0]);
    assert(fabs(wrap_pi(phi_hat - phi0)) < 1e-4);
}

/* ---------- Spectral Summary ---------- */

static int cmp_double_desc(const void *a, const void *b) {
    double da = *(const double *)a, db = *(const double *)b;
    return (da < db) ? 1 : ((da > db) ? -1 : 0);
}
static int cmp_double_asc(const void *a, const void *b) {
    double da = *(const double *)a, db = *(const double *)b;
    return (da > db) ? 1 : ((da < db) ? -1 : 0);
}

typedef struct {
    double top5_energy, gini, n_eff;
    int n_active_freqs;
    double norm_power[K_MAX + 1];
} SpecSummary;

static void summarize_spec(const double *power, SpecSummary *out) {
    double total = 0.0, vals[K_MAX];
    for (int k = 1; k <= K_MAX; k++) { vals[k - 1] = power[k]; total += power[k]; }
    out->norm_power[0] = 0.0;
    if (total <= 1e-30) {
        out->top5_energy = 0.0; out->gini = 0.0; out->n_eff = K_MAX; out->n_active_freqs = 0;
        for (int k = 1; k <= K_MAX; k++) out->norm_power[k] = 1.0 / K_MAX;
        return;
    }
    double ent = 0.0;
    int n_act = 0;
    for (int k = 1; k <= K_MAX; k++) {
        double p = power[k] / total;
        out->norm_power[k] = p;
        if (p > 1e-30) ent -= p * log(p);
        if (p >= 0.02) n_act++;
    }
    out->n_eff = exp(ent);
    out->n_active_freqs = n_act;

    double desc[K_MAX], asc[K_MAX];
    memcpy(desc, vals, sizeof(vals)); qsort(desc, K_MAX, sizeof(double), cmp_double_desc);
    double top5 = 0.0;
    for (int i = 0; i < 5; i++) top5 += desc[i];
    out->top5_energy = top5 / total;

    memcpy(asc, vals, sizeof(vals)); qsort(asc, K_MAX, sizeof(double), cmp_double_asc);
    double ws = 0.0;
    for (int i = 0; i < K_MAX; i++) ws += (double)(i + 1) * asc[i];
    out->gini = (2.0 * ws) / ((double)K_MAX * total) - ((double)(K_MAX + 1) / (double)K_MAX);
}

static void sort_freqs_desc(int *freqs, const double *scores) {
    for (int i = 0; i < K_MAX; i++) freqs[i] = i + 1;
    for (int i = 1; i < K_MAX; i++) {
        int key = freqs[i]; double ks = scores[key]; int j = i - 1;
        while (j >= 0 && (scores[freqs[j]] < ks || (scores[freqs[j]] == ks && freqs[j] > key))) {
            freqs[j + 1] = freqs[j]; j--;
        }
        freqs[j + 1] = key;
    }
}

/* ---------- Dataset (Modular Addition mod 59) ---------- */

typedef struct {
    int V, N_total, N_train, N_test;
    int *a_all, *b_all, *y_all;
    int *a_train, *b_train, *y_train;
    int *a_test, *b_test, *y_test;
} Dataset;

static void init_dataset(Dataset *ds, double alpha, uint64_t seed) {
    int V = PRIME_P;
    ds->V = V; ds->N_total = V * V;
    ds->N_train = (int)llround(alpha * (double)ds->N_total);
    ds->N_test = ds->N_total - ds->N_train;
    int *perm = malloc((size_t)ds->N_total * sizeof(int));
    ds->a_all = malloc((size_t)ds->N_total * sizeof(int));
    ds->b_all = malloc((size_t)ds->N_total * sizeof(int));
    ds->y_all = malloc((size_t)ds->N_total * sizeof(int));
    int idx = 0;
    for (int a = 0; a < V; a++) for (int b = 0; b < V; b++) {
        ds->a_all[idx] = a; ds->b_all[idx] = b; ds->y_all[idx] = (a + b) % V;
        perm[idx] = idx; idx++;
    }
    Rng rng; rng_seed(&rng, seed + 1000003ULL);
    for (int i = ds->N_total - 1; i > 0; i--) {
        int j = (int)(rng_next(&rng) % (uint64_t)(i + 1));
        int tmp = perm[i]; perm[i] = perm[j]; perm[j] = tmp;
    }
    ds->a_train = malloc((size_t)ds->N_train * sizeof(int));
    ds->b_train = malloc((size_t)ds->N_train * sizeof(int));
    ds->y_train = malloc((size_t)ds->N_train * sizeof(int));
    ds->a_test = malloc((size_t)ds->N_test * sizeof(int));
    ds->b_test = malloc((size_t)ds->N_test * sizeof(int));
    ds->y_test = malloc((size_t)ds->N_test * sizeof(int));
    for (int i = 0; i < ds->N_train; i++) {
        int p = perm[i]; ds->a_train[i] = ds->a_all[p]; ds->b_train[i] = ds->b_all[p]; ds->y_train[i] = ds->y_all[p];
    }
    for (int i = 0; i < ds->N_test; i++) {
        int p = perm[ds->N_train + i]; ds->a_test[i] = ds->a_all[p]; ds->b_test[i] = ds->b_all[p]; ds->y_test[i] = ds->y_all[p];
    }
    free(perm);
}

static void free_dataset(Dataset *ds) {
    free(ds->a_all); free(ds->b_all); free(ds->y_all);
    free(ds->a_train); free(ds->b_train); free(ds->y_train);
    free(ds->a_test); free(ds->b_test); free(ds->y_test);
}

/* ---------- Dynamic-Width 1-Hidden-Layer MLP ---------- */

typedef struct {
    int V, H, max_N;
    float *Wa, *Wb, *Wout;
    float *dWa, *dWb, *dWout;
    double *mWa, *mWb, *mWout;
    double *vWa, *vWb, *vWout;
    float *Z, *Hact, *Logits, *dLogits, *dH;
} MLP;

static void init_mlp(MLP *m, int H, int max_N, uint64_t seed) {
    int V = PRIME_P;
    m->V = V; m->H = H; m->max_N = max_N;
    size_t sz = (size_t)V * H;
    m->Wa = malloc(sz * sizeof(float));
    m->Wb = malloc(sz * sizeof(float));
    m->Wout = malloc(sz * sizeof(float));
    m->dWa = malloc(sz * sizeof(float));
    m->dWb = malloc(sz * sizeof(float));
    m->dWout = malloc(sz * sizeof(float));
    m->mWa = calloc(sz, sizeof(double));
    m->mWb = calloc(sz, sizeof(double));
    m->mWout = calloc(sz, sizeof(double));
    m->vWa = calloc(sz, sizeof(double));
    m->vWb = calloc(sz, sizeof(double));
    m->vWout = calloc(sz, sizeof(double));
    m->Z = malloc((size_t)max_N * H * sizeof(float));
    m->Hact = malloc((size_t)max_N * H * sizeof(float));
    m->Logits = malloc((size_t)max_N * V * sizeof(float));
    m->dLogits = malloc((size_t)max_N * V * sizeof(float));
    m->dH = malloc((size_t)max_N * H * sizeof(float));

    Rng rng; rng_seed(&rng, seed);
    float lim_emb = 1.0f / sqrtf(2.0f * (float)V);
    float lim_out = 1.0f / sqrtf((float)H);
    for (size_t i = 0; i < sz; i++) {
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
    int V = m->V, H = m->H;
    for (int n = 0; n < N; n++) {
        const float *wa = Wa + (size_t)a[n] * H;
        const float *wb = Wb + (size_t)b[n] * H;
        float *z = m->Z + (size_t)n * H;
        float *h = m->Hact + (size_t)n * H;
        for (int j = 0; j < H; j++) {
            float v = wa[j] + wb[j];
            z[j] = v;
            h[j] = (act == ACT_QUAD) ? (v * v) : ((v > 0.0f) ? v : 0.0f);
        }
    }
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                N, V, H, 1.0f, m->Hact, H, Wout, V, 0.0f, m->Logits, V);

    double total_loss = 0.0;
    int correct = 0;
    double inv_N = 1.0 / (double)N;
    for (int n = 0; n < N; n++) {
        const float *row = m->Logits + (size_t)n * V;
        double mx = (double)row[0]; int argmx = 0;
        for (int c = 1; c < V; c++) if ((double)row[c] > mx) { mx = (double)row[c]; argmx = c; }
        if (argmx == y[n]) correct++;
        double sum_exp = 0.0, exps[PRIME_P];
        for (int c = 0; c < V; c++) { exps[c] = exp((double)row[c] - mx); sum_exp += exps[c]; }
        double inv_sum = 1.0 / sum_exp;
        double p_true = exps[y[n]] * inv_sum;
        total_loss += -log(p_true > 1e-30 ? p_true : 1e-30);
        if (compute_grad) {
            float *drow = m->dLogits + (size_t)n * V;
            for (int c = 0; c < V; c++) {
                drow[c] = (float)((exps[c] * inv_sum - (c == y[n] ? 1.0 : 0.0)) * inv_N);
            }
        }
    }
    *loss_out = total_loss * inv_N;
    *acc_out = (double)correct * inv_N;
}

static void backward_adamw(MLP *m, ActMode act, const int *a, const int *b, int N,
                           int step, double lr, double wd) {
    int V = m->V, H = m->H;
    size_t sz = (size_t)V * H;
    cblas_sgemm(CblasRowMajor, CblasTrans, CblasNoTrans,
                H, V, N, 1.0f, m->Hact, H, m->dLogits, V, 0.0f, m->dWout, V);
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans,
                N, H, V, 1.0f, m->dLogits, V, m->Wout, V, 0.0f, m->dH, H);

    memset(m->dWa, 0, sz * sizeof(float));
    memset(m->dWb, 0, sz * sizeof(float));
    for (int n = 0; n < N; n++) {
        const float *z = m->Z + (size_t)n * H;
        const float *dh = m->dH + (size_t)n * H;
        float *dwa = m->dWa + (size_t)a[n] * H;
        float *dwb = m->dWb + (size_t)b[n] * H;
        for (int j = 0; j < H; j++) {
            float dz = (act == ACT_QUAD) ? (2.0f * z[j] * dh[j]) : ((z[j] > 0.0f) ? dh[j] : 0.0f);
            dwa[j] += dz; dwb[j] += dz;
        }
    }
    const double beta1 = 0.9, beta2 = 0.98, eps = 1e-8;
    double bc1 = 1.0 - pow(beta1, (double)step);
    double bc2 = 1.0 - pow(beta2, (double)step);
    double decay = 1.0 - lr * wd;
    float *params[3] = {m->Wa, m->Wb, m->Wout};
    const float *grads[3] = {m->dWa, m->dWb, m->dWout};
    double *ms[3] = {m->mWa, m->mWb, m->mWout};
    double *vs[3] = {m->vWa, m->vWb, m->vWout};
    for (int p = 0; p < 3; p++) {
        float *W = params[p]; const float *G = grads[p]; double *M = ms[p]; double *VV = vs[p];
        for (size_t i = 0; i < sz; i++) {
            double g = (double)G[i];
            M[i] = beta1 * M[i] + (1.0 - beta1) * g;
            VV[i] = beta2 * VV[i] + (1.0 - beta2) * g * g;
            W[i] = (float)((double)W[i] * decay - lr * (M[i] / bc1) / (sqrt(VV[i] / bc2) + eps));
        }
    }
}

static double weight_norm(const MLP *m) {
    size_t sz = (size_t)m->V * m->H; double s = 0.0;
    for (size_t i = 0; i < sz; i++) {
        double a = m->Wa[i], b = m->Wb[i], o = m->Wout[i];
        s += a * a + b * b + o * o;
    }
    return sqrt(s);
}

/* ---------- Full Metrics & Phase Geometry ---------- */

typedef struct {
    int j, dom_k;
    double purity_a, norm_a, amp_a;
    double phase_a, phase_b, phase_o, phase_err;
} NeuronPhase;

typedef struct {
    int H;
    ActMode act;
    double wd;
    uint64_t seed;
    double final_train_acc, final_test_acc;
    int t_mem, t_grok95, delay;
    double weight_norm;
    double top5_energy, gini, n_eff;
    int n_active_freqs;
    double mean_neuron_purity;
    double spectrum[K_MAX + 1];
    int dom_freq_counts[K_MAX + 1];
    int ranked_freqs[K_MAX];
    double keep_top_k_acc[K_MAX + 1];
    double drop_top_k_acc[K_MAX + 1];
    double loo_acc[K_MAX + 1];
    double min_loo_acc, top5_loo_mean;
    int n_critical_freqs, n_keep_95;
    double logit_peak, logit_margin;
    double mean_abs_phase_err_deg;
    NeuronPhase phases[MAX_H];
} RunMetrics;

static void analyze_run(const DFTBasis *d, MLP *m, ActMode act, const Dataset *ds, RunMetrics *r) {
    int V = PRIME_P, H = m->H;
    double pa[K_MAX + 1], pb[K_MAX + 1], po[K_MAX + 1];
    double *pna = malloc((size_t)H * (K_MAX + 1) * sizeof(double));
    double *pnb = malloc((size_t)H * (K_MAX + 1) * sizeof(double));
    double *pno = malloc((size_t)H * (K_MAX + 1) * sizeof(double));
    double *ca  = malloc((size_t)H * (K_MAX + 1) * sizeof(double));
    double *sa  = malloc((size_t)H * (K_MAX + 1) * sizeof(double));
    double *cb  = malloc((size_t)H * (K_MAX + 1) * sizeof(double));
    double *sb  = malloc((size_t)H * (K_MAX + 1) * sizeof(double));
    double *co  = malloc((size_t)H * (K_MAX + 1) * sizeof(double));
    double *so  = malloc((size_t)H * (K_MAX + 1) * sizeof(double));

    compute_spectrum_cs(d, m->Wa,   H, 0, pa, pna, ca, sa);
    compute_spectrum_cs(d, m->Wb,   H, 0, pb, pnb, cb, sb);
    compute_spectrum_cs(d, m->Wout, H, 1, po, pno, co, so);

    SpecSummary sma, smb, smo, smc;
    summarize_spec(pa, &sma); summarize_spec(pb, &smb); summarize_spec(po, &smo);
    double comb[K_MAX + 1]; comb[0] = 0.0;
    for (int k = 1; k <= K_MAX; k++) comb[k] = (sma.norm_power[k] + smb.norm_power[k] + smo.norm_power[k]) / 3.0;
    summarize_spec(comb, &smc);

    r->top5_energy = smc.top5_energy;
    r->gini = smc.gini;
    r->n_eff = smc.n_eff;
    r->n_active_freqs = smc.n_active_freqs;
    for (int k = 0; k <= K_MAX; k++) r->spectrum[k] = smc.norm_power[k];
    sort_freqs_desc(r->ranked_freqs, smc.norm_power);

    /* Per-neuron purity & phase geometry */
    memset(r->dom_freq_counts, 0, sizeof(r->dom_freq_counts));
    double max_nrm = 0.0;
    for (int j = 0; j < H; j++) {
        double ac_a = 0.0, best_p_tot = -1.0; int dom_k = 1;
        for (int k = 1; k <= K_MAX; k++) {
            int off = j * (K_MAX + 1) + k;
            ac_a += pna[off];
            double ptot = pna[off] + pnb[off] + pno[off];
            if (ptot > best_p_tot) { best_p_tot = ptot; dom_k = k; }
        }
        int off = j * (K_MAX + 1) + dom_k;
        double nrm_a = sqrt(ac_a);
        if (nrm_a > max_nrm) max_nrm = nrm_a;
        double pur_a = (ac_a > 1e-18) ? (pna[off] / ac_a) : 0.0;
        double pa_ang = atan2(sa[off], ca[off]);
        double pb_ang = atan2(sb[off], cb[off]);
        double po_ang = atan2(so[off], co[off]);
        double perr = wrap_pi(po_ang - (pa_ang + pb_ang));

        r->dom_freq_counts[dom_k]++;
        r->phases[j] = (NeuronPhase){
            j, dom_k, pur_a, nrm_a, sqrt(pna[off]),
            pa_ang, pb_ang, po_ang, perr
        };
    }

    double pur_sum = 0.0, perr_sum = 0.0;
    int pur_cnt = 0, perr_cnt = 0;
    for (int j = 0; j < H; j++) {
        if (r->phases[j].norm_a > 0.01 * max_nrm) {
            pur_sum += r->phases[j].purity_a;
            pur_cnt++;
        }
        if (r->phases[j].norm_a > 0.10 * max_nrm && r->phases[j].purity_a > 0.50) {
            perr_sum += fabs(r->phases[j].phase_err);
            perr_cnt++;
        }
    }
    r->mean_neuron_purity = pur_cnt ? (pur_sum / pur_cnt) : 0.0;
    r->mean_abs_phase_err_deg = perr_cnt ? (perr_sum / perr_cnt) * (180.0 / M_PI) : 0.0;

    /* Causal frequency projection ablations on test set */
    size_t sz = (size_t)V * H;
    float *Wa_p = malloc(sz * sizeof(float));
    float *Wb_p = malloc(sz * sizeof(float));
    float *Wo_p = malloc(sz * sizeof(float));
    int keep[K_MAX + 1];
    double loss, acc;

    r->n_keep_95 = -1;
    for (int K = 0; K <= K_MAX; K++) {
        memset(keep, 0, sizeof(keep)); keep[0] = 1;
        for (int i = 0; i < K; i++) keep[r->ranked_freqs[i]] = 1;
        project_freqs(d, m->Wa, H, 0, keep, Wa_p);
        project_freqs(d, m->Wb, H, 0, keep, Wb_p);
        project_freqs(d, m->Wout, H, 1, keep, Wo_p);
        forward_eval(m, act, Wa_p, Wb_p, Wo_p, ds->a_test, ds->b_test, ds->y_test, ds->N_test, 0, &loss, &acc);
        r->keep_top_k_acc[K] = acc;
        if (r->n_keep_95 < 0 && acc >= 0.95) r->n_keep_95 = K;
    }
    for (int K = 0; K <= K_MAX; K++) {
        for (int k = 0; k <= K_MAX; k++) keep[k] = 1;
        for (int i = 0; i < K; i++) keep[r->ranked_freqs[i]] = 0;
        project_freqs(d, m->Wa, H, 0, keep, Wa_p);
        project_freqs(d, m->Wb, H, 0, keep, Wb_p);
        project_freqs(d, m->Wout, H, 1, keep, Wo_p);
        forward_eval(m, act, Wa_p, Wb_p, Wo_p, ds->a_test, ds->b_test, ds->y_test, ds->N_test, 0, &loss, &acc);
        r->drop_top_k_acc[K] = acc;
    }

    r->loo_acc[0] = r->final_test_acc;
    r->min_loo_acc = 1.0;
    r->n_critical_freqs = 0;
    for (int fk = 1; fk <= K_MAX; fk++) {
        for (int k = 0; k <= K_MAX; k++) keep[k] = 1;
        keep[fk] = 0;
        project_freqs(d, m->Wa, H, 0, keep, Wa_p);
        project_freqs(d, m->Wb, H, 0, keep, Wb_p);
        project_freqs(d, m->Wout, H, 1, keep, Wo_p);
        forward_eval(m, act, Wa_p, Wb_p, Wo_p, ds->a_test, ds->b_test, ds->y_test, ds->N_test, 0, &loss, &acc);
        r->loo_acc[fk] = acc;
        if (acc < r->min_loo_acc) r->min_loo_acc = acc;
        if (acc < 0.90) r->n_critical_freqs++;
    }
    double t5loo = 0.0;
    for (int i = 0; i < 5; i++) t5loo += r->loo_acc[r->ranked_freqs[i]];
    r->top5_loo_mean = t5loo / 5.0;

    /* Logit margin on full 59x59 grid */
    forward_eval(m, act, m->Wa, m->Wb, m->Wout, ds->a_all, ds->b_all, ds->y_all, ds->N_total, 0, &loss, &acc);
    double prof[PRIME_P];
    for (int dl = 0; dl < V; dl++) prof[dl] = 0.0;
    for (int n = 0; n < ds->N_total; n++) {
        int y = ds->y_all[n];
        const float *row = m->Logits + (size_t)n * V;
        for (int c = 0; c < V; c++) prof[(c - y + V) % V] += (double)row[c];
    }
    for (int dl = 0; dl < V; dl++) prof[dl] /= (double)ds->N_total;
    r->logit_peak = prof[0];
    double max_off = prof[1];
    for (int dl = 2; dl < V; dl++) if (prof[dl] > max_off) max_off = prof[dl];
    r->logit_margin = prof[0] - max_off;

    free(pna); free(pnb); free(pno);
    free(ca); free(sa); free(cb); free(sb); free(co); free(so);
    free(Wa_p); free(Wb_p); free(Wo_p);
}

static void run_one(const DFTBasis *d, ActMode act, int H, double wd, double lr,
                    int epochs, uint64_t seed, RunMetrics *r) {
    memset(r, 0, sizeof(*r));
    r->H = H; r->act = act; r->wd = wd; r->seed = seed;
    r->t_mem = -1; r->t_grok95 = -1; r->delay = -1;

    Dataset ds; init_dataset(&ds, 0.40, seed);
    MLP m; init_mlp(&m, H, ds.N_total, seed);

    for (int ep = 0; ep <= epochs; ep++) {
        double tr_loss, tr_acc;
        forward_eval(&m, act, m.Wa, m.Wb, m.Wout, ds.a_train, ds.b_train, ds.y_train,
                     ds.N_train, ep < epochs ? 1 : 0, &tr_loss, &tr_acc);
        if (ep % 25 == 0 || ep == epochs) {
            double te_loss, te_acc;
            forward_eval(&m, act, m.Wa, m.Wb, m.Wout, ds.a_test, ds.b_test, ds.y_test,
                         ds.N_test, 0, &te_loss, &te_acc);
            if (r->t_mem < 0 && tr_acc >= 0.99) r->t_mem = ep;
            if (r->t_grok95 < 0 && te_acc >= 0.95) r->t_grok95 = ep;
            r->final_train_acc = tr_acc;
            r->final_test_acc = te_acc;
        }
        if (ep < epochs) backward_adamw(&m, act, ds.a_train, ds.b_train, ds.N_train, ep + 1, lr, wd);
    }
    r->delay = (r->t_grok95 >= 0 && r->t_mem >= 0) ? (r->t_grok95 - r->t_mem) : -1;
    r->weight_norm = weight_norm(&m);
    analyze_run(d, &m, act, &ds, r);

    free_mlp(&m);
    free_dataset(&ds);
}

/* ---------- Pthread Worker ---------- */

typedef struct {
    const DFTBasis *dft;
    ActMode act;
    int H;
    double wd, lr;
    int epochs;
    uint64_t seed;
    RunMetrics *out;
} Job;

static void *worker(void *arg) {
    Job *j = (Job *)arg;
    run_one(j->dft, j->act, j->H, j->wd, j->lr, j->epochs, j->seed, j->out);
    return NULL;
}

static void run_jobs_batched(Job *jobs, int n, int max_threads) {
    pthread_t *th = malloc((size_t)n * sizeof(pthread_t));
    for (int base = 0; base < n; base += max_threads) {
        int cnt = (base + max_threads <= n) ? max_threads : (n - base);
        for (int i = 0; i < cnt; i++) pthread_create(&th[base + i], NULL, worker, &jobs[base + i]);
        for (int i = 0; i < cnt; i++) pthread_join(th[base + i], NULL);
    }
    free(th);
}

/* ---------- JSON Helpers ---------- */

static void write_darr(FILE *f, const double *a, int s, int e, int prec) {
    fprintf(f, "[");
    for (int i = s; i <= e; i++) {
        double v = isfinite(a[i]) ? a[i] : 0.0;
        fprintf(f, "%s%.*f", i > s ? "," : "", prec, v);
    }
    fprintf(f, "]");
}
static void write_iarr(FILE *f, const int *a, int s, int e) {
    fprintf(f, "[");
    for (int i = s; i <= e; i++) fprintf(f, "%s%d", i > s ? "," : "", a[i]);
    fprintf(f, "]");
}

static void write_run_summary_json(FILE *f, const RunMetrics *r) {
    fprintf(f, "{\"H\":%d,\"seed\":%llu,\"tr\":%.4f,\"te\":%.4f,\"tm\":%d,\"tg\":%d,\"d\":%d,"
               "\"wn\":%.3f,\"t5\":%.4f,\"gini\":%.4f,\"neff\":%.3f,\"nact\":%d,"
               "\"pur\":%.4f,\"k5\":%.4f,\"d5\":%.4f,\"min_loo\":%.4f,\"t5_loo\":%.4f,"
               "\"ncrit\":%d,\"nk95\":%d,\"margin\":%.3f,\"perr_deg\":%.2f}",
            r->H, (unsigned long long)r->seed, r->final_train_acc, r->final_test_acc,
            r->t_mem, r->t_grok95, r->delay, r->weight_norm, r->top5_energy, r->gini,
            r->n_eff, r->n_active_freqs, r->mean_neuron_purity,
            r->keep_top_k_acc[5], r->drop_top_k_acc[5], r->min_loo_acc, r->top5_loo_mean,
            r->n_critical_freqs, r->n_keep_95, r->logit_margin, r->mean_abs_phase_err_deg);
}

static void write_microscope_json(FILE *f, const RunMetrics *r, int include_phases) {
    fprintf(f, "{\"H\":%d,\"te\":%.4f,\"tm\":%d,\"tg\":%d,\"d\":%d,\"wn\":%.3f,"
               "\"t5\":%.4f,\"neff\":%.3f,\"nact\":%d,\"pur\":%.4f,"
               "\"min_loo\":%.4f,\"ncrit\":%d,\"nk95\":%d,\"margin\":%.3f,\"perr_deg\":%.2f,",
            r->H, r->final_test_acc, r->t_mem, r->t_grok95, r->delay, r->weight_norm,
            r->top5_energy, r->n_eff, r->n_active_freqs, r->mean_neuron_purity,
            r->min_loo_acc, r->n_critical_freqs, r->n_keep_95, r->logit_margin, r->mean_abs_phase_err_deg);
    fprintf(f, "\"spectrum\":"); write_darr(f, r->spectrum, 1, K_MAX, 4);
    fprintf(f, ",\"dom_counts\":"); write_iarr(f, r->dom_freq_counts, 1, K_MAX);
    fprintf(f, ",\"ranked\":"); write_iarr(f, r->ranked_freqs, 0, K_MAX - 1);
    fprintf(f, ",\"keep_k\":"); write_darr(f, r->keep_top_k_acc, 0, K_MAX, 4);
    fprintf(f, ",\"drop_k\":"); write_darr(f, r->drop_top_k_acc, 0, K_MAX, 4);
    fprintf(f, ",\"loo\":"); write_darr(f, r->loo_acc, 1, K_MAX, 4);
    if (include_phases) {
        fprintf(f, ",\"phases\":[");
        for (int j = 0; j < r->H; j++) {
            const NeuronPhase *np = &r->phases[j];
            fprintf(f, "%s{\"j\":%d,\"k\":%d,\"pur\":%.3f,\"nrm\":%.3f,\"pa\":%.4f,\"pb\":%.4f,\"po\":%.4f,\"err\":%.4f}",
                    j ? "," : "", np->j, np->dom_k, np->purity_a, np->norm_a,
                    np->phase_a, np->phase_b, np->phase_o, np->phase_err);
        }
        fprintf(f, "]");
    }
    fprintf(f, "}");
}

/* ---------- Main ---------- */

int main(int argc, char **argv) {
    DFTBasis dft;
    init_dft(&dft);
    self_check_dft(&dft);
    printf("[ok] Parseval, inverse-DFT, and phase-recovery self-checks passed.\n");

    if (argc >= 2 && strcmp(argv[1], "--calibrate") == 0) {
        const int Hs_q[8] = {8, 12, 16, 20, 24, 32, 64, 128};
        const int Hs_r[5] = {16, 24, 32, 64, 128};
        Job jobs[21];
        RunMetrics *res = calloc(21, sizeof(RunMetrics));
        for (int i = 0; i < 8; i++) {
            jobs[i]     = (Job){&dft, ACT_QUAD, Hs_q[i], 1.0, 0.01, 3000, 42ULL, &res[i]};
            jobs[8 + i] = (Job){&dft, ACT_QUAD, Hs_q[i], 0.5, 0.01, 3000, 42ULL, &res[8 + i]};
        }
        for (int i = 0; i < 5; i++) {
            jobs[16 + i] = (Job){&dft, ACT_RELU, Hs_r[i], 0.5, 0.01, 5000, 42ULL, &res[16 + i]};
        }
        double t0 = now_sec();
        run_jobs_batched(jobs, 21, 8);
        printf("[calibrate] 21 runs finished in %.2fs\n", now_sec() - t0);

        const char *hdr = "  H |   test |  T_g95 |  n_eff | n_act |   top5 |    pur |  keep5 |  drop5 | min_loo | n_crit | perr°";
        printf("\n=== QUAD wd=1.0 (ep=3000) ===\n%s\n", hdr);
        for (int i = 0; i < 8; i++) {
            RunMetrics *r = &res[i];
            printf("%3d | %6.4f | %6d | %6.2f | %5d | %6.3f | %6.3f | %6.3f | %6.3f | %7.3f | %6d | %5.1f\n",
                   r->H, r->final_test_acc, r->t_grok95, r->n_eff, r->n_active_freqs,
                   r->top5_energy, r->mean_neuron_purity, r->keep_top_k_acc[5],
                   r->drop_top_k_acc[5], r->min_loo_acc, r->n_critical_freqs, r->mean_abs_phase_err_deg);
        }
        printf("\n=== QUAD wd=0.5 (ep=3000) ===\n%s\n", hdr);
        for (int i = 0; i < 8; i++) {
            RunMetrics *r = &res[8 + i];
            printf("%3d | %6.4f | %6d | %6.2f | %5d | %6.3f | %6.3f | %6.3f | %6.3f | %7.3f | %6d | %5.1f\n",
                   r->H, r->final_test_acc, r->t_grok95, r->n_eff, r->n_active_freqs,
                   r->top5_energy, r->mean_neuron_purity, r->keep_top_k_acc[5],
                   r->drop_top_k_acc[5], r->min_loo_acc, r->n_critical_freqs, r->mean_abs_phase_err_deg);
        }
        printf("\n=== RELU wd=0.5 (ep=5000) ===\n%s\n", hdr);
        for (int i = 0; i < 5; i++) {
            RunMetrics *r = &res[16 + i];
            printf("%3d | %6.4f | %6d | %6.2f | %5d | %6.3f | %6.3f | %6.3f | %6.3f | %7.3f | %6d | %5.1f\n",
                   r->H, r->final_test_acc, r->t_grok95, r->n_eff, r->n_active_freqs,
                   r->top5_energy, r->mean_neuron_purity, r->keep_top_k_acc[5],
                   r->drop_top_k_acc[5], r->min_loo_acc, r->n_critical_freqs, r->mean_abs_phase_err_deg);
        }
        free(res);
        return 0;
    }

    if (argc >= 2 && strcmp(argv[1], "--run-all") == 0) {
        double wd_q = (argc >= 3) ? atof(argv[2]) : 0.5;
        int ep_q    = (argc >= 4) ? atoi(argv[3]) : 3000;
        double wd_r = (argc >= 5) ? atof(argv[4]) : 0.5;
        int ep_r    = (argc >= 6) ? atoi(argv[5]) : 5000;

        const int Hs_q[12] = {8, 12, 16, 20, 24, 32, 48, 64, 96, 128, 192, 256};
        const uint64_t seeds_q[3] = {42ULL, 43ULL, 44ULL};
        const int Hs_r[8]  = {16, 24, 32, 48, 64, 96, 128, 256};
        const uint64_t seeds_r[2] = {42ULL, 43ULL};

        int n_q = 12 * 3;
        int n_r = 8 * 2;
        int total = n_q + n_r;
        Job *jobs = malloc((size_t)total * sizeof(Job));
        RunMetrics *res = calloc((size_t)total, sizeof(RunMetrics));

        int idx = 0;
        for (int ih = 0; ih < 12; ih++)
            for (int is = 0; is < 3; is++, idx++)
                jobs[idx] = (Job){&dft, ACT_QUAD, Hs_q[ih], wd_q, 0.01, ep_q, seeds_q[is], &res[idx]};
        for (int ih = 0; ih < 8; ih++)
            for (int is = 0; is < 2; is++, idx++)
                jobs[idx] = (Job){&dft, ACT_RELU, Hs_r[ih], wd_r, 0.01, ep_r, seeds_r[is], &res[idx]};

        double t0 = now_sec();
        printf("[1/2] Running %d jobs (%d QUAD + %d RELU) on 8 threads...\n", total, n_q, n_r);
        run_jobs_batched(jobs, total, 8);
        double elapsed = now_sec() - t0;
        printf("      done in %.2fs.\n", elapsed);

        /* Pick 5 microscope widths spanning sparse crystal -> full hologram (seed=42 QUAD) */
        int h_min = -1;
        for (int ih = 0; ih < 12; ih++) {
            if (res[ih * 3].final_test_acc >= 0.95) { h_min = Hs_q[ih]; break; }
        }
        if (h_min < 0) h_min = 32;
        int micro_H[6] = {8, 16, 24, 32, 48, 128};
        int n_micro = 6;

        const char *out_path = "bottleneck_results.json";
        FILE *f = fopen(out_path, "w");
        assert(f != NULL);
        fprintf(f, "{\n");
        fprintf(f, "  \"meta\": {\"prime\":%d,\"k_max\":%d,\"alpha\":0.40,\"lr\":0.01,\"wd_quad\":%.4g,\"ep_quad\":%d,\"wd_relu\":%.4g,\"ep_relu\":%d,\"h_min_95\":%d,\"elapsed_sec\":%.2f},\n",
                PRIME_P, K_MAX, wd_q, ep_q, wd_r, ep_r, h_min, elapsed);
        fprintf(f, "  \"quad_widths\": [8,12,16,20,24,32,48,64,96,128,192,256],\n");
        fprintf(f, "  \"relu_widths\": [16,24,32,48,64,96,128,256],\n");
        fprintf(f, "  \"quad_runs\": [\n");
        for (int i = 0; i < n_q; i++) {
            fprintf(f, "    "); write_run_summary_json(f, &res[i]);
            fprintf(f, "%s\n", i < n_q - 1 ? "," : "");
        }
        fprintf(f, "  ],\n");
        fprintf(f, "  \"relu_runs\": [\n");
        for (int i = 0; i < n_r; i++) {
            fprintf(f, "    "); write_run_summary_json(f, &res[n_q + i]);
            fprintf(f, "%s\n", i < n_r - 1 ? "," : "");
        }
        fprintf(f, "  ],\n");
        fprintf(f, "  \"microscope\": [\n");
        for (int mi = 0; mi < n_micro; mi++) {
            int target_H = micro_H[mi];
            const RunMetrics *found = NULL;
            for (int ih = 0; ih < 12; ih++) if (Hs_q[ih] == target_H) { found = &res[ih * 3]; break; }
            assert(found != NULL);
            fprintf(f, "    ");
            write_microscope_json(f, found, target_H <= 48 ? 1 : 0);
            fprintf(f, "%s\n", mi < n_micro - 1 ? "," : "");
        }
        fprintf(f, "  ]\n}\n");
        fclose(f);
        printf("[2/2] Wrote %s (h_min_95=%d, %d microscope snapshots).\n", out_path, h_min, n_micro);

        free(jobs); free(res);
        return 0;
    }

    printf("Usage: %s --calibrate | --run-all [wd_quad] [ep_quad] [wd_relu] [ep_relu]\n", argv[0]);
    return 1;
}
