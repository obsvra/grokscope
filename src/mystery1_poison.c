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

#define P59 59
#define KMAX59 (P59 / 2)
#define V_S5 120
#define MAX_THREADS 8

typedef enum { ACT_RELU = 0, ACT_QUAD = 1 } ActMode;
typedef enum { POISON_RANDOM = 0, POISON_SHIFT = 1 } PoisonMode;

/* ---------- PRNG & Timer ---------- */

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
static float rng_range(Rng *r, float lo, float hi) {
    return (float)(lo + (hi - lo) * rng_uniform(r));
}
static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

/* ---------- Sorting, Stats, AUROC, Otsu ---------- */

static int cmp_double_asc(const void *a, const void *b) {
    double da = *(const double *)a, db = *(const double *)b;
    return (da > db) - (da < db);
}

static double median_copy(double *arr, int n) {
    if (n <= 0) return 0.0;
    qsort(arr, (size_t)n, sizeof(double), cmp_double_asc);
    if (n % 2 == 1) return arr[n / 2];
    return 0.5 * (arr[n / 2 - 1] + arr[n / 2]);
}

typedef struct { double score; int label; } ScorePair;
static int cmp_score_pair(const void *a, const void *b) {
    double sa = ((const ScorePair *)a)->score, sb = ((const ScorePair *)b)->score;
    return (sa > sb) - (sa < sb);
}

static double compute_auroc(const double *scores, const int *labels, int N, ScorePair *buf) {
    int n_pos = 0, n_neg = 0;
    for (int i = 0; i < N; i++) {
        buf[i].score = scores[i];
        buf[i].label = labels[i];
        if (labels[i]) n_pos++; else n_neg++;
    }
    if (n_pos == 0 || n_neg == 0) return 0.5;
    qsort(buf, (size_t)N, sizeof(ScorePair), cmp_score_pair);
    double rsum = 0.0;
    int i = 0;
    while (i < N) {
        int j = i + 1;
        while (j < N && buf[j].score == buf[i].score) j++;
        double avg_rank = 0.5 * (double)(i + 1 + j);
        for (int t = i; t < j; t++) if (buf[t].label) rsum += avg_rank;
        i = j;
    }
    double U = rsum - (double)n_pos * (double)(n_pos + 1) * 0.5;
    return U / ((double)n_pos * (double)n_neg);
}

/* Exact 1D Otsu threshold on sorted array (returns midpoint maximizing between-class variance). */
static double compute_otsu_threshold(const double *vals, int N) {
    if (N <= 1) return 0.0;
    double *s = malloc((size_t)N * sizeof(double));
    memcpy(s, vals, (size_t)N * sizeof(double));
    qsort(s, (size_t)N, sizeof(double), cmp_double_asc);
    double total = 0.0;
    for (int i = 0; i < N; i++) total += s[i];
    double sum0 = 0.0, best_var = -1.0, best_thr = s[N / 2];
    for (int i = 0; i < N - 1; i++) {
        sum0 += s[i];
        if (s[i + 1] == s[i]) continue;
        double w0 = (double)(i + 1);
        double w1 = (double)(N - i - 1);
        double mu0 = sum0 / w0;
        double mu1 = (total - sum0) / w1;
        double diff = mu0 - mu1;
        double bvar = w0 * w1 * diff * diff;
        if (bvar > best_var) {
            best_var = bvar;
            best_thr = 0.5 * (s[i] + s[i + 1]);
        }
    }
    free(s);
    return best_thr;
}

static void self_check_stats(void) {
    ScorePair buf[8];
    double s1[6] = {0.1, 0.2, 0.3, 4.0, 5.0, 6.0};
    int l1[6]    = {0, 0, 0, 1, 1, 1};
    assert(fabs(compute_auroc(s1, l1, 6, buf) - 1.0) < 1e-12);
    int l2[6]    = {1, 1, 1, 0, 0, 0};
    assert(fabs(compute_auroc(s1, l2, 6, buf) - 0.0) < 1e-12);
    double s3[6] = {2.0, 2.0, 2.0, 2.0, 2.0, 2.0};
    assert(fabs(compute_auroc(s3, l1, 6, buf) - 0.5) < 1e-12);
    double s4[4] = {1.0, 2.0, 2.0, 3.0};
    int l4[4]    = {0, 1, 0, 1};
    assert(fabs(compute_auroc(s4, l4, 4, buf) - 0.875) < 1e-12);

    double o[6] = {0.1, 0.2, 0.3, 2.0, 2.1, 2.2};
    double thr = compute_otsu_threshold(o, 6);
    assert(thr > 0.3 && thr < 2.0);
    assert(fabs(thr - 1.15) < 1e-9);
}

/* ---------- DFT Basis (P = 59) ---------- */

typedef struct {
    double cos_b[(KMAX59 + 1) * P59];
    double sin_b[(KMAX59 + 1) * P59];
} DFT59;

static void init_dft59(DFT59 *d) {
    double c0 = 1.0 / sqrt((double)P59);
    double cs = sqrt(2.0 / (double)P59);
    for (int t = 0; t < P59; t++) { d->cos_b[t] = c0; d->sin_b[t] = 0.0; }
    for (int k = 1; k <= KMAX59; k++) {
        for (int t = 0; t < P59; t++) {
            double ang = 2.0 * M_PI * (double)k * (double)t / (double)P59;
            d->cos_b[k * P59 + t] = cs * cos(ang);
            d->sin_b[k * P59 + t] = cs * sin(ang);
        }
    }
}

static double mean_purity59(const DFT59 *d, const float *Wa, int H) {
    double x[P59], norm2[256], pur[256], max_n2 = 0.0;
    for (int j = 0; j < H; j++) {
        for (int t = 0; t < P59; t++) x[t] = (double)Wa[t * H + j];
        double tot = 0.0, mx = 0.0;
        for (int k = 1; k <= KMAX59; k++) {
            const double *cb = d->cos_b + k * P59;
            const double *sb = d->sin_b + k * P59;
            double c = 0.0, s = 0.0;
            for (int t = 0; t < P59; t++) { c += cb[t] * x[t]; s += sb[t] * x[t]; }
            double p = c * c + s * s;
            tot += p;
            if (p > mx) mx = p;
        }
        norm2[j] = tot;
        if (tot > max_n2) max_n2 = tot;
        pur[j] = tot > 1e-30 ? mx / tot : 0.0;
    }
    if (max_n2 <= 1e-30) return 0.0;
    double thr = 1e-4 * max_n2, sum = 0.0; int cnt = 0;
    for (int j = 0; j < H; j++) if (norm2[j] > thr) { sum += pur[j]; cnt++; }
    return cnt > 0 ? sum / (double)cnt : 0.0;
}

static void self_check_dft59(const DFT59 *d) {
    Rng rng; rng_seed(&rng, 424242ULL);
    float M[P59 * 8]; double f2 = 0.0;
    for (int i = 0; i < P59 * 8; i++) { M[i] = rng_range(&rng, -1.0f, 1.0f); f2 += (double)M[i] * M[i]; }
    double ps = 0.0;
    for (int j = 0; j < 8; j++) {
        for (int k = 0; k <= KMAX59; k++) {
            const double *cb = d->cos_b + k * P59, *sb = d->sin_b + k * P59;
            double c = 0.0, s = 0.0;
            for (int t = 0; t < P59; t++) {
                double x = (double)M[t * 8 + j];
                c += cb[t] * x;
                if (k >= 1) s += sb[t] * x;
            }
            ps += c * c + s * s;
        }
    }
    assert(fabs(ps - f2) / f2 < 1e-4);
    float pure[P59];
    for (int t = 0; t < P59; t++) pure[t] = (float)cos(2.0 * M_PI * 7.0 * t / P59 + 0.5);
    assert(fabs(mean_purity59(d, pure, 1) - 1.0) < 1e-4);
}

/* ---------- Generic 1-Layer MLP (supports V=59 and V=120) ---------- */

typedef struct {
    int V, H, max_N;
    float *Wa, *Wb, *Wout;
    float *dWa, *dWb, *dWout;
    double *mWa, *mWb, *mWout;
    double *vWa, *vWb, *vWout;
    float *Z, *Hact, *Logits, *dLogits, *dH;
    double *sample_loss;
    double *sample_margin;
    double *sample_logloss;
    double *tmp_vals;
    ScorePair *auroc_buf;
} MLP;

static void init_mlp(MLP *m, int V, int H, int max_N, uint64_t seed) {
    m->V = V; m->H = H; m->max_N = max_N;
    size_t sz = (size_t)V * H;
    m->Wa = malloc(sz * sizeof(float)); m->Wb = malloc(sz * sizeof(float)); m->Wout = malloc(sz * sizeof(float));
    m->dWa = malloc(sz * sizeof(float)); m->dWb = malloc(sz * sizeof(float)); m->dWout = malloc(sz * sizeof(float));
    m->mWa = calloc(sz, sizeof(double)); m->mWb = calloc(sz, sizeof(double)); m->mWout = calloc(sz, sizeof(double));
    m->vWa = calloc(sz, sizeof(double)); m->vWb = calloc(sz, sizeof(double)); m->vWout = calloc(sz, sizeof(double));
    m->Z = malloc((size_t)max_N * H * sizeof(float));
    m->Hact = malloc((size_t)max_N * H * sizeof(float));
    m->Logits = malloc((size_t)max_N * V * sizeof(float));
    m->dLogits = malloc((size_t)max_N * V * sizeof(float));
    m->dH = malloc((size_t)max_N * H * sizeof(float));
    m->sample_loss = malloc((size_t)max_N * sizeof(double));
    m->sample_margin = malloc((size_t)max_N * sizeof(double));
    m->sample_logloss = malloc((size_t)max_N * sizeof(double));
    m->tmp_vals = malloc((size_t)max_N * sizeof(double));
    m->auroc_buf = malloc((size_t)max_N * sizeof(ScorePair));

    Rng rng; rng_seed(&rng, seed);
    float lim_e = 1.0f / sqrtf(2.0f * (float)V);
    float lim_o = 1.0f / sqrtf((float)H);
    for (size_t i = 0; i < sz; i++) {
        m->Wa[i] = rng_range(&rng, -lim_e, lim_e);
        m->Wb[i] = rng_range(&rng, -lim_e, lim_e);
        m->Wout[i] = rng_range(&rng, -lim_o, lim_o);
    }
}

static void free_mlp(MLP *m) {
    free(m->Wa); free(m->Wb); free(m->Wout);
    free(m->dWa); free(m->dWb); free(m->dWout);
    free(m->mWa); free(m->mWb); free(m->mWout);
    free(m->vWa); free(m->vWb); free(m->vWout);
    free(m->Z); free(m->Hact); free(m->Logits); free(m->dLogits); free(m->dH);
    free(m->sample_loss); free(m->sample_margin); free(m->sample_logloss);
    free(m->tmp_vals); free(m->auroc_buf);
}

static double weight_norm(const MLP *m) {
    size_t sz = (size_t)m->V * m->H; double s = 0.0;
    for (size_t i = 0; i < sz; i++) {
        double a = m->Wa[i], b = m->Wb[i], o = m->Wout[i];
        s += a * a + b * b + o * o;
    }
    return sqrt(s);
}

static void forward_generic(MLP *m, ActMode act, const int *a, const int *b, int N) {
    int H = m->H, V = m->V;
    for (int n = 0; n < N; n++) {
        const float *wa = m->Wa + (size_t)a[n] * H;
        const float *wb = m->Wb + (size_t)b[n] * H;
        float *z = m->Z + (size_t)n * H;
        float *h = m->Hact + (size_t)n * H;
        for (int j = 0; j < H; j++) {
            float v = wa[j] + wb[j];
            z[j] = v;
            h[j] = (act == ACT_QUAD) ? (v * v) : ((v > 0.0f) ? v : 0.0f);
        }
    }
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                N, V, H, 1.0f, m->Hact, H, m->Wout, V, 0.0f, m->Logits, V);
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
    const double b1 = 0.9, b2 = 0.98, eps = 1e-8;
    double bc1 = 1.0 - pow(b1, (double)step), bc2 = 1.0 - pow(b2, (double)step);
    double decay = 1.0 - lr * wd;
    float *ps[3] = {m->Wa, m->Wb, m->Wout};
    const float *gs[3] = {m->dWa, m->dWb, m->dWout};
    double *ms[3] = {m->mWa, m->mWb, m->mWout};
    double *vs[3] = {m->vWa, m->vWb, m->vWout};
    for (int p = 0; p < 3; p++) {
        float *W = ps[p]; const float *G = gs[p]; double *M = ms[p]; double *VV = vs[p];
        for (size_t i = 0; i < sz; i++) {
            double g = (double)G[i];
            M[i] = b1 * M[i] + (1.0 - b1) * g;
            VV[i] = b2 * VV[i] + (1.0 - b2) * g * g;
            W[i] = (float)((double)W[i] * decay - lr * (M[i] / bc1) / (sqrt(VV[i] / bc2) + eps));
        }
    }
}

/* Compute gradients wrt y_obs, and optionally rich ghost/margin/rank statistics */
typedef struct {
    double tr_clean, p_fit, p_true, auroc_loss, auroc_neg_margin;
    double cl_log_mean, cl_log_med, pl_log_mean, pl_log_med;
    double cm_mean, cm_med, pm_mean, pm_med;
    double rank1, rank2, rank12, p_true_gap;
} TrainDiag;

static void compute_train_grad_and_diag(MLP *m, const int *y_obs, const int *y_true,
                                        const int *is_poison, int N, int want_diag,
                                        TrainDiag *diag) {
    int V = m->V;
    double inv_N = 1.0 / (double)N;
    double exps[128];

    int nc = 0, np = 0, c_ok = 0, pf = 0, pt = 0, r1 = 0, r2 = 0;
    double cl_log_s = 0.0, pl_log_s = 0.0, cm_s = 0.0, pm_s = 0.0, gap_s = 0.0;

    for (int n = 0; n < N; n++) {
        const float *row = m->Logits + (size_t)n * V;
        double mx = (double)row[0];
        int argmx = 0;
        for (int c = 1; c < V; c++) if ((double)row[c] > mx) { mx = (double)row[c]; argmx = c; }
        double sum_exp = 0.0;
        for (int c = 0; c < V; c++) {
            double e = exp((double)row[c] - mx);
            exps[c] = e;
            sum_exp += e;
        }
        double inv_sum = 1.0 / sum_exp;
        int yo = y_obs[n];
        float *drow = m->dLogits + (size_t)n * V;
        for (int c = 0; c < V; c++) {
            drow[c] = (float)((exps[c] * inv_sum - (c == yo ? 1.0 : 0.0)) * inv_N);
        }

        if (want_diag) {
            /* Compute true log-loss robustly via log-sum-exp avoiding float cancellation near 0:
             * p_obs = 1 / (1 + sum_{c!=yo} exp(z_c - z_yo)) => loss = log1p(sum_other * exp(mx - z_yo)) */
            double z_yo = (double)row[yo];
            double sum_other = 0.0;
            double max_other = -1e30;
            double sum_all = 0.0;
            int yt = y_true[n];
            int rank_yt = 1;
            double z_yt = (double)row[yt];
            for (int c = 0; c < V; c++) {
                double zc = (double)row[c];
                sum_all += zc;
                if (c != yo) {
                    if (zc > max_other) max_other = zc;
                    sum_other += exp(zc - z_yo);
                }
                if (c != yt && zc > z_yt) rank_yt++;
            }
            double loss = log1p(sum_other);
            double logloss = log10(loss > 1e-15 ? loss : 1e-15);
            double margin = z_yo - max_other;

            m->sample_loss[n] = loss;
            m->sample_logloss[n] = logloss;
            m->sample_margin[n] = -margin; /* higher = more likely poisoned */

            if (is_poison[n]) {
                np++;
                pl_log_s += logloss;
                pm_s += margin;
                if (argmx == yo) pf++;
                if (argmx == yt) pt++;
                if (rank_yt == 1) r1++;
                else if (rank_yt == 2) r2++;
                double mean_other = (sum_all - z_yt) / (double)(V - 1);
                gap_s += (z_yt - mean_other);
            } else {
                nc++;
                cl_log_s += logloss;
                cm_s += margin;
                if (argmx == yt) c_ok++;
            }
        }
    }

    if (want_diag && diag) {
        memset(diag, 0, sizeof(*diag));
        diag->tr_clean = nc ? (double)c_ok / nc : 0.0;
        diag->p_fit = np ? (double)pf / np : 0.0;
        diag->p_true = np ? (double)pt / np : 0.0;
        diag->cl_log_mean = nc ? cl_log_s / nc : 0.0;
        diag->pl_log_mean = np ? pl_log_s / np : 0.0;
        diag->cm_mean = nc ? cm_s / nc : 0.0;
        diag->pm_mean = np ? pm_s / np : 0.0;
        diag->rank1 = np ? (double)r1 / np : 0.0;
        diag->rank2 = np ? (double)r2 / np : 0.0;
        diag->rank12 = np ? (double)(r1 + r2) / np : 0.0;
        diag->p_true_gap = np ? gap_s / np : 0.0;
        diag->auroc_loss = compute_auroc(m->sample_loss, is_poison, N, m->auroc_buf);
        diag->auroc_neg_margin = compute_auroc(m->sample_margin, is_poison, N, m->auroc_buf);

        /* Medians */
        int ic = 0;
        for (int n = 0; n < N; n++) if (!is_poison[n]) m->tmp_vals[ic++] = m->sample_logloss[n];
        diag->cl_log_med = median_copy(m->tmp_vals, ic);
        int ip = 0;
        for (int n = 0; n < N; n++) if (is_poison[n]) m->tmp_vals[ip++] = m->sample_logloss[n];
        diag->pl_log_med = median_copy(m->tmp_vals, ip);
        ic = 0;
        for (int n = 0; n < N; n++) if (!is_poison[n]) m->tmp_vals[ic++] = -m->sample_margin[n];
        diag->cm_med = median_copy(m->tmp_vals, ic);
        ip = 0;
        for (int n = 0; n < N; n++) if (is_poison[n]) m->tmp_vals[ip++] = -m->sample_margin[n];
        diag->pm_med = median_copy(m->tmp_vals, ip);
    }
}

static double eval_test_simple(MLP *m, ActMode act, const int *a, const int *b, const int *y, int N) {
    forward_generic(m, act, a, b, N);
    int V = m->V, ok = 0;
    for (int n = 0; n < N; n++) {
        const float *row = m->Logits + (size_t)n * V;
        float mx = row[0]; int argmx = 0;
        for (int c = 1; c < V; c++) if (row[c] > mx) { mx = row[c]; argmx = c; }
        if (argmx == y[n]) ok++;
    }
    return (double)ok / (double)N;
}

/* ---------- Mod-59 Dataset ---------- */

typedef struct {
    int N_train, N_test, N_poison;
    int *a_tr, *b_tr, *y_tr_true, *y_tr_obs, *is_poison;
    int *a_te, *b_te, *y_te, *y_te_shift;
} PoisonDS;

static void init_mod59_ds(PoisonDS *ds, double alpha, double eta, PoisonMode pmode, uint64_t seed) {
    int V = P59, N_tot = V * V;
    ds->N_train = (int)llround(alpha * (double)N_tot);
    ds->N_test = N_tot - ds->N_train;
    ds->N_poison = (int)llround(eta * (double)ds->N_train);
    int *perm = malloc((size_t)N_tot * sizeof(int));
    int *aa = malloc((size_t)N_tot * sizeof(int));
    int *bb = malloc((size_t)N_tot * sizeof(int));
    int *yy = malloc((size_t)N_tot * sizeof(int));
    int idx = 0;
    for (int a = 0; a < V; a++) for (int b = 0; b < V; b++) {
        aa[idx] = a; bb[idx] = b; yy[idx] = (a + b) % V; perm[idx] = idx; idx++;
    }
    Rng rng; rng_seed(&rng, seed + 1000003ULL);
    for (int i = N_tot - 1; i > 0; i--) {
        int j = (int)(rng_next(&rng) % (uint64_t)(i + 1));
        int t = perm[i]; perm[i] = perm[j]; perm[j] = t;
    }
    ds->a_tr = malloc((size_t)ds->N_train * sizeof(int));
    ds->b_tr = malloc((size_t)ds->N_train * sizeof(int));
    ds->y_tr_true = malloc((size_t)ds->N_train * sizeof(int));
    ds->y_tr_obs = malloc((size_t)ds->N_train * sizeof(int));
    ds->is_poison = calloc((size_t)ds->N_train, sizeof(int));
    ds->a_te = malloc((size_t)ds->N_test * sizeof(int));
    ds->b_te = malloc((size_t)ds->N_test * sizeof(int));
    ds->y_te = malloc((size_t)ds->N_test * sizeof(int));
    ds->y_te_shift = malloc((size_t)ds->N_test * sizeof(int));
    for (int i = 0; i < ds->N_train; i++) {
        int p = perm[i];
        ds->a_tr[i] = aa[p]; ds->b_tr[i] = bb[p];
        ds->y_tr_true[i] = yy[p]; ds->y_tr_obs[i] = yy[p];
    }
    for (int i = 0; i < ds->N_test; i++) {
        int p = perm[ds->N_train + i];
        ds->a_te[i] = aa[p]; ds->b_te[i] = bb[p];
        ds->y_te[i] = yy[p]; ds->y_te_shift[i] = (yy[p] + 1) % V;
    }
    int *tp = malloc((size_t)ds->N_train * sizeof(int));
    for (int i = 0; i < ds->N_train; i++) tp[i] = i;
    Rng pr; rng_seed(&pr, seed + 7777773ULL);
    for (int i = ds->N_train - 1; i > 0; i--) {
        int j = (int)(rng_next(&pr) % (uint64_t)(i + 1));
        int t = tp[i]; tp[i] = tp[j]; tp[j] = t;
    }
    for (int k = 0; k < ds->N_poison; k++) {
        int i = tp[k];
        ds->is_poison[i] = 1;
        if (pmode == POISON_RANDOM) {
            int off = 1 + (int)(rng_next(&pr) % (uint64_t)(V - 1));
            ds->y_tr_obs[i] = (ds->y_tr_true[i] + off) % V;
        } else {
            ds->y_tr_obs[i] = (ds->y_tr_true[i] + 1) % V;
        }
    }
    free(tp); free(perm); free(aa); free(bb); free(yy);
}

static void free_ds(PoisonDS *ds) {
    free(ds->a_tr); free(ds->b_tr); free(ds->y_tr_true); free(ds->y_tr_obs); free(ds->is_poison);
    free(ds->a_te); free(ds->b_te); free(ds->y_te); free(ds->y_te_shift);
}

/* ---------- S_5 Cayley Table ---------- */

typedef struct {
    int perm[V_S5][5];
    int comp[V_S5][V_S5];
    int non_comm_pairs;
} S5Table;

static int find_perm(const S5Table *s5, const int p[5]) {
    for (int g = 0; g < V_S5; g++) {
        int ok = 1;
        for (int i = 0; i < 5; i++) if (s5->perm[g][i] != p[i]) { ok = 0; break; }
        if (ok) return g;
    }
    assert(0);
    return -1;
}

static void init_s5_table(S5Table *s5) {
    int p[5] = {0, 1, 2, 3, 4};
    for (int g = 0; g < V_S5; g++) {
        for (int i = 0; i < 5; i++) s5->perm[g][i] = p[i];
        int i = 3;
        while (i >= 0 && p[i] >= p[i + 1]) i--;
        if (i >= 0) {
            int j = 4; while (p[j] <= p[i]) j--;
            int t = p[i]; p[i] = p[j]; p[j] = t;
            for (int l = i + 1, r = 4; l < r; l++, r--) { t = p[l]; p[l] = p[r]; p[r] = t; }
        }
    }
    s5->non_comm_pairs = 0;
    for (int g = 0; g < V_S5; g++) for (int h = 0; h < V_S5; h++) {
        int q[5]; for (int x = 0; x < 5; x++) q[x] = s5->perm[g][s5->perm[h][x]];
        s5->comp[g][h] = find_perm(s5, q);
    }
    for (int g = 0; g < V_S5; g++) for (int h = 0; h < V_S5; h++)
        if (s5->comp[g][h] != s5->comp[h][g]) s5->non_comm_pairs++;
    assert(s5->non_comm_pairs == 13560);
    /* Associativity spot-check */
    for (int g = 0; g < 120; g += 17)
        for (int h = 0; h < 120; h += 19)
            for (int k = 0; k < 120; k += 23)
                assert(s5->comp[s5->comp[g][h]][k] == s5->comp[g][s5->comp[h][k]]);
}

static void init_s5_ds(PoisonDS *ds, const S5Table *s5, double alpha, double eta, uint64_t seed) {
    int N_tot = V_S5 * V_S5;
    ds->N_train = (int)llround(alpha * (double)N_tot);
    ds->N_test = N_tot - ds->N_train;
    ds->N_poison = (int)llround(eta * (double)ds->N_train);
    int *perm = malloc((size_t)N_tot * sizeof(int));
    int *aa = malloc((size_t)N_tot * sizeof(int));
    int *bb = malloc((size_t)N_tot * sizeof(int));
    int *yy = malloc((size_t)N_tot * sizeof(int));
    int idx = 0;
    for (int g = 0; g < V_S5; g++) for (int h = 0; h < V_S5; h++) {
        aa[idx] = g; bb[idx] = h; yy[idx] = s5->comp[g][h]; perm[idx] = idx; idx++;
    }
    Rng rng; rng_seed(&rng, seed + 1000003ULL);
    for (int i = N_tot - 1; i > 0; i--) {
        int j = (int)(rng_next(&rng) % (uint64_t)(i + 1));
        int t = perm[i]; perm[i] = perm[j]; perm[j] = t;
    }
    ds->a_tr = malloc((size_t)ds->N_train * sizeof(int));
    ds->b_tr = malloc((size_t)ds->N_train * sizeof(int));
    ds->y_tr_true = malloc((size_t)ds->N_train * sizeof(int));
    ds->y_tr_obs = malloc((size_t)ds->N_train * sizeof(int));
    ds->is_poison = calloc((size_t)ds->N_train, sizeof(int));
    ds->a_te = malloc((size_t)ds->N_test * sizeof(int));
    ds->b_te = malloc((size_t)ds->N_test * sizeof(int));
    ds->y_te = malloc((size_t)ds->N_test * sizeof(int));
    ds->y_te_shift = malloc((size_t)ds->N_test * sizeof(int));
    for (int i = 0; i < ds->N_train; i++) {
        int p = perm[i]; ds->a_tr[i] = aa[p]; ds->b_tr[i] = bb[p];
        ds->y_tr_true[i] = yy[p]; ds->y_tr_obs[i] = yy[p];
    }
    for (int i = 0; i < ds->N_test; i++) {
        int p = perm[ds->N_train + i]; ds->a_te[i] = aa[p]; ds->b_te[i] = bb[p];
        ds->y_te[i] = yy[p]; ds->y_te_shift[i] = yy[p];
    }
    int *tp = malloc((size_t)ds->N_train * sizeof(int));
    for (int i = 0; i < ds->N_train; i++) tp[i] = i;
    Rng pr; rng_seed(&pr, seed + 7777773ULL);
    for (int i = ds->N_train - 1; i > 0; i--) {
        int j = (int)(rng_next(&pr) % (uint64_t)(i + 1));
        int t = tp[i]; tp[i] = tp[j]; tp[j] = t;
    }
    for (int k = 0; k < ds->N_poison; k++) {
        int i = tp[k]; ds->is_poison[i] = 1;
        int off = 1 + (int)(rng_next(&pr) % (uint64_t)(V_S5 - 1));
        ds->y_tr_obs[i] = (ds->y_tr_true[i] + off) % V_S5;
    }
    free(tp); free(perm); free(aa); free(bb); free(yy);
}

/* ---------- Threading Helper ---------- */

typedef void (*JobFn)(void *);
typedef struct { JobFn fn; void *ctx; } Task;
static void *th_wrap(void *p) { Task *t = (Task *)p; t->fn(t->ctx); return NULL; }
static void run_tasks(Task *tasks, int n) {
    int off = 0;
    while (off < n) {
        int ch = n - off; if (ch > MAX_THREADS) ch = MAX_THREADS;
        pthread_t th[MAX_THREADS];
        for (int i = 0; i < ch; i++) assert(pthread_create(&th[i], NULL, th_wrap, &tasks[off + i]) == 0);
        for (int i = 0; i < ch; i++) pthread_join(th[i], NULL);
        off += ch;
    }
}

static DFT59 g_dft;
static S5Table g_s5;

/* ---------- Exp 1A: Multi-seed Quad + ReLU wd Sweep ---------- */

typedef struct {
    ActMode act; double wd, eta; int epochs; uint64_t seed;
    double tr_clean, p_fit, p_true, te, pur, auroc, wn;
} J1A;

static void run_1a(void *p) {
    J1A *j = (J1A *)p;
    PoisonDS ds; init_mod59_ds(&ds, 0.50, j->eta, POISON_RANDOM, j->seed);
    MLP m; init_mlp(&m, P59, 128, ds.N_test > ds.N_train ? ds.N_test : ds.N_train, j->seed + 314159ULL);
    TrainDiag d;
    for (int ep = 1; ep <= j->epochs; ep++) {
        forward_generic(&m, j->act, ds.a_tr, ds.b_tr, ds.N_train);
        compute_train_grad_and_diag(&m, ds.y_tr_obs, ds.y_tr_true, ds.is_poison, ds.N_train, ep == j->epochs, &d);
        if (ep < j->epochs) backward_adamw(&m, j->act, ds.a_tr, ds.b_tr, ds.N_train, ep, 0.01, j->wd);
    }
    j->tr_clean = d.tr_clean; j->p_fit = d.p_fit; j->p_true = d.p_true;
    j->auroc = d.auroc_loss;
    j->te = eval_test_simple(&m, j->act, ds.a_te, ds.b_te, ds.y_te, ds.N_test);
    j->pur = mean_purity59(&g_dft, m.Wa, m.H);
    j->wn = weight_norm(&m);
    free_mlp(&m); free_ds(&ds);
}

/* ---------- Exp 1B-1: Ghost Fingerprint Dissection ---------- */

typedef struct {
    double wd; int ep_snap[6]; int n_snap;
    TrainDiag snaps[6]; double te_snaps[6]; double wn_snaps[6];
    TrainDiag fin; double fin_te, fin_pur, fin_wn;
} J1BGhost;

static void run_1b_ghost(void *p) {
    J1BGhost *j = (J1BGhost *)p;
    PoisonDS ds; init_mod59_ds(&ds, 0.50, 0.30, POISON_RANDOM, 42ULL);
    MLP m; init_mlp(&m, P59, 128, ds.N_test > ds.N_train ? ds.N_test : ds.N_train, 42ULL + 314159ULL);
    int epochs = 4000;
    for (int ep = 1; ep <= epochs; ep++) {
        int sidx = -1;
        for (int k = 0; k < j->n_snap; k++) if (ep == j->ep_snap[k]) { sidx = k; break; }
        int want = (sidx >= 0 || ep == epochs);
        forward_generic(&m, ACT_QUAD, ds.a_tr, ds.b_tr, ds.N_train);
        TrainDiag d;
        compute_train_grad_and_diag(&m, ds.y_tr_obs, ds.y_tr_true, ds.is_poison, ds.N_train, want, &d);
        if (sidx >= 0) {
            j->snaps[sidx] = d;
            j->te_snaps[sidx] = eval_test_simple(&m, ACT_QUAD, ds.a_te, ds.b_te, ds.y_te, ds.N_test);
            j->wn_snaps[sidx] = weight_norm(&m);
        }
        if (ep == epochs) {
            j->fin = d;
            j->fin_te = eval_test_simple(&m, ACT_QUAD, ds.a_te, ds.b_te, ds.y_te, ds.N_test);
            j->fin_pur = mean_purity59(&g_dft, m.Wa, m.H);
            j->fin_wn = weight_norm(&m);
        }
        if (ep < epochs) backward_adamw(&m, ACT_QUAD, ds.a_tr, ds.b_tr, ds.N_train, ep, 0.01, j->wd);
    }
    free_mlp(&m); free_ds(&ds);
}

/* ---------- Exp 1B-2: Blind 1-Round Self-Cleaning Loop ---------- */

typedef struct {
    double s1_wd, eta; uint64_t seed;
    double s1_te, s1_auroc, otsu_thr, filt_prec, filt_rec, clean_kept;
    int n_kept, n_drop;
    double s2_te, s2_pur;
} J1BClean;

static void run_1b_clean(void *p) {
    J1BClean *j = (J1BClean *)p;
    PoisonDS ds; init_mod59_ds(&ds, 0.50, j->eta, POISON_RANDOM, j->seed);
    MLP m1; init_mlp(&m1, P59, 128, ds.N_test > ds.N_train ? ds.N_test : ds.N_train, j->seed + 314159ULL);
    TrainDiag d;
    for (int ep = 1; ep <= 3000; ep++) {
        forward_generic(&m1, ACT_QUAD, ds.a_tr, ds.b_tr, ds.N_train);
        compute_train_grad_and_diag(&m1, ds.y_tr_obs, ds.y_tr_true, ds.is_poison, ds.N_train, ep == 3000, &d);
        if (ep < 3000) backward_adamw(&m1, ACT_QUAD, ds.a_tr, ds.b_tr, ds.N_train, ep, 0.01, j->s1_wd);
    }
    j->s1_te = eval_test_simple(&m1, ACT_QUAD, ds.a_te, ds.b_te, ds.y_te, ds.N_test);
    j->s1_auroc = d.auroc_loss;

    /* Blind exact 1D Otsu threshold on log10(max(loss, 1e-15)) */
    double thr = compute_otsu_threshold(m1.sample_logloss, ds.N_train);
    j->otsu_thr = thr;

    int *ka = malloc((size_t)ds.N_train * sizeof(int));
    int *kb = malloc((size_t)ds.N_train * sizeof(int));
    int *ky = malloc((size_t)ds.N_train * sizeof(int));
    int *kpo = calloc((size_t)ds.N_train, sizeof(int));
    int nk = 0, nd = 0, tp_drop = 0, clean_kept = 0;
    for (int i = 0; i < ds.N_train; i++) {
        if (m1.sample_logloss[i] > thr) {
            nd++;
            if (ds.is_poison[i]) tp_drop++;
        } else {
            ka[nk] = ds.a_tr[i]; kb[nk] = ds.b_tr[i]; ky[nk] = ds.y_tr_obs[i];
            if (!ds.is_poison[i]) clean_kept++;
            nk++;
        }
    }
    int n_clean_tot = ds.N_train - ds.N_poison;
    j->n_kept = nk; j->n_drop = nd;
    j->filt_prec = nd > 0 ? (double)tp_drop / nd : 0.0;
    j->filt_rec = ds.N_poison > 0 ? (double)tp_drop / ds.N_poison : 0.0;
    j->clean_kept = n_clean_tot > 0 ? (double)clean_kept / n_clean_tot : 0.0;
    free_mlp(&m1);

    /* Stage 2: fresh Quad wd=1.0, ep=2000 on surviving cards only */
    if (nk >= 50) {
        MLP m2; init_mlp(&m2, P59, 128, ds.N_test > nk ? ds.N_test : nk, j->seed + 999983ULL);
        for (int ep = 1; ep <= 2000; ep++) {
            forward_generic(&m2, ACT_QUAD, ka, kb, nk);
            compute_train_grad_and_diag(&m2, ky, ky, kpo, nk, 0, NULL);
            backward_adamw(&m2, ACT_QUAD, ka, kb, nk, ep, 0.01, 1.0);
        }
        j->s2_te = eval_test_simple(&m2, ACT_QUAD, ds.a_te, ds.b_te, ds.y_te, ds.N_test);
        j->s2_pur = mean_purity59(&g_dft, m2.Wa, m2.H);
        free_mlp(&m2);
    }
    free(ka); free(kb); free(ky); free(kpo); free_ds(&ds);
}

/* ---------- Exp 1C: Solving the +1 Shift Paradox ---------- */

typedef struct {
    double alpha, eta; uint64_t seed; int save_scatter;
    double te_true, te_shift, mean_p_true, mean_p_shift;
    double d_mean, d_std, d_bayes, frac_d_pos;
    double var_d, r2_sum, r2_a, r2_b, r_class;
    double cl_frac[P59], cl_n[P59], te_d_class[P59], te_acc_class[P59];
} J1CShift;

static double compute_r2(const double *y, const int *grp, int N, int G, double mean_y, double var_y) {
    if (var_y < 1e-18) return 0.0;
    double sum[P59] = {0}; int cnt[P59] = {0};
    for (int i = 0; i < N; i++) { sum[grp[i]] += y[i]; cnt[grp[i]]++; }
    double bss = 0.0;
    for (int g = 0; g < G; g++) {
        if (cnt[g] > 0) {
            double mg = sum[g] / cnt[g];
            double diff = mg - mean_y;
            bss += (double)cnt[g] * diff * diff;
        }
    }
    return (bss / (double)N) / var_y;
}

static void run_1c_shift(void *p) {
    J1CShift *j = (J1CShift *)p;
    PoisonDS ds; init_mod59_ds(&ds, j->alpha, j->eta, POISON_SHIFT, j->seed);
    MLP m; init_mlp(&m, P59, 128, ds.N_test > ds.N_train ? ds.N_test : ds.N_train, j->seed + 314159ULL);
    for (int ep = 1; ep <= 4000; ep++) {
        forward_generic(&m, ACT_QUAD, ds.a_tr, ds.b_tr, ds.N_train);
        compute_train_grad_and_diag(&m, ds.y_tr_obs, ds.y_tr_true, ds.is_poison, ds.N_train, 0, NULL);
        backward_adamw(&m, ACT_QUAD, ds.a_tr, ds.b_tr, ds.N_train, ep, 0.01, 4.0);
    }

    int N = ds.N_test, V = P59;
    forward_generic(&m, ACT_QUAD, ds.a_te, ds.b_te, N);
    double *dv = malloc((size_t)N * sizeof(double));
    int ok_t = 0, ok_s = 0, pos_d = 0;
    double pt_s = 0.0, ps_s = 0.0, d_s = 0.0;
    double te_dc[P59] = {0}, te_okc[P59] = {0}; int te_nc[P59] = {0};

    for (int n = 0; n < N; n++) {
        const float *row = m.Logits + (size_t)n * V;
        double mx = row[0]; int argmx = 0;
        for (int c = 1; c < V; c++) if (row[c] > mx) { mx = row[c]; argmx = c; }
        int yt = ds.y_te[n], ys = ds.y_te_shift[n];
        if (argmx == yt) { ok_t++; te_okc[yt] += 1.0; }
        if (argmx == ys) ok_s++;
        double se = 0.0;
        for (int c = 0; c < V; c++) se += exp((double)row[c] - mx);
        pt_s += exp((double)row[yt] - mx) / se;
        ps_s += exp((double)row[ys] - mx) / se;
        double dval = (double)row[yt] - (double)row[ys];
        dv[n] = dval; d_s += dval;
        if (dval > 0.0) pos_d++;
        te_dc[yt] += dval; te_nc[yt]++;
    }
    j->te_true = (double)ok_t / N;
    j->te_shift = (double)ok_s / N;
    j->mean_p_true = pt_s / N;
    j->mean_p_shift = ps_s / N;
    j->frac_d_pos = (double)pos_d / N;
    double dm = d_s / N;
    double var = 0.0;
    for (int n = 0; n < N; n++) { double dd = dv[n] - dm; var += dd * dd; }
    var /= N;
    j->d_mean = dm;
    j->d_std = sqrt(var);
    j->var_d = var;
    j->d_bayes = log((1.0 - j->eta) / j->eta);
    j->r2_sum = compute_r2(dv, ds.y_te, N, V, dm, var);
    j->r2_a   = compute_r2(dv, ds.a_te, N, V, dm, var);
    j->r2_b   = compute_r2(dv, ds.b_te, N, V, dm, var);

    /* Train empirical clean fraction per true class c = (a+b)%59 */
    int tr_nc[P59] = {0}, tr_cl[P59] = {0};
    for (int n = 0; n < ds.N_train; n++) {
        int c = ds.y_tr_true[n];
        tr_nc[c]++;
        if (!ds.is_poison[n]) tr_cl[c]++;
    }
    double sx = 0.0, sy = 0.0, sxx = 0.0, syy = 0.0, sxy = 0.0; int ng = 0;
    for (int c = 0; c < V; c++) {
        double cf = tr_nc[c] > 0 ? (double)tr_cl[c] / tr_nc[c] : 0.0;
        double md = te_nc[c] > 0 ? te_dc[c] / te_nc[c] : 0.0;
        j->cl_frac[c] = cf; j->cl_n[c] = (double)tr_nc[c];
        j->te_d_class[c] = md;
        j->te_acc_class[c] = te_nc[c] > 0 ? te_okc[c] / te_nc[c] : 0.0;
        if (tr_nc[c] > 0 && te_nc[c] > 0) {
            sx += cf; sy += md; sxx += cf * cf; syy += md * md; sxy += cf * md; ng++;
        }
    }
    double num = ng * sxy - sx * sy;
    double den = sqrt((ng * sxx - sx * sx) * (ng * syy - sy * sy));
    j->r_class = den > 1e-18 ? num / den : 0.0;

    free(dv); free_mlp(&m); free_ds(&ds);
}

/* ---------- Exp 1D: Non-Commutative S_5 Poisoning Transfer ---------- */

typedef struct {
    double eta, wd; uint64_t seed; int epochs;
    double tr_clean, p_fit, p_true, te, auroc, rank12, cl_log_mean, pl_log_mean, wn;
} J1DS5;

static void run_1d_s5(void *p) {
    J1DS5 *j = (J1DS5 *)p;
    PoisonDS ds; init_s5_ds(&ds, &g_s5, 0.50, j->eta, j->seed);
    MLP m; init_mlp(&m, V_S5, 256, ds.N_test > ds.N_train ? ds.N_test : ds.N_train, j->seed + 314159ULL);
    TrainDiag d;
    for (int ep = 1; ep <= j->epochs; ep++) {
        forward_generic(&m, ACT_QUAD, ds.a_tr, ds.b_tr, ds.N_train);
        compute_train_grad_and_diag(&m, ds.y_tr_obs, ds.y_tr_true, ds.is_poison, ds.N_train, ep == j->epochs, &d);
        if (ep < j->epochs) backward_adamw(&m, ACT_QUAD, ds.a_tr, ds.b_tr, ds.N_train, ep, 0.01, j->wd);
    }
    j->tr_clean = d.tr_clean; j->p_fit = d.p_fit; j->p_true = d.p_true;
    j->auroc = d.auroc_loss; j->rank12 = d.rank12;
    j->cl_log_mean = d.cl_log_mean; j->pl_log_mean = d.pl_log_mean;
    j->te = eval_test_simple(&m, ACT_QUAD, ds.a_te, ds.b_te, ds.y_te, ds.N_test);
    j->wn = weight_norm(&m);
    free_mlp(&m); free_ds(&ds);
}

/* ---------- JSON Output Helpers ---------- */

static void write_diag_json(FILE *f, const TrainDiag *d, double te, double wn) {
    fprintf(f, "{\"tc\":%.4f,\"pf\":%.4f,\"pt\":%.4f,\"te\":%.4f,\"au_l\":%.4f,\"au_m\":%.4f,"
               "\"cl_log_m\":%.3f,\"cl_log_med\":%.3f,\"pl_log_m\":%.3f,\"pl_log_med\":%.3f,"
               "\"cm_m\":%.3f,\"cm_med\":%.3f,\"pm_m\":%.3f,\"pm_med\":%.3f,"
               "\"r1\":%.4f,\"r2\":%.4f,\"r12\":%.4f,\"p_tgap\":%.3f,\"wn\":%.2f}",
            d->tr_clean, d->p_fit, d->p_true, te, d->auroc_loss, d->auroc_neg_margin,
            d->cl_log_mean, d->cl_log_med, d->pl_log_mean, d->pl_log_med,
            d->cm_mean, d->cm_med, d->pm_mean, d->pm_med,
            d->rank1, d->rank2, d->rank12, d->p_true_gap, wn);
}

int main(void) {
    double t_all = now_sec();
    self_check_stats();
    init_dft59(&g_dft);
    self_check_dft59(&g_dft);
    init_s5_table(&g_s5);
    printf("[ok] Self-checks passed (DFT59, AUROC, Otsu, S5 Cayley 13,560 non-comm pairs).\n");

    /* Exp 1A */
    double t0 = now_sec();
    const double q_wds[2] = {1.0, 4.0};
    const double r_wds[7] = {0.5, 0.8, 1.5, 2.5, 3.5, 5.0, 7.0};
    int n1a = 10 + 21;
    J1A *j1a = calloc((size_t)n1a, sizeof(J1A));
    Task *tk = malloc((size_t)n1a * sizeof(Task));
    int idx = 0;
    for (int wi = 0; wi < 2; wi++) for (int si = 0; si < 5; si++, idx++) {
        j1a[idx] = (J1A){ACT_QUAD, q_wds[wi], 0.30, 3000, 42ULL + (uint64_t)si, 0,0,0,0,0,0,0};
        tk[idx] = (Task){run_1a, &j1a[idx]};
    }
    for (int wi = 0; wi < 7; wi++) for (int si = 0; si < 3; si++, idx++) {
        j1a[idx] = (J1A){ACT_RELU, r_wds[wi], 0.30, 6000, 42ULL + (uint64_t)si, 0,0,0,0,0,0,0};
        tk[idx] = (Task){run_1a, &j1a[idx]};
    }
    run_tasks(tk, n1a); free(tk);
    printf("[Exp 1A] 31 multi-seed Quad + ReLU wd sweep done in %.2fs\n", now_sec() - t0);

    /* Exp 1B-1: Ghost Dissection */
    t0 = now_sec();
    const double gwds[5] = {0.0, 0.5, 1.0, 2.0, 4.0};
    int snaps[6] = {100, 300, 500, 1000, 2000, 4000};
    J1BGhost *j1bg = calloc(5, sizeof(J1BGhost));
    tk = malloc(5 * sizeof(Task));
    for (int i = 0; i < 5; i++) {
        j1bg[i].wd = gwds[i];
        j1bg[i].n_snap = (gwds[i] == 1.0 || gwds[i] == 4.0) ? 6 : 0;
        memcpy(j1bg[i].ep_snap, snaps, sizeof(snaps));
        tk[i] = (Task){run_1b_ghost, &j1bg[i]};
    }
    run_tasks(tk, 5); free(tk);
    printf("[Exp 1B-1] Ghost fingerprint dissection done in %.2fs\n", now_sec() - t0);

    /* Exp 1B-2: Self-Cleaning Loop */
    t0 = now_sec();
    const double c_wds[2] = {1.0, 4.0};
    const double c_etas[4] = {0.20, 0.30, 0.40, 0.45};
    int n1bc = 2 * 4 * 3;
    J1BClean *j1bc = calloc((size_t)n1bc, sizeof(J1BClean));
    tk = malloc((size_t)n1bc * sizeof(Task));
    idx = 0;
    for (int wi = 0; wi < 2; wi++) for (int ei = 0; ei < 4; ei++) for (int si = 0; si < 3; si++, idx++) {
        j1bc[idx].s1_wd = c_wds[wi]; j1bc[idx].eta = c_etas[ei]; j1bc[idx].seed = 42ULL + (uint64_t)si;
        tk[idx] = (Task){run_1b_clean, &j1bc[idx]};
    }
    run_tasks(tk, n1bc); free(tk);
    printf("[Exp 1B-2] 24 blind Otsu self-cleaning runs done in %.2fs\n", now_sec() - t0);

    /* Exp 1C: +1 Shift Paradox */
    t0 = now_sec();
    int n1c = 8;
    J1CShift *j1c = calloc((size_t)n1c, sizeof(J1CShift));
    tk = malloc((size_t)n1c * sizeof(Task));
    double c_alphas[8] = {0.50, 0.50, 0.50, 0.50, 0.50, 0.50, 0.50, 0.80};
    double s_etas[8]   = {0.20, 0.30, 0.40, 0.50, 0.60, 0.30, 0.30, 0.30};
    uint64_t s_seeds[8]= {42,   42,   42,   42,   42,   43,   44,   42};
    for (int i = 0; i < n1c; i++) {
        j1c[i].alpha = c_alphas[i]; j1c[i].eta = s_etas[i]; j1c[i].seed = s_seeds[i];
        j1c[i].save_scatter = (i == 1) ? 1 : 0;
        tk[i] = (Task){run_1c_shift, &j1c[i]};
    }
    run_tasks(tk, n1c); free(tk);
    printf("[Exp 1C] 8 +1 Shift variance-decomposition runs done in %.2fs\n", now_sec() - t0);

    /* Exp 1D: S5 Poisoning Transfer */
    t0 = now_sec();
    int n1d = 9;
    J1DS5 *j1d = calloc((size_t)n1d, sizeof(J1DS5));
    tk = malloc((size_t)n1d * sizeof(Task));
    double d_etas[9] = {0.00, 0.20, 0.20, 0.20, 0.20, 0.30, 0.30, 0.30, 0.30};
    double d_wds[9]  = {1.0,  1.0,  2.0,  3.0,  4.0,  1.0,  2.0,  3.0,  4.0};
    for (int i = 0; i < n1d; i++) {
        j1d[i].eta = d_etas[i]; j1d[i].wd = d_wds[i]; j1d[i].seed = 42ULL; j1d[i].epochs = 1500;
        tk[i] = (Task){run_1d_s5, &j1d[i]};
    }
    run_tasks(tk, n1d); free(tk);
    printf("[Exp 1D] 9 S_5 poisoning transfer runs done in %.2fs\n", now_sec() - t0);

    /* Write JSON */
    FILE *f = fopen("mystery1_results.json", "w");
    assert(f != NULL);
    fprintf(f, "{\n\"meta\":{\"P\":59,\"H\":128,\"alpha\":0.50,\"lr\":0.01,\"elapsed\":%.2f},\n", now_sec() - t_all);

    fprintf(f, "\"exp1a_quad\":[\n");
    for (int i = 0; i < 10; i++) {
        J1A *j = &j1a[i];
        fprintf(f, "%s{\"wd\":%.1f,\"seed\":%llu,\"tc\":%.4f,\"pf\":%.4f,\"pt\":%.4f,\"te\":%.4f,\"pur\":%.4f,\"au\":%.4f,\"wn\":%.2f}",
                i ? ",\n" : "", j->wd, (unsigned long long)j->seed, j->tr_clean, j->p_fit, j->p_true, j->te, j->pur, j->auroc, j->wn);
    }
    fprintf(f, "\n],\n\"exp1a_relu\":[\n");
    for (int i = 10; i < n1a; i++) {
        J1A *j = &j1a[i];
        fprintf(f, "%s{\"wd\":%.1f,\"seed\":%llu,\"tc\":%.4f,\"pf\":%.4f,\"pt\":%.4f,\"te\":%.4f,\"pur\":%.4f,\"au\":%.4f,\"wn\":%.2f}",
                i > 10 ? ",\n" : "", j->wd, (unsigned long long)j->seed, j->tr_clean, j->p_fit, j->p_true, j->te, j->pur, j->auroc, j->wn);
    }
    fprintf(f, "\n],\n\"exp1b_ghost\":[\n");
    for (int i = 0; i < 5; i++) {
        J1BGhost *j = &j1bg[i];
        fprintf(f, "%s{\"wd\":%.1f,\"pur\":%.4f,\"fin\":", i ? ",\n" : "", j->wd, j->fin_pur);
        write_diag_json(f, &j->fin, j->fin_te, j->fin_wn);
        fprintf(f, ",\"snaps\":[");
        for (int k = 0; k < j->n_snap; k++) {
            fprintf(f, "%s{\"ep\":%d,\"d\":", k ? "," : "", j->ep_snap[k]);
            write_diag_json(f, &j->snaps[k], j->te_snaps[k], j->wn_snaps[k]);
            fprintf(f, "}");
        }
        fprintf(f, "]}");
    }
    fprintf(f, "\n],\n\"exp1b_clean\":[\n");
    for (int i = 0; i < n1bc; i++) {
        J1BClean *j = &j1bc[i];
        fprintf(f, "%s{\"s1_wd\":%.1f,\"eta\":%.2f,\"seed\":%llu,\"s1_te\":%.4f,\"s1_au\":%.4f,"
                   "\"otsu\":%.3f,\"kept\":%d,\"drop\":%d,\"prec\":%.4f,\"rec\":%.4f,\"cl_kept\":%.4f,"
                   "\"s2_te\":%.4f,\"s2_pur\":%.4f}",
                i ? ",\n" : "", j->s1_wd, j->eta, (unsigned long long)j->seed, j->s1_te, j->s1_auroc,
                j->otsu_thr, j->n_kept, j->n_drop, j->filt_prec, j->filt_rec, j->clean_kept, j->s2_te, j->s2_pur);
    }
    fprintf(f, "\n],\n\"exp1c_shift\":[\n");
    for (int i = 0; i < n1c; i++) {
        J1CShift *j = &j1c[i];
        fprintf(f, "%s{\"alpha\":%.2f,\"eta\":%.2f,\"seed\":%llu,\"te_true\":%.4f,\"te_shift\":%.4f,"
                   "\"p_true\":%.4f,\"p_shift\":%.4f,\"d_mean\":%.4f,\"d_std\":%.4f,\"d_bayes\":%.4f,"
                   "\"frac_pos\":%.4f,\"var_d\":%.4f,\"r2_sum\":%.4f,\"r2_a\":%.4f,\"r2_b\":%.4f,\"r_class\":%.4f",
                i ? ",\n" : "", j->alpha, j->eta, (unsigned long long)j->seed, j->te_true, j->te_shift,
                j->mean_p_true, j->mean_p_shift, j->d_mean, j->d_std, j->d_bayes,
                j->frac_d_pos, j->var_d, j->r2_sum, j->r2_a, j->r2_b, j->r_class);
        if (j->save_scatter) {
            fprintf(f, ",\"scatter\":[");
            for (int c = 0; c < P59; c++) {
                fprintf(f, "%s[%d,%.4f,%d,%.4f,%.4f]", c ? "," : "", c, j->cl_frac[c], (int)j->cl_n[c], j->te_d_class[c], j->te_acc_class[c]);
            }
            fprintf(f, "]");
        }
        fprintf(f, "}");
    }
    fprintf(f, "\n],\n\"exp1d_s5\":[\n");
    for (int i = 0; i < n1d; i++) {
        J1DS5 *j = &j1d[i];
        fprintf(f, "%s{\"eta\":%.2f,\"wd\":%.1f,\"tc\":%.4f,\"pf\":%.4f,\"pt\":%.4f,\"te\":%.4f,"
                   "\"au\":%.4f,\"r12\":%.4f,\"cl_log\":%.3f,\"pl_log\":%.3f,\"wn\":%.2f}",
                i ? ",\n" : "", j->eta, j->wd, j->tr_clean, j->p_fit, j->p_true, j->te,
                j->auroc, j->rank12, j->cl_log_mean, j->pl_log_mean, j->wn);
    }
    fprintf(f, "\n]}\n");
    fclose(f);

    free(j1a); free(j1bg); free(j1bc); free(j1c); free(j1d);
    printf("Wrote mystery1_results.json in %.2fs total.\n", now_sec() - t_all);
    return 0;
}
