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
#define HIST_BINS 24
#define HIST_MAX_LOSS 12.0
#define MAX_TRAJ 300
#define MAX_THREADS 8

typedef enum {
    ACT_RELU = 0,
    ACT_QUAD = 1
} ActMode;

typedef enum {
    POISON_RANDOM = 0,
    POISON_SHIFT = 1
} PoisonMode;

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

static double compute_mean_purity(const DFTBasis *d, const float *Wa, int H) {
    int V = d->V;
    double x[PRIME_P];
    double neuron_norm2[256];
    double neuron_purity[256];
    double max_norm2 = 0.0;

    for (int j = 0; j < H; j++) {
        for (int t = 0; t < V; t++) x[t] = (double)Wa[t * H + j];
        double total_p = 0.0, max_p = 0.0;
        for (int k = 1; k <= K_MAX; k++) {
            const double *cb = d->cos_b + k * V;
            const double *sb = d->sin_b + k * V;
            double c = 0.0, s = 0.0;
            for (int t = 0; t < V; t++) {
                c += cb[t] * x[t];
                s += sb[t] * x[t];
            }
            double p = c * c + s * s;
            total_p += p;
            if (p > max_p) max_p = p;
        }
        neuron_norm2[j] = total_p;
        if (total_p > max_norm2) max_norm2 = total_p;
        neuron_purity[j] = (total_p > 1e-30) ? (max_p / total_p) : 0.0;
    }
    if (max_norm2 <= 1e-30) return 0.0;
    double thresh = 1e-4 * max_norm2; /* norm > 1% of max */
    double sum_pur = 0.0;
    int count = 0;
    for (int j = 0; j < H; j++) {
        if (neuron_norm2[j] > thresh) {
            sum_pur += neuron_purity[j];
            count++;
        }
    }
    return (count > 0) ? (sum_pur / (double)count) : 0.0;
}

static void self_check_dft(const DFTBasis *d) {
    int V = d->V, H = 8;
    Rng rng; rng_seed(&rng, 424242ULL);
    float M[PRIME_P * 8];
    double frob2 = 0.0;
    for (int i = 0; i < V * H; i++) {
        M[i] = rng_uniform_range(&rng, -1.0f, 1.0f);
        frob2 += (double)M[i] * (double)M[i];
    }
    double psum = 0.0;
    for (int j = 0; j < H; j++) {
        for (int k = 0; k <= K_MAX; k++) {
            const double *cb = d->cos_b + k * V;
            const double *sb = d->sin_b + k * V;
            double c = 0.0, s = 0.0;
            for (int t = 0; t < V; t++) {
                double x = (double)M[t * H + j];
                c += cb[t] * x;
                if (k >= 1) s += sb[t] * x;
            }
            psum += c * c + s * s;
        }
    }
    assert(fabs(psum - frob2) / frob2 < 1e-4);

    /* Pure sinusoid must have purity == 1.0 */
    float pure[PRIME_P];
    for (int t = 0; t < V; t++) pure[t] = (float)cos(2.0 * M_PI * 7.0 * t / V + 0.5);
    double pur = compute_mean_purity(d, pure, 1);
    assert(fabs(pur - 1.0) < 1e-4);
}

/* ---------- Exact Mann-Whitney U AUROC (with average-rank tie handling) ---------- */

typedef struct {
    double score;
    int label;
} ScorePair;

static int cmp_score_pair(const void *a, const void *b) {
    double sa = ((const ScorePair *)a)->score;
    double sb = ((const ScorePair *)b)->score;
    if (sa < sb) return -1;
    if (sa > sb) return 1;
    return 0;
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
    double rank_sum_pos = 0.0;
    int i = 0;
    while (i < N) {
        int j = i + 1;
        while (j < N && buf[j].score == buf[i].score) j++;
        /* 1-indexed average rank for tied block [i, j-1] */
        double avg_rank = 0.5 * (double)(i + 1 + j);
        for (int t = i; t < j; t++) {
            if (buf[t].label) rank_sum_pos += avg_rank;
        }
        i = j;
    }
    double U = rank_sum_pos - (double)n_pos * (double)(n_pos + 1) * 0.5;
    return U / ((double)n_pos * (double)n_neg);
}

static void self_check_auroc(void) {
    ScorePair buf[8];
    double s1[6] = {0.1, 0.2, 0.3, 4.0, 5.0, 6.0};
    int l1[6]    = {0,   0,   0,   1,   1,   1};
    double a1 = compute_auroc(s1, l1, 6, buf);
    assert(fabs(a1 - 1.0) < 1e-12);

    int l2[6]    = {1,   1,   1,   0,   0,   0};
    double a2 = compute_auroc(s1, l2, 6, buf);
    assert(fabs(a2 - 0.0) < 1e-12);

    double s3[6] = {2.0, 2.0, 2.0, 2.0, 2.0, 2.0};
    double a3 = compute_auroc(s3, l1, 6, buf);
    assert(fabs(a3 - 0.5) < 1e-12);

    double s4[4] = {1.0, 2.0, 2.0, 3.0};
    int l4[4]    = {0,   1,   0,   1};
    /* Ranks: 1.0->1(0), 2.0->2.5(1), 2.0->2.5(0), 3.0->4(1); sum=6.5; U=6.5-3=3.5; AUROC=3.5/4=0.875 */
    double a4 = compute_auroc(s4, l4, 4, buf);
    assert(fabs(a4 - 0.875) < 1e-12);
}

/* ---------- Dataset (Modular Addition mod 59 + Controlled Label Poisoning) ---------- */

typedef struct {
    int V, N_total, N_train, N_test, N_poison;
    int *a_train, *b_train, *y_tr_true, *y_tr_obs, *is_poison;
    int *a_test, *b_test, *y_test, *y_test_shift;
} PoisonDataset;

static void init_poison_dataset(PoisonDataset *ds, double alpha, double eta,
                                PoisonMode pmode, uint64_t seed) {
    int V = PRIME_P;
    ds->V = V;
    ds->N_total = V * V;
    ds->N_train = (int)llround(alpha * (double)ds->N_total);
    ds->N_test = ds->N_total - ds->N_train;
    ds->N_poison = (int)llround(eta * (double)ds->N_train);
    if (ds->N_poison < 0) ds->N_poison = 0;
    if (ds->N_poison > ds->N_train) ds->N_poison = ds->N_train;

    int *perm = malloc((size_t)ds->N_total * sizeof(int));
    int *a_all = malloc((size_t)ds->N_total * sizeof(int));
    int *b_all = malloc((size_t)ds->N_total * sizeof(int));
    int *y_all = malloc((size_t)ds->N_total * sizeof(int));
    int idx = 0;
    for (int a = 0; a < V; a++) {
        for (int b = 0; b < V; b++) {
            a_all[idx] = a;
            b_all[idx] = b;
            y_all[idx] = (a + b) % V;
            perm[idx] = idx;
            idx++;
        }
    }

    Rng rng;
    rng_seed(&rng, seed + 1000003ULL);
    for (int i = ds->N_total - 1; i > 0; i--) {
        int j = (int)(rng_next(&rng) % (uint64_t)(i + 1));
        int tmp = perm[i]; perm[i] = perm[j]; perm[j] = tmp;
    }

    ds->a_train = malloc((size_t)ds->N_train * sizeof(int));
    ds->b_train = malloc((size_t)ds->N_train * sizeof(int));
    ds->y_tr_true = malloc((size_t)ds->N_train * sizeof(int));
    ds->y_tr_obs = malloc((size_t)ds->N_train * sizeof(int));
    ds->is_poison = calloc((size_t)ds->N_train, sizeof(int));

    ds->a_test = malloc((size_t)ds->N_test * sizeof(int));
    ds->b_test = malloc((size_t)ds->N_test * sizeof(int));
    ds->y_test = malloc((size_t)ds->N_test * sizeof(int));
    ds->y_test_shift = malloc((size_t)ds->N_test * sizeof(int));

    for (int i = 0; i < ds->N_train; i++) {
        int p = perm[i];
        ds->a_train[i] = a_all[p];
        ds->b_train[i] = b_all[p];
        ds->y_tr_true[i] = y_all[p];
        ds->y_tr_obs[i] = y_all[p];
    }
    for (int i = 0; i < ds->N_test; i++) {
        int p = perm[ds->N_train + i];
        ds->a_test[i] = a_all[p];
        ds->b_test[i] = b_all[p];
        ds->y_test[i] = y_all[p];
        ds->y_test_shift[i] = (y_all[p] + 1) % V;
    }

    /* Independently pick N_poison training indices to corrupt */
    int *tperm = malloc((size_t)ds->N_train * sizeof(int));
    for (int i = 0; i < ds->N_train; i++) tperm[i] = i;
    Rng prng;
    rng_seed(&prng, seed + 7777773ULL);
    for (int i = ds->N_train - 1; i > 0; i--) {
        int j = (int)(rng_next(&prng) % (uint64_t)(i + 1));
        int tmp = tperm[i]; tperm[i] = tperm[j]; tperm[j] = tmp;
    }
    for (int k = 0; k < ds->N_poison; k++) {
        int i = tperm[k];
        ds->is_poison[i] = 1;
        int yt = ds->y_tr_true[i];
        if (pmode == POISON_RANDOM) {
            int offset = 1 + (int)(rng_next(&prng) % (uint64_t)(V - 1));
            ds->y_tr_obs[i] = (yt + offset) % V;
        } else {
            ds->y_tr_obs[i] = (yt + 1) % V;
        }
    }

    free(tperm);
    free(perm);
    free(a_all);
    free(b_all);
    free(y_all);
}

static void free_poison_dataset(PoisonDataset *ds) {
    free(ds->a_train); free(ds->b_train);
    free(ds->y_tr_true); free(ds->y_tr_obs); free(ds->is_poison);
    free(ds->a_test); free(ds->b_test);
    free(ds->y_test); free(ds->y_test_shift);
}

/* ---------- Dynamic-Width 1-Hidden-Layer MLP ---------- */

typedef struct {
    int V, H, max_N;
    float *Wa, *Wb, *Wout;
    float *dWa, *dWb, *dWout;
    double *mWa, *mWb, *mWout;
    double *vWa, *vWb, *vWout;
    float *Z, *Hact, *Logits, *dLogits, *dH;
    double *sample_loss;
    ScorePair *auroc_buf;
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
    m->sample_loss = malloc((size_t)max_N * sizeof(double));
    m->auroc_buf = malloc((size_t)max_N * sizeof(ScorePair));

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
    free(m->sample_loss); free(m->auroc_buf);
}

static void forward_train(MLP *m, ActMode act, const PoisonDataset *ds,
                          int compute_stats, double *tr_clean_acc,
                          double *tr_poison_fit, double *tr_poison_true,
                          double *tr_clean_loss, double *tr_poison_loss,
                          double *auroc_out,
                          int *hist_clean, int *hist_poison) {
    int V = m->V, H = m->H, N = ds->N_train;
    for (int n = 0; n < N; n++) {
        const float *wa = m->Wa + (size_t)ds->a_train[n] * H;
        const float *wb = m->Wb + (size_t)ds->b_train[n] * H;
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

    int n_clean = 0, n_poison = 0;
    int clean_ok = 0, p_fit = 0, p_true = 0;
    double sum_closs = 0.0, sum_ploss = 0.0;
    double inv_N = 1.0 / (double)N;
    if (hist_clean) memset(hist_clean, 0, HIST_BINS * sizeof(int));
    if (hist_poison) memset(hist_poison, 0, HIST_BINS * sizeof(int));

    for (int n = 0; n < N; n++) {
        const float *row = m->Logits + (size_t)n * V;
        double mx = (double)row[0];
        int argmx = 0;
        for (int c = 1; c < V; c++) {
            if ((double)row[c] > mx) { mx = (double)row[c]; argmx = c; }
        }
        double sum_exp = 0.0, exps[PRIME_P];
        for (int c = 0; c < V; c++) {
            exps[c] = exp((double)row[c] - mx);
            sum_exp += exps[c];
        }
        double inv_sum = 1.0 / sum_exp;
        int y_obs = ds->y_tr_obs[n];
        float *drow = m->dLogits + (size_t)n * V;
        for (int c = 0; c < V; c++) {
            drow[c] = (float)((exps[c] * inv_sum - (c == y_obs ? 1.0 : 0.0)) * inv_N);
        }

        if (compute_stats) {
            double p_obs = exps[y_obs] * inv_sum;
            double loss = -log(p_obs > 1e-30 ? p_obs : 1e-30);
            m->sample_loss[n] = loss;
            int bin = (int)(loss * ((double)HIST_BINS / HIST_MAX_LOSS));
            if (bin < 0) bin = 0;
            if (bin >= HIST_BINS) bin = HIST_BINS - 1;

            if (ds->is_poison[n]) {
                n_poison++;
                sum_ploss += loss;
                if (argmx == y_obs) p_fit++;
                if (argmx == ds->y_tr_true[n]) p_true++;
                if (hist_poison) hist_poison[bin]++;
            } else {
                n_clean++;
                sum_closs += loss;
                if (argmx == ds->y_tr_true[n]) clean_ok++;
                if (hist_clean) hist_clean[bin]++;
            }
        }
    }

    if (compute_stats) {
        *tr_clean_acc = (n_clean > 0) ? ((double)clean_ok / (double)n_clean) : 0.0;
        *tr_poison_fit = (n_poison > 0) ? ((double)p_fit / (double)n_poison) : 0.0;
        *tr_poison_true = (n_poison > 0) ? ((double)p_true / (double)n_poison) : 0.0;
        *tr_clean_loss = (n_clean > 0) ? (sum_closs / (double)n_clean) : 0.0;
        *tr_poison_loss = (n_poison > 0) ? (sum_ploss / (double)n_poison) : 0.0;
        *auroc_out = compute_auroc(m->sample_loss, ds->is_poison, N, m->auroc_buf);
    }
}

static void eval_test(MLP *m, ActMode act, const PoisonDataset *ds,
                      double *te_acc_out, double *te_shift_acc_out, double *te_loss_out) {
    int V = m->V, H = m->H, N = ds->N_test;
    for (int n = 0; n < N; n++) {
        const float *wa = m->Wa + (size_t)ds->a_test[n] * H;
        const float *wb = m->Wb + (size_t)ds->b_test[n] * H;
        float *h = m->Hact + (size_t)n * H;
        for (int j = 0; j < H; j++) {
            float v = wa[j] + wb[j];
            h[j] = (act == ACT_QUAD) ? (v * v) : ((v > 0.0f) ? v : 0.0f);
        }
    }
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                N, V, H, 1.0f, m->Hact, H, m->Wout, V, 0.0f, m->Logits, V);

    int ok = 0, ok_shift = 0;
    double total_loss = 0.0;
    for (int n = 0; n < N; n++) {
        const float *row = m->Logits + (size_t)n * V;
        double mx = (double)row[0];
        int argmx = 0;
        for (int c = 1; c < V; c++) {
            if ((double)row[c] > mx) { mx = (double)row[c]; argmx = c; }
        }
        if (argmx == ds->y_test[n]) ok++;
        if (argmx == ds->y_test_shift[n]) ok_shift++;
        double sum_exp = 0.0;
        for (int c = 0; c < V; c++) sum_exp += exp((double)row[c] - mx);
        double p_true = exp((double)row[ds->y_test[n]] - mx) / sum_exp;
        total_loss += -log(p_true > 1e-30 ? p_true : 1e-30);
    }
    double inv_N = 1.0 / (double)N;
    *te_acc_out = (double)ok * inv_N;
    *te_shift_acc_out = (double)ok_shift * inv_N;
    *te_loss_out = total_loss * inv_N;
}

static void backward_adamw(MLP *m, ActMode act, const PoisonDataset *ds,
                           int step, double lr, double wd) {
    int V = m->V, H = m->H, N = ds->N_train;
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
        float *dwa = m->dWa + (size_t)ds->a_train[n] * H;
        float *dwb = m->dWb + (size_t)ds->b_train[n] * H;
        for (int j = 0; j < H; j++) {
            float dz = (act == ACT_QUAD) ? (2.0f * z[j] * dh[j]) : ((z[j] > 0.0f) ? dh[j] : 0.0f);
            dwa[j] += dz;
            dwb[j] += dz;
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
        float *W = params[p];
        const float *G = grads[p];
        double *M = ms[p];
        double *VV = vs[p];
        for (size_t i = 0; i < sz; i++) {
            double g = (double)G[i];
            M[i] = beta1 * M[i] + (1.0 - beta1) * g;
            VV[i] = beta2 * VV[i] + (1.0 - beta2) * g * g;
            W[i] = (float)((double)W[i] * decay - lr * (M[i] / bc1) / (sqrt(VV[i] / bc2) + eps));
        }
    }
}

static double weight_norm(const MLP *m) {
    size_t sz = (size_t)m->V * m->H;
    double s = 0.0;
    for (size_t i = 0; i < sz; i++) {
        double a = m->Wa[i], b = m->Wb[i], o = m->Wout[i];
        s += a * a + b * b + o * o;
    }
    return sqrt(s);
}

/* ---------- Experiment Structures & Runner ---------- */

typedef struct {
    int epoch;
    double tr_clean, p_fit, p_true, te, te_shift, pur, auroc, wn, closs, ploss, te_loss;
} TrajPt;

typedef struct {
    int epoch;
    int clean[HIST_BINS];
    int poison[HIST_BINS];
} HistSnap;

typedef struct {
    char label[64];
    ActMode act;
    PoisonMode pmode;
    int H, epochs, eval_every, record_traj;
    double alpha, eta, lr, wd;
    uint64_t seed;
} RunCfg;

typedef struct {
    RunCfg cfg;
    int N_train, N_poison, N_clean;
    double tr_clean, p_fit, p_true, te, te_shift, pur, auroc, wn, closs, ploss, te_loss;
    int tg95;
    int n_traj;
    TrajPt traj[MAX_TRAJ];
    int n_hist;
    HistSnap hist[3];
    double elapsed;
} RunRes;

static const DFTBasis *g_dft = NULL;

static void run_single(const RunCfg *cfg, RunRes *res) {
    double t0 = now_sec();
    memset(res, 0, sizeof(*res));
    res->cfg = *cfg;
    res->tg95 = -1;

    PoisonDataset ds;
    init_poison_dataset(&ds, cfg->alpha, cfg->eta, cfg->pmode, cfg->seed);
    res->N_train = ds.N_train;
    res->N_poison = ds.N_poison;
    res->N_clean = ds.N_train - ds.N_poison;

    int max_N = (ds.N_train > ds.N_test) ? ds.N_train : ds.N_test;
    MLP m;
    init_mlp(&m, cfg->H, max_N, cfg->seed + 314159ULL);

    int h_ep[3] = {100, 500, cfg->epochs};

    for (int ep = 1; ep <= cfg->epochs; ep++) {
        int want_hist_idx = -1;
        if (cfg->record_traj) {
            for (int k = 0; k < 3; k++) {
                if (ep == h_ep[k]) { want_hist_idx = k; break; }
            }
        }
        int want_eval = (ep == 1 || ep % cfg->eval_every == 0 || ep == cfg->epochs || want_hist_idx >= 0);

        double tr_clean = 0.0, p_fit = 0.0, p_true = 0.0, closs = 0.0, ploss = 0.0, auroc = 0.5;
        int *hc = (want_hist_idx >= 0) ? res->hist[want_hist_idx].clean : NULL;
        int *hp = (want_hist_idx >= 0) ? res->hist[want_hist_idx].poison : NULL;
        if (want_hist_idx >= 0) res->hist[want_hist_idx].epoch = ep;

        forward_train(&m, cfg->act, &ds, want_eval,
                      &tr_clean, &p_fit, &p_true, &closs, &ploss, &auroc, hc, hp);

        if (want_eval) {
            double te = 0.0, te_shift = 0.0, te_loss = 0.0;
            eval_test(&m, cfg->act, &ds, &te, &te_shift, &te_loss);
            if (res->tg95 < 0 && te >= 0.95) res->tg95 = ep;
            double pur = compute_mean_purity(g_dft, m.Wa, m.H);
            double wn = weight_norm(&m);

            if (cfg->record_traj && res->n_traj < MAX_TRAJ &&
                (ep == 1 || ep % cfg->eval_every == 0 || ep == cfg->epochs)) {
                TrajPt *pt = &res->traj[res->n_traj++];
                pt->epoch = ep;
                pt->tr_clean = tr_clean;
                pt->p_fit = p_fit;
                pt->p_true = p_true;
                pt->te = te;
                pt->te_shift = te_shift;
                pt->pur = pur;
                pt->auroc = auroc;
                pt->wn = wn;
                pt->closs = closs;
                pt->ploss = ploss;
                pt->te_loss = te_loss;
            }
            if (ep == cfg->epochs) {
                res->tr_clean = tr_clean;
                res->p_fit = p_fit;
                res->p_true = p_true;
                res->te = te;
                res->te_shift = te_shift;
                res->pur = pur;
                res->auroc = auroc;
                res->wn = wn;
                res->closs = closs;
                res->ploss = ploss;
                res->te_loss = te_loss;
            }
        }
        backward_adamw(&m, cfg->act, &ds, ep, cfg->lr, cfg->wd);
    }

    if (cfg->record_traj) res->n_hist = 3;
    free_mlp(&m);
    free_poison_dataset(&ds);
    res->elapsed = now_sec() - t0;
}

typedef struct {
    const RunCfg *cfg;
    RunRes *res;
} ThreadJob;

static void *worker_fn(void *arg) {
    ThreadJob *job = (ThreadJob *)arg;
    run_single(job->cfg, job->res);
    return NULL;
}

static void run_batch(const RunCfg *cfgs, RunRes *results, int n_jobs) {
    int offset = 0;
    while (offset < n_jobs) {
        int chunk = n_jobs - offset;
        if (chunk > MAX_THREADS) chunk = MAX_THREADS;
        pthread_t threads[MAX_THREADS];
        ThreadJob jobs[MAX_THREADS];
        for (int i = 0; i < chunk; i++) {
            jobs[i].cfg = &cfgs[offset + i];
            jobs[i].res = &results[offset + i];
            int rc = pthread_create(&threads[i], NULL, worker_fn, &jobs[i]);
            assert(rc == 0);
        }
        for (int i = 0; i < chunk; i++) pthread_join(threads[i], NULL);
        offset += chunk;
    }
}

/* ---------- JSON Helpers ---------- */

static void write_traj_json(FILE *f, const RunRes *r) {
    fprintf(f, "{\"label\":\"%s\",\"eta\":%.2f,\"wd\":%.2f,\"epochs\":%d,\"N_train\":%d,\"N_clean\":%d,\"N_poison\":%d,"
               "\"tr_clean\":%.5f,\"p_fit\":%.5f,\"p_true\":%.5f,\"te\":%.5f,\"te_shift\":%.5f,"
               "\"pur\":%.5f,\"auroc\":%.5f,\"wn\":%.3f,\"closs\":%.5f,\"ploss\":%.5f,\"te_loss\":%.5f,\"tg95\":%d,\n",
            r->cfg.label, r->cfg.eta, r->cfg.wd, r->cfg.epochs, r->N_train, r->N_clean, r->N_poison,
            r->tr_clean, r->p_fit, r->p_true, r->te, r->te_shift,
            r->pur, r->auroc, r->wn, r->closs, r->ploss, r->te_loss, r->tg95);

    fprintf(f, "\"traj\":[");
    for (int i = 0; i < r->n_traj; i++) {
        const TrajPt *p = &r->traj[i];
        if (i > 0) fprintf(f, ",");
        fprintf(f, "{\"ep\":%d,\"tc\":%.4f,\"pf\":%.4f,\"pt\":%.4f,\"te\":%.4f,\"pur\":%.4f,\"au\":%.4f,\"wn\":%.2f,\"cl\":%.4f,\"pl\":%.4f,\"tl\":%.4f}",
                p->epoch, p->tr_clean, p->p_fit, p->p_true, p->te, p->pur, p->auroc, p->wn, p->closs, p->ploss, p->te_loss);
    }
    fprintf(f, "],\n\"hists\":[");
    for (int k = 0; k < r->n_hist; k++) {
        if (k > 0) fprintf(f, ",");
        fprintf(f, "{\"ep\":%d,\"clean\":[", r->hist[k].epoch);
        for (int b = 0; b < HIST_BINS; b++) {
            if (b > 0) fprintf(f, ",");
            fprintf(f, "%d", r->hist[k].clean[b]);
        }
        fprintf(f, "],\"poison\":[");
        for (int b = 0; b < HIST_BINS; b++) {
            if (b > 0) fprintf(f, ",");
            fprintf(f, "%d", r->hist[k].poison[b]);
        }
        fprintf(f, "]}");
    }
    fprintf(f, "]}");
}

static void write_summary_json(FILE *f, const RunRes *r) {
    fprintf(f, "{\"eta\":%.2f,\"wd\":%.2f,\"pmode\":\"%s\",\"act\":\"%s\",\"epochs\":%d,"
               "\"tr_clean\":%.5f,\"p_fit\":%.5f,\"p_true\":%.5f,\"te\":%.5f,\"te_shift\":%.5f,"
               "\"pur\":%.5f,\"auroc\":%.5f,\"wn\":%.3f,\"closs\":%.5f,\"ploss\":%.5f,\"tg95\":%d}",
            r->cfg.eta, r->cfg.wd,
            r->cfg.pmode == POISON_RANDOM ? "random" : "shift",
            r->cfg.act == ACT_QUAD ? "quad" : "relu",
            r->cfg.epochs,
            r->tr_clean, r->p_fit, r->p_true, r->te, r->te_shift,
            r->pur, r->auroc, r->wn, r->closs, r->ploss, r->tg95);
}

/* ---------- Main ---------- */

static void run_calibrate(int high) {
    double t0 = now_sec();
    const double eta_low[8]  = {0.30, 0.30, 0.30, 0.30, 0.30, 0.30, 0.50, 0.50};
    const double wd_low[8]   = {0.5,  1.0,  1.5,  2.0,  2.5,  3.0,  1.5,  2.5};
    const double eta_high[8] = {0.30, 0.30, 0.30, 0.30, 0.30, 0.30, 0.50, 0.50};
    const double wd_high[8]  = {3.0,  3.5,  4.0,  4.5,  5.0,  6.0,  4.0,  5.5};
    const double *eta_list = high ? eta_high : eta_low;
    const double *wd_list  = high ? wd_high  : wd_low;
    RunCfg cfgs[8];
    RunRes *res = malloc(8 * sizeof(RunRes));
    for (int i = 0; i < 8; i++) {
        memset(&cfgs[i], 0, sizeof(cfgs[i]));
        snprintf(cfgs[i].label, sizeof(cfgs[i].label), "cal_%d", i);
        cfgs[i].act = ACT_QUAD;
        cfgs[i].pmode = POISON_RANDOM;
        cfgs[i].H = 128;
        cfgs[i].epochs = 3000;
        cfgs[i].eval_every = 25;
        cfgs[i].record_traj = 0;
        cfgs[i].alpha = 0.50;
        cfgs[i].eta = eta_list[i];
        cfgs[i].lr = 0.01;
        cfgs[i].wd = wd_list[i];
        cfgs[i].seed = 42ULL;
    }
    run_batch(cfgs, res, 8);
    printf("eta  | wd  | tr_clean | pois_fit | pois_true |   test  |   pur  | auroc  |   ||W||  | tg95 | sec\n");
    printf("-----+-----+----------+----------+-----------+---------+--------+--------+----------+------+-----\n");
    for (int i = 0; i < 8; i++) {
        const RunRes *r = &res[i];
        printf("%.2f | %.1f |  %6.2f%% |  %6.2f%% |   %6.2f%% | %6.2f%% | %.4f | %.4f | %8.2f | %4d | %.2f\n",
               r->cfg.eta, r->cfg.wd,
               100.0 * r->tr_clean, 100.0 * r->p_fit, 100.0 * r->p_true,
               100.0 * r->te, r->pur, r->auroc, r->wn, r->tg95, r->elapsed);
    }
    printf("Calibration done in %.2fs\n", now_sec() - t0);
    free(res);
}

static void run_all(double wd_coex, double wd_rebel, int ep_quad) {
    double t0 = now_sec();
    printf("Running full Investigation #3 suite: wd_coex=%.2f, wd_rebel=%.2f, ep_quad=%d\n",
           wd_coex, wd_rebel, ep_quad);

    /* Exp 1: 3 detailed runs */
    RunCfg e1_cfg[3];
    const char *e1_lbl[3] = {"rebel_30", "coex_30", "rebel_50"};
    const double e1_eta[3] = {0.30, 0.30, 0.50};
    const double e1_wd[3]  = {wd_rebel, wd_coex, wd_rebel};
    for (int i = 0; i < 3; i++) {
        memset(&e1_cfg[i], 0, sizeof(RunCfg));
        snprintf(e1_cfg[i].label, sizeof(e1_cfg[i].label), "%s", e1_lbl[i]);
        e1_cfg[i].act = ACT_QUAD;
        e1_cfg[i].pmode = POISON_RANDOM;
        e1_cfg[i].H = 128;
        e1_cfg[i].epochs = ep_quad;
        e1_cfg[i].eval_every = 25;
        e1_cfg[i].record_traj = 1;
        e1_cfg[i].alpha = 0.50;
        e1_cfg[i].eta = e1_eta[i];
        e1_cfg[i].lr = 0.01;
        e1_cfg[i].wd = e1_wd[i];
        e1_cfg[i].seed = 42ULL;
    }
    RunRes *e1_res = malloc(3 * sizeof(RunRes));
    run_batch(e1_cfg, e1_res, 3);
    printf("[Exp 1] done in %.2fs\n", now_sec() - t0);

    /* Exp 2: 8x7 phase diagram (56 runs) */
    const double grid_etas[8] = {0.00, 0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70};
    const double grid_wds[7]  = {0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 7.0};
    int n_e2 = 8 * 7;
    RunCfg *e2_cfg = calloc((size_t)n_e2, sizeof(RunCfg));
    RunRes *e2_res = malloc((size_t)n_e2 * sizeof(RunRes));
    for (int ei = 0; ei < 8; ei++) {
        for (int wi = 0; wi < 7; wi++) {
            int idx = ei * 7 + wi;
            snprintf(e2_cfg[idx].label, 64, "g_%.2f_%.1f", grid_etas[ei], grid_wds[wi]);
            e2_cfg[idx].act = ACT_QUAD;
            e2_cfg[idx].pmode = POISON_RANDOM;
            e2_cfg[idx].H = 128;
            e2_cfg[idx].epochs = ep_quad;
            e2_cfg[idx].eval_every = 25;
            e2_cfg[idx].record_traj = 0;
            e2_cfg[idx].alpha = 0.50;
            e2_cfg[idx].eta = grid_etas[ei];
            e2_cfg[idx].lr = 0.01;
            e2_cfg[idx].wd = grid_wds[wi];
            e2_cfg[idx].seed = 42ULL;
        }
    }
    double t2 = now_sec();
    run_batch(e2_cfg, e2_res, n_e2);
    printf("[Exp 2] %d phase-grid runs done in %.2fs\n", n_e2, now_sec() - t2);

    /* Exp 3a: Random vs Shift (+1) across 9 etas (18 runs) */
    const double e3_etas[9] = {0.00, 0.10, 0.20, 0.30, 0.40, 0.45, 0.50, 0.55, 0.60};
    int n_e3a = 18;
    RunCfg *e3a_cfg = calloc((size_t)n_e3a, sizeof(RunCfg));
    RunRes *e3a_res = malloc((size_t)n_e3a * sizeof(RunRes));
    for (int i = 0; i < 9; i++) {
        /* Random */
        snprintf(e3a_cfg[i].label, 64, "rand_%.2f", e3_etas[i]);
        e3a_cfg[i].act = ACT_QUAD; e3a_cfg[i].pmode = POISON_RANDOM;
        e3a_cfg[i].H = 128; e3a_cfg[i].epochs = ep_quad; e3a_cfg[i].eval_every = 25;
        e3a_cfg[i].alpha = 0.50; e3a_cfg[i].eta = e3_etas[i];
        e3a_cfg[i].lr = 0.01; e3a_cfg[i].wd = wd_rebel; e3a_cfg[i].seed = 42ULL;
        /* Shift (+1) */
        snprintf(e3a_cfg[9 + i].label, 64, "shift_%.2f", e3_etas[i]);
        e3a_cfg[9 + i].act = ACT_QUAD; e3a_cfg[9 + i].pmode = POISON_SHIFT;
        e3a_cfg[9 + i].H = 128; e3a_cfg[9 + i].epochs = ep_quad; e3a_cfg[9 + i].eval_every = 25;
        e3a_cfg[9 + i].alpha = 0.50; e3a_cfg[9 + i].eta = e3_etas[i];
        e3a_cfg[9 + i].lr = 0.01; e3a_cfg[9 + i].wd = wd_rebel; e3a_cfg[9 + i].seed = 42ULL;
    }
    double t3a = now_sec();
    run_batch(e3a_cfg, e3a_res, n_e3a);
    printf("[Exp 3a] %d random-vs-shift runs done in %.2fs\n", n_e3a, now_sec() - t3a);

    /* Exp 3b: ReLU (wd=0.8, epochs=5000) across 6 etas */
    const double relu_etas[6] = {0.00, 0.10, 0.20, 0.30, 0.40, 0.50};
    int n_e3b = 6;
    RunCfg *e3b_cfg = calloc((size_t)n_e3b, sizeof(RunCfg));
    RunRes *e3b_res = malloc((size_t)n_e3b * sizeof(RunRes));
    for (int i = 0; i < 6; i++) {
        snprintf(e3b_cfg[i].label, 64, "relu_%.2f", relu_etas[i]);
        e3b_cfg[i].act = ACT_RELU; e3b_cfg[i].pmode = POISON_RANDOM;
        e3b_cfg[i].H = 128; e3b_cfg[i].epochs = 5000; e3b_cfg[i].eval_every = 50;
        e3b_cfg[i].alpha = 0.50; e3b_cfg[i].eta = relu_etas[i];
        e3b_cfg[i].lr = 0.01; e3b_cfg[i].wd = 0.8; e3b_cfg[i].seed = 42ULL;
    }
    double t3b = now_sec();
    run_batch(e3b_cfg, e3b_res, n_e3b);
    printf("[Exp 3b] %d ReLU runs done in %.2fs\n", n_e3b, now_sec() - t3b);

    /* Write JSON */
    FILE *f = fopen("poison_results.json", "w");
    assert(f != NULL);
    fprintf(f, "{\n\"meta\":{\"P\":%d,\"H\":128,\"alpha\":0.50,\"lr\":0.01,\"wd_coex\":%.2f,\"wd_rebel\":%.2f,"
               "\"ep_quad\":%d,\"ep_relu\":5000,\"relu_wd\":0.8,\"hist_bins\":%d,\"hist_max_loss\":%.1f,\"seed\":42},\n",
            PRIME_P, wd_coex, wd_rebel, ep_quad, HIST_BINS, HIST_MAX_LOSS);

    fprintf(f, "\"exp1\":{\n");
    for (int i = 0; i < 3; i++) {
        if (i > 0) fprintf(f, ",\n");
        fprintf(f, "\"%s\":", e1_lbl[i]);
        write_traj_json(f, &e1_res[i]);
    }
    fprintf(f, "\n},\n");

    fprintf(f, "\"exp2\":{\"etas\":[");
    for (int i = 0; i < 8; i++) fprintf(f, "%s%.2f", i ? "," : "", grid_etas[i]);
    fprintf(f, "],\"wds\":[");
    for (int i = 0; i < 7; i++) fprintf(f, "%s%.1f", i ? "," : "", grid_wds[i]);
    fprintf(f, "],\"cells\":[\n");
    for (int i = 0; i < n_e2; i++) {
        if (i > 0) fprintf(f, ",\n");
        write_summary_json(f, &e2_res[i]);
    }
    fprintf(f, "\n]},\n");

    fprintf(f, "\"exp3_random\":[\n");
    for (int i = 0; i < 9; i++) {
        if (i > 0) fprintf(f, ",\n");
        write_summary_json(f, &e3a_res[i]);
    }
    fprintf(f, "\n],\n\"exp3_shift\":[\n");
    for (int i = 0; i < 9; i++) {
        if (i > 0) fprintf(f, ",\n");
        write_summary_json(f, &e3a_res[9 + i]);
    }
    fprintf(f, "\n],\n\"exp3_relu\":[\n");
    for (int i = 0; i < 6; i++) {
        if (i > 0) fprintf(f, ",\n");
        write_summary_json(f, &e3b_res[i]);
    }
    fprintf(f, "\n]}\n");
    fclose(f);

    free(e1_res);
    free(e2_cfg); free(e2_res);
    free(e3a_cfg); free(e3a_res);
    free(e3b_cfg); free(e3b_res);
    printf("Wrote poison_results.json. Total elapsed: %.2fs\n", now_sec() - t0);
}

int main(int argc, char **argv) {
    DFTBasis dft;
    init_dft(&dft);
    g_dft = &dft;
    self_check_dft(&dft);
    self_check_auroc();
    printf("Self-checks passed (DFT Parseval/purity, exact Mann-Whitney U AUROC).\n");

    if (argc >= 2 && strcmp(argv[1], "--calibrate") == 0) {
        run_calibrate(0);
        return 0;
    }
    if (argc >= 2 && strcmp(argv[1], "--calibrate-high") == 0) {
        run_calibrate(1);
        return 0;
    }
    if (argc >= 2 && strcmp(argv[1], "--run-all") == 0) {
        double wd_coex = (argc >= 3) ? atof(argv[2]) : 0.5;
        double wd_rebel = (argc >= 4) ? atof(argv[3]) : 2.0;
        int ep_quad = (argc >= 5) ? atoi(argv[4]) : 3000;
        run_all(wd_coex, wd_rebel, ep_quad);
        return 0;
    }
    printf("Usage:\n  %s --calibrate\n  %s --run-all [wd_coex] [wd_rebel] [ep_quad]\n", argv[0], argv[0]);
    return 1;
}
