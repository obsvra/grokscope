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

#define MAX_P 64
#define MAX_THREADS 8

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

/* ---------- Variable-Prime Orthonormal Real DFT ---------- */

typedef struct {
    int P, K_max;
    double cos_b[(MAX_P / 2 + 1) * MAX_P];
    double sin_b[(MAX_P / 2 + 1) * MAX_P];
} DFT;

static void init_dft(DFT *d, int P) {
    d->P = P;
    d->K_max = P / 2;
    double c0 = 1.0 / sqrt((double)P);
    double cs = sqrt(2.0 / (double)P);
    for (int t = 0; t < P; t++) { d->cos_b[t] = c0; d->sin_b[t] = 0.0; }
    for (int k = 1; k <= d->K_max; k++) {
        for (int t = 0; t < P; t++) {
            double ang = 2.0 * M_PI * (double)k * (double)t / (double)P;
            d->cos_b[k * P + t] = cs * cos(ang);
            d->sin_b[k * P + t] = cs * sin(ang);
        }
    }
}

static double mean_purity(const DFT *d, const float *Wa, int H) {
    int P = d->P, K = d->K_max;
    double x[MAX_P], norm2[256], pur[256], max_n2 = 0.0;
    for (int j = 0; j < H; j++) {
        for (int t = 0; t < P; t++) x[t] = (double)Wa[t * H + j];
        double tot = 0.0, mx = 0.0;
        for (int k = 1; k <= K; k++) {
            const double *cb = d->cos_b + k * P;
            const double *sb = d->sin_b + k * P;
            double c = 0.0, s = 0.0;
            for (int t = 0; t < P; t++) { c += cb[t] * x[t]; s += sb[t] * x[t]; }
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

static void self_check_dft(const DFT *d) {
    int P = d->P, K = d->K_max;
    Rng rng; rng_seed(&rng, 424242ULL + (uint64_t)P);
    float M[MAX_P * 6]; double f2 = 0.0;
    for (int i = 0; i < P * 6; i++) { M[i] = rng_range(&rng, -1.0f, 1.0f); f2 += (double)M[i] * M[i]; }
    double ps = 0.0;
    for (int j = 0; j < 6; j++) {
        for (int k = 0; k <= K; k++) {
            const double *cb = d->cos_b + k * P, *sb = d->sin_b + k * P;
            double c = 0.0, s = 0.0;
            for (int t = 0; t < P; t++) {
                double x = (double)M[t * 6 + j];
                c += cb[t] * x;
                if (k >= 1) s += sb[t] * x;
            }
            ps += c * c + s * s;
        }
    }
    assert(fabs(ps - f2) / f2 < 1e-4);
    float pure[MAX_P];
    for (int t = 0; t < P; t++) pure[t] = (float)cos(2.0 * M_PI * 5.0 * t / P + 0.3);
    assert(fabs(mean_purity(d, pure, 1) - 1.0) < 1e-4);
}

/* ---------- Dataset & Fast ReLU MLP ---------- */

typedef struct {
    int P, N_train, N_test;
    int *a_tr, *b_tr, *y_tr;
    int *a_te, *b_te, *y_te;
} Dataset;

static void init_ds(Dataset *ds, int P, double alpha, uint64_t seed) {
    ds->P = P;
    int N_tot = P * P;
    ds->N_train = (int)llround(alpha * (double)N_tot);
    ds->N_test = N_tot - ds->N_train;
    int *perm = malloc((size_t)N_tot * sizeof(int));
    int *aa = malloc((size_t)N_tot * sizeof(int));
    int *bb = malloc((size_t)N_tot * sizeof(int));
    int *yy = malloc((size_t)N_tot * sizeof(int));
    int idx = 0;
    for (int a = 0; a < P; a++) for (int b = 0; b < P; b++) {
        aa[idx] = a; bb[idx] = b; yy[idx] = (a + b) % P; perm[idx] = idx; idx++;
    }
    Rng rng; rng_seed(&rng, seed + 1000003ULL);
    for (int i = N_tot - 1; i > 0; i--) {
        int j = (int)(rng_next(&rng) % (uint64_t)(i + 1));
        int t = perm[i]; perm[i] = perm[j]; perm[j] = t;
    }
    ds->a_tr = malloc((size_t)ds->N_train * sizeof(int));
    ds->b_tr = malloc((size_t)ds->N_train * sizeof(int));
    ds->y_tr = malloc((size_t)ds->N_train * sizeof(int));
    ds->a_te = malloc((size_t)ds->N_test * sizeof(int));
    ds->b_te = malloc((size_t)ds->N_test * sizeof(int));
    ds->y_te = malloc((size_t)ds->N_test * sizeof(int));
    for (int i = 0; i < ds->N_train; i++) {
        int p = perm[i]; ds->a_tr[i] = aa[p]; ds->b_tr[i] = bb[p]; ds->y_tr[i] = yy[p];
    }
    for (int i = 0; i < ds->N_test; i++) {
        int p = perm[ds->N_train + i]; ds->a_te[i] = aa[p]; ds->b_te[i] = bb[p]; ds->y_te[i] = yy[p];
    }
    free(perm); free(aa); free(bb); free(yy);
}

static void free_ds(Dataset *ds) {
    free(ds->a_tr); free(ds->b_tr); free(ds->y_tr);
    free(ds->a_te); free(ds->b_te); free(ds->y_te);
}

typedef struct {
    int P, H, max_N;
    float *Wa, *Wb, *Wout;
    float *dWa, *dWb, *dWout;
    double *mWa, *mWb, *mWout;
    double *vWa, *vWb, *vWout;
    float *Z, *Hact, *Logits, *dLogits, *dH;
} MLP;

static void init_mlp(MLP *m, int P, int H, int max_N, uint64_t seed) {
    m->P = P; m->H = H; m->max_N = max_N;
    size_t sz = (size_t)P * H;
    m->Wa = malloc(sz * sizeof(float)); m->Wb = malloc(sz * sizeof(float)); m->Wout = malloc(sz * sizeof(float));
    m->dWa = malloc(sz * sizeof(float)); m->dWb = malloc(sz * sizeof(float)); m->dWout = malloc(sz * sizeof(float));
    m->mWa = calloc(sz, sizeof(double)); m->mWb = calloc(sz, sizeof(double)); m->mWout = calloc(sz, sizeof(double));
    m->vWa = calloc(sz, sizeof(double)); m->vWb = calloc(sz, sizeof(double)); m->vWout = calloc(sz, sizeof(double));
    m->Z = malloc((size_t)max_N * H * sizeof(float));
    m->Hact = malloc((size_t)max_N * H * sizeof(float));
    m->Logits = malloc((size_t)max_N * P * sizeof(float));
    m->dLogits = malloc((size_t)max_N * P * sizeof(float));
    m->dH = malloc((size_t)max_N * H * sizeof(float));
    Rng rng; rng_seed(&rng, seed);
    float lim_e = 1.0f / sqrtf(2.0f * (float)P);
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
}

static double weight_norm(const MLP *m) {
    size_t sz = (size_t)m->P * m->H; double s = 0.0;
    for (size_t i = 0; i < sz; i++) {
        double a = m->Wa[i], b = m->Wb[i], o = m->Wout[i];
        s += a * a + b * b + o * o;
    }
    return sqrt(s);
}

static double forward_relu_train(MLP *m, const int *a, const int *b, const int *y, int N, int need_acc) {
    int P = m->P, H = m->H;
    for (int n = 0; n < N; n++) {
        const float *wa = m->Wa + (size_t)a[n] * H;
        const float *wb = m->Wb + (size_t)b[n] * H;
        float *z = m->Z + (size_t)n * H;
        float *h = m->Hact + (size_t)n * H;
        for (int j = 0; j < H; j++) {
            float v = wa[j] + wb[j];
            z[j] = v;
            h[j] = v > 0.0f ? v : 0.0f;
        }
    }
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                N, P, H, 1.0f, m->Hact, H, m->Wout, P, 0.0f, m->Logits, P);

    double inv_N = 1.0 / (double)N;
    float inv_nf = (float)inv_N;
    float exps[MAX_P];
    int ok = 0;
    for (int n = 0; n < N; n++) {
        const float *row = m->Logits + (size_t)n * P;
        float mx = row[0]; int argmx = 0;
        for (int c = 1; c < P; c++) if (row[c] > mx) { mx = row[c]; argmx = c; }
        if (need_acc && argmx == y[n]) ok++;
        double se = 0.0;
        for (int c = 0; c < P; c++) { float e = expf(row[c] - mx); exps[c] = e; se += (double)e; }
        float is = (float)(inv_N / se);
        float *drow = m->dLogits + (size_t)n * P;
        for (int c = 0; c < P; c++) drow[c] = exps[c] * is;
        drow[y[n]] -= inv_nf;
    }
    return need_acc ? (double)ok * inv_N : 0.0;
}

static double eval_relu_test(MLP *m, const int *a, const int *b, const int *y, int N) {
    int P = m->P, H = m->H;
    for (int n = 0; n < N; n++) {
        const float *wa = m->Wa + (size_t)a[n] * H;
        const float *wb = m->Wb + (size_t)b[n] * H;
        float *h = m->Hact + (size_t)n * H;
        for (int j = 0; j < H; j++) {
            float v = wa[j] + wb[j];
            h[j] = v > 0.0f ? v : 0.0f;
        }
    }
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                N, P, H, 1.0f, m->Hact, H, m->Wout, P, 0.0f, m->Logits, P);
    int ok = 0;
    for (int n = 0; n < N; n++) {
        const float *row = m->Logits + (size_t)n * P;
        float mx = row[0]; int argmx = 0;
        for (int c = 1; c < P; c++) if (row[c] > mx) { mx = row[c]; argmx = c; }
        if (argmx == y[n]) ok++;
    }
    return (double)ok / (double)N;
}

static void backward_relu_adamw(MLP *m, const int *a, const int *b, int N,
                                int step, double lr, double wd) {
    int P = m->P, H = m->H;
    size_t sz = (size_t)P * H;
    cblas_sgemm(CblasRowMajor, CblasTrans, CblasNoTrans,
                H, P, N, 1.0f, m->Hact, H, m->dLogits, P, 0.0f, m->dWout, P);
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans,
                N, H, P, 1.0f, m->dLogits, P, m->Wout, P, 0.0f, m->dH, H);

    memset(m->dWa, 0, sz * sizeof(float));
    memset(m->dWb, 0, sz * sizeof(float));
    for (int n = 0; n < N; n++) {
        const float *z = m->Z + (size_t)n * H;
        const float *dh = m->dH + (size_t)n * H;
        float *dwa = m->dWa + (size_t)a[n] * H;
        float *dwb = m->dWb + (size_t)b[n] * H;
        for (int j = 0; j < H; j++) {
            float dz = z[j] > 0.0f ? dh[j] : 0.0f;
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

/* ---------- Jobs & Runner ---------- */

static DFT g_dft59, g_dft47;

typedef struct {
    int P, H, epochs;
    double wd;
    uint64_t seed;
    int t_mem, t_grok50, t_grok95;
    double ck_te[5]; /* {3000, 5000, 10000, 15000, 25000} or final */
    double final_tr, final_te, final_pur, final_wn;
} Job;

static void *worker(void *arg) {
    Job *j = (Job *)arg;
    Dataset ds; init_ds(&ds, j->P, 0.40, j->seed);
    MLP m; init_mlp(&m, j->P, j->H, ds.N_test > ds.N_train ? ds.N_test : ds.N_train, j->seed);

    j->t_mem = -1; j->t_grok50 = -1; j->t_grok95 = -1;
    for (int k = 0; k < 5; k++) j->ck_te[k] = -1.0;
    const int cks[5] = {3000, 5000, 10000, 15000, 25000};

    for (int ep = 1; ep <= j->epochs; ep++) {
        int is_ck = 0;
        for (int k = 0; k < 5; k++) if (ep == cks[k]) is_ck = 1;
        int want_eval = (ep % 100 == 0 || is_ck || ep == j->epochs);
        double tr = forward_relu_train(&m, ds.a_tr, ds.b_tr, ds.y_tr, ds.N_train, want_eval);
        if (want_eval) {
            double te = eval_relu_test(&m, ds.a_te, ds.b_te, ds.y_te, ds.N_test);
            if (j->t_mem < 0 && tr >= 0.99) j->t_mem = ep;
            if (j->t_grok50 < 0 && te >= 0.50) j->t_grok50 = ep;
            if (j->t_grok95 < 0 && te >= 0.95) j->t_grok95 = ep;
            for (int k = 0; k < 5; k++) if (ep == cks[k]) j->ck_te[k] = te;
            j->final_tr = tr;
            j->final_te = te;
        }
        if (ep < j->epochs) backward_relu_adamw(&m, ds.a_tr, ds.b_tr, ds.N_train, ep, 0.01, j->wd);
    }
    j->final_pur = mean_purity(j->P == 59 ? &g_dft59 : &g_dft47, m.Wa, m.H);
    j->final_wn = weight_norm(&m);
    free_mlp(&m); free_ds(&ds);
    return NULL;
}

static void run_batched(Job *jobs, int n) {
    int off = 0;
    while (off < n) {
        int ch = n - off; if (ch > MAX_THREADS) ch = MAX_THREADS;
        pthread_t th[MAX_THREADS];
        for (int i = 0; i < ch; i++) assert(pthread_create(&th[i], NULL, worker, &jobs[off + i]) == 0);
        for (int i = 0; i < ch; i++) pthread_join(th[i], NULL);
        off += ch;
    }
}

static void write_job(FILE *f, const Job *j) {
    fprintf(f, "{\"P\":%d,\"H\":%d,\"wd\":%.1f,\"seed\":%llu,\"ep\":%d,"
               "\"tr\":%.4f,\"te\":%.4f,\"pur\":%.4f,\"wn\":%.2f,"
               "\"tm\":%d,\"tg50\":%d,\"tg95\":%d,"
               "\"ck\":[%.4f,%.4f,%.4f,%.4f,%.4f]}",
            j->P, j->H, j->wd, (unsigned long long)j->seed, j->epochs,
            j->final_tr, j->final_te, j->final_pur, j->final_wn,
            j->t_mem, j->t_grok50, j->t_grok95,
            j->ck_te[0], j->ck_te[1], j->ck_te[2], j->ck_te[3], j->ck_te[4]);
}

int main(void) {
    double t_all = now_sec();
    init_dft(&g_dft59, 59); self_check_dft(&g_dft59);
    init_dft(&g_dft47, 47); self_check_dft(&g_dft47);
    printf("[ok] DFT Parseval & purity self-checks passed for P=59 and P=47.\n");

    const int Hs_a[8] = {12, 16, 20, 24, 32, 48, 64, 128};
    const int Hs_b[6] = {16, 24, 32, 48, 64, 128};
    const double wds_b[5] = {0.2, 0.5, 0.8, 1.2, 2.0};

    int n2a = 8 * 5;
    int n2b = 6 * 5 * 2;
    int n2c = 8 * 5;
    int tot = n2a + n2b + n2c;
    Job *jobs = calloc((size_t)tot, sizeof(Job));

    int idx = 0;
    for (int hi = 0; hi < 8; hi++) for (int si = 0; si < 5; si++, idx++)
        jobs[idx] = (Job){59, Hs_a[hi], 25000, 0.5, 42ULL + (uint64_t)si, 0,0,0,{0},0,0,0,0};
    for (int hi = 0; hi < 6; hi++) for (int wi = 0; wi < 5; wi++) for (int si = 0; si < 2; si++, idx++)
        jobs[idx] = (Job){59, Hs_b[hi], 12000, wds_b[wi], 42ULL + (uint64_t)si, 0,0,0,{0},0,0,0,0};
    for (int hi = 0; hi < 8; hi++) for (int si = 0; si < 5; si++, idx++)
        jobs[idx] = (Job){47, Hs_a[hi], 15000, 0.5, 42ULL + (uint64_t)si, 0,0,0,{0},0,0,0,0};

    double t0 = now_sec();
    run_batched(jobs, n2a);
    printf("[Exp 2A] 40 long-horizon P=59 runs (25k ep) done in %.2fs\n", now_sec() - t0);

    t0 = now_sec();
    run_batched(jobs + n2a, n2b);
    printf("[Exp 2B] 60 (H x wd) P=59 runs (12k ep) done in %.2fs\n", now_sec() - t0);

    t0 = now_sec();
    run_batched(jobs + n2a + n2b, n2c);
    printf("[Exp 2C] 40 P=47 replication runs (15k ep) done in %.2fs\n", now_sec() - t0);

    FILE *f = fopen("mystery2_results.json", "w");
    assert(f != NULL);
    fprintf(f, "{\n\"meta\":{\"alpha\":0.40,\"lr\":0.01,\"wd_relu\":0.5,\"cks\":[3000,5000,10000,15000,25000],\"elapsed\":%.2f},\n",
            now_sec() - t_all);
    fprintf(f, "\"exp2a\":[\n");
    for (int i = 0; i < n2a; i++) { fprintf(f, "%s", i ? ",\n" : ""); write_job(f, &jobs[i]); }
    fprintf(f, "\n],\n\"exp2b\":[\n");
    for (int i = 0; i < n2b; i++) { fprintf(f, "%s", i ? ",\n" : ""); write_job(f, &jobs[n2a + i]); }
    fprintf(f, "\n],\n\"exp2c\":[\n");
    for (int i = 0; i < n2c; i++) { fprintf(f, "%s", i ? ",\n" : ""); write_job(f, &jobs[n2a + n2b + i]); }
    fprintf(f, "\n]}\n");
    fclose(f);

    free(jobs);
    printf("Wrote mystery2_results.json in %.2fs total.\n", now_sec() - t_all);
    return 0;
}
