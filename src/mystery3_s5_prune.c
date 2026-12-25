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

#define V_S5 120
#define N_IRREPS 7
#define MAX_D 6
#define MAX_THREADS 8

static const int IRREP_DIMS[N_IRREPS] = {1, 1, 4, 4, 5, 5, 6};
static const int IRREP_OFF[N_IRREPS]  = {0, 1, 2, 18, 34, 59, 84};

typedef enum { ACT_RELU = 0, ACT_QUAD = 1 } ActMode;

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

/* ---------- S_5 Group & Exact Peter-Weyl Basis ---------- */

typedef struct {
    int perm[V_S5][5];
    int sgn[V_S5];
    int comp[V_S5][V_S5];
    double Phi[V_S5 * V_S5];
    double R_std[V_S5][16];
    double R_32[V_S5][25];
    double R_311[V_S5][36];
} S5Group;

static int find_perm(const S5Group *s5, const int p[5]) {
    for (int g = 0; g < V_S5; g++) {
        int ok = 1;
        for (int i = 0; i < 5; i++) if (s5->perm[g][i] != p[i]) { ok = 0; break; }
        if (ok) return g;
    }
    assert(0);
    return -1;
}

static void init_s5(S5Group *s5) {
    memset(s5, 0, sizeof(*s5));
    int p[5] = {0, 1, 2, 3, 4};
    for (int g = 0; g < V_S5; g++) {
        int inv = 0;
        for (int i = 0; i < 5; i++) {
            s5->perm[g][i] = p[i];
            for (int j = i + 1; j < 5; j++) if (p[i] > p[j]) inv++;
        }
        s5->sgn[g] = (inv % 2 == 0) ? 1 : -1;
        int i = 3;
        while (i >= 0 && p[i] >= p[i + 1]) i--;
        if (i >= 0) {
            int j = 4; while (p[j] <= p[i]) j--;
            int t = p[i]; p[i] = p[j]; p[j] = t;
            for (int l = i + 1, r = 4; l < r; l++, r--) { t = p[l]; p[l] = p[r]; p[r] = t; }
        }
    }
    for (int g = 0; g < V_S5; g++) for (int h = 0; h < V_S5; h++) {
        int q[5]; for (int x = 0; x < 5; x++) q[x] = s5->perm[g][s5->perm[h][x]];
        s5->comp[g][h] = find_perm(s5, q);
    }

    double Q_std[5][4] = {0};
    for (int m = 0; m < 4; m++) {
        double nrm = sqrt((double)((m + 1) * (m + 2)));
        for (int i = 0; i <= m; i++) Q_std[i][m] = 1.0 / nrm;
        Q_std[m + 1][m] = -(double)(m + 1) / nrm;
    }
    for (int g = 0; g < V_S5; g++) for (int r = 0; r < 4; r++) for (int c = 0; c < 4; c++) {
        double sum = 0.0;
        for (int x = 0; x < 5; x++) sum += Q_std[s5->perm[g][x]][r] * Q_std[x][c];
        s5->R_std[g][r * 4 + c] = sum;
    }

    int pair_i[10], pair_j[10], pair_id[5][5], np = 0;
    for (int i = 0; i < 5; i++) for (int j = i + 1; j < 5; j++) {
        pair_i[np] = i; pair_j[np] = j; pair_id[i][j] = pair_id[j][i] = np; np++;
    }
    double B[10][10]; int nb = 0;
    for (int u = 0; u < 10; u++) B[nb][u] = 1.0;
    nb++;
    for (int m = 0; m < 4; m++) {
        for (int u = 0; u < 10; u++) B[nb][u] = Q_std[pair_i[u]][m] + Q_std[pair_j[u]][m];
        nb++;
    }
    for (int b = 0; b < 5; b++) {
        for (int pass = 0; pass < 2; pass++) for (int prev = 0; prev < b; prev++) {
            double dot = 0.0; for (int u = 0; u < 10; u++) dot += B[b][u] * B[prev][u];
            for (int u = 0; u < 10; u++) B[b][u] -= dot * B[prev][u];
        }
        double nrm = 0.0; for (int u = 0; u < 10; u++) nrm += B[b][u] * B[b][u];
        nrm = sqrt(nrm); assert(nrm > 1e-6);
        for (int u = 0; u < 10; u++) B[b][u] /= nrm;
    }
    for (int cand = 0; cand < 10 && nb < 10; cand++) {
        double v[10] = {0}; v[cand] = 1.0;
        for (int pass = 0; pass < 2; pass++) for (int prev = 0; prev < nb; prev++) {
            double dot = 0.0; for (int u = 0; u < 10; u++) dot += v[u] * B[prev][u];
            for (int u = 0; u < 10; u++) v[u] -= dot * B[prev][u];
        }
        double nrm = 0.0; for (int u = 0; u < 10; u++) nrm += v[u] * v[u];
        nrm = sqrt(nrm);
        if (nrm > 1e-5) { for (int u = 0; u < 10; u++) B[nb][u] = v[u] / nrm; nb++; }
    }
    assert(nb == 10);
    for (int g = 0; g < V_S5; g++) for (int r = 0; r < 5; r++) for (int c = 0; c < 5; c++) {
        double sum = 0.0;
        for (int u = 0; u < 10; u++) {
            int gu = pair_id[s5->perm[g][pair_i[u]]][s5->perm[g][pair_j[u]]];
            sum += B[5 + r][gu] * B[5 + c][u];
        }
        s5->R_32[g][r * 5 + c] = sum;
    }

    int ea[6], eb[6], ne = 0;
    for (int a = 0; a < 4; a++) for (int b = a + 1; b < 4; b++) { ea[ne] = a; eb[ne] = b; ne++; }
    for (int g = 0; g < V_S5; g++) {
        const double *R = s5->R_std[g];
        for (int r = 0; r < 6; r++) for (int c = 0; c < 6; c++) {
            s5->R_311[g][r * 6 + c] =
                R[ea[r] * 4 + ea[c]] * R[eb[r] * 4 + eb[c]] -
                R[ea[r] * 4 + eb[c]] * R[eb[r] * 4 + ea[c]];
        }
    }

    for (int g = 0; g < V_S5; g++) {
        double s1 = sqrt(1.0 / V_S5), s4 = sqrt(4.0 / V_S5);
        double s5sc = sqrt(5.0 / V_S5), s6 = sqrt(6.0 / V_S5);
        s5->Phi[0 * V_S5 + g] = s1;
        s5->Phi[1 * V_S5 + g] = s1 * (double)s5->sgn[g];
        for (int i = 0; i < 16; i++) {
            s5->Phi[(IRREP_OFF[2] + i) * V_S5 + g] = s4 * s5->R_std[g][i];
            s5->Phi[(IRREP_OFF[3] + i) * V_S5 + g] = s4 * (double)s5->sgn[g] * s5->R_std[g][i];
        }
        for (int i = 0; i < 25; i++) {
            s5->Phi[(IRREP_OFF[4] + i) * V_S5 + g] = s5sc * s5->R_32[g][i];
            s5->Phi[(IRREP_OFF[5] + i) * V_S5 + g] = s5sc * (double)s5->sgn[g] * s5->R_32[g][i];
        }
        for (int i = 0; i < 36; i++) {
            s5->Phi[(IRREP_OFF[6] + i) * V_S5 + g] = s6 * s5->R_311[g][i];
        }
    }
    /* Verify Phi * Phi^T = I_120 */
    double max_err = 0.0;
    for (int i = 0; i < V_S5; i++) for (int j = i; j < V_S5; j++) {
        double s = 0.0;
        for (int g = 0; g < V_S5; g++) s += s5->Phi[i * V_S5 + g] * s5->Phi[j * V_S5 + g];
        double e = fabs(s - (i == j ? 1.0 : 0.0));
        if (e > max_err) max_err = e;
    }
    assert(max_err < 1e-10);
    printf("[ok] S_5 Peter-Weyl basis verified (Phi*Phi^T=I, max_err=%.2e).\n", max_err);
}

static void pw_transform(const S5Group *s5, const float *M, int H, int transpose_M, double *C_out) {
    double *X = malloc((size_t)V_S5 * H * sizeof(double));
    if (!transpose_M) {
        for (int i = 0; i < V_S5 * H; i++) X[i] = (double)M[i];
    } else {
        for (int j = 0; j < H; j++) for (int g = 0; g < V_S5; g++) X[g * H + j] = (double)M[j * V_S5 + g];
    }
    cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                V_S5, H, V_S5, 1.0, s5->Phi, V_S5, X, H, 0.0, C_out, H);
    free(X);
}

static void pw_project(const S5Group *s5, const double *C_in, int H, const int keep[N_IRREPS],
                       int transpose_M, float *M_out) {
    double *Cm = calloc((size_t)V_S5 * H, sizeof(double));
    for (int r = 0; r < N_IRREPS; r++) {
        if (!keep[r]) continue;
        int off = IRREP_OFF[r], sz = IRREP_DIMS[r] * IRREP_DIMS[r];
        memcpy(Cm + (size_t)off * H, C_in + (size_t)off * H, (size_t)sz * H * sizeof(double));
    }
    double *Xr = malloc((size_t)V_S5 * H * sizeof(double));
    cblas_dgemm(CblasRowMajor, CblasTrans, CblasNoTrans,
                V_S5, H, V_S5, 1.0, s5->Phi, V_S5, Cm, H, 0.0, Xr, H);
    if (!transpose_M) {
        for (int i = 0; i < V_S5 * H; i++) M_out[i] = (float)Xr[i];
    } else {
        for (int j = 0; j < H; j++) for (int g = 0; g < V_S5; g++) M_out[j * V_S5 + g] = (float)Xr[g * H + j];
    }
    free(Cm); free(Xr);
}

/* ---------- Dataset & MLP ---------- */

typedef struct {
    int N_total, N_train, N_test;
    int *a_tr, *b_tr, *y_tr, *a_te, *b_te, *y_te;
} Dataset;

static void init_ds(Dataset *ds, const S5Group *s5, double alpha, uint64_t seed) {
    ds->N_total = V_S5 * V_S5;
    ds->N_train = (int)llround(alpha * (double)ds->N_total);
    ds->N_test = ds->N_total - ds->N_train;
    int *aa = malloc((size_t)ds->N_total * sizeof(int));
    int *bb = malloc((size_t)ds->N_total * sizeof(int));
    int *yy = malloc((size_t)ds->N_total * sizeof(int));
    int *perm = malloc((size_t)ds->N_total * sizeof(int));
    int idx = 0;
    for (int g = 0; g < V_S5; g++) for (int h = 0; h < V_S5; h++) {
        aa[idx] = g; bb[idx] = h; yy[idx] = s5->comp[g][h]; perm[idx] = idx; idx++;
    }
    Rng rng; rng_seed(&rng, seed + 1000003ULL);
    for (int i = ds->N_total - 1; i > 0; i--) {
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
    free(aa); free(bb); free(yy); free(perm);
}

static void free_ds(Dataset *ds) {
    free(ds->a_tr); free(ds->b_tr); free(ds->y_tr);
    free(ds->a_te); free(ds->b_te); free(ds->y_te);
}

typedef struct {
    int H, max_N;
    float *Wa, *Wb, *Wout;
    float *dWa, *dWb, *dWout;
    double *mWa, *mWb, *mWout;
    double *vWa, *vWb, *vWout;
    float *Z, *Hact, *Logits, *dLogits, *dH;
} MLP;

static void init_mlp(MLP *m, int H, int max_N, uint64_t seed) {
    m->H = H; m->max_N = max_N;
    size_t sz = (size_t)V_S5 * H;
    m->Wa = malloc(sz * sizeof(float)); m->Wb = malloc(sz * sizeof(float)); m->Wout = malloc(sz * sizeof(float));
    m->dWa = malloc(sz * sizeof(float)); m->dWb = malloc(sz * sizeof(float)); m->dWout = malloc(sz * sizeof(float));
    m->mWa = calloc(sz, sizeof(double)); m->mWb = calloc(sz, sizeof(double)); m->mWout = calloc(sz, sizeof(double));
    m->vWa = calloc(sz, sizeof(double)); m->vWb = calloc(sz, sizeof(double)); m->vWout = calloc(sz, sizeof(double));
    m->Z = malloc((size_t)max_N * H * sizeof(float));
    m->Hact = malloc((size_t)max_N * H * sizeof(float));
    m->Logits = malloc((size_t)max_N * V_S5 * sizeof(float));
    m->dLogits = malloc((size_t)max_N * V_S5 * sizeof(float));
    m->dH = malloc((size_t)max_N * H * sizeof(float));
    Rng rng; rng_seed(&rng, seed);
    float lim_e = 1.0f / sqrtf(2.0f * (float)V_S5);
    float lim_o = 1.0f / sqrtf((float)H);
    for (size_t i = 0; i < sz; i++) {
        m->Wa[i] = rng_range(&rng, -lim_e, lim_e);
        m->Wb[i] = rng_range(&rng, -lim_e, lim_e);
        m->Wout[i] = rng_range(&rng, -lim_o, lim_o);
    }
}

static void clone_mlp_weights(const MLP *src, MLP *dst) {
    size_t sz = (size_t)V_S5 * src->H;
    memcpy(dst->Wa, src->Wa, sz * sizeof(float));
    memcpy(dst->Wb, src->Wb, sz * sizeof(float));
    memcpy(dst->Wout, src->Wout, sz * sizeof(float));
    memcpy(dst->mWa, src->mWa, sz * sizeof(double));
    memcpy(dst->mWb, src->mWb, sz * sizeof(double));
    memcpy(dst->mWout, src->mWout, sz * sizeof(double));
    memcpy(dst->vWa, src->vWa, sz * sizeof(double));
    memcpy(dst->vWb, src->vWb, sz * sizeof(double));
    memcpy(dst->vWout, src->vWout, sz * sizeof(double));
}

static void free_mlp(MLP *m) {
    free(m->Wa); free(m->Wb); free(m->Wout);
    free(m->dWa); free(m->dWb); free(m->dWout);
    free(m->mWa); free(m->mWb); free(m->mWout);
    free(m->vWa); free(m->vWb); free(m->vWout);
    free(m->Z); free(m->Hact); free(m->Logits); free(m->dLogits); free(m->dH);
}

static void forward_eval_s5(MLP *m, ActMode act, const float *Wa, const float *Wb, const float *Wout,
                            const int *a, const int *b, const int *y, int N,
                            int compute_grad, double *acc_out) {
    int H = m->H;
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
                N, V_S5, H, 1.0f, m->Hact, H, Wout, V_S5, 0.0f, m->Logits, V_S5);
    int ok = 0;
    double inv_N = 1.0 / (double)N;
    float inv_nf = (float)inv_N;
    float exps[V_S5];
    for (int n = 0; n < N; n++) {
        const float *row = m->Logits + (size_t)n * V_S5;
        float mx = row[0]; int argmx = 0;
        for (int c = 1; c < V_S5; c++) if (row[c] > mx) { mx = row[c]; argmx = c; }
        if (argmx == y[n]) ok++;
        if (compute_grad) {
            double se = 0.0;
            for (int c = 0; c < V_S5; c++) { float e = expf(row[c] - mx); exps[c] = e; se += (double)e; }
            float is = (float)(inv_N / se);
            float *drow = m->dLogits + (size_t)n * V_S5;
            for (int c = 0; c < V_S5; c++) drow[c] = exps[c] * is;
            drow[y[n]] -= inv_nf;
        }
    }
    if (acc_out) *acc_out = (double)ok * inv_N;
}

static void backward_adamw(MLP *m, ActMode act, const int *a, const int *b, int N,
                           int step, double lr, double wd) {
    int H = m->H; size_t sz = (size_t)V_S5 * H;
    cblas_sgemm(CblasRowMajor, CblasTrans, CblasNoTrans,
                H, V_S5, N, 1.0f, m->Hact, H, m->dLogits, V_S5, 0.0f, m->dWout, V_S5);
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans,
                N, H, V_S5, 1.0f, m->dLogits, V_S5, m->Wout, V_S5, 0.0f, m->dH, H);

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

static S5Group g_s5;

/* Measure LOO accuracy, delta, and energy share for irreps 1..6 */
static void analyze_loo(MLP *m, ActMode act, const Dataset *ds,
                        double *base_te, double loo[N_IRREPS], double delta[N_IRREPS], double energy[N_IRREPS]) {
    int H = m->H;
    size_t sz = (size_t)V_S5 * H;
    double *Ca = malloc(sz * sizeof(double));
    double *Cb = malloc(sz * sizeof(double));
    double *Co = malloc(sz * sizeof(double));
    pw_transform(&g_s5, m->Wa, H, 0, Ca);
    pw_transform(&g_s5, m->Wb, H, 0, Cb);
    pw_transform(&g_s5, m->Wout, H, 1, Co);

    double ea[N_IRREPS] = {0}, eb[N_IRREPS] = {0}, eo[N_IRREPS] = {0};
    double ta = 0, tb = 0, to = 0;
    for (int r = 1; r < N_IRREPS; r++) {
        int off = IRREP_OFF[r], n = IRREP_DIMS[r] * IRREP_DIMS[r];
        for (int i = off * H; i < (off + n) * H; i++) {
            ea[r] += Ca[i] * Ca[i]; eb[r] += Cb[i] * Cb[i]; eo[r] += Co[i] * Co[i];
        }
        ta += ea[r]; tb += eb[r]; to += eo[r];
    }
    energy[0] = 0.0;
    for (int r = 1; r < N_IRREPS; r++) {
        energy[r] = ((ta > 0 ? ea[r]/ta : 0) + (tb > 0 ? eb[r]/tb : 0) + (to > 0 ? eo[r]/to : 0)) / 3.0;
    }

    forward_eval_s5(m, act, m->Wa, m->Wb, m->Wout, ds->a_te, ds->b_te, ds->y_te, ds->N_test, 0, base_te);
    loo[0] = *base_te; delta[0] = 0.0;

    float *Wap = malloc(sz * sizeof(float));
    float *Wbp = malloc(sz * sizeof(float));
    float *Wop = malloc(sz * sizeof(float));
    for (int r = 1; r < N_IRREPS; r++) {
        int keep[N_IRREPS] = {1,1,1,1,1,1,1};
        keep[r] = 0;
        pw_project(&g_s5, Ca, H, keep, 0, Wap);
        pw_project(&g_s5, Cb, H, keep, 0, Wbp);
        pw_project(&g_s5, Co, H, keep, 1, Wop);
        double acc = 0.0;
        forward_eval_s5(m, act, Wap, Wbp, Wop, ds->a_te, ds->b_te, ds->y_te, ds->N_test, 0, &acc);
        loo[r] = acc;
        delta[r] = acc - *base_te;
    }
    free(Ca); free(Cb); free(Co); free(Wap); free(Wbp); free(Wop);
}

static void drop_irrep_inplace(MLP *m, int r_drop) {
    int H = m->H;
    size_t sz = (size_t)V_S5 * H;
    double *C = malloc(sz * sizeof(double));
    int keep[N_IRREPS] = {1,1,1,1,1,1,1};
    keep[r_drop] = 0;

    pw_transform(&g_s5, m->Wa, H, 0, C);
    pw_project(&g_s5, C, H, keep, 0, m->Wa);
    pw_transform(&g_s5, m->Wb, H, 0, C);
    pw_project(&g_s5, C, H, keep, 0, m->Wb);
    pw_transform(&g_s5, m->Wout, H, 1, C);
    pw_project(&g_s5, C, H, keep, 1, m->Wout);
    free(C);
}

/* ---------- Exp 3A: 5-Seed LOO-Irrep Trajectories ---------- */

typedef struct {
    ActMode act; double wd; int epochs; uint64_t seed;
    int cks[8];
    double te[8], loo[8][N_IRREPS], delta[8][N_IRREPS], energy[8][N_IRREPS];
} J3A;

static void *worker_3a(void *arg) {
    J3A *j = (J3A *)arg;
    Dataset ds; init_ds(&ds, &g_s5, 0.40, j->seed);
    MLP m; init_mlp(&m, 256, ds.N_test > ds.N_train ? ds.N_test : ds.N_train, j->seed);
    for (int ep = 1; ep <= j->epochs; ep++) {
        forward_eval_s5(&m, j->act, m.Wa, m.Wb, m.Wout, ds.a_tr, ds.b_tr, ds.y_tr, ds.N_train, 1, NULL);
        for (int k = 0; k < 8; k++) {
            if (ep == j->cks[k]) {
                analyze_loo(&m, j->act, &ds, &j->te[k], j->loo[k], j->delta[k], j->energy[k]);
            }
        }
        if (ep < j->epochs) backward_adamw(&m, j->act, ds.a_tr, ds.b_tr, ds.N_train, ep, 0.01, j->wd);
    }
    free_mlp(&m); free_ds(&ds);
    return NULL;
}

/* ---------- Exp 3B: Surgical Mid-Training Intervention (ReLU H=256) ---------- */

#define N_INTV_PTS 17 /* ep 4000, 4250, ..., 8000 */

typedef struct {
    uint64_t seed;
    int pruned_irrep;
    double pruned_delta_ep4000;
    double te_ctrl[N_INTV_PTS];
    double te_oneshot[N_INTV_PTS];
    double te_clamp[N_INTV_PTS];
} J3B;

static void *worker_3b(void *arg) {
    J3B *j = (J3B *)arg;
    Dataset ds; init_ds(&ds, &g_s5, 0.40, j->seed);
    int max_N = ds.N_test > ds.N_train ? ds.N_test : ds.N_train;
    MLP base; init_mlp(&base, 256, max_N, j->seed);

    for (int ep = 1; ep <= 4000; ep++) {
        forward_eval_s5(&base, ACT_RELU, base.Wa, base.Wb, base.Wout, ds.a_tr, ds.b_tr, ds.y_tr, ds.N_train, 1, NULL);
        backward_adamw(&base, ACT_RELU, ds.a_tr, ds.b_tr, ds.N_train, ep, 0.01, 0.8);
    }

    double base_te = 0.0, loo[N_IRREPS], delta[N_IRREPS], en[N_IRREPS];
    analyze_loo(&base, ACT_RELU, &ds, &base_te, loo, delta, en);
    int best_r = 6; double best_d = delta[6];
    for (int r = 1; r < N_IRREPS; r++) if (delta[r] > best_d) { best_d = delta[r]; best_r = r; }
    j->pruned_irrep = best_r;
    j->pruned_delta_ep4000 = best_d;

    MLP m_ctrl, m_one, m_clamp;
    init_mlp(&m_ctrl, 256, max_N, j->seed);
    init_mlp(&m_one, 256, max_N, j->seed);
    init_mlp(&m_clamp, 256, max_N, j->seed);
    clone_mlp_weights(&base, &m_ctrl);
    clone_mlp_weights(&base, &m_one);
    clone_mlp_weights(&base, &m_clamp);
    free_mlp(&base);

    /* Apply surgery at ep 4000 */
    j->te_ctrl[0] = base_te;
    drop_irrep_inplace(&m_one, best_r);
    forward_eval_s5(&m_one, ACT_RELU, m_one.Wa, m_one.Wb, m_one.Wout, ds.a_te, ds.b_te, ds.y_te, ds.N_test, 0, &j->te_oneshot[0]);
    drop_irrep_inplace(&m_clamp, 6);
    forward_eval_s5(&m_clamp, ACT_RELU, m_clamp.Wa, m_clamp.Wb, m_clamp.Wout, ds.a_te, ds.b_te, ds.y_te, ds.N_test, 0, &j->te_clamp[0]);

    for (int ep = 4001; ep <= 8000; ep++) {
        forward_eval_s5(&m_ctrl, ACT_RELU, m_ctrl.Wa, m_ctrl.Wb, m_ctrl.Wout, ds.a_tr, ds.b_tr, ds.y_tr, ds.N_train, 1, NULL);
        backward_adamw(&m_ctrl, ACT_RELU, ds.a_tr, ds.b_tr, ds.N_train, ep, 0.01, 0.8);

        forward_eval_s5(&m_one, ACT_RELU, m_one.Wa, m_one.Wb, m_one.Wout, ds.a_tr, ds.b_tr, ds.y_tr, ds.N_train, 1, NULL);
        backward_adamw(&m_one, ACT_RELU, ds.a_tr, ds.b_tr, ds.N_train, ep, 0.01, 0.8);

        forward_eval_s5(&m_clamp, ACT_RELU, m_clamp.Wa, m_clamp.Wb, m_clamp.Wout, ds.a_tr, ds.b_tr, ds.y_tr, ds.N_train, 1, NULL);
        backward_adamw(&m_clamp, ACT_RELU, ds.a_tr, ds.b_tr, ds.N_train, ep, 0.01, 0.8);
        if (ep % 10 == 0) drop_irrep_inplace(&m_clamp, 6);

        if ((ep - 4000) % 250 == 0) {
            int idx = (ep - 4000) / 250;
            forward_eval_s5(&m_ctrl, ACT_RELU, m_ctrl.Wa, m_ctrl.Wb, m_ctrl.Wout, ds.a_te, ds.b_te, ds.y_te, ds.N_test, 0, &j->te_ctrl[idx]);
            forward_eval_s5(&m_one, ACT_RELU, m_one.Wa, m_one.Wb, m_one.Wout, ds.a_te, ds.b_te, ds.y_te, ds.N_test, 0, &j->te_oneshot[idx]);
            forward_eval_s5(&m_clamp, ACT_RELU, m_clamp.Wa, m_clamp.Wb, m_clamp.Wout, ds.a_te, ds.b_te, ds.y_te, ds.N_test, 0, &j->te_clamp[idx]);
        }
    }
    free_mlp(&m_ctrl); free_mlp(&m_one); free_mlp(&m_clamp); free_ds(&ds);
    return NULL;
}

int main(void) {
    double t_all = now_sec();
    init_s5(&g_s5);

    const int relu_cks[8] = {1000, 2000, 3000, 4000, 5000, 6000, 7000, 8000};
    const int quad_cks[8] = {100, 200, 300, 400, 600, 800, 1200, 2000};

    J3A *j3a = calloc(10, sizeof(J3A));
    pthread_t th[10];
    for (int s = 0; s < 5; s++) {
        j3a[s] = (J3A){ACT_RELU, 0.8, 8000, 42ULL + (uint64_t)s, {0}, {0}, {{0}}, {{0}}, {{0}}};
        memcpy(j3a[s].cks, relu_cks, sizeof(relu_cks));
        j3a[5 + s] = (J3A){ACT_QUAD, 1.0, 2000, 42ULL + (uint64_t)s, {0}, {0}, {{0}}, {{0}}, {{0}}};
        memcpy(j3a[5 + s].cks, quad_cks, sizeof(quad_cks));
    }

    double t0 = now_sec();
    for (int i = 0; i < 8; i++) assert(pthread_create(&th[i], NULL, worker_3a, &j3a[i]) == 0);
    for (int i = 0; i < 8; i++) pthread_join(th[i], NULL);
    for (int i = 8; i < 10; i++) assert(pthread_create(&th[i], NULL, worker_3a, &j3a[i]) == 0);
    for (int i = 8; i < 10; i++) pthread_join(th[i], NULL);
    printf("[Exp 3A] 10 five-seed LOO-irrep trajectory runs done in %.2fs\n", now_sec() - t0);

    J3B *j3b = calloc(3, sizeof(J3B));
    pthread_t tb[3];
    t0 = now_sec();
    for (int s = 0; s < 3; s++) {
        j3b[s].seed = 42ULL + (uint64_t)s;
        assert(pthread_create(&tb[s], NULL, worker_3b, &j3b[s]) == 0);
    }
    for (int s = 0; s < 3; s++) pthread_join(tb[s], NULL);
    printf("[Exp 3B] 3 surgical mid-training intervention runs done in %.2fs\n", now_sec() - t0);

    FILE *f = fopen("mystery3_results.json", "w");
    assert(f != NULL);
    fprintf(f, "{\n\"meta\":{\"group\":\"S5\",\"H\":256,\"alpha\":0.40,\"lr\":0.01,\"wd_relu\":0.8,\"wd_quad\":1.0,"
               "\"irrep_names\":[\"Sign(1D)\",\"Std(4D)\",\"Sign*Std(4D)\",\"(3,2)(5D)\",\"(2,2,1)(5D)\",\"(3,1,1)(6D)\"],"
               "\"elapsed\":%.2f},\n", now_sec() - t_all);
    fprintf(f, "\"exp3a_relu\":[\n");
    for (int s = 0; s < 5; s++) {
        J3A *j = &j3a[s];
        fprintf(f, "%s{\"seed\":%llu,\"snaps\":[", s ? ",\n" : "", (unsigned long long)j->seed);
        for (int k = 0; k < 8; k++) {
            fprintf(f, "%s{\"ep\":%d,\"te\":%.4f,\"delta\":[", k ? "," : "", j->cks[k], j->te[k]);
            for (int r = 1; r < N_IRREPS; r++) fprintf(f, "%s%.4f", r > 1 ? "," : "", j->delta[k][r]);
            fprintf(f, "],\"energy\":[");
            for (int r = 1; r < N_IRREPS; r++) fprintf(f, "%s%.4f", r > 1 ? "," : "", j->energy[k][r]);
            fprintf(f, "]}");
        }
        fprintf(f, "]}");
    }
    fprintf(f, "\n],\n\"exp3a_quad\":[\n");
    for (int s = 0; s < 5; s++) {
        J3A *j = &j3a[5 + s];
        fprintf(f, "%s{\"seed\":%llu,\"snaps\":[", s ? ",\n" : "", (unsigned long long)j->seed);
        for (int k = 0; k < 8; k++) {
            fprintf(f, "%s{\"ep\":%d,\"te\":%.4f,\"delta\":[", k ? "," : "", j->cks[k], j->te[k]);
            for (int r = 1; r < N_IRREPS; r++) fprintf(f, "%s%.4f", r > 1 ? "," : "", j->delta[k][r]);
            fprintf(f, "],\"energy\":[");
            for (int r = 1; r < N_IRREPS; r++) fprintf(f, "%s%.4f", r > 1 ? "," : "", j->energy[k][r]);
            fprintf(f, "]}");
        }
        fprintf(f, "]}");
    }
    fprintf(f, "\n],\n\"exp3b_surgery\":[\n");
    for (int s = 0; s < 3; s++) {
        J3B *j = &j3b[s];
        fprintf(f, "%s{\"seed\":%llu,\"pruned_irrep\":%d,\"pruned_delta\":%.4f,\"ctrl\":[",
                s ? ",\n" : "", (unsigned long long)j->seed, j->pruned_irrep, j->pruned_delta_ep4000);
        for (int k = 0; k < N_INTV_PTS; k++) fprintf(f, "%s%.4f", k ? "," : "", j->te_ctrl[k]);
        fprintf(f, "],\"oneshot\":[");
        for (int k = 0; k < N_INTV_PTS; k++) fprintf(f, "%s%.4f", k ? "," : "", j->te_oneshot[k]);
        fprintf(f, "],\"clamp\":[");
        for (int k = 0; k < N_INTV_PTS; k++) fprintf(f, "%s%.4f", k ? "," : "", j->te_clamp[k]);
        fprintf(f, "]}");
    }
    fprintf(f, "\n]}\n");
    fclose(f);

    free(j3a); free(j3b);
    printf("Wrote mystery3_results.json in %.2fs total.\n", now_sec() - t_all);
    return 0;
}
