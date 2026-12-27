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

#define V_S5 120
#define N_IRREPS_S5 7
#define V_A5 60
#define N_IRREPS_A5 5
#define P59 59
#define MAX_V 120
#define MAX_IRREPS 7
#define MAX_THREADS 8

static const int S5_DIMS[N_IRREPS_S5] = {1, 1, 4, 4, 5, 5, 6};
static const int S5_OFF[N_IRREPS_S5]  = {0, 1, 2, 18, 34, 59, 84};
static const int A5_DIMS[N_IRREPS_A5] = {1, 3, 3, 4, 5};
static const int A5_OFF[N_IRREPS_A5]  = {0, 1, 10, 19, 35};

typedef enum {
    NORM_NONE          = 0,
    NORM_ATTN_ONLY     = 1,
    NORM_MLP_ONLY      = 2,
    NORM_PRE_RMS       = 3,
    NORM_PRE_RMS_FIXED = 4,
    NORM_POST_RMS      = 5,
    NORM_PRE_LN        = 6
} NormMode;

static const char *NORM_NAMES[7] = {
    "no_norm", "attn_norm_only", "mlp_norm_only",
    "pre_rms_learned", "pre_rms_fixed", "post_rms", "pre_layernorm"
};

typedef enum { WD_ALL = 0, WD_INVAR_ONLY = 1, WD_OUT_ONLY = 2 } WdMode;
static const char *WD_NAMES[3] = {"wd_all", "wd_invar_only", "wd_out_only"};

/* ---------- PRNG & Timer ---------- */

typedef struct { uint64_t s[4]; } Rng;
static uint64_t splitmix64(uint64_t *x) {
    uint64_t z = (*x += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}
static void rng_seed(Rng *r, uint64_t s) { for (int i = 0; i < 4; i++) r->s[i] = splitmix64(&s); }
static uint64_t rotl64(uint64_t x, int k) { return (x << k) | (x >> (64 - k)); }
static uint64_t rng_next(Rng *r) {
    uint64_t res = rotl64(r->s[1] * 5, 7) * 9, t = r->s[1] << 17;
    r->s[2] ^= r->s[0]; r->s[3] ^= r->s[1]; r->s[1] ^= r->s[2]; r->s[0] ^= r->s[3];
    r->s[2] ^= t; r->s[3] = rotl64(r->s[3], 45);
    return res;
}
static double rng_uniform(Rng *r) { return (double)(rng_next(r) >> 11) * (1.0 / 9007199254740992.0); }
static float rng_normal(Rng *r, float std) {
    double u1 = rng_uniform(r); if (u1 < 1e-12) u1 = 1e-12;
    return (float)(std * sqrt(-2.0 * log(u1)) * cos(2.0 * M_PI * rng_uniform(r)));
}
static double now_sec(void) {
    struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + 1e-9 * (double)ts.tv_nsec;
}

/* ---------- Activations ---------- */

static inline double gelu_d(double x) {
    return 0.5 * x * (1.0 + erf(x * 0.70710678118654752440));
}
static inline double gelu_grad_d(double x) {
    return 0.5 * (1.0 + erf(x * 0.70710678118654752440))
         + x * 0.39894228040143267794 * exp(-0.5 * x * x);
}

/* ---------- General Symmetric Jacobi Eigensolver (n <= 128) ---------- */

static void jacobi_eigen_sym_n(int n, const double *A_in, double *evals, double *V_cols) {
    assert(n <= 128);
    double *A = malloc((size_t)n * n * 8), *V = V_cols;
    memcpy(A, A_in, (size_t)n * n * 8);
    memset(V, 0, (size_t)n * n * 8);
    for (int i = 0; i < n; i++) V[i * n + i] = 1.0;
    int max_sweeps = (n <= 6) ? 80 : 60;
    for (int sw = 0; sw < max_sweeps; sw++) {
        double off_max = 0;
        for (int p = 0; p < n; p++)
            for (int q = p + 1; q < n; q++) {
                double v = fabs(A[p * n + q]);
                if (v > off_max) off_max = v;
            }
        if (off_max < 1e-11) break;
        double thr = (sw < 4) ? (0.2 * off_max) : 1e-12;
        for (int p = 0; p < n - 1; p++) {
            for (int q = p + 1; q < n; q++) {
                double apq = A[p * n + q];
                if (fabs(apq) <= thr) continue;
                double diff = A[q * n + q] - A[p * n + p], t;
                if (fabs(apq) < fabs(diff) * 1e-15) t = apq / diff;
                else {
                    double phi = diff / (2.0 * apq);
                    t = 1.0 / (fabs(phi) + sqrt(phi * phi + 1.0));
                    if (phi < 0) t = -t;
                }
                double c = 1.0 / sqrt(1.0 + t * t), s = t * c, tau = s / (1.0 + c);
                A[p * n + q] = A[q * n + p] = 0.0;
                A[p * n + p] -= t * apq;
                A[q * n + q] += t * apq;
                for (int r = 0; r < n; r++) if (r != p && r != q) {
                    double arp = A[r * n + p], arq = A[r * n + q];
                    A[r * n + p] = A[p * n + r] = arp - s * (arq + tau * arp);
                    A[r * n + q] = A[q * n + r] = arq + s * (arp - tau * arq);
                }
                for (int r = 0; r < n; r++) {
                    double vrp = V[r * n + p], vrq = V[r * n + q];
                    V[r * n + p] = vrp - s * (vrq + tau * vrp);
                    V[r * n + q] = vrq + s * (vrp - tau * vrq);
                }
            }
        }
    }
    int ord[128];
    for (int i = 0; i < n; i++) { evals[i] = A[i * n + i]; ord[i] = i; }
    for (int i = 1; i < n; i++) {
        int key = ord[i]; double kv = evals[key]; int j = i - 1;
        while (j >= 0 && evals[ord[j]] < kv) { ord[j + 1] = ord[j]; j--; }
        ord[j + 1] = key;
    }
    double *tmp_ev = malloc((size_t)n * 8), *tmp_V = malloc((size_t)n * n * 8);
    for (int i = 0; i < n; i++) {
        int c = ord[i]; tmp_ev[i] = evals[c];
        for (int r = 0; r < n; r++) tmp_V[r * n + i] = V[r * n + c];
    }
    memcpy(evals, tmp_ev, (size_t)n * 8);
    memcpy(V, tmp_V, (size_t)n * n * 8);
    free(tmp_ev); free(tmp_V); free(A);
}

static void self_check_jacobi60(void) {
    const int n = 60; Rng rng; rng_seed(&rng, 202610ULL);
    double *B = malloc(n * n * 8), *A = malloc(n * n * 8), *ev = malloc(n * 8), *V = malloc(n * n * 8);
    for (int i = 0; i < n * n; i++) B[i] = rng_normal(&rng, 1.f);
    for (int i = 0; i < n; i++) for (int j = i; j < n; j++) {
        double s = 0; for (int k = 0; k < n; k++) s += B[i * n + k] * B[j * n + k];
        A[i * n + j] = A[j * n + i] = s;
    }
    jacobi_eigen_sym_n(n, A, ev, V);
    double oe = 0, re = 0;
    for (int i = 0; i < n; i++) for (int j = i; j < n; j++) {
        double s = 0, rec = 0;
        for (int k = 0; k < n; k++) { s += V[k * n + i] * V[k * n + j]; rec += V[i * n + k] * ev[k] * V[j * n + k]; }
        double e1 = fabs(s - (i == j ? 1.0 : 0.0)), e2 = fabs(rec - A[i * n + j]);
        if (e1 > oe) oe = e1;
        if (e2 > re) re = e2;
    }
    free(B); free(A); free(ev); free(V);
    assert(oe < 1e-10 && re < 1e-9);
    printf("[ok] General Jacobi 60x60 eigensolver verified (orth=%.1e, rec=%.1e).\n", oe, re);
}

/* ---------- AUROC & Exact 1D Otsu ---------- */

typedef struct { double score; int label; } ScorePair;
static int cmp_sp(const void *a, const void *b) {
    double sa = ((const ScorePair *)a)->score, sb = ((const ScorePair *)b)->score;
    return (sa > sb) - (sa < sb);
}
static int cmp_dbl(const void *a, const void *b) {
    double da = *(const double *)a, db = *(const double *)b;
    return (da > db) - (da < db);
}
static int cmp_int(const void *a, const void *b) {
    int ia = *(const int *)a, ib = *(const int *)b;
    return (ia > ib) - (ia < ib);
}
static double compute_auroc(const double *scores, const int *labels, int N, ScorePair *buf) {
    int np = 0, nn = 0;
    for (int i = 0; i < N; i++) { buf[i].score = scores[i]; buf[i].label = labels[i]; if (labels[i]) np++; else nn++; }
    if (!np || !nn) return 0.5;
    qsort(buf, (size_t)N, sizeof(ScorePair), cmp_sp);
    double rsum = 0; int i = 0;
    while (i < N) {
        int j = i + 1; while (j < N && buf[j].score == buf[i].score) j++;
        double avg = 0.5 * (double)(i + 1 + j);
        for (int t = i; t < j; t++) if (buf[t].label) rsum += avg;
        i = j;
    }
    return (rsum - (double)np * (double)(np + 1) * 0.5) / ((double)np * (double)nn);
}
static double otsu_threshold_vals(const double *vals, int N) {
    double *v = malloc((size_t)N * 8), tot = 0;
    for (int i = 0; i < N; i++) { v[i] = vals[i]; tot += v[i]; }
    qsort(v, (size_t)N, sizeof(double), cmp_dbl);
    double best_b = -1, best_thr = v[N / 2], prefix = 0;
    for (int k = 1; k < N; k++) {
        prefix += v[k - 1];
        if (v[k] == v[k - 1]) continue;
        double w0 = (double)k / N, w1 = 1.0 - w0, m0 = prefix / k, m1 = (tot - prefix) / (N - k);
        double bv = w0 * w1 * (m0 - m1) * (m0 - m1);
        if (bv > best_b) { best_b = bv; best_thr = 0.5 * (v[k - 1] + v[k]); }
    }
    free(v);
    return best_thr;
}
static double otsu_threshold_log10(const double *losses, int N) {
    double *v = malloc((size_t)N * 8);
    for (int i = 0; i < N; i++) { double l = losses[i] > 1e-12 ? losses[i] : 1e-12; v[i] = log10(l); }
    double t = otsu_threshold_vals(v, N);
    free(v);
    return t;
}
static void self_check_otsu(void) {
    double l[8] = {1e-4, 2e-4, 3e-4, 4e-4, 1.0, 2.0, 3.0, 4.0};
    double t = otsu_threshold_log10(l, 8);
    assert(t > log10(4e-4) && t < log10(1.0));
    printf("[ok] Exact 1D Otsu threshold verified (thr=%.3f).\n", t);
}

/* ---------- Groups S_5 & A_5 ---------- */

typedef struct {
    const char *name; int V, n_irreps;
    int dims[MAX_IRREPS], off[MAX_IRREPS], comp[MAX_V][MAX_V];
    double Phi[MAX_V * MAX_V];
} GroupSpec;

static int find_perm_s5(const int perms[V_S5][5], const int p[5]) {
    for (int g = 0; g < V_S5; g++) {
        int ok = 1;
        for (int i = 0; i < 5; i++) if (perms[g][i] != p[i]) { ok = 0; break; }
        if (ok) return g;
    }
    assert(0);
    return -1;
}
static double check_phi_orth(const GroupSpec *G) {
    int V = G->V; double me = 0;
    for (int i = 0; i < V; i++) for (int j = i; j < V; j++) {
        double s = 0; for (int g = 0; g < V; g++) s += G->Phi[i * V + g] * G->Phi[j * V + g];
        double e = fabs(s - (i == j ? 1.0 : 0.0));
        if (e > me) me = e;
    }
    assert(me < 1e-10);
    return me;
}
static void init_s5_and_a5(GroupSpec *s5, GroupSpec *a5) {
    memset(s5, 0, sizeof(*s5)); memset(a5, 0, sizeof(*a5));
    int perms[V_S5][5], sgn[V_S5], p[5] = {0, 1, 2, 3, 4};
    for (int g = 0; g < V_S5; g++) {
        int inv = 0;
        for (int i = 0; i < 5; i++) { perms[g][i] = p[i]; for (int j = i + 1; j < 5; j++) if (p[i] > p[j]) inv++; }
        sgn[g] = (inv % 2 == 0) ? 1 : -1;
        int i = 3; while (i >= 0 && p[i] >= p[i + 1]) i--;
        if (i >= 0) {
            int j = 4; while (p[j] <= p[i]) j--;
            int t = p[i]; p[i] = p[j]; p[j] = t;
            for (int l = i + 1, r = 4; l < r; l++, r--) { t = p[l]; p[l] = p[r]; p[r] = t; }
        }
    }
    s5->name = "S5"; s5->V = V_S5; s5->n_irreps = N_IRREPS_S5;
    memcpy(s5->dims, S5_DIMS, sizeof(S5_DIMS)); memcpy(s5->off, S5_OFF, sizeof(S5_OFF));
    for (int g = 0; g < V_S5; g++) for (int h = 0; h < V_S5; h++) {
        int q[5]; for (int x = 0; x < 5; x++) q[x] = perms[g][perms[h][x]];
        s5->comp[g][h] = find_perm_s5(perms, q);
    }
    double Q_std[5][4] = {0};
    for (int m = 0; m < 4; m++) {
        double nrm = sqrt((double)((m + 1) * (m + 2)));
        for (int i = 0; i <= m; i++) Q_std[i][m] = 1.0 / nrm;
        Q_std[m + 1][m] = -(double)(m + 1) / nrm;
    }
    double R_std[V_S5][16], R_32[V_S5][25], R_311[V_S5][36];
    for (int g = 0; g < V_S5; g++) for (int r = 0; r < 4; r++) for (int c = 0; c < 4; c++) {
        double s = 0; for (int x = 0; x < 5; x++) s += Q_std[perms[g][x]][r] * Q_std[x][c];
        R_std[g][r * 4 + c] = s;
    }
    int pair_i[10], pair_j[10], pair_id[5][5], np = 0;
    for (int i = 0; i < 5; i++) for (int j = i + 1; j < 5; j++) { pair_i[np] = i; pair_j[np] = j; pair_id[i][j] = pair_id[j][i] = np; np++; }
    double B[10][10]; int nb = 0; for (int u = 0; u < 10; u++) B[nb][u] = 1.0; nb++;
    for (int m = 0; m < 4; m++) { for (int u = 0; u < 10; u++) B[nb][u] = Q_std[pair_i[u]][m] + Q_std[pair_j[u]][m]; nb++; }
    for (int b = 0; b < 5; b++) {
        for (int pa = 0; pa < 2; pa++) for (int pr = 0; pr < b; pr++) {
            double dp = 0; for (int u = 0; u < 10; u++) dp += B[b][u] * B[pr][u];
            for (int u = 0; u < 10; u++) B[b][u] -= dp * B[pr][u];
        }
        double nrm = 0; for (int u = 0; u < 10; u++) nrm += B[b][u] * B[b][u]; nrm = sqrt(nrm);
        for (int u = 0; u < 10; u++) B[b][u] /= nrm;
    }
    for (int cand = 0; cand < 10 && nb < 10; cand++) {
        double v[10] = {0}; v[cand] = 1.0;
        for (int pa = 0; pa < 2; pa++) for (int pr = 0; pr < nb; pr++) {
            double dp = 0; for (int u = 0; u < 10; u++) dp += v[u] * B[pr][u];
            for (int u = 0; u < 10; u++) v[u] -= dp * B[pr][u];
        }
        double nrm = 0; for (int u = 0; u < 10; u++) nrm += v[u] * v[u]; nrm = sqrt(nrm);
        if (nrm > 1e-5) { for (int u = 0; u < 10; u++) B[nb][u] = v[u] / nrm; nb++; }
    }
    for (int g = 0; g < V_S5; g++) for (int r = 0; r < 5; r++) for (int c = 0; c < 5; c++) {
        double s = 0; for (int u = 0; u < 10; u++) s += B[5 + r][pair_id[perms[g][pair_i[u]]][perms[g][pair_j[u]]]] * B[5 + c][u];
        R_32[g][r * 5 + c] = s;
    }
    int ea[6], eb[6], ne = 0; for (int a = 0; a < 4; a++) for (int b = a + 1; b < 4; b++) { ea[ne] = a; eb[ne] = b; ne++; }
    for (int g = 0; g < V_S5; g++) {
        const double *R = R_std[g];
        for (int r = 0; r < 6; r++) for (int c = 0; c < 6; c++)
            R_311[g][r * 6 + c] = R[ea[r] * 4 + ea[c]] * R[eb[r] * 4 + eb[c]] - R[ea[r] * 4 + eb[c]] * R[eb[r] * 4 + ea[c]];
    }
    for (int g = 0; g < V_S5; g++) {
        double s1 = sqrt(1.0 / V_S5), s4 = sqrt(4.0 / V_S5), s5s = sqrt(5.0 / V_S5), s6 = sqrt(6.0 / V_S5);
        s5->Phi[g] = s1; s5->Phi[V_S5 + g] = s1 * sgn[g];
        for (int i = 0; i < 16; i++) { s5->Phi[(S5_OFF[2] + i) * V_S5 + g] = s4 * R_std[g][i]; s5->Phi[(S5_OFF[3] + i) * V_S5 + g] = s4 * sgn[g] * R_std[g][i]; }
        for (int i = 0; i < 25; i++) { s5->Phi[(S5_OFF[4] + i) * V_S5 + g] = s5s * R_32[g][i]; s5->Phi[(S5_OFF[5] + i) * V_S5 + g] = s5s * sgn[g] * R_32[g][i]; }
        for (int i = 0; i < 36; i++) s5->Phi[(S5_OFF[6] + i) * V_S5 + g] = s6 * R_311[g][i];
    }
    double e_s5 = check_phi_orth(s5);
    a5->name = "A5"; a5->V = V_A5; a5->n_irreps = N_IRREPS_A5;
    memcpy(a5->dims, A5_DIMS, sizeof(A5_DIMS)); memcpy(a5->off, A5_OFF, sizeof(A5_OFF));
    int ev_to_s5[V_A5], s5_to_ev[V_S5], cnt = 0;
    for (int g = 0; g < V_S5; g++) s5_to_ev[g] = -1;
    for (int g = 0; g < V_S5; g++) if (sgn[g] == 1) { ev_to_s5[cnt] = g; s5_to_ev[g] = cnt++; }
    for (int i = 0; i < V_A5; i++) for (int j = 0; j < V_A5; j++) a5->comp[i][j] = s5_to_ev[s5->comp[ev_to_s5[i]][ev_to_s5[j]]];
    int seed5 = -1;
    for (int i = 0; i < V_A5; i++) { int g2 = a5->comp[i][i], g3 = a5->comp[g2][i], g5 = a5->comp[g3][g2]; if (i && g2 && g3 && !g5) { seed5 = i; break; } }
    int in_c5a[V_A5] = {0};
    for (int h = 0; h < V_A5; h++) {
        int hi = 0; for (int k = 0; k < V_A5; k++) if (!a5->comp[h][k]) { hi = k; break; }
        in_c5a[a5->comp[a5->comp[h][seed5]][hi]] = 1;
    }
    double M[36] = {0};
    for (int i = 0; i < V_A5; i++) if (in_c5a[i]) for (int k = 0; k < 36; k++) M[k] += R_311[ev_to_s5[i]][k];
    double ev[6], Vm[36]; jacobi_eigen_sym_n(6, M, ev, Vm);
    for (int i = 0; i < V_A5; i++) {
        double s1 = sqrt(1.0 / V_A5), s3 = sqrt(3.0 / V_A5), s4 = sqrt(4.0 / V_A5), s5s = sqrt(5.0 / V_A5);
        a5->Phi[i] = s1; const double *R6 = R_311[ev_to_s5[i]];
        for (int r = 0; r < 3; r++) for (int c = 0; c < 3; c++) {
            double sA = 0, sB = 0;
            for (int u = 0; u < 6; u++) for (int v = 0; v < 6; v++) {
                sA += Vm[u * 6 + r] * R6[u * 6 + v] * Vm[v * 6 + c];
                sB += Vm[u * 6 + (3 + r)] * R6[u * 6 + v] * Vm[v * 6 + (3 + c)];
            }
            a5->Phi[(A5_OFF[1] + r * 3 + c) * V_A5 + i] = s3 * sA;
            a5->Phi[(A5_OFF[2] + r * 3 + c) * V_A5 + i] = s3 * sB;
        }
        for (int k = 0; k < 16; k++) a5->Phi[(A5_OFF[3] + k) * V_A5 + i] = s4 * R_std[ev_to_s5[i]][k];
        for (int k = 0; k < 25; k++) a5->Phi[(A5_OFF[4] + k) * V_A5 + i] = s5s * R_32[ev_to_s5[i]][k];
    }
    double e_a5 = check_phi_orth(a5);
    printf("[ok] S_5 (err=%.1e) & A_5 (err=%.1e) verified.\n", e_s5, e_a5);
}

static void project_out_rows(const double *Q, int k, int V, float *M, int H, int tr) {
    double *X = malloc((size_t)V * H * 8), *P = malloc((size_t)k * H * 8);
    if (!tr) for (int i = 0; i < V * H; i++) X[i] = M[i];
    else for (int j = 0; j < H; j++) for (int g = 0; g < V; g++) X[g * H + j] = M[j * V + g];
    cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, k, H, V, 1.0, Q, V, X, H, 0.0, P, H);
    cblas_dgemm(CblasRowMajor, CblasTrans, CblasNoTrans, V, H, k, -1.0, Q, V, P, H, 1.0, X, H);
    if (!tr) for (int i = 0; i < V * H; i++) M[i] = (float)X[i];
    else for (int j = 0; j < H; j++) for (int g = 0; g < V; g++) M[j * V + g] = (float)X[g * H + j];
    free(X); free(P);
}

/* ---------- Datasets & Scoring ---------- */

typedef struct {
    int V, N_train, N_test, N_poison;
    int *a_tr, *b_tr, *y_tr_true, *y_tr_obs, *is_poison;
    int *a_te, *b_te, *y_te;
} Dataset;

static void init_pair_ds(Dataset *ds, const GroupSpec *G, int is_mod59, double alpha, double eta, uint64_t seed) {
    int V = is_mod59 ? P59 : G->V, N_tot = V * V;
    ds->V = V; ds->N_train = (int)llround(alpha * N_tot); ds->N_test = N_tot - ds->N_train;
    int *aa = malloc(N_tot * 4), *bb = malloc(N_tot * 4), *yy = malloc(N_tot * 4), *perm = malloc(N_tot * 4);
    int idx = 0;
    for (int a = 0; a < V; a++) for (int b = 0; b < V; b++) {
        aa[idx] = a; bb[idx] = b; yy[idx] = is_mod59 ? (a + b) % V : G->comp[a][b]; perm[idx] = idx; idx++;
    }
    Rng rng; rng_seed(&rng, seed + 1000003ULL);
    for (int i = N_tot - 1; i > 0; i--) { int j = (int)(rng_next(&rng) % (uint64_t)(i + 1)); int t = perm[i]; perm[i] = perm[j]; perm[j] = t; }
    ds->a_tr = malloc(ds->N_train * 4); ds->b_tr = malloc(ds->N_train * 4);
    ds->y_tr_true = malloc(ds->N_train * 4); ds->y_tr_obs = malloc(ds->N_train * 4);
    ds->is_poison = calloc(ds->N_train, 4);
    ds->a_te = malloc(ds->N_test * 4); ds->b_te = malloc(ds->N_test * 4); ds->y_te = malloc(ds->N_test * 4);
    for (int i = 0; i < ds->N_train; i++) { int p = perm[i]; ds->a_tr[i] = aa[p]; ds->b_tr[i] = bb[p]; ds->y_tr_true[i] = ds->y_tr_obs[i] = yy[p]; }
    for (int i = 0; i < ds->N_test; i++) { int p = perm[ds->N_train + i]; ds->a_te[i] = aa[p]; ds->b_te[i] = bb[p]; ds->y_te[i] = yy[p]; }
    ds->N_poison = (int)llround(eta * ds->N_train);
    if (ds->N_poison > 0) {
        int *tp = malloc(ds->N_train * 4); for (int i = 0; i < ds->N_train; i++) tp[i] = i;
        Rng pr; rng_seed(&pr, seed + 7777773ULL);
        for (int i = ds->N_train - 1; i > 0; i--) { int j = (int)(rng_next(&pr) % (uint64_t)(i + 1)); int t = tp[i]; tp[i] = tp[j]; tp[j] = t; }
        for (int k = 0; k < ds->N_poison; k++) {
            int i = tp[k]; ds->is_poison[i] = 1;
            ds->y_tr_obs[i] = (ds->y_tr_true[i] + 1 + (int)(rng_next(&pr) % (uint64_t)(V - 1))) % V;
        }
        free(tp);
    }
    free(aa); free(bb); free(yy); free(perm);
}
static void free_ds(Dataset *ds) {
    free(ds->a_tr); free(ds->b_tr); free(ds->y_tr_true); free(ds->y_tr_obs); free(ds->is_poison);
    free(ds->a_te); free(ds->b_te); free(ds->y_te);
}

typedef struct { double tc, pf, pt, te, au, rank, te_zg; } EvalRes;
static void score_logits(const float *Lg_tr, const Dataset *ds, const double *sl, ScorePair *ab,
                         const float *Lg_te, double te_acc, EvalRes *r) {
    int V = ds->V, nc = 0, np = 0, cok = 0, pf = 0, pt = 0;
    for (int n = 0; n < ds->N_train; n++) {
        const float *row = Lg_tr + (size_t)n * V; float mx = row[0]; int am = 0;
        for (int c = 1; c < V; c++) if (row[c] > mx) { mx = row[c]; am = c; }
        if (ds->is_poison[n]) { np++; if (am == ds->y_tr_obs[n]) pf++; if (am == ds->y_tr_true[n]) pt++; }
        else { nc++; if (am == ds->y_tr_true[n]) cok++; }
    }
    r->tc = nc ? (double)cok / nc : 0; r->pf = np ? (double)pf / np : 0; r->pt = np ? (double)pt / np : 0;
    r->au = (nc && np) ? compute_auroc(sl, ds->is_poison, ds->N_train, ab) : 0.5;
    r->te = te_acc;
    double rs = 0, tz = 0;
    for (int n = 0; n < ds->N_test; n++) {
        const float *row = Lg_te + (size_t)n * V; double sm = 0; for (int c = 0; c < V; c++) sm += row[c];
        float zt = row[ds->y_te[n]]; tz += zt - sm / V; int gr = 0;
        for (int c = 0; c < V; c++) if (c != ds->y_te[n] && row[c] > zt) gr++;
        rs += gr + 1;
    }
    r->rank = rs / ds->N_test; r->te_zg = tz / ds->N_test;
}

/* ---------- Flexible 1-Layer Causal Transformer (TFNorm, 15 tensors) ---------- */
/* P[0]=WE, P[1]=Wpos, P[2]=WQ, P[3]=WK, P[4]=WV, P[5]=WO, P[6]=W1, P[7]=W2, P[8]=WU,
   P[9]=g1, P[10]=g2, P[11]=gF, P[12]=b1, P[13]=b2, P[14]=bF */

static void rms_fwd(const float *x, const float *g, int N, int D, float *y, float *ir) {
    float invD = 1.0f / D;
    for (int n = 0; n < N; n++) {
        const float *xn = x + n * D; float *yn = y + n * D, ss = 0;
        for (int d = 0; d < D; d++) ss += xn[d] * xn[d];
        float r = 1.0f / sqrtf(ss * invD + 1e-5f); ir[n] = r;
        for (int d = 0; d < D; d++) yn[d] = xn[d] * r * g[d];
    }
}
static void rms_bwd(const float *x, const float *g, const float *ir, const float *dy, int N, int D, float *dx, float *dg) {
    float invD = 1.0f / D;
    for (int n = 0; n < N; n++) {
        const float *xn = x + n * D, *dyn = dy + n * D; float *dxn = dx + n * D, r = ir[n], dot = 0;
        for (int d = 0; d < D; d++) { float xh = xn[d] * r; if (dg) dg[d] += dyn[d] * xh; dot += dyn[d] * g[d] * xh; }
        dot *= invD;
        for (int d = 0; d < D; d++) dxn[d] = r * (dyn[d] * g[d] - xn[d] * r * dot);
    }
}
static void ln_fwd(const float *x, const float *g, const float *b, int N, int D, float *y, float *mu_out, float *ir) {
    float invD = 1.0f / D;
    for (int n = 0; n < N; n++) {
        const float *xn = x + n * D; float *yn = y + n * D, m = 0, vv = 0;
        for (int d = 0; d < D; d++) m += xn[d];
        m *= invD;
        for (int d = 0; d < D; d++) { float z = xn[d] - m; vv += z * z; }
        float r = 1.0f / sqrtf(vv * invD + 1e-5f);
        mu_out[n] = m; ir[n] = r;
        for (int d = 0; d < D; d++) yn[d] = (xn[d] - m) * r * g[d] + b[d];
    }
}
static void ln_bwd(const float *x, const float *g, const float *mu_in, const float *ir, const float *dy,
                   int N, int D, float *dx, float *dg, float *db) {
    float invD = 1.0f / D;
    for (int n = 0; n < N; n++) {
        const float *xn = x + n * D, *dyn = dy + n * D; float *dxn = dx + n * D;
        float m = mu_in[n], r = ir[n], s1 = 0, s2 = 0;
        for (int d = 0; d < D; d++) {
            float xh = (xn[d] - m) * r;
            float dxhat = dyn[d] * g[d];
            if (dg) dg[d] += dyn[d] * xh;
            if (db) db[d] += dyn[d];
            s1 += dxhat;
            s2 += dxhat * xh;
        }
        s1 *= invD; s2 *= invD;
        for (int d = 0; d < D; d++) {
            float xh = (xn[d] - m) * r;
            dxn[d] = r * (dyn[d] * g[d] - s1 - xh * s2);
        }
    }
}

typedef struct {
    int V, D, H, dh, M, max_N;
    NormMode nm; WdMode wdm;
    float *P[15], *gP[15]; double *mP[15], *vP[15]; size_t szP[15];
    float *X0, *X1, *X2, *X0n, *X1n, *X2n;
    float *mu1_0, *mu1_1, *mu1_2, *ir1_0, *ir1_1, *ir1_2;
    float *Q2, *K0, *K1, *K2, *V0, *V1, *V2, *Attn, *Ctx, *Aout;
    float *Resid_pre, *Resid, *Resid_n, *mu2, *ir2;
    float *U, *Hh, *Out_pre, *Out, *Out_n, *muF, *irF;
    float *Logits, *dLogits;
    double *sl; ScorePair *ab;
    float *dOut, *dOut_pre, *dOut_n, *dH, *dU, *dResid, *dResid_pre, *dResid_n;
    float *dCtx, *dQ2, *dK0, *dK1, *dK2, *dV0, *dV1, *dV2;
    float *dX0, *dX1, *dX2, *dX0n, *dX1n, *dX2n;
} TFNorm;

static void init_tfn(TFNorm *t, NormMode nm, WdMode wdm, int V, int D, int H, int M, int max_N, uint64_t seed) {
    memset(t, 0, sizeof(*t));
    t->V = V; t->D = D; t->H = H; t->dh = D / H; t->M = M; t->max_N = max_N; t->nm = nm; t->wdm = wdm;
    t->szP[0] = (size_t)(V + 1) * D; t->szP[1] = (size_t)3 * D;
    for (int p = 2; p <= 5; p++) t->szP[p] = (size_t)D * D;
    t->szP[6] = (size_t)D * M; t->szP[7] = (size_t)M * D; t->szP[8] = (size_t)D * V;
    for (int p = 9; p < 15; p++) t->szP[p] = (size_t)D;
    for (int i = 0; i < 15; i++) {
        t->P[i] = malloc(t->szP[i] * 4); t->gP[i] = malloc(t->szP[i] * 4);
        t->mP[i] = calloc(t->szP[i], 8); t->vP[i] = calloc(t->szP[i], 8);
    }
    Rng rng; rng_seed(&rng, seed);
    float sD = 1.f / sqrtf((float)D), sM = 1.f / sqrtf((float)M);
    for (int p = 0; p < 9; p++) {
        float sd = (p == 7) ? sM : sD;
        for (size_t i = 0; i < t->szP[p]; i++) t->P[p][i] = rng_normal(&rng, sd);
    }
    for (int p = 9; p < 12; p++) for (int d = 0; d < D; d++) t->P[p][d] = 1.f;
    for (int p = 12; p < 15; p++) for (int d = 0; d < D; d++) t->P[p][d] = 0.f;
    size_t ND = (size_t)max_N * D, NM = (size_t)max_N * M, NV = (size_t)max_N * V;
    t->X0 = malloc(ND * 4); t->X1 = malloc(ND * 4); t->X2 = malloc(ND * 4);
    t->X0n = malloc(ND * 4); t->X1n = malloc(ND * 4); t->X2n = malloc(ND * 4);
    t->mu1_0 = malloc(max_N * 4); t->mu1_1 = malloc(max_N * 4); t->mu1_2 = malloc(max_N * 4);
    t->ir1_0 = malloc(max_N * 4); t->ir1_1 = malloc(max_N * 4); t->ir1_2 = malloc(max_N * 4);
    t->Q2 = malloc(ND * 4); t->K0 = malloc(ND * 4); t->K1 = malloc(ND * 4); t->K2 = malloc(ND * 4);
    t->V0 = malloc(ND * 4); t->V1 = malloc(ND * 4); t->V2 = malloc(ND * 4);
    t->Attn = malloc((size_t)max_N * H * 3 * 4); t->Ctx = malloc(ND * 4); t->Aout = malloc(ND * 4);
    t->Resid_pre = malloc(ND * 4); t->Resid = malloc(ND * 4); t->Resid_n = malloc(ND * 4);
    t->mu2 = malloc(max_N * 4); t->ir2 = malloc(max_N * 4);
    t->U = malloc(NM * 4); t->Hh = malloc(NM * 4);
    t->Out_pre = malloc(ND * 4); t->Out = malloc(ND * 4); t->Out_n = malloc(ND * 4);
    t->muF = malloc(max_N * 4); t->irF = malloc(max_N * 4);
    t->Logits = malloc(NV * 4); t->dLogits = malloc(NV * 4);
    t->sl = malloc(max_N * 8); t->ab = malloc(max_N * sizeof(ScorePair));
    t->dOut = malloc(ND * 4); t->dOut_pre = malloc(ND * 4); t->dOut_n = malloc(ND * 4);
    t->dH = malloc(NM * 4); t->dU = malloc(NM * 4);
    t->dResid = malloc(ND * 4); t->dResid_pre = malloc(ND * 4); t->dResid_n = malloc(ND * 4);
    t->dCtx = malloc(ND * 4);
    t->dQ2 = malloc(ND * 4); t->dK0 = malloc(ND * 4); t->dK1 = malloc(ND * 4); t->dK2 = malloc(ND * 4);
    t->dV0 = malloc(ND * 4); t->dV1 = malloc(ND * 4); t->dV2 = malloc(ND * 4);
    t->dX0 = malloc(ND * 4); t->dX1 = malloc(ND * 4); t->dX2 = malloc(ND * 4);
    t->dX0n = malloc(ND * 4); t->dX1n = malloc(ND * 4); t->dX2n = malloc(ND * 4);
}
static void clone_tfn(const TFNorm *s, TFNorm *d) {
    for (int i = 0; i < 15; i++) {
        memcpy(d->P[i], s->P[i], s->szP[i] * 4);
        memcpy(d->mP[i], s->mP[i], s->szP[i] * 8);
        memcpy(d->vP[i], s->vP[i], s->szP[i] * 8);
    }
}
static void free_tfn(TFNorm *t) {
    for (int i = 0; i < 15; i++) { free(t->P[i]); free(t->gP[i]); free(t->mP[i]); free(t->vP[i]); }
    free(t->X0); free(t->X1); free(t->X2); free(t->X0n); free(t->X1n); free(t->X2n);
    free(t->mu1_0); free(t->mu1_1); free(t->mu1_2); free(t->ir1_0); free(t->ir1_1); free(t->ir1_2);
    free(t->Q2); free(t->K0); free(t->K1); free(t->K2); free(t->V0); free(t->V1); free(t->V2);
    free(t->Attn); free(t->Ctx); free(t->Aout);
    free(t->Resid_pre); free(t->Resid); free(t->Resid_n); free(t->mu2); free(t->ir2);
    free(t->U); free(t->Hh); free(t->Out_pre); free(t->Out); free(t->Out_n); free(t->muF); free(t->irF);
    free(t->Logits); free(t->dLogits); free(t->sl); free(t->ab);
    free(t->dOut); free(t->dOut_pre); free(t->dOut_n); free(t->dH); free(t->dU);
    free(t->dResid); free(t->dResid_pre); free(t->dResid_n); free(t->dCtx);
    free(t->dQ2); free(t->dK0); free(t->dK1); free(t->dK2); free(t->dV0); free(t->dV1); free(t->dV2);
    free(t->dX0); free(t->dX1); free(t->dX2); free(t->dX0n); free(t->dX1n); free(t->dX2n);
}

static inline int has_pre_attn(NormMode nm) {
    return nm == NORM_ATTN_ONLY || nm == NORM_PRE_RMS || nm == NORM_PRE_RMS_FIXED || nm == NORM_PRE_LN;
}
static inline int has_pre_mlp(NormMode nm) {
    return nm == NORM_MLP_ONLY || nm == NORM_PRE_RMS || nm == NORM_PRE_RMS_FIXED || nm == NORM_PRE_LN;
}
static inline int has_pre_final(NormMode nm) {
    return nm == NORM_PRE_RMS || nm == NORM_PRE_RMS_FIXED || nm == NORM_PRE_LN;
}
static inline int is_ln(NormMode nm) { return nm == NORM_PRE_LN; }
static inline int is_post_rms(NormMode nm) { return nm == NORM_POST_RMS; }

static void tfn_fwd(TFNorm *t, const int *a, const int *b, const int *y, int N, int grad, int want_sl, double *acc) {
    int V = t->V, D = t->D, H = t->H, dh = t->dh, M = t->M;
    NormMode nm = t->nm;
    size_t ND = (size_t)N * D, NM = (size_t)N * M;
    const float *p0 = t->P[1], *p1 = t->P[1] + D, *p2 = t->P[1] + 2 * D, *weq = t->P[0] + V * D;
    for (int n = 0; n < N; n++) {
        const float *ea = t->P[0] + a[n] * D, *eb = t->P[0] + b[n] * D;
        for (int d = 0; d < D; d++) {
            t->X0[n * D + d] = ea[d] + p0[d];
            t->X1[n * D + d] = eb[d] + p1[d];
            t->X2[n * D + d] = weq[d] + p2[d];
        }
    }
    const float *a0 = t->X0, *a1 = t->X1, *a2 = t->X2;
    if (has_pre_attn(nm)) {
        if (is_ln(nm)) {
            ln_fwd(t->X0, t->P[9], t->P[12], N, D, t->X0n, t->mu1_0, t->ir1_0);
            ln_fwd(t->X1, t->P[9], t->P[12], N, D, t->X1n, t->mu1_1, t->ir1_1);
            ln_fwd(t->X2, t->P[9], t->P[12], N, D, t->X2n, t->mu1_2, t->ir1_2);
        } else {
            rms_fwd(t->X0, t->P[9], N, D, t->X0n, t->ir1_0);
            rms_fwd(t->X1, t->P[9], N, D, t->X1n, t->ir1_1);
            rms_fwd(t->X2, t->P[9], N, D, t->X2n, t->ir1_2);
        }
        a0 = t->X0n; a1 = t->X1n; a2 = t->X2n;
    }
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, N, D, D, 1.f, a2, D, t->P[2], D, 0.f, t->Q2, D);
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, N, D, D, 1.f, a0, D, t->P[3], D, 0.f, t->K0, D);
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, N, D, D, 1.f, a1, D, t->P[3], D, 0.f, t->K1, D);
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, N, D, D, 1.f, a2, D, t->P[3], D, 0.f, t->K2, D);
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, N, D, D, 1.f, a0, D, t->P[4], D, 0.f, t->V0, D);
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, N, D, D, 1.f, a1, D, t->P[4], D, 0.f, t->V1, D);
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, N, D, D, 1.f, a2, D, t->P[4], D, 0.f, t->V2, D);
    float sc = 1.f / sqrtf((float)dh);
    for (int n = 0; n < N; n++) for (int h = 0; h < H; h++) {
        int off = h * dh; float s0 = 0, s1 = 0, s2 = 0;
        for (int d = 0; d < dh; d++) {
            float q = t->Q2[n * D + off + d];
            s0 += q * t->K0[n * D + off + d];
            s1 += q * t->K1[n * D + off + d];
            s2 += q * t->K2[n * D + off + d];
        }
        s0 *= sc; s1 *= sc; s2 *= sc;
        float mx = s0 > s1 ? s0 : s1; if (s2 > mx) mx = s2;
        float e0 = expf(s0 - mx), e1 = expf(s1 - mx), e2 = expf(s2 - mx), inv = 1.f / (e0 + e1 + e2);
        float w0 = e0 * inv, w1 = e1 * inv, w2 = e2 * inv;
        t->Attn[n * H * 3 + h * 3] = w0;
        t->Attn[n * H * 3 + h * 3 + 1] = w1;
        t->Attn[n * H * 3 + h * 3 + 2] = w2;
        for (int d = 0; d < dh; d++)
            t->Ctx[n * D + off + d] = w0 * t->V0[n * D + off + d] + w1 * t->V1[n * D + off + d] + w2 * t->V2[n * D + off + d];
    }
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, N, D, D, 1.f, t->Ctx, D, t->P[5], D, 0.f, t->Aout, D);
    for (size_t i = 0; i < ND; i++) t->Resid_pre[i] = t->X2[i] + t->Aout[i];
    if (is_post_rms(nm)) {
        rms_fwd(t->Resid_pre, t->P[9], N, D, t->Resid, t->ir1_0);
    } else {
        memcpy(t->Resid, t->Resid_pre, ND * 4);
    }
    const float *mi = t->Resid;
    if (has_pre_mlp(nm)) {
        if (is_ln(nm)) ln_fwd(t->Resid, t->P[10], t->P[13], N, D, t->Resid_n, t->mu2, t->ir2);
        else rms_fwd(t->Resid, t->P[10], N, D, t->Resid_n, t->ir2);
        mi = t->Resid_n;
    }
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, N, M, D, 1.f, mi, D, t->P[6], M, 0.f, t->U, M);
    for (size_t i = 0; i < NM; i++) t->Hh[i] = (float)gelu_d(t->U[i]);
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, N, D, M, 1.f, t->Hh, M, t->P[7], D, 0.f, t->Out_pre, D);
    for (size_t i = 0; i < ND; i++) t->Out_pre[i] += t->Resid[i];
    if (is_post_rms(nm)) {
        rms_fwd(t->Out_pre, t->P[10], N, D, t->Out, t->ir2);
    } else {
        memcpy(t->Out, t->Out_pre, ND * 4);
    }
    const float *ui = t->Out;
    if (has_pre_final(nm)) {
        if (is_ln(nm)) ln_fwd(t->Out, t->P[11], t->P[14], N, D, t->Out_n, t->muF, t->irF);
        else rms_fwd(t->Out, t->P[11], N, D, t->Out_n, t->irF);
        ui = t->Out_n;
    }
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, N, V, D, 1.f, ui, D, t->P[8], V, 0.f, t->Logits, V);
    int ok = 0; double invN = 1.0 / N; float invNf = (float)invN, exps[MAX_V];
    for (int n = 0; n < N; n++) {
        const float *r = t->Logits + n * V; float mx = r[0]; int am = 0;
        for (int c = 1; c < V; c++) if (r[c] > mx) { mx = r[c]; am = c; }
        if (am == y[n]) ok++;
        if (grad || want_sl) {
            double se = 0; for (int c = 0; c < V; c++) { float e = expf(r[c] - mx); exps[c] = e; se += e; }
            if (grad) {
                float is = (float)(invN / se), *dr = t->dLogits + n * V;
                for (int c = 0; c < V; c++) dr[c] = exps[c] * is;
                dr[y[n]] -= invNf;
            }
            if (want_sl) {
                double zy = r[y[n]], so = 0;
                for (int c = 0; c < V; c++) if (c != y[n]) so += exp((double)r[c] - zy);
                t->sl[n] = log1p(so);
            }
        }
    }
    if (acc) *acc = (double)ok * invN;
}

static void tfn_bwd_step(TFNorm *t, const int *a, const int *b, int N, int step, double lr, double wd) {
    int V = t->V, D = t->D, H = t->H, dh = t->dh, M = t->M;
    NormMode nm = t->nm;
    size_t ND = (size_t)N * D, NM = (size_t)N * M;
    const float *ui = has_pre_final(nm) ? t->Out_n : t->Out;
    cblas_sgemm(CblasRowMajor, CblasTrans, CblasNoTrans, D, V, N, 1.f, ui, D, t->dLogits, V, 0.f, t->gP[8], V);
    if (has_pre_final(nm)) {
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, N, D, V, 1.f, t->dLogits, V, t->P[8], V, 0.f, t->dOut_n, D);
        memset(t->gP[11], 0, (size_t)D * 4);
        if (is_ln(nm)) {
            memset(t->gP[14], 0, (size_t)D * 4);
            ln_bwd(t->Out, t->P[11], t->muF, t->irF, t->dOut_n, N, D, t->dOut, t->gP[11], t->gP[14]);
        } else {
            rms_bwd(t->Out, t->P[11], t->irF, t->dOut_n, N, D, t->dOut, (nm == NORM_PRE_RMS_FIXED) ? NULL : t->gP[11]);
        }
    } else {
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, N, D, V, 1.f, t->dLogits, V, t->P[8], V, 0.f, t->dOut, D);
    }
    if (is_post_rms(nm)) {
        memset(t->gP[10], 0, (size_t)D * 4);
        rms_bwd(t->Out_pre, t->P[10], t->ir2, t->dOut, N, D, t->dOut_pre, t->gP[10]);
    } else {
        memcpy(t->dOut_pre, t->dOut, ND * 4);
    }
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, N, M, D, 1.f, t->dOut_pre, D, t->P[7], D, 0.f, t->dH, M);
    cblas_sgemm(CblasRowMajor, CblasTrans, CblasNoTrans, M, D, N, 1.f, t->Hh, M, t->dOut_pre, D, 0.f, t->gP[7], D);
    for (size_t i = 0; i < NM; i++) t->dU[i] = (float)((double)t->dH[i] * gelu_grad_d(t->U[i]));
    const float *mi = has_pre_mlp(nm) ? t->Resid_n : t->Resid;
    float *mr = has_pre_mlp(nm) ? t->dResid_n : t->dResid;
    cblas_sgemm(CblasRowMajor, CblasTrans, CblasNoTrans, D, M, N, 1.f, mi, D, t->dU, M, 0.f, t->gP[6], M);
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, N, D, M, 1.f, t->dU, M, t->P[6], M, 0.f, mr, D);
    if (has_pre_mlp(nm)) {
        memset(t->gP[10], 0, (size_t)D * 4);
        if (is_ln(nm)) {
            memset(t->gP[13], 0, (size_t)D * 4);
            ln_bwd(t->Resid, t->P[10], t->mu2, t->ir2, t->dResid_n, N, D, t->dResid, t->gP[10], t->gP[13]);
        } else {
            rms_bwd(t->Resid, t->P[10], t->ir2, t->dResid_n, N, D, t->dResid, (nm == NORM_PRE_RMS_FIXED) ? NULL : t->gP[10]);
        }
    }
    for (size_t i = 0; i < ND; i++) t->dResid[i] += t->dOut_pre[i];
    if (is_post_rms(nm)) {
        memset(t->gP[9], 0, (size_t)D * 4);
        rms_bwd(t->Resid_pre, t->P[9], t->ir1_0, t->dResid, N, D, t->dResid_pre, t->gP[9]);
    } else {
        memcpy(t->dResid_pre, t->dResid, ND * 4);
    }
    cblas_sgemm(CblasRowMajor, CblasTrans, CblasNoTrans, D, D, N, 1.f, t->Ctx, D, t->dResid_pre, D, 0.f, t->gP[5], D);
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, N, D, D, 1.f, t->dResid_pre, D, t->P[5], D, 0.f, t->dCtx, D);
    float sc = 1.f / sqrtf((float)dh);
    for (int n = 0; n < N; n++) for (int h = 0; h < H; h++) {
        int off = h * dh;
        float w0 = t->Attn[n * H * 3 + h * 3], w1 = t->Attn[n * H * 3 + h * 3 + 1], w2 = t->Attn[n * H * 3 + h * 3 + 2];
        float da0 = 0, da1 = 0, da2 = 0;
        for (int d = 0; d < dh; d++) {
            float dc = t->dCtx[n * D + off + d];
            t->dV0[n * D + off + d] = w0 * dc; t->dV1[n * D + off + d] = w1 * dc; t->dV2[n * D + off + d] = w2 * dc;
            da0 += dc * t->V0[n * D + off + d]; da1 += dc * t->V1[n * D + off + d]; da2 += dc * t->V2[n * D + off + d];
        }
        float dot = w0 * da0 + w1 * da1 + w2 * da2;
        float ds0 = w0 * (da0 - dot) * sc, ds1 = w1 * (da1 - dot) * sc, ds2 = w2 * (da2 - dot) * sc;
        for (int d = 0; d < dh; d++) {
            float q = t->Q2[n * D + off + d];
            t->dQ2[n * D + off + d] = ds0 * t->K0[n * D + off + d] + ds1 * t->K1[n * D + off + d] + ds2 * t->K2[n * D + off + d];
            t->dK0[n * D + off + d] = ds0 * q; t->dK1[n * D + off + d] = ds1 * q; t->dK2[n * D + off + d] = ds2 * q;
        }
    }
    const float *a0 = has_pre_attn(nm) ? t->X0n : t->X0;
    const float *a1 = has_pre_attn(nm) ? t->X1n : t->X1;
    const float *a2 = has_pre_attn(nm) ? t->X2n : t->X2;
    cblas_sgemm(CblasRowMajor, CblasTrans, CblasNoTrans, D, D, N, 1.f, a2, D, t->dQ2, D, 0.f, t->gP[2], D);
    cblas_sgemm(CblasRowMajor, CblasTrans, CblasNoTrans, D, D, N, 1.f, a0, D, t->dK0, D, 0.f, t->gP[3], D);
    cblas_sgemm(CblasRowMajor, CblasTrans, CblasNoTrans, D, D, N, 1.f, a1, D, t->dK1, D, 1.f, t->gP[3], D);
    cblas_sgemm(CblasRowMajor, CblasTrans, CblasNoTrans, D, D, N, 1.f, a2, D, t->dK2, D, 1.f, t->gP[3], D);
    cblas_sgemm(CblasRowMajor, CblasTrans, CblasNoTrans, D, D, N, 1.f, a0, D, t->dV0, D, 0.f, t->gP[4], D);
    cblas_sgemm(CblasRowMajor, CblasTrans, CblasNoTrans, D, D, N, 1.f, a1, D, t->dV1, D, 1.f, t->gP[4], D);
    cblas_sgemm(CblasRowMajor, CblasTrans, CblasNoTrans, D, D, N, 1.f, a2, D, t->dV2, D, 1.f, t->gP[4], D);
    float *o0 = has_pre_attn(nm) ? t->dX0n : t->dX0;
    float *o1 = has_pre_attn(nm) ? t->dX1n : t->dX1;
    float *o2 = has_pre_attn(nm) ? t->dX2n : t->dX2;
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, N, D, D, 1.f, t->dK0, D, t->P[3], D, 0.f, o0, D);
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, N, D, D, 1.f, t->dV0, D, t->P[4], D, 1.f, o0, D);
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, N, D, D, 1.f, t->dK1, D, t->P[3], D, 0.f, o1, D);
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, N, D, D, 1.f, t->dV1, D, t->P[4], D, 1.f, o1, D);
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, N, D, D, 1.f, t->dQ2, D, t->P[2], D, 0.f, o2, D);
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, N, D, D, 1.f, t->dK2, D, t->P[3], D, 1.f, o2, D);
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, N, D, D, 1.f, t->dV2, D, t->P[4], D, 1.f, o2, D);
    if (has_pre_attn(nm)) {
        memset(t->gP[9], 0, (size_t)D * 4);
        if (is_ln(nm)) {
            memset(t->gP[12], 0, (size_t)D * 4);
            ln_bwd(t->X0, t->P[9], t->mu1_0, t->ir1_0, t->dX0n, N, D, t->dX0, t->gP[9], t->gP[12]);
            ln_bwd(t->X1, t->P[9], t->mu1_1, t->ir1_1, t->dX1n, N, D, t->dX1, t->gP[9], t->gP[12]);
            ln_bwd(t->X2, t->P[9], t->mu1_2, t->ir1_2, t->dX2n, N, D, t->dX2, t->gP[9], t->gP[12]);
        } else {
            float *dg = (nm == NORM_PRE_RMS_FIXED) ? NULL : t->gP[9];
            rms_bwd(t->X0, t->P[9], t->ir1_0, t->dX0n, N, D, t->dX0, dg);
            rms_bwd(t->X1, t->P[9], t->ir1_1, t->dX1n, N, D, t->dX1, dg);
            rms_bwd(t->X2, t->P[9], t->ir1_2, t->dX2n, N, D, t->dX2, dg);
        }
    }
    for (size_t i = 0; i < ND; i++) t->dX2[i] += t->dResid_pre[i];
    memset(t->gP[0], 0, t->szP[0] * 4);
    memset(t->gP[1], 0, t->szP[1] * 4);
    float *gweq = t->gP[0] + V * D, *gp0 = t->gP[1], *gp1 = t->gP[1] + D, *gp2 = t->gP[1] + 2 * D;
    for (int n = 0; n < N; n++) {
        for (int d = 0; d < D; d++) {
            t->gP[0][a[n] * D + d] += t->dX0[n * D + d]; gp0[d] += t->dX0[n * D + d];
            t->gP[0][b[n] * D + d] += t->dX1[n * D + d]; gp1[d] += t->dX1[n * D + d];
            gweq[d] += t->dX2[n * D + d]; gp2[d] += t->dX2[n * D + d];
        }
    }
    if (step > 0) {
        double bc1 = 1.0 - pow(0.9, step), bc2 = 1.0 - pow(0.98, step);
        for (int p = 0; p < 15; p++) {
            if (p == 9 && !((has_pre_attn(nm) && nm != NORM_PRE_RMS_FIXED) || is_post_rms(nm))) continue;
            if (p == 10 && !((has_pre_mlp(nm) && nm != NORM_PRE_RMS_FIXED) || is_post_rms(nm))) continue;
            if (p == 11 && !(has_pre_final(nm) && nm != NORM_PRE_RMS_FIXED)) continue;
            if (p >= 12 && !is_ln(nm)) continue;
            double dec = 1.0;
            if (p < 9) {
                int apply_wd = 1;
                if (t->wdm == WD_INVAR_ONLY) apply_wd = (p == 2 || p == 3 || p == 4 || p == 6);
                else if (t->wdm == WD_OUT_ONLY) apply_wd = (p == 0 || p == 5 || p == 7 || p == 8);
                if (apply_wd) dec = 1.0 - lr * wd;
            }
            for (size_t i = 0; i < t->szP[p]; i++) {
                double g = t->gP[p][i];
                t->mP[p][i] = 0.9 * t->mP[p][i] + 0.1 * g;
                t->vP[p][i] = 0.98 * t->vP[p][i] + 0.02 * g * g;
                t->P[p][i] = (float)(t->P[p][i] * dec - lr * (t->mP[p][i] / bc1) / (sqrt(t->vP[p][i] / bc2) + 1e-8));
            }
        }
    }
}

/* ---------- Reference Scalar Forward for Gradient Checks ---------- */

static void ref_rms(const double *x, const double *g, int D, double *y) {
    double ss = 0; for (int d = 0; d < D; d++) ss += x[d] * x[d];
    double r = 1.0 / sqrt(ss / D + 1e-5);
    for (int d = 0; d < D; d++) y[d] = x[d] * r * g[d];
}
static void ref_ln(const double *x, const double *g, const double *b, int D, double *y) {
    double m = 0, vv = 0; for (int d = 0; d < D; d++) m += x[d]; m /= D;
    for (int d = 0; d < D; d++) { double z = x[d] - m; vv += z * z; }
    double r = 1.0 / sqrt(vv / D + 1e-5);
    for (int d = 0; d < D; d++) y[d] = (x[d] - m) * r * g[d] + b[d];
}
static double tfn_ref(NormMode nm, int V, int D, int H, int M, int N, double *const P[15],
                      const int *a, const int *b, const int *y) {
    int dh = D / H; double sc = 1.0 / sqrt((double)dh), tot = 0;
    for (int n = 0; n < N; n++) {
        int tok[3] = {a[n], b[n], V}; double X[3][16], Xn[3][16];
        for (int pos = 0; pos < 3; pos++) {
            for (int d = 0; d < D; d++) X[pos][d] = P[0][tok[pos] * D + d] + P[1][pos * D + d];
            if (has_pre_attn(nm)) {
                if (is_ln(nm)) ref_ln(X[pos], P[9], P[12], D, Xn[pos]);
                else ref_rms(X[pos], P[9], D, Xn[pos]);
            } else for (int d = 0; d < D; d++) Xn[pos][d] = X[pos][d];
        }
        double Q2[16], K[3][16], Vp[3][16];
        for (int d = 0; d < D; d++) { double s = 0; for (int i = 0; i < D; i++) s += Xn[2][i] * P[2][i * D + d]; Q2[d] = s; }
        for (int pos = 0; pos < 3; pos++) for (int d = 0; d < D; d++) {
            double sk = 0, sv = 0;
            for (int i = 0; i < D; i++) { sk += Xn[pos][i] * P[3][i * D + d]; sv += Xn[pos][i] * P[4][i * D + d]; }
            K[pos][d] = sk; Vp[pos][d] = sv;
        }
        double ctx[16] = {0}, res_pre[16], res[16], resn[16], h[32], out_pre[16], out[16], outn[16];
        for (int hi = 0; hi < H; hi++) {
            int off = hi * dh; double s[3], mx = -1e30;
            for (int t2 = 0; t2 < 3; t2++) {
                double dp = 0; for (int d = 0; d < dh; d++) dp += Q2[off + d] * K[t2][off + d];
                s[t2] = dp * sc; if (s[t2] > mx) mx = s[t2];
            }
            double se = 0; for (int t2 = 0; t2 < 3; t2++) se += exp(s[t2] - mx);
            for (int t2 = 0; t2 < 3; t2++) {
                double wt = exp(s[t2] - mx) / se;
                for (int d = 0; d < dh; d++) ctx[off + d] += wt * Vp[t2][off + d];
            }
        }
        for (int d = 0; d < D; d++) { double s = 0; for (int i = 0; i < D; i++) s += ctx[i] * P[5][i * D + d]; res_pre[d] = X[2][d] + s; }
        if (is_post_rms(nm)) ref_rms(res_pre, P[9], D, res);
        else for (int d = 0; d < D; d++) res[d] = res_pre[d];
        if (has_pre_mlp(nm)) {
            if (is_ln(nm)) ref_ln(res, P[10], P[13], D, resn);
            else ref_rms(res, P[10], D, resn);
        } else for (int d = 0; d < D; d++) resn[d] = res[d];
        for (int m = 0; m < M; m++) { double u = 0; for (int d = 0; d < D; d++) u += resn[d] * P[6][d * M + m]; h[m] = gelu_d(u); }
        for (int d = 0; d < D; d++) { double s = 0; for (int m = 0; m < M; m++) s += h[m] * P[7][m * D + d]; out_pre[d] = res[d] + s; }
        if (is_post_rms(nm)) ref_rms(out_pre, P[10], D, out);
        else for (int d = 0; d < D; d++) out[d] = out_pre[d];
        if (has_pre_final(nm)) {
            if (is_ln(nm)) ref_ln(out, P[11], P[14], D, outn);
            else ref_rms(out, P[11], D, outn);
        } else for (int d = 0; d < D; d++) outn[d] = out[d];
        double lg[16], mx = -1e30;
        for (int c = 0; c < V; c++) { double s = 0; for (int d = 0; d < D; d++) s += outn[d] * P[8][d * V + c]; lg[c] = s; if (s > mx) mx = s; }
        double se = 0; for (int c = 0; c < V; c++) se += exp(lg[c] - mx);
        tot += -(lg[y[n]] - mx - log(se));
    }
    return tot / N;
}

static void self_check_tfn(NormMode nm) {
    const int V = 5, D = 8, H = 2, M = 10, N = 4;
    int a[4] = {0, 2, 4, 1}, b[4] = {3, 1, 0, 4}, y[4] = {3, 3, 4, 0};
    TFNorm t; init_tfn(&t, nm, WD_ALL, V, D, H, M, N, 700ULL + (uint64_t)nm);
    double *Pd[15];
    for (int p = 0; p < 15; p++) { Pd[p] = malloc(t.szP[p] * 8); for (size_t i = 0; i < t.szP[p]; i++) Pd[p][i] = t.P[p][i]; }
    tfn_fwd(&t, a, b, y, N, 1, 0, NULL);
    tfn_bwd_step(&t, a, b, N, 0, 0, 0);
    double eps = 1e-6, gm = 0;
    for (int p = 0; p < 15; p++) {
        if (p == 9 && !((has_pre_attn(nm) && nm != NORM_PRE_RMS_FIXED) || is_post_rms(nm))) continue;
        if (p == 10 && !((has_pre_mlp(nm) && nm != NORM_PRE_RMS_FIXED) || is_post_rms(nm))) continue;
        if (p == 11 && !(has_pre_final(nm) && nm != NORM_PRE_RMS_FIXED)) continue;
        if (p >= 12 && !is_ln(nm)) continue;
        for (size_t i = 0; i < t.szP[p]; i++) {
            double o = Pd[p][i];
            Pd[p][i] = o + eps; double lp = tfn_ref(nm, V, D, H, M, N, Pd, a, b, y);
            Pd[p][i] = o - eps; double lm = tfn_ref(nm, V, D, H, M, N, Pd, a, b, y);
            Pd[p][i] = o;
            double fd = (lp - lm) / (2 * eps), an = (double)t.gP[p][i];
            double err = fabs(fd - an);
            if (err > gm) gm = err;
        }
    }
    for (int p = 0; p < 15; p++) free(Pd[p]);
    free_tfn(&t);
    assert(gm < 1e-4);
    printf("[ok] TFNorm(%s) finite-diff grad check passed (max_abs_err=%.2e).\n", NORM_NAMES[nm], gm);
}

/* ---------- Diagnostics for Exp 10A ---------- */

static double frob_norm(const float *x, size_t n) {
    double s = 0; for (size_t i = 0; i < n; i++) s += (double)x[i] * x[i];
    return sqrt(s);
}
static void tfn_diagnostics(const TFNorm *t, int N, double *rms_mid, double *rms_out, double *attn_ent,
                            double *n_we, double *n_qkv, double *n_w1, double *n_wu) {
    int D = t->D, H = t->H;
    double sm = 0, so = 0, se = 0;
    for (int n = 0; n < N; n++) {
        double s1 = 0, s2 = 0;
        for (int d = 0; d < D; d++) {
            double v1 = t->Resid[n * D + d], v2 = t->Out[n * D + d];
            s1 += v1 * v1; s2 += v2 * v2;
        }
        sm += sqrt(s1 / D); so += sqrt(s2 / D);
        for (int h = 0; h < H; h++) {
            double w0 = t->Attn[n * H * 3 + h * 3];
            double w1 = t->Attn[n * H * 3 + h * 3 + 1];
            double w2 = t->Attn[n * H * 3 + h * 3 + 2];
            double ent = 0;
            if (w0 > 1e-12) ent -= w0 * log(w0);
            if (w1 > 1e-12) ent -= w1 * log(w1);
            if (w2 > 1e-12) ent -= w2 * log(w2);
            se += ent;
        }
    }
    *rms_mid = sm / N; *rms_out = so / N; *attn_ent = se / (N * H);
    *n_we = frob_norm(t->P[0], t->szP[0]);
    double sq = frob_norm(t->P[2], t->szP[2]), sk = frob_norm(t->P[3], t->szP[3]), sv = frob_norm(t->P[4], t->szP[4]);
    *n_qkv = sqrt(sq * sq + sk * sk + sv * sv);
    *n_w1 = frob_norm(t->P[6], t->szP[6]);
    *n_wu = frob_norm(t->P[8], t->szP[8]);
}

/* ---------- Blind Ratio-Component Schur Averaging Discovery (Exp 10C) ---------- */

typedef struct {
    int n_comps, n_blocks;
    int block_dims[MAX_V];
    double *B; /* V x V row-major, rows of each block are contiguous orthonormal basis vectors */
    int block_off[MAX_V];
} SchurResult;

static int uf_find(int *par, int x) {
    while (par[x] != x) { par[x] = par[par[x]]; x = par[x]; }
    return x;
}
static void uf_union(int *par, int x, int y) {
    int rx = uf_find(par, x), ry = uf_find(par, y);
    if (rx != ry) par[rx] = ry;
}

typedef struct { int c1, c2; } Edge;
static int cmp_edge(const void *a, const void *b) {
    const Edge *ea = (const Edge *)a, *eb = (const Edge *)b;
    if (ea->c1 != eb->c1) return ea->c1 - eb->c1;
    return ea->c2 - eb->c2;
}

/* Discovers Peter-Weyl isotypic blocks strictly from observed training triples (a, b, y).
   ZERO group-table knowledge used. */
static void blind_schur_discover(int V, const int *a_tr, const int *b_tr, const int *y_tr, int N_tr,
                                 int min_shared, int min_votes, uint64_t seed, SchurResult *out) {
    memset(out, 0, sizeof(*out));
    int *L = malloc((size_t)V * V * 4);
    for (int i = 0; i < V * V; i++) L[i] = -1;
    for (int n = 0; n < N_tr; n++) L[a_tr[n] * V + b_tr[n]] = y_tr[n];

    int npairs = V * V;
    int *par = malloc((size_t)npairs * 4);
    int *edge_owner = malloc((size_t)npairs * 4);
    int *pair_has = calloc((size_t)npairs, 4);
    for (int i = 0; i < npairs; i++) { par[i] = i; edge_owner[i] = -1; }

    /* First pass: union pairs sharing >= min_shared edges */
    int *pcount = malloc((size_t)npairs * 4);
    int *seen_stamp = calloc((size_t)npairs, 4);
    int *edge_list = malloc((size_t)V * 4);
    int *owner_hits = calloc((size_t)npairs, 4);
    int *hit_ids = malloc((size_t)V * 4);
    int stamp = 1;

    for (int a = 0; a < V; a++) {
        const int *La = L + a * V;
        for (int b = 0; b < V; b++) {
            const int *Lb = L + b * V;
            int pid = a * V + b, ne = 0;
            for (int x = 0; x < V; x++) {
                int c1 = La[x], c2 = Lb[x];
                if (c1 >= 0 && c2 >= 0) edge_list[ne++] = c1 * V + c2;
            }
            if (ne == 0) continue;
            pair_has[pid] = 1;
            if (min_shared <= 1) {
                for (int i = 0; i < ne; i++) {
                    int e = edge_list[i];
                    if (edge_owner[e] >= 0) uf_union(par, pid, edge_owner[e]);
                    else edge_owner[e] = pid;
                }
            } else {
                /* Group owners hit by this pair's edges; only union if >= min_shared edges match same root */
                int nh = 0;
                for (int i = 0; i < ne; i++) {
                    int ow = edge_owner[edge_list[i]];
                    if (ow >= 0) {
                        int rw = uf_find(par, ow);
                        if (seen_stamp[rw] != stamp) { seen_stamp[rw] = stamp; owner_hits[rw] = 0; hit_ids[nh++] = rw; }
                        owner_hits[rw]++;
                    }
                }
                stamp++;
                for (int i = 0; i < nh; i++) {
                    if (owner_hits[hit_ids[i]] >= min_shared) uf_union(par, pid, hit_ids[i]);
                }
                for (int i = 0; i < ne; i++) {
                    int e = edge_list[i];
                    if (edge_owner[e] < 0) edge_owner[e] = pid;
                }
            }
        }
    }
    free(pcount); free(seen_stamp); free(edge_list); free(owner_hits); free(hit_ids); free(edge_owner);

    /* Map roots to compact component IDs and gather raw edge votes */
    int *root_to_cid = malloc((size_t)npairs * 4);
    for (int i = 0; i < npairs; i++) root_to_cid[i] = -1;
    int n_raw = 0;
    for (int pid = 0; pid < npairs; pid++) if (pair_has[pid]) {
        int r = uf_find(par, pid);
        if (root_to_cid[r] < 0) root_to_cid[r] = n_raw++;
    }

    /* Count edges per component by sorting edge arrays (handles up to V=120 cleanly in low RAM) */
    int *comp_cap = calloc((size_t)n_raw, 4);
    int *comp_len = calloc((size_t)n_raw, 4);
    for (int a = 0; a < V; a++) {
        const int *La = L + a * V;
        for (int b = 0; b < V; b++) {
            int pid = a * V + b;
            if (!pair_has[pid]) continue;
            int cid = root_to_cid[uf_find(par, pid)];
            const int *Lb = L + b * V;
            for (int x = 0; x < V; x++) if (La[x] >= 0 && Lb[x] >= 0) comp_cap[cid]++;
        }
    }
    Edge **raw_edges = calloc((size_t)n_raw, sizeof(Edge *));
    for (int c = 0; c < n_raw; c++) if (comp_cap[c] > 0) raw_edges[c] = malloc((size_t)comp_cap[c] * sizeof(Edge));
    for (int a = 0; a < V; a++) {
        const int *La = L + a * V;
        for (int b = 0; b < V; b++) {
            int pid = a * V + b;
            if (!pair_has[pid]) continue;
            int cid = root_to_cid[uf_find(par, pid)];
            const int *Lb = L + b * V;
            for (int x = 0; x < V; x++) if (La[x] >= 0 && Lb[x] >= 0) {
                raw_edges[cid][comp_len[cid]++] = (Edge){La[x], Lb[x]};
            }
        }
    }

    /* Deduplicate + vote-filter edges; keep components with >= V/2 surviving edges */
    Edge **clean_edges = calloc((size_t)n_raw, sizeof(Edge *));
    int *clean_len = calloc((size_t)n_raw, 4);
    int n_kept = 0;
    for (int c = 0; c < n_raw; c++) {
        int m = comp_len[c];
        if (m == 0) continue;
        qsort(raw_edges[c], (size_t)m, sizeof(Edge), cmp_edge);
        Edge *ce = malloc((size_t)V * 2 * sizeof(Edge));
        int cl = 0, i = 0;
        if (min_votes <= 1) {
            while (i < m) {
                Edge e = raw_edges[c][i];
                int j = i + 1;
                while (j < m && raw_edges[c][j].c1 == e.c1 && raw_edges[c][j].c2 == e.c2) j++;
                if (cl < V * 2) ce[cl++] = e;
                i = j;
            }
        } else {
            /* For each c1, keep the single highest-voted c2 if votes >= min_votes */
            while (i < m) {
                int c1 = raw_edges[c][i].c1, best_c2 = -1, best_cnt = 0;
                while (i < m && raw_edges[c][i].c1 == c1) {
                    int c2 = raw_edges[c][i].c2, j = i + 1;
                    while (j < m && raw_edges[c][j].c1 == c1 && raw_edges[c][j].c2 == c2) j++;
                    if (j - i > best_cnt) { best_cnt = j - i; best_c2 = c2; }
                    i = j;
                }
                if (best_cnt >= min_votes && cl < V) ce[cl++] = (Edge){c1, best_c2};
            }
        }
        free(raw_edges[c]); raw_edges[c] = NULL;
        if (cl >= V / 2) { clean_edges[n_kept] = ce; clean_len[n_kept] = cl; n_kept++; }
        else free(ce);
    }
    free(raw_edges); free(comp_cap); free(comp_len); free(root_to_cid); free(pair_has); free(par); free(L);
    out->n_comps = n_kept;

    /* Build random symmetrized central operator M = 0.5 * sum_g (P_g W P_g^T + sym) */
    Rng rng; rng_seed(&rng, seed + 555555ULL);
    double *W = calloc((size_t)V * V, 8);
    double *M = calloc((size_t)V * V, 8);
    if (n_kept > 0) {
        for (int h = 0; h < n_kept; h++) {
            double wh = (double)rng_normal(&rng, 1.f);
            const Edge *es = clean_edges[h]; int el = clean_len[h];
            for (int i = 0; i < el; i++) W[es[i].c1 * V + es[i].c2] += wh;
        }
        for (int g = 0; g < n_kept; g++) {
            const Edge *es = clean_edges[g]; int el = clean_len[g];
            for (int i = 0; i < el; i++) {
                int c1 = es[i].c1, b1 = es[i].c2;
                const double *rowW = W + b1 * V;
                double *rowM = M + c1 * V;
                for (int j = 0; j < el; j++) rowM[es[j].c1] += rowW[es[j].c2];
            }
        }
        for (int i = 0; i < V; i++) for (int j = i + 1; j < V; j++) {
            double v = 0.5 * (M[i * V + j] + M[j * V + i]);
            M[i * V + j] = M[j * V + i] = v;
        }
    }
    for (int g = 0; g < n_kept; g++) free(clean_edges[g]);
    free(clean_edges); free(clean_len); free(W);

    double *ev = malloc((size_t)V * 8), *Vcols = malloc((size_t)V * V * 8);
    jacobi_eigen_sym_n(V, M, ev, Vcols);
    free(M);

    /* Cluster eigenvalues into isotypic blocks */
    double scale = 1.0;
    for (int i = 0; i < V; i++) if (fabs(ev[i]) > scale) scale = fabs(ev[i]);
    double gap = 1e-2 * scale;
    int nb = 0, i = 0;
    while (i < V) {
        int j = i + 1;
        while (j < V && fabs(ev[j] - ev[i]) <= gap) j++;
        out->block_off[nb] = i;
        out->block_dims[nb] = j - i;
        nb++;
        i = j;
    }
    out->n_blocks = nb;
    /* Transpose Vcols -> B (row r of B is eigenvector r) */
    out->B = malloc((size_t)V * V * 8);
    for (int r = 0; r < V; r++) for (int c = 0; c < V; c++) out->B[r * V + c] = Vcols[c * V + r];
    free(ev); free(Vcols);
}

static void free_schur(SchurResult *s) { free(s->B); s->B = NULL; }

/* Subspace overlap tr(P_true * P_blind) / d_true between true irrep block and blind block */
static double subspace_overlap(int V, const double *Q_true, int dt, const double *Q_blind, int db) {
    double *G = malloc((size_t)dt * db * 8);
    cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, dt, db, V, 1.0, Q_true, V, Q_blind, V, 0.0, G, db);
    double s = 0;
    for (int i = 0; i < dt * db; i++) s += G[i] * G[i];
    free(G);
    return s / (double)dt;
}

static double best_block_overlap(const GroupSpec *G, int irrep_idx, const SchurResult *S) {
    int V = G->V, dt = G->dims[irrep_idx] * G->dims[irrep_idx], off = G->off[irrep_idx];
    const double *Qt = G->Phi + off * V;
    double best = 0;
    for (int b = 0; b < S->n_blocks; b++) {
        double ov = subspace_overlap(V, Qt, dt, S->B + S->block_off[b] * V, S->block_dims[b]);
        if (ov > best) best = ov;
    }
    return best;
}

/* Basis-invariant spectral concentration s1_frac(B_r) = sigma_1(B_r W_E)^2 / ||B_r W_E||_F^2 */
static double block_s1_frac(const double *Q, int k, int V, const float *WE, int D) {
    double *X = malloc((size_t)V * D * 8), *C = malloc((size_t)k * D * 8), *CC = malloc((size_t)k * k * 8);
    for (int i = 0; i < V * D; i++) X[i] = WE[i];
    cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, k, D, V, 1.0, Q, V, X, D, 0.0, C, D);
    double tot = 0; for (int i = 0; i < k * D; i++) tot += C[i] * C[i];
    if (tot < 1e-18) { free(X); free(C); free(CC); return 0.0; }
    cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, k, k, D, 1.0, C, D, C, D, 0.0, CC, k);
    for (int i = 0; i < k; i++) for (int j = i + 1; j < k; j++) {
        double v = 0.5 * (CC[i * k + j] + CC[j * k + i]);
        CC[i * k + j] = CC[j * k + i] = v;
    }
    double *ev = malloc((size_t)k * 8), *Vm = malloc((size_t)k * k * 8);
    jacobi_eigen_sym_n(k, CC, ev, Vm);
    double s1 = ev[0] > 0 ? ev[0] : 0;
    free(ev); free(Vm); free(CC); free(C); free(X);
    return s1 / tot;
}

/* Basis-free ordinary SVD of W_E (V x D), returns bottom k left singular vectors as rows (k x V) */
static void ordinary_we_bot_svd(int V, int D, const float *WE, int k, double *Q_bot) {
    double *X = malloc((size_t)V * D * 8), *XX = malloc((size_t)V * V * 8);
    for (int i = 0; i < V * D; i++) X[i] = WE[i];
    cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, V, V, D, 1.0, X, D, X, D, 0.0, XX, V);
    for (int i = 0; i < V; i++) for (int j = i + 1; j < V; j++) {
        double v = 0.5 * (XX[i * V + j] + XX[j * V + i]);
        XX[i * V + j] = XX[j * V + i] = v;
    }
    double *ev = malloc((size_t)V * 8), *Vcols = malloc((size_t)V * V * 8);
    jacobi_eigen_sym_n(V, XX, ev, Vcols);
    for (int r = 0; r < k; r++) {
        int col = V - k + r;
        for (int g = 0; g < V; g++) Q_bot[r * V + g] = Vcols[g * V + col];
    }
    free(ev); free(Vcols); free(XX); free(X);
}

static GroupSpec g_s5, g_a5;

static void self_check_blind_schur(void) {
    Dataset ds; init_pair_ds(&ds, &g_a5, 0, 0.50, 0.0, 42ULL);
    SchurResult S;
    blind_schur_discover(V_A5, ds.a_tr, ds.b_tr, ds.y_tr_obs, ds.N_train, 1, 1, 42ULL, &S);
    int dims[MAX_V]; memcpy(dims, S.block_dims, (size_t)S.n_blocks * 4);
    qsort(dims, (size_t)S.n_blocks, 4, cmp_int);
    assert(S.n_comps == 60 && S.n_blocks == 5);
    assert(dims[0] == 1 && dims[1] == 9 && dims[2] == 9 && dims[3] == 16 && dims[4] == 25);
    double ov5 = best_block_overlap(&g_a5, 4, &S);
    assert(ov5 > 0.9999);
    printf("[ok] Blind Schur discovery verified on 50%% A_5 split: comps=%d blocks=[%d,%d,%d,%d,%d] ov_Sym5D=%.6f.\n",
           S.n_comps, dims[0], dims[1], dims[2], dims[3], dims[4], ov5);
    free_schur(&S); free_ds(&ds);
}

/* ---------- Threading ---------- */

typedef void (*JobFn)(void *);
typedef struct { JobFn fn; void *ctx; } Task;
static void *th_wrap(void *p) { Task *t = (Task *)p; t->fn(t->ctx); return NULL; }
static void run_tasks(Task *tk, int n) {
    int off = 0;
    while (off < n) {
        int ch = n - off; if (ch > MAX_THREADS) ch = MAX_THREADS;
        pthread_t th[MAX_THREADS];
        for (int i = 0; i < ch; i++) assert(pthread_create(&th[i], NULL, th_wrap, &tk[off + i]) == 0);
        for (int i = 0; i < ch; i++) pthread_join(th[i], NULL);
        off += ch;
    }
}

/* ---------- Exp 10A: Pre-RMSNorm Surgical Autopsy ---------- */

typedef struct {
    NormMode nm; WdMode wdm; double wd; uint64_t seed; int want_traj;
    EvalRes res;
    double rms_mid, rms_out, attn_ent, n_we, n_qkv, n_w1, n_wu;
    double traj_te[9], traj_au[9], traj_rms[9], traj_ent[9];
} Job10A;

static void run_10a(void *ctx) {
    Job10A *j = (Job10A *)ctx;
    Dataset ds; init_pair_ds(&ds, NULL, 1, 0.50, 0.30, j->seed);
    TFNorm t; init_tfn(&t, j->nm, j->wdm, P59, 64, 4, 256, ds.N_train, j->seed + 100ULL);
    float *Lg_tr = malloc((size_t)ds.N_train * P59 * 4);
    for (int ep = 0; ep <= 4000; ep++) {
        if (j->want_traj && ep % 500 == 0) {
            int k = ep / 500;
            double te = 0, rm, ro, ae, nw, nq, n1, nu;
            tfn_fwd(&t, ds.a_tr, ds.b_tr, ds.y_tr_obs, ds.N_train, 0, 1, NULL);
            tfn_diagnostics(&t, ds.N_train, &rm, &ro, &ae, &nw, &nq, &n1, &nu);
            double au = compute_auroc(t.sl, ds.is_poison, ds.N_train, t.ab);
            tfn_fwd(&t, ds.a_te, ds.b_te, ds.y_te, ds.N_test, 0, 0, &te);
            j->traj_te[k] = te; j->traj_au[k] = au; j->traj_rms[k] = ro; j->traj_ent[k] = ae;
        }
        if (ep == 4000) break;
        tfn_fwd(&t, ds.a_tr, ds.b_tr, ds.y_tr_obs, ds.N_train, 1, 0, NULL);
        tfn_bwd_step(&t, ds.a_tr, ds.b_tr, ds.N_train, ep + 1, 0.003, j->wd);
    }
    tfn_fwd(&t, ds.a_tr, ds.b_tr, ds.y_tr_obs, ds.N_train, 0, 1, NULL);
    memcpy(Lg_tr, t.Logits, (size_t)ds.N_train * P59 * 4);
    tfn_diagnostics(&t, ds.N_train, &j->rms_mid, &j->rms_out, &j->attn_ent, &j->n_we, &j->n_qkv, &j->n_w1, &j->n_wu);
    double te = 0;
    tfn_fwd(&t, ds.a_te, ds.b_te, ds.y_te, ds.N_test, 0, 0, &te);
    score_logits(Lg_tr, &ds, t.sl, t.ab, t.Logits, te, &j->res);
    free(Lg_tr); free_tfn(&t); free_ds(&ds);
}

/* ---------- Exp 10B: Temporal Loss Averaging & Floored Otsu ---------- */

typedef struct {
    uint64_t seed;
    double pre_te, au_single, au_temporal;
    double prec[3], rec[3], kept[3], retrain_te[3]; /* 0=single_otsu, 1=temporal_otsu, 2=temporal_floored */
} Job10B;

static void run_10b(void *ctx) {
    Job10B *j = (Job10B *)ctx;
    Dataset ds; init_pair_ds(&ds, NULL, 1, 0.50, 0.30, j->seed);
    TFNorm t; init_tfn(&t, NORM_PRE_RMS, WD_ALL, P59, 64, 4, 256, ds.N_train, j->seed + 200ULL);
    double *acc_log = calloc((size_t)ds.N_train, 8);
    double *final_log = malloc((size_t)ds.N_train * 8);
    int n_ck = 0;
    for (int ep = 1; ep <= 6000; ep++) {
        tfn_fwd(&t, ds.a_tr, ds.b_tr, ds.y_tr_obs, ds.N_train, 1, 0, NULL);
        tfn_bwd_step(&t, ds.a_tr, ds.b_tr, ds.N_train, ep, 0.003, 4.0);
        if (ep >= 2000 && ep % 200 == 0) {
            tfn_fwd(&t, ds.a_tr, ds.b_tr, ds.y_tr_obs, ds.N_train, 0, 1, NULL);
            for (int n = 0; n < ds.N_train; n++) {
                double lv = t.sl[n] > 1e-12 ? t.sl[n] : 1e-12;
                double lg = log10(lv);
                acc_log[n] += lg;
                if (ep == 6000) final_log[n] = lg;
            }
            n_ck++;
        }
    }
    double te = 0;
    tfn_fwd(&t, ds.a_te, ds.b_te, ds.y_te, ds.N_test, 0, 0, &te);
    j->pre_te = te;
    for (int n = 0; n < ds.N_train; n++) acc_log[n] /= n_ck;
    j->au_single = compute_auroc(final_log, ds.is_poison, ds.N_train, t.ab);
    j->au_temporal = compute_auroc(acc_log, ds.is_poison, ds.N_train, t.ab);
    free_tfn(&t);

    double *tmp_sort = malloc((size_t)ds.N_train * 8);
    int *ka = malloc((size_t)ds.N_train * 4), *kb = malloc((size_t)ds.N_train * 4), *ky = malloc((size_t)ds.N_train * 4);
    for (int m = 0; m < 3; m++) {
        const double *sc = (m == 0) ? final_log : acc_log;
        double thr = otsu_threshold_vals(sc, ds.N_train);
        if (m == 2) {
            memcpy(tmp_sort, sc, (size_t)ds.N_train * 8);
            qsort(tmp_sort, (size_t)ds.N_train, 8, cmp_dbl);
            int idx60 = (int)ceil(0.60 * ds.N_train) - 1;
            if (idx60 < 0) idx60 = 0;
            if (idx60 >= ds.N_train) idx60 = ds.N_train - 1;
            if (tmp_sort[idx60] > thr) thr = tmp_sort[idx60];
        }
        int nk = 0, tp = 0, fp = 0, np = ds.N_poison;
        for (int n = 0; n < ds.N_train; n++) {
            if (sc[n] <= thr) { ka[nk] = ds.a_tr[n]; kb[nk] = ds.b_tr[n]; ky[nk] = ds.y_tr_obs[n]; nk++; }
            else { if (ds.is_poison[n]) tp++; else fp++; }
        }
        j->prec[m] = (tp + fp) ? (double)tp / (tp + fp) : 0;
        j->rec[m] = np ? (double)tp / np : 0;
        j->kept[m] = (double)nk / ds.N_train;
        if (nk >= 32) {
            TFNorm r; init_tfn(&r, NORM_PRE_RMS, WD_ALL, P59, 64, 4, 256, ds.N_train, j->seed + 1000ULL + (uint64_t)m * 37ULL);
            for (int ep = 1; ep <= 6000; ep++) {
                tfn_fwd(&r, ka, kb, ky, nk, 1, 0, NULL);
                tfn_bwd_step(&r, ka, kb, nk, ep, 0.003, 4.0);
            }
            double rte = 0;
            tfn_fwd(&r, ds.a_te, ds.b_te, ds.y_te, ds.N_test, 0, 0, &rte);
            j->retrain_te[m] = rte;
            free_tfn(&r);
        }
    }
    free(tmp_sort); free(ka); free(kb); free(ky); free(acc_log); free(final_log); free_ds(&ds);
}

/* ---------- Exp 10C-2: End-to-End Zero-Group-Theory Auto-Cast ---------- */

typedef struct {
    const TFNorm *base; const Dataset *ds; const double *Q; int k, use_cast, t_trig, t_end;
    double te[15];
} J10CBranch;

static void run_10c_branch(void *ctx) {
    J10CBranch *j = (J10CBranch *)ctx;
    const Dataset *ds = j->ds;
    TFNorm t; init_tfn(&t, NORM_PRE_RMS, WD_ALL, V_A5, 128, 4, 512, ds->N_train, 1ULL);
    clone_tfn(j->base, &t);
    if (j->use_cast) {
        project_out_rows(j->Q, j->k, V_A5, t.P[0], t.D, 0);
        project_out_rows(j->Q, j->k, V_A5, t.P[8], t.D, 1);
    }
    double te0 = 0; tfn_fwd(&t, ds->a_te, ds->b_te, ds->y_te, ds->N_test, 0, 0, &te0);
    j->te[0] = te0;
    for (int ep = j->t_trig + 1; ep <= j->t_end; ep++) {
        tfn_fwd(&t, ds->a_tr, ds->b_tr, ds->y_tr_obs, ds->N_train, 1, 0, NULL);
        tfn_bwd_step(&t, ds->a_tr, ds->b_tr, ds->N_train, ep, 0.001, 1.0);
        if (j->use_cast && ep % 10 == 0 && ep <= j->t_trig + 1500) {
            project_out_rows(j->Q, j->k, V_A5, t.P[0], t.D, 0);
            project_out_rows(j->Q, j->k, V_A5, t.P[8], t.D, 1);
        }
        if ((ep - j->t_trig) % 250 == 0) {
            int idx = (ep - j->t_trig) / 250;
            if (idx >= 0 && idx < 15) {
                double acc = 0; tfn_fwd(&t, ds->a_te, ds->b_te, ds->y_te, ds->N_test, 0, 0, &acc);
                j->te[idx] = acc;
            }
        }
    }
    free_tfn(&t);
}

/* ---------- JSON Helpers ---------- */

static void write_eval(FILE *f, const EvalRes *r) {
    fprintf(f, "\"tc\":%.4f,\"pf\":%.4f,\"pt\":%.4f,\"te\":%.4f,\"au\":%.4f,\"rank\":%.2f,\"te_zg\":%.3f",
            r->tc, r->pf, r->pt, r->te, r->au, r->rank, r->te_zg);
}
static void write_arr_d(FILE *f, const double *v, int n) {
    fprintf(f, "["); for (int i = 0; i < n; i++) fprintf(f, "%s%.4f", i ? "," : "", v[i]); fprintf(f, "]");
}

int main(int argc, char **argv) {
    setenv("VECLIB_MAXIMUM_THREADS", "1", 1);
    int check_only = (argc >= 2 && strcmp(argv[1], "--check") == 0);
    double t0 = now_sec();
    printf("=== grokscope Investigation #10: Pre-RMSNorm Autopsy, Temporal Otsu & Blind Schur Auto-Cast ===\n");
    self_check_jacobi60();
    self_check_otsu();
    init_s5_and_a5(&g_s5, &g_a5);
    self_check_tfn(NORM_ATTN_ONLY);
    self_check_tfn(NORM_MLP_ONLY);
    self_check_tfn(NORM_PRE_RMS_FIXED);
    self_check_tfn(NORM_POST_RMS);
    self_check_tfn(NORM_PRE_LN);
    self_check_blind_schur();
    if (check_only) { printf("[ok] --check complete (%.2fs).\n", now_sec() - t0); return 0; }

    /* ----- Exp 10A: 48 runs ----- */
    printf("\n[Exp 10A] Running 48 Pre-RMSNorm surgical autopsy runs (mod 59, 4k ep, 3 seeds)...\n");
    fflush(stdout);
    Job10A j10a[48]; Task tk10a[48]; int na = 0;
    double wds[2] = {1.0, 4.0};
    for (int nm = 0; nm < 7; nm++) {
        for (int wi = 0; wi < 2; wi++) {
            for (int s = 0; s < 3; s++) {
                Job10A *j = &j10a[na]; memset(j, 0, sizeof(*j));
                j->nm = (NormMode)nm; j->wdm = WD_ALL; j->wd = wds[wi]; j->seed = 42ULL + (uint64_t)s;
                j->want_traj = (s == 0 && wi == 1 && nm != NORM_PRE_RMS_FIXED);
                tk10a[na] = (Task){run_10a, j}; na++;
            }
        }
    }
    for (int wm = 1; wm <= 2; wm++) {
        for (int s = 0; s < 3; s++) {
            Job10A *j = &j10a[na]; memset(j, 0, sizeof(*j));
            j->nm = NORM_PRE_RMS_FIXED; j->wdm = (WdMode)wm; j->wd = 4.0; j->seed = 42ULL + (uint64_t)s;
            tk10a[na] = (Task){run_10a, j}; na++;
        }
    }
    assert(na == 48);
    run_tasks(tk10a, na);
    printf("  Exp 10A done (%.1fs)\n", now_sec() - t0);

    /* ----- Exp 10B: 3 base + 9 retrains ----- */
    printf("\n[Exp 10B] Running temporal Otsu & 60%%-floored self-cleaning on Pre-RMSNorm TF (6k ep, 3 seeds)...\n");
    fflush(stdout);
    Job10B j10b[3]; Task tk10b[3];
    for (int s = 0; s < 3; s++) { memset(&j10b[s], 0, sizeof(Job10B)); j10b[s].seed = 42ULL + (uint64_t)s; tk10b[s] = (Task){run_10b, &j10b[s]}; }
    run_tasks(tk10b, 3);
    for (int s = 0; s < 3; s++) {
        printf("  s=%llu pre_te=%.3f au_1=%.3f au_T=%.3f | 1otsu=%.3f Totsu=%.3f Tflr=%.3f\n",
               (unsigned long long)j10b[s].seed, j10b[s].pre_te, j10b[s].au_single, j10b[s].au_temporal,
               j10b[s].retrain_te[0], j10b[s].retrain_te[1], j10b[s].retrain_te[2]);
    }
    printf("  Exp 10B done (%.1fs)\n", now_sec() - t0);

    /* ----- Exp 10C-1: Blind Schur Audit ----- */
    printf("\n[Exp 10C-1] Auditing blind ratio-component Schur discovery across splits & noise...\n");
    fflush(stdout);
    typedef struct {
        const char *grp; double alpha, eta; int min_sh, min_vt; uint64_t seed;
        int n_comps, n_blocks, block_dims[MAX_V]; double ov_top;
    } AuditRow;
    AuditRow aud[48]; int nau = 0;
    double a5_alphas[6] = {0.50, 0.40, 0.35, 0.30, 0.25, 0.20};
    for (int ai = 0; ai < 6; ai++) for (int s = 0; s < 3; s++) {
        AuditRow *r = &aud[nau++]; memset(r, 0, sizeof(*r));
        r->grp = "A5"; r->alpha = a5_alphas[ai]; r->eta = 0.0; r->min_sh = 1; r->min_vt = 1; r->seed = 42ULL + s;
        Dataset ds; init_pair_ds(&ds, &g_a5, 0, r->alpha, 0.0, r->seed);
        SchurResult S; blind_schur_discover(V_A5, ds.a_tr, ds.b_tr, ds.y_tr_obs, ds.N_train, 1, 1, r->seed, &S);
        r->n_comps = S.n_comps; r->n_blocks = S.n_blocks;
        memcpy(r->block_dims, S.block_dims, (size_t)S.n_blocks * 4);
        qsort(r->block_dims, (size_t)r->n_blocks, 4, cmp_int);
        r->ov_top = best_block_overlap(&g_a5, 4, &S);
        free_schur(&S); free_ds(&ds);
    }
    double s5_alphas[3] = {0.50, 0.30, 0.20};
    for (int ai = 0; ai < 3; ai++) for (int s = 0; s < 3; s++) {
        AuditRow *r = &aud[nau++]; memset(r, 0, sizeof(*r));
        r->grp = "S5"; r->alpha = s5_alphas[ai]; r->eta = 0.0; r->min_sh = 1; r->min_vt = 1; r->seed = 42ULL + s;
        Dataset ds; init_pair_ds(&ds, &g_s5, 0, r->alpha, 0.0, r->seed);
        SchurResult S; blind_schur_discover(V_S5, ds.a_tr, ds.b_tr, ds.y_tr_obs, ds.N_train, 1, 1, r->seed, &S);
        r->n_comps = S.n_comps; r->n_blocks = S.n_blocks;
        memcpy(r->block_dims, S.block_dims, (size_t)S.n_blocks * 4);
        qsort(r->block_dims, (size_t)r->n_blocks, 4, cmp_int);
        r->ov_top = best_block_overlap(&g_s5, 6, &S);
        free_schur(&S); free_ds(&ds);
    }
    double etas[2] = {0.01, 0.05};
    for (int ei = 0; ei < 2; ei++) for (int cfg = 0; cfg < 2; cfg++) for (int s = 0; s < 3; s++) {
        AuditRow *r = &aud[nau++]; memset(r, 0, sizeof(*r));
        r->grp = "A5_noisy"; r->alpha = 0.50; r->eta = etas[ei];
        r->min_sh = cfg ? 2 : 1; r->min_vt = cfg ? 2 : 1; r->seed = 42ULL + s;
        Dataset ds; init_pair_ds(&ds, &g_a5, 0, 0.50, r->eta, r->seed);
        SchurResult S; blind_schur_discover(V_A5, ds.a_tr, ds.b_tr, ds.y_tr_obs, ds.N_train, r->min_sh, r->min_vt, r->seed, &S);
        r->n_comps = S.n_comps; r->n_blocks = S.n_blocks;
        memcpy(r->block_dims, S.block_dims, (size_t)S.n_blocks * 4);
        qsort(r->block_dims, (size_t)r->n_blocks, 4, cmp_int);
        r->ov_top = best_block_overlap(&g_a5, 4, &S);
        free_schur(&S); free_ds(&ds);
    }
    printf("  Exp 10C-1 done: %d audit rows (%.1fs)\n", nau, now_sec() - t0);

    /* ----- Exp 10C-2: End-to-End Zero-Group-Theory Auto-Cast (3 seeds x 4 branches) ----- */
    printf("\n[Exp 10C-2] Running end-to-end blind Schur auto-cast on Pre-RMSNorm A_5 TF (3 seeds)...\n");
    fflush(stdout);
    typedef struct {
        uint64_t seed; int t_mem, t_trig, picked_dim, n_blocks;
        double ov_sym5d, ov_picked_5d, ov_svd_bot, s1_fracs[5];
        double te_ctrl[15], te_svd_bot[15], te_blind[15], te_oracle[15];
    } Cast10C;
    Cast10C c10[3];
    for (int s = 0; s < 3; s++) {
        Cast10C *c = &c10[s]; memset(c, 0, sizeof(*c));
        c->seed = 42ULL + (uint64_t)s; c->t_mem = -1; c->t_trig = 2500;
        Dataset ds; init_pair_ds(&ds, &g_a5, 0, 0.50, 0.0, c->seed);
        SchurResult S;
        blind_schur_discover(V_A5, ds.a_tr, ds.b_tr, ds.y_tr_obs, ds.N_train, 1, 1, c->seed, &S);
        c->n_blocks = S.n_blocks;
        c->ov_sym5d = best_block_overlap(&g_a5, 4, &S);
        assert(c->ov_sym5d > 0.9999);

        TFNorm base; init_tfn(&base, NORM_PRE_RMS, WD_ALL, V_A5, 128, 4, 512, ds.N_train, c->seed + 300ULL);
        for (int ep = 1; ep <= 5000; ep++) {
            double tr = 0; tfn_fwd(&base, ds.a_tr, ds.b_tr, ds.y_tr_obs, ds.N_train, 1, 0, &tr);
            tfn_bwd_step(&base, ds.a_tr, ds.b_tr, ds.N_train, ep, 0.001, 1.0);
            if (c->t_mem < 0 && ep % 100 == 0 && tr >= 0.99) { c->t_mem = ep; c->t_trig = ep + 1200; }
            if (c->t_mem >= 0 && ep == c->t_trig) break;
        }
        int best_b = -1; double best_s1 = 2.0;
        for (int b = 0; b < S.n_blocks; b++) {
            int k = S.block_dims[b];
            double sf = block_s1_frac(S.B + S.block_off[b] * V_A5, k, V_A5, base.P[0], base.D);
            if (b < 5) c->s1_fracs[b] = sf;
            if (k > 1 && sf < best_s1) { best_s1 = sf; best_b = b; }
        }
        assert(best_b >= 0);
        c->picked_dim = S.block_dims[best_b];
        const double *Q_blind = S.B + S.block_off[best_b] * V_A5;
        const double *Q_oracle = g_a5.Phi + g_a5.off[4] * V_A5;
        c->ov_picked_5d = subspace_overlap(V_A5, Q_oracle, 25, Q_blind, c->picked_dim);

        double *Q_svd = malloc((size_t)25 * V_A5 * 8);
        ordinary_we_bot_svd(V_A5, base.D, base.P[0], 25, Q_svd);
        c->ov_svd_bot = subspace_overlap(V_A5, Q_oracle, 25, Q_svd, 25);

        J10CBranch br[4]; Task tk[4];
        br[0] = (J10CBranch){&base, &ds, NULL,    0,             0, c->t_trig, 5000, {0}};
        br[1] = (J10CBranch){&base, &ds, Q_svd,   25,            1, c->t_trig, 5000, {0}};
        br[2] = (J10CBranch){&base, &ds, Q_blind, c->picked_dim, 1, c->t_trig, 5000, {0}};
        br[3] = (J10CBranch){&base, &ds, Q_oracle, 25,           1, c->t_trig, 5000, {0}};
        for (int i = 0; i < 4; i++) tk[i] = (Task){run_10c_branch, &br[i]};
        run_tasks(tk, 4);
        memcpy(c->te_ctrl, br[0].te, sizeof(c->te_ctrl));
        memcpy(c->te_svd_bot, br[1].te, sizeof(c->te_svd_bot));
        memcpy(c->te_blind, br[2].te, sizeof(c->te_blind));
        memcpy(c->te_oracle, br[3].te, sizeof(c->te_oracle));
        printf("  s=%llu t_trig=%d picked_dim=%d ov_5D=%.4f | ctrl=%.3f svd_bot=%.3f blind=%.3f oracle=%.3f\n",
               (unsigned long long)c->seed, c->t_trig, c->picked_dim, c->ov_picked_5d,
               c->te_ctrl[14], c->te_svd_bot[14], c->te_blind[14], c->te_oracle[14]);
        free(Q_svd); free_tfn(&base); free_schur(&S); free_ds(&ds);
    }

    double elapsed = now_sec() - t0;
    FILE *f = fopen("inv10_results.json", "w");
    assert(f);
    fprintf(f, "{\n\"meta\":{\"elapsed\":%.2f},\n", elapsed);

    fprintf(f, "\"exp10a\":[\n");
    for (int i = 0; i < na; i++) {
        Job10A *j = &j10a[i];
        fprintf(f, "%s{\"norm\":\"%s\",\"wd_mode\":\"%s\",\"wd\":%.1f,\"seed\":%llu,",
                i ? ",\n" : "", NORM_NAMES[j->nm], WD_NAMES[j->wdm], j->wd, (unsigned long long)j->seed);
        write_eval(f, &j->res);
        fprintf(f, ",\"rms_mid\":%.4f,\"rms_out\":%.4f,\"attn_ent\":%.4f,\"n_we\":%.3f,\"n_qkv\":%.3f,\"n_w1\":%.3f,\"n_wu\":%.3f",
                j->rms_mid, j->rms_out, j->attn_ent, j->n_we, j->n_qkv, j->n_w1, j->n_wu);
        if (j->want_traj) {
            fprintf(f, ",\"traj_te\":"); write_arr_d(f, j->traj_te, 9);
            fprintf(f, ",\"traj_au\":"); write_arr_d(f, j->traj_au, 9);
            fprintf(f, ",\"traj_rms\":"); write_arr_d(f, j->traj_rms, 9);
            fprintf(f, ",\"traj_ent\":"); write_arr_d(f, j->traj_ent, 9);
        }
        fprintf(f, "}");
    }
    fprintf(f, "\n],\n");

    fprintf(f, "\"exp10b\":[\n");
    for (int s = 0; s < 3; s++) {
        Job10B *j = &j10b[s];
        fprintf(f, "%s{\"seed\":%llu,\"pre_te\":%.4f,\"au_single\":%.4f,\"au_temporal\":%.4f,\"filters\":[",
                s ? ",\n" : "", (unsigned long long)j->seed, j->pre_te, j->au_single, j->au_temporal);
        const char *fn[3] = {"single_otsu", "temporal_otsu", "temporal_floored"};
        for (int m = 0; m < 3; m++) {
            fprintf(f, "%s{\"name\":\"%s\",\"prec\":%.4f,\"rec\":%.4f,\"kept\":%.4f,\"retrain_te\":%.4f}",
                    m ? "," : "", fn[m], j->prec[m], j->rec[m], j->kept[m], j->retrain_te[m]);
        }
        fprintf(f, "]}");
    }
    fprintf(f, "\n],\n");

    fprintf(f, "\"exp10c_audit\":[\n");
    for (int i = 0; i < nau; i++) {
        AuditRow *r = &aud[i];
        fprintf(f, "%s{\"group\":\"%s\",\"alpha\":%.2f,\"eta\":%.2f,\"min_sh\":%d,\"min_vt\":%d,\"seed\":%llu,\"n_comps\":%d,\"n_blocks\":%d,\"ov_top\":%.4f,\"dims\":[",
                i ? ",\n" : "", r->grp, r->alpha, r->eta, r->min_sh, r->min_vt, (unsigned long long)r->seed,
                r->n_comps, r->n_blocks, r->ov_top);
        int lim = r->n_blocks < 16 ? r->n_blocks : 16;
        for (int k = 0; k < lim; k++) fprintf(f, "%s%d", k ? "," : "", r->block_dims[k]);
        fprintf(f, "]}");
    }
    fprintf(f, "\n],\n");

    fprintf(f, "\"exp10c_cast\":[\n");
    for (int s = 0; s < 3; s++) {
        Cast10C *c = &c10[s];
        fprintf(f, "%s{\"seed\":%llu,\"t_mem\":%d,\"t_trig\":%d,\"n_blocks\":%d,\"picked_dim\":%d,"
                "\"ov_sym5d\":%.4f,\"ov_picked_5d\":%.4f,\"ov_svd_bot\":%.4f,\"s1_fracs\":",
                s ? ",\n" : "", (unsigned long long)c->seed, c->t_mem, c->t_trig, c->n_blocks, c->picked_dim,
                c->ov_sym5d, c->ov_picked_5d, c->ov_svd_bot);
        write_arr_d(f, c->s1_fracs, 5);
        fprintf(f, ",\"te\":{\"ctrl\":"); write_arr_d(f, c->te_ctrl, 15);
        fprintf(f, ",\"svd_bot_cast\":"); write_arr_d(f, c->te_svd_bot, 15);
        fprintf(f, ",\"blind_schur_cast\":"); write_arr_d(f, c->te_blind, 15);
        fprintf(f, ",\"oracle_pw_cast\":"); write_arr_d(f, c->te_oracle, 15);
        fprintf(f, "}}");
    }
    fprintf(f, "\n]}\n");
    fclose(f);
    printf("\n=== DONE in %.2fs -> inv10_results.json ===\n", elapsed);
    return 0;
}
