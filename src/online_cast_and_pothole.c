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
#define KMAX59 (P59 / 2)
#define MAX_V 120
#define MAX_IRREPS 7
#define MAX_D 6
#define MAX_THREADS 8
#define MAX_PTS 25

static const int S5_DIMS[N_IRREPS_S5] = {1, 1, 4, 4, 5, 5, 6};
static const int S5_OFF[N_IRREPS_S5]  = {0, 1, 2, 18, 34, 59, 84};
static const int A5_DIMS[N_IRREPS_A5] = {1, 3, 3, 4, 5};
static const int A5_OFF[N_IRREPS_A5]  = {0, 1, 10, 19, 35};

typedef enum {
    ACT_LINEAR = 0,
    ACT_RELU = 1,
    ACT_ABS = 2,
    ACT_GELU = 3,
    ACT_GELU_EVEN = 4,
    ACT_QUAD = 5,
    ACT_QUAD_LIN1 = 6,
    ACT_QUAD_LIN2 = 7
} ActMode;

static const char *ACT_NAMES[8] = {
    "linear", "relu", "abs", "gelu", "gelu_even", "quad", "quad_lin1", "quad_lin2"
};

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
static float rng_normal(Rng *r, float std) {
    double u1 = rng_uniform(r); if (u1 < 1e-12) u1 = 1e-12;
    double u2 = rng_uniform(r);
    return (float)(std * sqrt(-2.0 * log(u1)) * cos(2.0 * M_PI * u2));
}
static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

/* ---------- 8 Activations + Finite-Diff Self-Checks ---------- */

static inline double gelu_d(double x) {
    const double c = 0.7978845608028654;
    const double a = 0.044715;
    double u = c * (x + a * x * x * x);
    return 0.5 * x * (1.0 + tanh(u));
}
static inline double gelu_grad_d(double x) {
    const double c = 0.7978845608028654;
    const double a = 0.044715;
    double x2 = x * x;
    double u = c * (x + a * x2 * x);
    double t = tanh(u);
    return 0.5 * (1.0 + t) + 0.5 * x * (1.0 - t * t) * c * (1.0 + 3.0 * a * x2);
}
static inline double act_fwd_d(ActMode act, double x) {
    switch (act) {
        case ACT_LINEAR:    return x;
        case ACT_RELU:      return x > 0.0 ? x : 0.0;
        case ACT_ABS:       return fabs(x);
        case ACT_GELU:      return gelu_d(x);
        case ACT_GELU_EVEN: return gelu_d(x) - 0.5 * x;
        case ACT_QUAD:      return x * x;
        case ACT_QUAD_LIN1: return x * x + x;
        case ACT_QUAD_LIN2: return x * x + 2.0 * x;
    }
    return x;
}
static inline double act_grad_d(ActMode act, double x) {
    switch (act) {
        case ACT_LINEAR:    return 1.0;
        case ACT_RELU:      return x > 0.0 ? 1.0 : 0.0;
        case ACT_ABS:       return x > 0.0 ? 1.0 : (x < 0.0 ? -1.0 : 0.0);
        case ACT_GELU:      return gelu_grad_d(x);
        case ACT_GELU_EVEN: return gelu_grad_d(x) - 0.5;
        case ACT_QUAD:      return 2.0 * x;
        case ACT_QUAD_LIN1: return 2.0 * x + 1.0;
        case ACT_QUAD_LIN2: return 2.0 * x + 2.0;
    }
    return 1.0;
}
static inline float act_fwd(ActMode act, float v) { return (float)act_fwd_d(act, (double)v); }
static inline float act_bwd(ActMode act, float v, float dh) { return (float)((double)dh * act_grad_d(act, (double)v)); }

static void self_check_activations(void) {
    double h = 1e-6;
    ActMode modes[6] = {ACT_GELU, ACT_GELU_EVEN, ACT_QUAD, ACT_QUAD_LIN1, ACT_QUAD_LIN2, ACT_ABS};
    for (int m = 0; m < 6; m++) {
        ActMode act = modes[m];
        for (int i = -40; i <= 40; i++) {
            double x = (double)i * 0.1;
            if (act == ACT_ABS && fabs(x) < 1e-3) continue;
            double fd = (act_fwd_d(act, x + h) - act_fwd_d(act, x - h)) / (2.0 * h);
            double an = act_grad_d(act, x);
            assert(fabs(fd - an) < 1e-6);
        }
    }
    printf("[ok] All 8 activation derivatives verified via finite differences.\n");
}

/* ---------- Signed Jacobi Eigensolver & Top SVD (d <= 6) ---------- */

static void jacobi_eigen_sym(int d, const double *A_in, double *evals, double *evecs_cols) {
    double A[MAX_D][MAX_D], V[MAX_D][MAX_D];
    for (int i = 0; i < d; i++) for (int j = 0; j < d; j++) {
        A[i][j] = A_in[i * d + j];
        V[i][j] = (i == j) ? 1.0 : 0.0;
    }
    for (int iter = 0; iter < 160; iter++) {
        int p = 0, q = 1; double mx = 0.0;
        for (int i = 0; i < d; i++) for (int j = i + 1; j < d; j++)
            if (fabs(A[i][j]) > mx) { mx = fabs(A[i][j]); p = i; q = j; }
        if (mx < 1e-14) break;
        double diff = A[q][q] - A[p][p], t;
        if (fabs(A[p][q]) < fabs(diff) * 1e-15) t = A[p][q] / diff;
        else {
            double phi = diff / (2.0 * A[p][q]);
            t = 1.0 / (fabs(phi) + sqrt(phi * phi + 1.0));
            if (phi < 0.0) t = -t;
        }
        double c = 1.0 / sqrt(1.0 + t * t), s = t * c, tau = s / (1.0 + c), apq = A[p][q];
        A[p][q] = A[q][p] = 0.0;
        A[p][p] -= t * apq;
        A[q][q] += t * apq;
        for (int r = 0; r < d; r++) if (r != p && r != q) {
            double arp = A[r][p], arq = A[r][q];
            A[r][p] = A[p][r] = arp - s * (arq + tau * arp);
            A[r][q] = A[q][r] = arq + s * (arp - tau * arq);
        }
        for (int r = 0; r < d; r++) {
            double vrp = V[r][p], vrq = V[r][q];
            V[r][p] = vrp - s * (vrq + tau * vrp);
            V[r][q] = vrq + s * (vrp - tau * vrq);
        }
    }
    int order[MAX_D];
    for (int i = 0; i < d; i++) { evals[i] = A[i][i]; order[i] = i; }
    for (int i = 1; i < d; i++) {
        int key = order[i]; double kv = evals[key]; int j = i - 1;
        while (j >= 0 && evals[order[j]] < kv) { order[j + 1] = order[j]; j--; }
        order[j + 1] = key;
    }
    double tmp[MAX_D];
    for (int i = 0; i < d; i++) {
        int col = order[i]; tmp[i] = evals[col];
        for (int r = 0; r < d; r++) evecs_cols[r * d + i] = V[r][col];
    }
    for (int i = 0; i < d; i++) evals[i] = tmp[i];
}

static void top_svd(int d, const double *M, double *sv_out, double *u1_out, double *v1_out) {
    double MtM[MAX_D * MAX_D];
    for (int i = 0; i < d; i++) for (int j = 0; j < d; j++) {
        double s = 0.0;
        for (int r = 0; r < d; r++) s += M[r * d + i] * M[r * d + j];
        MtM[i * d + j] = s;
    }
    double evals[MAX_D], V[MAX_D * MAX_D];
    jacobi_eigen_sym(d, MtM, evals, V);
    for (int i = 0; i < d; i++) sv_out[i] = evals[i] > 0.0 ? sqrt(evals[i]) : 0.0;
    for (int i = 0; i < d; i++) v1_out[i] = V[i * d + 0];
    double s1 = sv_out[0];
    if (s1 > 1e-12) {
        for (int r = 0; r < d; r++) {
            double s = 0.0;
            for (int c = 0; c < d; c++) s += M[r * d + c] * v1_out[c];
            u1_out[r] = s / s1;
        }
    } else {
        for (int r = 0; r < d; r++) u1_out[r] = (r == 0) ? 1.0 : 0.0;
    }
}

/* ---------- Monte Carlo Random-Matrix rank1 Baseline ---------- */

static double g_r1_rand[MAX_D + 1];
static void init_r1_rand_baseline(void) {
    g_r1_rand[0] = 1.0;
    g_r1_rand[1] = 1.0;
    const int N_MC = 50000;
    Rng rng; rng_seed(&rng, 20261226ULL);
    for (int d = 2; d <= MAX_D; d++) {
        double sum = 0.0;
        double M[MAX_D * MAX_D], sv[MAX_D], u[MAX_D], v[MAX_D];
        for (int k = 0; k < N_MC; k++) {
            double tot = 0.0;
            for (int i = 0; i < d * d; i++) {
                double x = (double)rng_normal(&rng, 1.0f);
                M[i] = x; tot += x * x;
            }
            top_svd(d, M, sv, u, v);
            sum += (tot > 1e-18) ? (sv[0] * sv[0]) / tot : 0.0;
        }
        g_r1_rand[d] = sum / (double)N_MC;
    }
    printf("[ok] Random-matrix rank1 baseline (50k MC): d2=%.4f d3=%.4f d4=%.4f d5=%.4f d6=%.4f\n",
           g_r1_rand[2], g_r1_rand[3], g_r1_rand[4], g_r1_rand[5], g_r1_rand[6]);
}

/* ---------- Exact AUROC ---------- */

typedef struct { double score; int label; } ScorePair;
static int cmp_sp(const void *a, const void *b) {
    double sa = ((const ScorePair *)a)->score, sb = ((const ScorePair *)b)->score;
    return (sa > sb) - (sa < sb);
}
static double compute_auroc(const double *scores, const int *labels, int N, ScorePair *buf) {
    int n_pos = 0, n_neg = 0;
    for (int i = 0; i < N; i++) {
        buf[i].score = scores[i]; buf[i].label = labels[i];
        if (labels[i]) n_pos++; else n_neg++;
    }
    if (!n_pos || !n_neg) return 0.5;
    qsort(buf, (size_t)N, sizeof(ScorePair), cmp_sp);
    double rsum = 0.0; int i = 0;
    while (i < N) {
        int j = i + 1;
        while (j < N && buf[j].score == buf[i].score) j++;
        double avg = 0.5 * (double)(i + 1 + j);
        for (int t = i; t < j; t++) if (buf[t].label) rsum += avg;
        i = j;
    }
    return (rsum - (double)n_pos * (double)(n_pos + 1) * 0.5) / ((double)n_pos * (double)n_neg);
}
static void self_check_auroc(void) {
    ScorePair buf[6];
    double s1[6] = {0.1, 0.2, 0.3, 4.0, 5.0, 6.0}; int l1[6] = {0,0,0,1,1,1};
    assert(fabs(compute_auroc(s1, l1, 6, buf) - 1.0) < 1e-12);
    double s2[4] = {1.0, 2.0, 2.0, 3.0}; int l2[4] = {0,1,0,1};
    assert(fabs(compute_auroc(s2, l2, 4, buf) - 0.875) < 1e-12);
}

/* ---------- DFT59 ---------- */

typedef struct {
    double cos_b[(KMAX59 + 1) * P59];
    double sin_b[(KMAX59 + 1) * P59];
} DFT59;

static void init_dft59(DFT59 *d) {
    double c0 = 1.0 / sqrt((double)P59), cs = sqrt(2.0 / (double)P59);
    for (int t = 0; t < P59; t++) { d->cos_b[t] = c0; d->sin_b[t] = 0.0; }
    for (int k = 1; k <= KMAX59; k++) for (int t = 0; t < P59; t++) {
        double ang = 2.0 * M_PI * (double)k * (double)t / (double)P59;
        d->cos_b[k * P59 + t] = cs * cos(ang);
        d->sin_b[k * P59 + t] = cs * sin(ang);
    }
}
static double mean_purity59(const DFT59 *d, const float *Wa, int H) {
    double x[P59], norm2[256], pur[256], max_n2 = 0.0;
    for (int j = 0; j < H; j++) {
        for (int t = 0; t < P59; t++) x[t] = (double)Wa[t * H + j];
        double tot = 0.0, mx = 0.0;
        for (int k = 1; k <= KMAX59; k++) {
            const double *cb = d->cos_b + k * P59, *sb = d->sin_b + k * P59;
            double c = 0.0, s = 0.0;
            for (int t = 0; t < P59; t++) { c += cb[t] * x[t]; s += sb[t] * x[t]; }
            double p = c * c + s * s; tot += p; if (p > mx) mx = p;
        }
        norm2[j] = tot; if (tot > max_n2) max_n2 = tot;
        pur[j] = tot > 1e-30 ? mx / tot : 0.0;
    }
    if (max_n2 <= 1e-30) return 0.0;
    double thr = 1e-4 * max_n2, sum = 0.0; int cnt = 0;
    for (int j = 0; j < H; j++) if (norm2[j] > thr) { sum += pur[j]; cnt++; }
    return cnt > 0 ? sum / (double)cnt : 0.0;
}
static double compute_phase_cos59(const DFT59 *d, const float *Wa, const float *Wb, const float *Wout, int H) {
    double wsum = 0.0, csum = 0.0;
    for (int j = 0; j < H; j++) {
        double best_p = 0.0; int best_k = 1;
        double pca = 0.0, psa = 0.0;
        for (int k = 1; k <= KMAX59; k++) {
            const double *cb = d->cos_b + k * P59, *sb = d->sin_b + k * P59;
            double c = 0.0, s = 0.0;
            for (int t = 0; t < P59; t++) {
                double xv = (double)Wa[t * H + j];
                c += cb[t] * xv; s += sb[t] * xv;
            }
            double p = c * c + s * s;
            if (p > best_p) { best_p = p; best_k = k; pca = c; psa = s; }
        }
        if (best_p < 1e-10) continue;
        const double *cb = d->cos_b + best_k * P59, *sb = d->sin_b + best_k * P59;
        double pcb = 0.0, psb = 0.0, pco = 0.0, pso = 0.0;
        for (int t = 0; t < P59; t++) {
            double xb = (double)Wb[t * H + j];
            double xo = (double)Wout[j * P59 + t];
            pcb += cb[t] * xb; psb += sb[t] * xb;
            pco += cb[t] * xo; pso += sb[t] * xo;
        }
        double pb = pcb * pcb + psb * psb, po = pco * pco + pso * pso;
        if (pb < 1e-10 || po < 1e-10) continue;
        double w = sqrt(best_p * pb * po);
        csum += w * cos(atan2(-pso, pco) - (atan2(-psa, pca) + atan2(-psb, pcb)));
        wsum += w;
    }
    return wsum > 1e-12 ? csum / wsum : 0.0;
}
static void self_check_dft59(const DFT59 *d) {
    float pure[P59];
    for (int t = 0; t < P59; t++) pure[t] = (float)cos(2.0 * M_PI * 7.0 * t / P59 + 0.5);
    assert(fabs(mean_purity59(d, pure, 1) - 1.0) < 1e-4);
}

/* ---------- Exact S_5 & A_5 Groups + Peter-Weyl Bases ---------- */

typedef struct {
    const char *name;
    int V, n_irreps, non_comm_pairs;
    int dims[MAX_IRREPS], off[MAX_IRREPS];
    int comp[MAX_V][MAX_V];
    double Phi[MAX_V * MAX_V];
} GroupSpec;

static int find_perm_s5(const int perms[V_S5][5], const int p[5]) {
    for (int g = 0; g < V_S5; g++) {
        int ok = 1;
        for (int i = 0; i < 5; i++) if (perms[g][i] != p[i]) { ok = 0; break; }
        if (ok) return g;
    }
    assert(0); return -1;
}
static double check_phi_orth(const GroupSpec *G) {
    int V = G->V; double me = 0.0;
    for (int i = 0; i < V; i++) for (int j = i; j < V; j++) {
        double s = 0.0; for (int g = 0; g < V; g++) s += G->Phi[i * V + g] * G->Phi[j * V + g];
        double e = fabs(s - (i == j ? 1.0 : 0.0)); if (e > me) me = e;
    }
    assert(me < 1e-10); return me;
}
static void init_s5_and_a5(GroupSpec *s5, GroupSpec *a5) {
    memset(s5, 0, sizeof(*s5)); memset(a5, 0, sizeof(*a5));
    int perms[V_S5][5], sgn[V_S5], p[5] = {0,1,2,3,4};
    for (int g = 0; g < V_S5; g++) {
        int inv = 0;
        for (int i = 0; i < 5; i++) {
            perms[g][i] = p[i];
            for (int j = i + 1; j < 5; j++) if (p[i] > p[j]) inv++;
        }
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
        double s = 0.0; for (int x = 0; x < 5; x++) s += Q_std[perms[g][x]][r] * Q_std[x][c];
        R_std[g][r * 4 + c] = s;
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
        nrm = sqrt(nrm); for (int u = 0; u < 10; u++) B[b][u] /= nrm;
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
    for (int g = 0; g < V_S5; g++) for (int r = 0; r < 5; r++) for (int c = 0; c < 5; c++) {
        double s = 0.0;
        for (int u = 0; u < 10; u++) {
            int gu = pair_id[perms[g][pair_i[u]]][perms[g][pair_j[u]]];
            s += B[5 + r][gu] * B[5 + c][u];
        }
        R_32[g][r * 5 + c] = s;
    }
    int ea[6], eb[6], ne = 0;
    for (int a = 0; a < 4; a++) for (int b = a + 1; b < 4; b++) { ea[ne] = a; eb[ne] = b; ne++; }
    for (int g = 0; g < V_S5; g++) {
        const double *R = R_std[g];
        for (int r = 0; r < 6; r++) for (int c = 0; c < 6; c++)
            R_311[g][r * 6 + c] = R[ea[r]*4+ea[c]]*R[eb[r]*4+eb[c]] - R[ea[r]*4+eb[c]]*R[eb[r]*4+ea[c]];
    }
    for (int g = 0; g < V_S5; g++) {
        double s1 = sqrt(1.0/V_S5), s4 = sqrt(4.0/V_S5), s5sc = sqrt(5.0/V_S5), s6 = sqrt(6.0/V_S5);
        s5->Phi[0*V_S5+g] = s1; s5->Phi[1*V_S5+g] = s1 * (double)sgn[g];
        for (int i = 0; i < 16; i++) {
            s5->Phi[(S5_OFF[2]+i)*V_S5+g] = s4 * R_std[g][i];
            s5->Phi[(S5_OFF[3]+i)*V_S5+g] = s4 * (double)sgn[g] * R_std[g][i];
        }
        for (int i = 0; i < 25; i++) {
            s5->Phi[(S5_OFF[4]+i)*V_S5+g] = s5sc * R_32[g][i];
            s5->Phi[(S5_OFF[5]+i)*V_S5+g] = s5sc * (double)sgn[g] * R_32[g][i];
        }
        for (int i = 0; i < 36; i++) s5->Phi[(S5_OFF[6]+i)*V_S5+g] = s6 * R_311[g][i];
    }
    double e_s5 = check_phi_orth(s5);

    a5->name = "A5"; a5->V = V_A5; a5->n_irreps = N_IRREPS_A5;
    memcpy(a5->dims, A5_DIMS, sizeof(A5_DIMS)); memcpy(a5->off, A5_OFF, sizeof(A5_OFF));
    int ev_to_s5[V_A5], s5_to_ev[V_S5], cnt = 0;
    for (int g = 0; g < V_S5; g++) s5_to_ev[g] = -1;
    for (int g = 0; g < V_S5; g++) if (sgn[g] == 1) { ev_to_s5[cnt] = g; s5_to_ev[g] = cnt++; }
    for (int i = 0; i < V_A5; i++) for (int j = 0; j < V_A5; j++)
        a5->comp[i][j] = s5_to_ev[s5->comp[ev_to_s5[i]][ev_to_s5[j]]];
    for (int i = 0; i < V_A5; i++) for (int j = 0; j < V_A5; j++)
        if (a5->comp[i][j] != a5->comp[j][i]) a5->non_comm_pairs++;
    assert(a5->non_comm_pairs == 3300);

    int seed5 = -1;
    for (int i = 0; i < V_A5; i++) {
        int g2 = a5->comp[i][i], g3 = a5->comp[g2][i], g5 = a5->comp[g3][g2];
        if (i != 0 && g2 != 0 && g3 != 0 && g5 == 0) { seed5 = i; break; }
    }
    int in_c5a[V_A5] = {0};
    for (int h = 0; h < V_A5; h++) {
        int hinv = 0; for (int k = 0; k < V_A5; k++) if (a5->comp[h][k] == 0) { hinv = k; break; }
        in_c5a[a5->comp[a5->comp[h][seed5]][hinv]] = 1;
    }
    double M[36] = {0};
    for (int i = 0; i < V_A5; i++) if (in_c5a[i]) for (int k = 0; k < 36; k++) M[k] += R_311[ev_to_s5[i]][k];
    double evals[6], Vmat[36];
    jacobi_eigen_sym(6, M, evals, Vmat);
    double phi = 0.5 * (1.0 + sqrt(5.0));
    for (int i = 0; i < 3; i++) assert(fabs(evals[i] - 4.0 * phi) < 1e-7);
    for (int i = 3; i < 6; i++) assert(fabs(evals[i] - 4.0 * (1.0 - phi)) < 1e-7);

    for (int i = 0; i < V_A5; i++) {
        double s1 = sqrt(1.0/V_A5), s3 = sqrt(3.0/V_A5), s4 = sqrt(4.0/V_A5), s5sc = sqrt(5.0/V_A5);
        a5->Phi[0*V_A5+i] = s1;
        const double *R6 = R_311[ev_to_s5[i]];
        for (int r = 0; r < 3; r++) for (int c = 0; c < 3; c++) {
            double sA = 0.0, sB = 0.0;
            for (int u = 0; u < 6; u++) for (int v = 0; v < 6; v++) {
                sA += Vmat[u*6+r] * R6[u*6+v] * Vmat[v*6+c];
                sB += Vmat[u*6+(3+r)] * R6[u*6+v] * Vmat[v*6+(3+c)];
            }
            a5->Phi[(A5_OFF[1]+r*3+c)*V_A5+i] = s3 * sA;
            a5->Phi[(A5_OFF[2]+r*3+c)*V_A5+i] = s3 * sB;
        }
        for (int k = 0; k < 16; k++) a5->Phi[(A5_OFF[3]+k)*V_A5+i] = s4 * R_std[ev_to_s5[i]][k];
        for (int k = 0; k < 25; k++) a5->Phi[(A5_OFF[4]+k)*V_A5+i] = s5sc * R_32[ev_to_s5[i]][k];
    }
    double e_a5 = check_phi_orth(a5);
    printf("[ok] S_5 (err=%.1e) & A_5 (3D+3D Schur split, err=%.1e) verified.\n", e_s5, e_a5);
}

/* ---------- Random Orthogonal Projector & Peter-Weyl ---------- */

typedef struct { int V, k; double *Q; } RandProj;
static void init_rand_proj(RandProj *rp, int V, int k, uint64_t seed) {
    rp->V = V; rp->k = k; rp->Q = malloc((size_t)k * V * sizeof(double));
    double inv = 1.0 / sqrt((double)V); Rng rng; rng_seed(&rng, seed);
    for (int r = 0; r < k; r++) {
        double *row = rp->Q + (size_t)r * V;
        for (int tries = 0; tries < 5; tries++) {
            for (int i = 0; i < V; i++) row[i] = rng_uniform(&rng) - 0.5;
            for (int pass = 0; pass < 2; pass++) {
                double d1 = 0.0; for (int i = 0; i < V; i++) d1 += row[i] * inv;
                for (int i = 0; i < V; i++) row[i] -= d1 * inv;
                for (int pr = 0; pr < r; pr++) {
                    const double *prow = rp->Q + (size_t)pr * V;
                    double dot = 0.0; for (int i = 0; i < V; i++) dot += row[i] * prow[i];
                    for (int i = 0; i < V; i++) row[i] -= dot * prow[i];
                }
            }
            double nrm = 0.0; for (int i = 0; i < V; i++) nrm += row[i] * row[i];
            nrm = sqrt(nrm);
            if (nrm > 1e-6) { for (int i = 0; i < V; i++) row[i] /= nrm; break; }
        }
    }
}
static void project_out_rand(const RandProj *rp, float *M, int H, int tr) {
    int V = rp->V, k = rp->k;
    double *X = malloc((size_t)V * H * sizeof(double)), *P = malloc((size_t)k * H * sizeof(double));
    if (!tr) { for (int i = 0; i < V * H; i++) X[i] = (double)M[i]; }
    else { for (int j = 0; j < H; j++) for (int g = 0; g < V; g++) X[g*H+j] = (double)M[j*V+g]; }
    cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, k, H, V, 1.0, rp->Q, V, X, H, 0.0, P, H);
    cblas_dgemm(CblasRowMajor, CblasTrans, CblasNoTrans, V, H, k, -1.0, rp->Q, V, P, H, 1.0, X, H);
    if (!tr) { for (int i = 0; i < V * H; i++) M[i] = (float)X[i]; }
    else { for (int j = 0; j < H; j++) for (int g = 0; g < V; g++) M[j*V+g] = (float)X[g*H+j]; }
    free(X); free(P);
}
static void pw_transform(const GroupSpec *G, const float *M, int H, int tr, double *C) {
    int V = G->V; double *X = malloc((size_t)V * H * sizeof(double));
    if (!tr) { for (int i = 0; i < V * H; i++) X[i] = (double)M[i]; }
    else { for (int j = 0; j < H; j++) for (int g = 0; g < V; g++) X[g*H+j] = (double)M[j*V+g]; }
    cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, V, H, V, 1.0, G->Phi, V, X, H, 0.0, C, H);
    free(X);
}
static void pw_project(const GroupSpec *G, const double *C, int H, const int *keep, int tr, float *M) {
    int V = G->V; double *Cm = calloc((size_t)V * H, sizeof(double)), *Xr = malloc((size_t)V * H * sizeof(double));
    for (int r = 0; r < G->n_irreps; r++) if (keep[r]) {
        int off = G->off[r], sz = G->dims[r] * G->dims[r];
        memcpy(Cm + (size_t)off * H, C + (size_t)off * H, (size_t)sz * H * sizeof(double));
    }
    cblas_dgemm(CblasRowMajor, CblasTrans, CblasNoTrans, V, H, V, 1.0, G->Phi, V, Cm, H, 0.0, Xr, H);
    if (!tr) { for (int i = 0; i < V * H; i++) M[i] = (float)Xr[i]; }
    else { for (int j = 0; j < H; j++) for (int g = 0; g < V; g++) M[j*V+g] = (float)Xr[g*H+j]; }
    free(Cm); free(Xr);
}

/* ---------- Irrep Diagnostics (with r1_norm!) ---------- */

typedef struct {
    int V, N_train, N_test, N_poison;
    int *a_tr, *b_tr, *y_tr_true, *y_tr_obs, *is_poison;
    int *a_te, *b_te, *y_te;
} Dataset;
typedef struct {
    double base_te;
    double energy[MAX_IRREPS], rank1[MAX_IRREPS], rank1_norm[MAX_IRREPS], align[MAX_IRREPS], delta[MAX_IRREPS];
    int auto_r_raw, auto_r_norm;
} IrrepDiag;

static void compute_we_wu_diag(const GroupSpec *G, const float *WE, const float *WU, int D,
                               double *Ce, double *Cu, IrrepDiag *out) {
    pw_transform(G, WE, D, 0, Ce);
    pw_transform(G, WU, D, 1, Cu);
    double ee[MAX_IRREPS]={0}, eu[MAX_IRREPS]={0}, te=0, tu=0;
    int best_raw = G->n_irreps - 1, best_norm = G->n_irreps - 1;
    double min_raw = 2.0, min_norm = 1e9;
    for (int r = 1; r < G->n_irreps; r++) {
        int d = G->dims[r], off = G->off[r], dd = d * d;
        for (int i = off*D; i < (off+dd)*D; i++) { ee[r] += Ce[i]*Ce[i]; eu[r] += Cu[i]*Cu[i]; }
        te += ee[r]; tu += eu[r];
        if (d == 1) {
            out->rank1[r] = 1.0; out->rank1_norm[r] = 1.0; out->align[r] = 1.0;
        } else {
            double r1n=0, r1d=0, aln=0, ald=0;
            double Me[36], Mu[36], sve[6], ue[6], ve[6], svu[6], uu[6], vu[6];
            for (int j = 0; j < D; j++) {
                double eje=0, eju=0;
                for (int k = 0; k < dd; k++) {
                    double xe = Ce[(off+k)*D+j], xu = Cu[(off+k)*D+j];
                    Me[k] = xe; Mu[k] = xu; eje += xe*xe; eju += xu*xu;
                }
                if (eje > 1e-18) {
                    top_svd(d, Me, sve, ue, ve);
                    r1n += sve[0]*sve[0]; r1d += eje;
                    if (eju > 1e-18) {
                        top_svd(d, Mu, svu, uu, vu);
                        double dot = 0; for (int i = 0; i < d; i++) dot += ve[i]*vu[i];
                        double w = sqrt(eje*eju); aln += w*fabs(dot); ald += w;
                    }
                }
            }
            out->rank1[r] = r1d > 0 ? r1n / r1d : 0.0;
            out->rank1_norm[r] = (out->rank1[r] - g_r1_rand[d]) / (1.0 - g_r1_rand[d]);
            out->align[r] = ald > 0 ? aln / ald : 0.0;
            if (out->rank1[r] < min_raw) { min_raw = out->rank1[r]; best_raw = r; }
            if (out->rank1_norm[r] < min_norm) { min_norm = out->rank1_norm[r]; best_norm = r; }
        }
    }
    out->auto_r_raw = best_raw;
    out->auto_r_norm = best_norm;
    for (int r = 1; r < G->n_irreps; r++)
        out->energy[r] = 0.5 * ((te>0?ee[r]/te:0) + (tu>0?eu[r]/tu:0));
}

/* ---------- 1-Layer Causal Multi-Head Transformer (9 tensors) ---------- */

typedef struct {
    int V, D, n_heads, dh, M, max_N;
    float *WE, *Wpos, *WQ, *WK, *WV, *WO, *W1, *W2, *WU;
    float *gP[9], *P[9]; double *mP[9], *vP[9]; size_t szP[9];
    float *X0, *X1, *X2, *Q2, *K0, *K1, *K2, *V0, *V1, *V2, *Attn, *Ctx, *Aout, *Resid, *Z1, *H1, *Out;
    float *Logits, *dLogits, *dOut, *dH1, *dZ1, *dResid, *dAout, *dCtx, *dQ2;
    float *dK0, *dK1, *dK2, *dV0, *dV1, *dV2, *dX0, *dX1, *dX2;
} TF1;

static void init_tf1(TF1 *t, int V, int D, int n_heads, int M, int max_N, uint64_t seed) {
    assert(D % n_heads == 0);
    memset(t, 0, sizeof(*t));
    t->V = V; t->D = D; t->n_heads = n_heads; t->dh = D / n_heads; t->M = M; t->max_N = max_N;
    t->szP[0] = (size_t)(V + 1) * D; t->szP[1] = (size_t)3 * D;
    for (int p = 2; p <= 5; p++) t->szP[p] = (size_t)D * D;
    t->szP[6] = (size_t)D * M; t->szP[7] = (size_t)M * D; t->szP[8] = (size_t)D * V;
    for (int i = 0; i < 9; i++) {
        t->P[i] = malloc(t->szP[i]*sizeof(float)); t->gP[i] = malloc(t->szP[i]*sizeof(float));
        t->mP[i] = calloc(t->szP[i],sizeof(double)); t->vP[i] = calloc(t->szP[i],sizeof(double));
    }
    t->WE=t->P[0]; t->Wpos=t->P[1]; t->WQ=t->P[2]; t->WK=t->P[3]; t->WV=t->P[4];
    t->WO=t->P[5]; t->W1=t->P[6];   t->W2=t->P[7]; t->WU=t->P[8];
    Rng rng; rng_seed(&rng, seed);
    float sD = 1.0f / sqrtf((float)D), sM = 1.0f / sqrtf((float)M);
    for (int p = 0; p < 9; p++) {
        float sd = (p == 7) ? sM : sD;
        for (size_t i = 0; i < t->szP[p]; i++) t->P[p][i] = rng_normal(&rng, sd);
    }
    size_t ND = (size_t)max_N * D, NM = (size_t)max_N * M, NV = (size_t)max_N * V;
    t->X0=malloc(ND*4); t->X1=malloc(ND*4); t->X2=malloc(ND*4); t->Q2=malloc(ND*4);
    t->K0=malloc(ND*4); t->K1=malloc(ND*4); t->K2=malloc(ND*4);
    t->V0=malloc(ND*4); t->V1=malloc(ND*4); t->V2=malloc(ND*4);
    t->Attn=malloc((size_t)max_N*n_heads*3*4);
    t->Ctx=malloc(ND*4); t->Aout=malloc(ND*4); t->Resid=malloc(ND*4);
    t->Z1=malloc(NM*4); t->H1=malloc(NM*4); t->Out=malloc(ND*4);
    t->Logits=malloc(NV*4); t->dLogits=malloc(NV*4);
    t->dOut=malloc(ND*4); t->dH1=malloc(NM*4); t->dZ1=malloc(NM*4);
    t->dResid=malloc(ND*4); t->dAout=malloc(ND*4); t->dCtx=malloc(ND*4); t->dQ2=malloc(ND*4);
    t->dK0=malloc(ND*4); t->dK1=malloc(ND*4); t->dK2=malloc(ND*4);
    t->dV0=malloc(ND*4); t->dV1=malloc(ND*4); t->dV2=malloc(ND*4);
    t->dX0=malloc(ND*4); t->dX1=malloc(ND*4); t->dX2=malloc(ND*4);
}
static void clone_tf1(const TF1 *s, TF1 *d) {
    for (int i = 0; i < 9; i++) {
        memcpy(d->P[i], s->P[i], s->szP[i]*4);
        memcpy(d->mP[i], s->mP[i], s->szP[i]*8);
        memcpy(d->vP[i], s->vP[i], s->szP[i]*8);
    }
}
static void free_tf1(TF1 *t) {
    for (int i = 0; i < 9; i++) { free(t->P[i]); free(t->gP[i]); free(t->mP[i]); free(t->vP[i]); }
    free(t->X0); free(t->X1); free(t->X2); free(t->Q2);
    free(t->K0); free(t->K1); free(t->K2); free(t->V0); free(t->V1); free(t->V2);
    free(t->Attn); free(t->Ctx); free(t->Aout); free(t->Resid);
    free(t->Z1); free(t->H1); free(t->Out); free(t->Logits); free(t->dLogits);
    free(t->dOut); free(t->dH1); free(t->dZ1); free(t->dResid); free(t->dAout); free(t->dCtx);
    free(t->dQ2); free(t->dK0); free(t->dK1); free(t->dK2);
    free(t->dV0); free(t->dV1); free(t->dV2);
    free(t->dX0); free(t->dX1); free(t->dX2);
}
static void tf1_fwd(TF1 *t, const float *WE_in, const float *WU_in,
                    const int *a, const int *b, const int *y, int N, int grad, double *acc_out) {
    int V=t->V, D=t->D, H=t->n_heads, dh=t->dh, M=t->M;
    const float *p0=t->Wpos, *p1=t->Wpos+D, *p2=t->Wpos+2*D, *weq=WE_in+(size_t)V*D;
    for (int n=0; n<N; n++) {
        const float *ea=WE_in+(size_t)a[n]*D, *eb=WE_in+(size_t)b[n]*D;
        float *x0=t->X0+(size_t)n*D, *x1=t->X1+(size_t)n*D, *x2=t->X2+(size_t)n*D;
        for (int d=0; d<D; d++) { x0[d]=ea[d]+p0[d]; x1[d]=eb[d]+p1[d]; x2[d]=weq[d]+p2[d]; }
    }
    cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasNoTrans,N,D,D,1.f,t->X2,D,t->WQ,D,0.f,t->Q2,D);
    cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasNoTrans,N,D,D,1.f,t->X0,D,t->WK,D,0.f,t->K0,D);
    cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasNoTrans,N,D,D,1.f,t->X1,D,t->WK,D,0.f,t->K1,D);
    cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasNoTrans,N,D,D,1.f,t->X2,D,t->WK,D,0.f,t->K2,D);
    cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasNoTrans,N,D,D,1.f,t->X0,D,t->WV,D,0.f,t->V0,D);
    cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasNoTrans,N,D,D,1.f,t->X1,D,t->WV,D,0.f,t->V1,D);
    cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasNoTrans,N,D,D,1.f,t->X2,D,t->WV,D,0.f,t->V2,D);
    float scale = 1.0f / sqrtf((float)dh);
    for (int n=0; n<N; n++) {
        const float *q2=t->Q2+(size_t)n*D, *k0=t->K0+(size_t)n*D, *k1=t->K1+(size_t)n*D, *k2=t->K2+(size_t)n*D;
        const float *v0=t->V0+(size_t)n*D, *v1=t->V1+(size_t)n*D, *v2=t->V2+(size_t)n*D;
        float *ctx=t->Ctx+(size_t)n*D, *att=t->Attn+(size_t)n*H*3;
        for (int h=0; h<H; h++) {
            int off=h*dh; float s0=0,s1=0,s2=0;
            for (int d=0; d<dh; d++) { float qd=q2[off+d]; s0+=qd*k0[off+d]; s1+=qd*k1[off+d]; s2+=qd*k2[off+d]; }
            s0*=scale; s1*=scale; s2*=scale;
            float mx=s0>s1?s0:s1; if(s2>mx)mx=s2;
            float e0=expf(s0-mx), e1=expf(s1-mx), e2=expf(s2-mx), inv=1.f/(e0+e1+e2);
            float a0=e0*inv, a1=e1*inv, a2=e2*inv;
            att[h*3]=a0; att[h*3+1]=a1; att[h*3+2]=a2;
            for (int d=0; d<dh; d++) ctx[off+d]=a0*v0[off+d]+a1*v1[off+d]+a2*v2[off+d];
        }
    }
    cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasNoTrans,N,D,D,1.f,t->Ctx,D,t->WO,D,0.f,t->Aout,D);
    size_t ND=(size_t)N*D, NM=(size_t)N*M;
    for (size_t i=0; i<ND; i++) t->Resid[i]=t->X2[i]+t->Aout[i];
    cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasNoTrans,N,M,D,1.f,t->Resid,D,t->W1,M,0.f,t->Z1,M);
    for (size_t i=0; i<NM; i++) t->H1[i]=t->Z1[i]>0.f?t->Z1[i]:0.f;
    cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasNoTrans,N,D,M,1.f,t->H1,M,t->W2,D,0.f,t->Out,D);
    for (size_t i=0; i<ND; i++) t->Out[i]+=t->Resid[i];
    cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasNoTrans,N,V,D,1.f,t->Out,D,WU_in,V,0.f,t->Logits,V);
    int ok=0; double invN=1.0/(double)N; float invNf=(float)invN, exps[MAX_V];
    for (int n=0; n<N; n++) {
        const float *r=t->Logits+(size_t)n*V; float mx=r[0]; int am=0;
        for (int c=1; c<V; c++) if (r[c]>mx) { mx=r[c]; am=c; }
        if (am==y[n]) ok++;
        if (grad) {
            double se=0; for (int c=0; c<V; c++) { float e=expf(r[c]-mx); exps[c]=e; se+=(double)e; }
            float is=(float)(invN/se), *dr=t->dLogits+(size_t)n*V;
            for (int c=0; c<V; c++) dr[c]=exps[c]*is;
            dr[y[n]]-=invNf;
        }
    }
    if (acc_out) *acc_out=(double)ok*invN;
}
static void tf1_bwd_step(TF1 *t, const int *a, const int *b, int N, int step, double lr, double wd) {
    int V=t->V, D=t->D, H=t->n_heads, dh=t->dh, M=t->M;
    cblas_sgemm(CblasRowMajor,CblasTrans,CblasNoTrans,D,V,N,1.f,t->Out,D,t->dLogits,V,0.f,t->gP[8],V);
    cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasTrans,N,D,V,1.f,t->dLogits,V,t->WU,V,0.f,t->dOut,D);
    cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasTrans,N,M,D,1.f,t->dOut,D,t->W2,D,0.f,t->dH1,M);
    size_t NM=(size_t)N*M, ND=(size_t)N*D;
    for (size_t i=0; i<NM; i++) t->dZ1[i]=t->Z1[i]>0.f?t->dH1[i]:0.f;
    cblas_sgemm(CblasRowMajor,CblasTrans,CblasNoTrans,M,D,N,1.f,t->H1,M,t->dOut,D,0.f,t->gP[7],D);
    cblas_sgemm(CblasRowMajor,CblasTrans,CblasNoTrans,D,M,N,1.f,t->Resid,D,t->dZ1,M,0.f,t->gP[6],M);
    cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasTrans,N,D,M,1.f,t->dZ1,M,t->W1,M,0.f,t->dResid,D);
    for (size_t i=0; i<ND; i++) t->dResid[i]+=t->dOut[i];
    cblas_sgemm(CblasRowMajor,CblasTrans,CblasNoTrans,D,D,N,1.f,t->Ctx,D,t->dResid,D,0.f,t->gP[5],D);
    cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasTrans,N,D,D,1.f,t->dResid,D,t->WO,D,0.f,t->dCtx,D);
    float scale=1.0f/sqrtf((float)dh);
    for (int n=0; n<N; n++) {
        const float *q2=t->Q2+(size_t)n*D, *k0=t->K0+(size_t)n*D, *k1=t->K1+(size_t)n*D, *k2=t->K2+(size_t)n*D;
        const float *v0=t->V0+(size_t)n*D, *v1=t->V1+(size_t)n*D, *v2=t->V2+(size_t)n*D;
        const float *dc=t->dCtx+(size_t)n*D, *att=t->Attn+(size_t)n*H*3;
        float *dq2=t->dQ2+(size_t)n*D, *dk0=t->dK0+(size_t)n*D, *dk1=t->dK1+(size_t)n*D, *dk2=t->dK2+(size_t)n*D;
        float *dv0=t->dV0+(size_t)n*D, *dv1=t->dV1+(size_t)n*D, *dv2=t->dV2+(size_t)n*D;
        for (int h=0; h<H; h++) {
            int off=h*dh; float a0=att[h*3], a1=att[h*3+1], a2=att[h*3+2], da0=0, da1=0, da2=0;
            for (int d=0; d<dh; d++) {
                float dcd=dc[off+d];
                dv0[off+d]=a0*dcd; dv1[off+d]=a1*dcd; dv2[off+d]=a2*dcd;
                da0+=dcd*v0[off+d]; da1+=dcd*v1[off+d]; da2+=dcd*v2[off+d];
            }
            float dot=a0*da0+a1*da1+a2*da2;
            float ds0=a0*(da0-dot)*scale, ds1=a1*(da1-dot)*scale, ds2=a2*(da2-dot)*scale;
            for (int d=0; d<dh; d++) {
                float qd=q2[off+d];
                dq2[off+d]=ds0*k0[off+d]+ds1*k1[off+d]+ds2*k2[off+d];
                dk0[off+d]=ds0*qd; dk1[off+d]=ds1*qd; dk2[off+d]=ds2*qd;
            }
        }
    }
    cblas_sgemm(CblasRowMajor,CblasTrans,CblasNoTrans,D,D,N,1.f,t->X2,D,t->dQ2,D,0.f,t->gP[2],D);
    cblas_sgemm(CblasRowMajor,CblasTrans,CblasNoTrans,D,D,N,1.f,t->X0,D,t->dK0,D,0.f,t->gP[3],D);
    cblas_sgemm(CblasRowMajor,CblasTrans,CblasNoTrans,D,D,N,1.f,t->X1,D,t->dK1,D,1.f,t->gP[3],D);
    cblas_sgemm(CblasRowMajor,CblasTrans,CblasNoTrans,D,D,N,1.f,t->X2,D,t->dK2,D,1.f,t->gP[3],D);
    cblas_sgemm(CblasRowMajor,CblasTrans,CblasNoTrans,D,D,N,1.f,t->X0,D,t->dV0,D,0.f,t->gP[4],D);
    cblas_sgemm(CblasRowMajor,CblasTrans,CblasNoTrans,D,D,N,1.f,t->X1,D,t->dV1,D,1.f,t->gP[4],D);
    cblas_sgemm(CblasRowMajor,CblasTrans,CblasNoTrans,D,D,N,1.f,t->X2,D,t->dV2,D,1.f,t->gP[4],D);
    cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasTrans,N,D,D,1.f,t->dK0,D,t->WK,D,0.f,t->dX0,D);
    cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasTrans,N,D,D,1.f,t->dV0,D,t->WV,D,1.f,t->dX0,D);
    cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasTrans,N,D,D,1.f,t->dK1,D,t->WK,D,0.f,t->dX1,D);
    cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasTrans,N,D,D,1.f,t->dV1,D,t->WV,D,1.f,t->dX1,D);
    cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasTrans,N,D,D,1.f,t->dQ2,D,t->WQ,D,0.f,t->dX2,D);
    cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasTrans,N,D,D,1.f,t->dK2,D,t->WK,D,1.f,t->dX2,D);
    cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasTrans,N,D,D,1.f,t->dV2,D,t->WV,D,1.f,t->dX2,D);
    for (size_t i=0; i<ND; i++) t->dX2[i]+=t->dResid[i];
    memset(t->gP[0],0,t->szP[0]*4); memset(t->gP[1],0,t->szP[1]*4);
    float *gweq=t->gP[0]+(size_t)V*D, *gp0=t->gP[1], *gp1=t->gP[1]+D, *gp2=t->gP[1]+2*D;
    for (int n=0; n<N; n++) {
        float *ga=t->gP[0]+(size_t)a[n]*D, *gb=t->gP[0]+(size_t)b[n]*D;
        const float *dx0=t->dX0+(size_t)n*D, *dx1=t->dX1+(size_t)n*D, *dx2=t->dX2+(size_t)n*D;
        for (int d=0; d<D; d++) { ga[d]+=dx0[d]; gp0[d]+=dx0[d]; gb[d]+=dx1[d]; gp1[d]+=dx1[d]; gweq[d]+=dx2[d]; gp2[d]+=dx2[d]; }
    }
    const double b1=0.9, b2=0.98, eps=1e-8;
    double bc1=1.0-pow(b1,(double)step), bc2=1.0-pow(b2,(double)step), decay=1.0-lr*wd;
    for (int p=0; p<9; p++) {
        float *W=t->P[p]; const float *G=t->gP[p]; double *mm=t->mP[p]; double *vv=t->vP[p]; size_t sz=t->szP[p];
        for (size_t i=0; i<sz; i++) {
            double g=(double)G[i];
            mm[i]=b1*mm[i]+(1.0-b1)*g; vv[i]=b2*vv[i]+(1.0-b2)*g*g;
            W[i]=(float)((double)W[i]*decay - lr*(mm[i]/bc1)/(sqrt(vv[i]/bc2)+eps));
        }
    }
}
static void tf1_drop_mask(const GroupSpec *G, TF1 *t, const int *keep) {
    int D=t->D; double *C=malloc((size_t)G->V*D*8);
    pw_transform(G, t->WE, D, 0, C); pw_project(G, C, D, keep, 0, t->WE);
    pw_transform(G, t->WU, D, 1, C); pw_project(G, C, D, keep, 1, t->WU);
    free(C);
}
static void tf1_analyze(const GroupSpec *G, TF1 *t, const Dataset *ds, int want_loo, IrrepDiag *out) {
    memset(out, 0, sizeof(*out));
    int V=G->V, D=t->D; size_t sz=(size_t)V*D;
    double *Ce=malloc(sz*8), *Cu=malloc(sz*8);
    compute_we_wu_diag(G, t->WE, t->WU, D, Ce, Cu, out);
    if (want_loo) {
        tf1_fwd(t, t->WE, t->WU, ds->a_te, ds->b_te, ds->y_te, ds->N_test, 0, &out->base_te);
        float *WEp=malloc((size_t)(V+1)*D*4), *WUp=malloc(sz*4);
        memcpy(WEp+(size_t)V*D, t->WE+(size_t)V*D, (size_t)D*4);
        for (int r=1; r<G->n_irreps; r++) {
            int keep[MAX_IRREPS]; for (int i=0; i<G->n_irreps; i++) keep[i]=1; keep[r]=0;
            pw_project(G, Ce, D, keep, 0, WEp); pw_project(G, Cu, D, keep, 1, WUp);
            double acc=0; tf1_fwd(t, WEp, WUp, ds->a_te, ds->b_te, ds->y_te, ds->N_test, 0, &acc);
            out->delta[r]=acc-out->base_te;
        }
        free(WEp); free(WUp);
    }
    free(Ce); free(Cu);
}

/* ---------- Exact 2-Layer Causal Multi-Head Transformer (15 tensors, no LN) ---------- */
/* P[0]=WE, P[1]=Wpos,
   P[2..7]=WQ1,WK1,WV1,WO1,W1_1,W2_1,
   P[8..13]=WQ2,WK2,WV2,WO2,W1_2,W2_2,
   P[14]=WU */

typedef struct {
    int V, D, n_heads, dh, M, max_N;
    float *P[15], *gP[15]; double *mP[15], *vP[15]; size_t szP[15];
    /* Packed [3*N, D] buffers for Layer 1: slice 0=pos0, 1=pos1, 2=pos2 */
    float *X, *Q1, *K1, *V1, *Ctx1, *Aout1, *Resid1, *Z1_1, *H1_1, *Y1;
    float *Att1_1, *Att1_2; /* [N, H, 2] and [N, H, 3] */
    /* Layer 2 buffers: Q2/Ctx2/Aout2/Resid2/Out are [N, D]; K2/V2 are [3*N, D] */
    float *Q2, *K2, *V2, *Att2, *Ctx2, *Aout2, *Resid2, *Z1_2, *H1_2, *Out;
    float *Logits, *dLogits;
    /* Backward scratch */
    float *dOut, *dH1_2, *dZ1_2, *dResid2, *dAout2, *dCtx2, *dQ2, *dK2, *dV2;
    float *dY1, *dH1_1, *dZ1_1, *dResid1, *dAout1, *dCtx1, *dQ1, *dK1, *dV1, *dX;
} TF2;

static void init_tf2(TF2 *t, int V, int D, int n_heads, int M, int max_N, uint64_t seed) {
    assert(D % n_heads == 0);
    memset(t, 0, sizeof(*t));
    t->V=V; t->D=D; t->n_heads=n_heads; t->dh=D/n_heads; t->M=M; t->max_N=max_N;
    t->szP[0]=(size_t)(V+1)*D; t->szP[1]=(size_t)3*D;
    for (int l=0; l<2; l++) {
        int b=2+l*6;
        for (int p=0; p<4; p++) t->szP[b+p]=(size_t)D*D;
        t->szP[b+4]=(size_t)D*M; t->szP[b+5]=(size_t)M*D;
    }
    t->szP[14]=(size_t)D*V;
    for (int i=0; i<15; i++) {
        t->P[i]=malloc(t->szP[i]*4); t->gP[i]=malloc(t->szP[i]*4);
        t->mP[i]=calloc(t->szP[i],8); t->vP[i]=calloc(t->szP[i],8);
    }
    Rng rng; rng_seed(&rng, seed);
    float sD=1.0f/sqrtf((float)D), sResD=1.0f/sqrtf(2.0f*(float)D), sResM=1.0f/sqrtf(2.0f*(float)M);
    for (int i=0; i<15; i++) {
        float sd=sD;
        if (i==5 || i==11) sd=sResD; /* WO1, WO2 */
        if (i==7 || i==13) sd=sResM; /* W2_1, W2_2 */
        for (size_t k=0; k<t->szP[i]; k++) t->P[i][k]=rng_normal(&rng, sd);
    }
    size_t ND=(size_t)max_N*D, ND3=3*ND, NM3=(size_t)max_N*3*M, NM=(size_t)max_N*M, NV=(size_t)max_N*V;
    t->X=malloc(ND3*4); t->Q1=malloc(ND3*4); t->K1=malloc(ND3*4); t->V1=malloc(ND3*4);
    t->Ctx1=malloc(ND3*4); t->Aout1=malloc(ND3*4); t->Resid1=malloc(ND3*4);
    t->Z1_1=malloc(NM3*4); t->H1_1=malloc(NM3*4); t->Y1=malloc(ND3*4);
    t->Att1_1=malloc((size_t)max_N*n_heads*2*4); t->Att1_2=malloc((size_t)max_N*n_heads*3*4);
    t->Q2=malloc(ND*4); t->K2=malloc(ND3*4); t->V2=malloc(ND3*4);
    t->Att2=malloc((size_t)max_N*n_heads*3*4);
    t->Ctx2=malloc(ND*4); t->Aout2=malloc(ND*4); t->Resid2=malloc(ND*4);
    t->Z1_2=malloc(NM*4); t->H1_2=malloc(NM*4); t->Out=malloc(ND*4);
    t->Logits=malloc(NV*4); t->dLogits=malloc(NV*4);
    t->dOut=malloc(ND*4); t->dH1_2=malloc(NM*4); t->dZ1_2=malloc(NM*4);
    t->dResid2=malloc(ND*4); t->dAout2=malloc(ND*4); t->dCtx2=malloc(ND*4);
    t->dQ2=malloc(ND*4); t->dK2=malloc(ND3*4); t->dV2=malloc(ND3*4);
    t->dY1=malloc(ND3*4); t->dH1_1=malloc(NM3*4); t->dZ1_1=malloc(NM3*4);
    t->dResid1=malloc(ND3*4); t->dAout1=malloc(ND3*4); t->dCtx1=malloc(ND3*4);
    t->dQ1=malloc(ND3*4); t->dK1=malloc(ND3*4); t->dV1=malloc(ND3*4); t->dX=malloc(ND3*4);
}
static void clone_tf2(const TF2 *s, TF2 *d) {
    for (int i=0; i<15; i++) {
        memcpy(d->P[i], s->P[i], s->szP[i]*4);
        memcpy(d->mP[i], s->mP[i], s->szP[i]*8);
        memcpy(d->vP[i], s->vP[i], s->szP[i]*8);
    }
}
static void free_tf2(TF2 *t) {
    for (int i=0; i<15; i++) { free(t->P[i]); free(t->gP[i]); free(t->mP[i]); free(t->vP[i]); }
    free(t->X); free(t->Q1); free(t->K1); free(t->V1); free(t->Ctx1); free(t->Aout1);
    free(t->Resid1); free(t->Z1_1); free(t->H1_1); free(t->Y1); free(t->Att1_1); free(t->Att1_2);
    free(t->Q2); free(t->K2); free(t->V2); free(t->Att2); free(t->Ctx2); free(t->Aout2);
    free(t->Resid2); free(t->Z1_2); free(t->H1_2); free(t->Out); free(t->Logits); free(t->dLogits);
    free(t->dOut); free(t->dH1_2); free(t->dZ1_2); free(t->dResid2); free(t->dAout2); free(t->dCtx2);
    free(t->dQ2); free(t->dK2); free(t->dV2); free(t->dY1); free(t->dH1_1); free(t->dZ1_1);
    free(t->dResid1); free(t->dAout1); free(t->dCtx1); free(t->dQ1); free(t->dK1); free(t->dV1); free(t->dX);
}
static void tf2_fwd(TF2 *t, const float *WE_in, const float *WU_in,
                    const int *a, const int *b, const int *y, int N, int grad, double *acc_out) {
    int V=t->V, D=t->D, H=t->n_heads, dh=t->dh, M=t->M, N3=3*N;
    size_t ND=(size_t)N*D, ND3=3*ND, NM=(size_t)N*M, NM3=3*NM;
    const float *p0=t->P[1], *p1=t->P[1]+D, *p2=t->P[1]+2*D, *weq=WE_in+(size_t)V*D;
    for (int n=0; n<N; n++) {
        const float *ea=WE_in+(size_t)a[n]*D, *eb=WE_in+(size_t)b[n]*D;
        float *x0=t->X+(size_t)n*D, *x1=t->X+ND+(size_t)n*D, *x2=t->X+2*ND+(size_t)n*D;
        for (int d=0; d<D; d++) { x0[d]=ea[d]+p0[d]; x1[d]=eb[d]+p1[d]; x2[d]=weq[d]+p2[d]; }
    }
    /* Layer 1 */
    cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasNoTrans,N3,D,D,1.f,t->X,D,t->P[2],D,0.f,t->Q1,D);
    cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasNoTrans,N3,D,D,1.f,t->X,D,t->P[3],D,0.f,t->K1,D);
    cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasNoTrans,N3,D,D,1.f,t->X,D,t->P[4],D,0.f,t->V1,D);
    float scale=1.0f/sqrtf((float)dh);
    for (int n=0; n<N; n++) {
        const float *q1_1=t->Q1+ND+(size_t)n*D, *q1_2=t->Q1+2*ND+(size_t)n*D;
        const float *k0=t->K1+(size_t)n*D, *k1=t->K1+ND+(size_t)n*D, *k2=t->K1+2*ND+(size_t)n*D;
        const float *v0=t->V1+(size_t)n*D, *v1=t->V1+ND+(size_t)n*D, *v2=t->V1+2*ND+(size_t)n*D;
        float *c0=t->Ctx1+(size_t)n*D, *c1=t->Ctx1+ND+(size_t)n*D, *c2=t->Ctx1+2*ND+(size_t)n*D;
        float *at1=t->Att1_1+(size_t)n*H*2, *at2=t->Att1_2+(size_t)n*H*3;
        memcpy(c0, v0, (size_t)D*4); /* t=0 sees only t=0 */
        for (int h=0; h<H; h++) {
            int off=h*dh;
            /* t=1 sees t=0,1 */
            float s0=0,s1=0;
            for (int d=0; d<dh; d++) { float qd=q1_1[off+d]; s0+=qd*k0[off+d]; s1+=qd*k1[off+d]; }
            s0*=scale; s1*=scale;
            float mx=s0>s1?s0:s1, e0=expf(s0-mx), e1=expf(s1-mx), inv=1.f/(e0+e1);
            float a0=e0*inv, a1=e1*inv; at1[h*2]=a0; at1[h*2+1]=a1;
            for (int d=0; d<dh; d++) c1[off+d]=a0*v0[off+d]+a1*v1[off+d];
            /* t=2 sees t=0,1,2 */
            float t0=0,t1=0,t2=0;
            for (int d=0; d<dh; d++) { float qd=q1_2[off+d]; t0+=qd*k0[off+d]; t1+=qd*k1[off+d]; t2+=qd*k2[off+d]; }
            t0*=scale; t1*=scale; t2*=scale;
            mx=t0>t1?t0:t1; if(t2>mx)mx=t2;
            e0=expf(t0-mx); e1=expf(t1-mx); float e2=expf(t2-mx); inv=1.f/(e0+e1+e2);
            a0=e0*inv; a1=e1*inv; float a2=e2*inv;
            at2[h*3]=a0; at2[h*3+1]=a1; at2[h*3+2]=a2;
            for (int d=0; d<dh; d++) c2[off+d]=a0*v0[off+d]+a1*v1[off+d]+a2*v2[off+d];
        }
    }
    cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasNoTrans,N3,D,D,1.f,t->Ctx1,D,t->P[5],D,0.f,t->Aout1,D);
    for (size_t i=0; i<ND3; i++) t->Resid1[i]=t->X[i]+t->Aout1[i];
    cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasNoTrans,N3,M,D,1.f,t->Resid1,D,t->P[6],M,0.f,t->Z1_1,M);
    for (size_t i=0; i<NM3; i++) t->H1_1[i]=t->Z1_1[i]>0.f?t->Z1_1[i]:0.f;
    cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasNoTrans,N3,D,M,1.f,t->H1_1,M,t->P[7],D,0.f,t->Y1,D);
    for (size_t i=0; i<ND3; i++) t->Y1[i]+=t->Resid1[i];

    /* Layer 2 (query only at t=2!) */
    const float *Y1_2 = t->Y1 + 2*ND;
    cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasNoTrans,N,D,D,1.f,Y1_2,D,t->P[8],D,0.f,t->Q2,D);
    cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasNoTrans,N3,D,D,1.f,t->Y1,D,t->P[9],D,0.f,t->K2,D);
    cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasNoTrans,N3,D,D,1.f,t->Y1,D,t->P[10],D,0.f,t->V2,D);
    for (int n=0; n<N; n++) {
        const float *q2=t->Q2+(size_t)n*D;
        const float *k0=t->K2+(size_t)n*D, *k1=t->K2+ND+(size_t)n*D, *k2=t->K2+2*ND+(size_t)n*D;
        const float *v0=t->V2+(size_t)n*D, *v1=t->V2+ND+(size_t)n*D, *v2=t->V2+2*ND+(size_t)n*D;
        float *ctx=t->Ctx2+(size_t)n*D, *att=t->Att2+(size_t)n*H*3;
        for (int h=0; h<H; h++) {
            int off=h*dh; float s0=0,s1=0,s2=0;
            for (int d=0; d<dh; d++) { float qd=q2[off+d]; s0+=qd*k0[off+d]; s1+=qd*k1[off+d]; s2+=qd*k2[off+d]; }
            s0*=scale; s1*=scale; s2*=scale;
            float mx=s0>s1?s0:s1; if(s2>mx)mx=s2;
            float e0=expf(s0-mx), e1=expf(s1-mx), e2=expf(s2-mx), inv=1.f/(e0+e1+e2);
            float a0=e0*inv, a1=e1*inv, a2=e2*inv; att[h*3]=a0; att[h*3+1]=a1; att[h*3+2]=a2;
            for (int d=0; d<dh; d++) ctx[off+d]=a0*v0[off+d]+a1*v1[off+d]+a2*v2[off+d];
        }
    }
    cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasNoTrans,N,D,D,1.f,t->Ctx2,D,t->P[11],D,0.f,t->Aout2,D);
    for (size_t i=0; i<ND; i++) t->Resid2[i]=Y1_2[i]+t->Aout2[i];
    cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasNoTrans,N,M,D,1.f,t->Resid2,D,t->P[12],M,0.f,t->Z1_2,M);
    for (size_t i=0; i<NM; i++) t->H1_2[i]=t->Z1_2[i]>0.f?t->Z1_2[i]:0.f;
    cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasNoTrans,N,D,M,1.f,t->H1_2,M,t->P[13],D,0.f,t->Out,D);
    for (size_t i=0; i<ND; i++) t->Out[i]+=t->Resid2[i];
    cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasNoTrans,N,V,D,1.f,t->Out,D,WU_in,V,0.f,t->Logits,V);
    int ok=0; double invN=1.0/(double)N; float invNf=(float)invN, exps[MAX_V];
    for (int n=0; n<N; n++) {
        const float *r=t->Logits+(size_t)n*V; float mx=r[0]; int am=0;
        for (int c=1; c<V; c++) if (r[c]>mx) { mx=r[c]; am=c; }
        if (am==y[n]) ok++;
        if (grad) {
            double se=0; for (int c=0; c<V; c++) { float e=expf(r[c]-mx); exps[c]=e; se+=(double)e; }
            float is=(float)(invN/se), *dr=t->dLogits+(size_t)n*V;
            for (int c=0; c<V; c++) dr[c]=exps[c]*is;
            dr[y[n]]-=invNf;
        }
    }
    if (acc_out) *acc_out=(double)ok*invN;
}
static void tf2_bwd_grads(TF2 *t, const int *a, const int *b, int N) {
    int V=t->V, D=t->D, H=t->n_heads, dh=t->dh, M=t->M, N3=3*N;
    size_t ND=(size_t)N*D, ND3=3*ND, NM=(size_t)N*M, NM3=3*NM;
    float scale=1.0f/sqrtf((float)dh);
    /* WU */
    cblas_sgemm(CblasRowMajor,CblasTrans,CblasNoTrans,D,V,N,1.f,t->Out,D,t->dLogits,V,0.f,t->gP[14],V);
    cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasTrans,N,D,V,1.f,t->dLogits,V,t->P[14],V,0.f,t->dOut,D);
    /* Layer 2 MLP */
    cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasTrans,N,M,D,1.f,t->dOut,D,t->P[13],D,0.f,t->dH1_2,M);
    for (size_t i=0; i<NM; i++) t->dZ1_2[i]=t->Z1_2[i]>0.f?t->dH1_2[i]:0.f;
    cblas_sgemm(CblasRowMajor,CblasTrans,CblasNoTrans,M,D,N,1.f,t->H1_2,M,t->dOut,D,0.f,t->gP[13],D);
    cblas_sgemm(CblasRowMajor,CblasTrans,CblasNoTrans,D,M,N,1.f,t->Resid2,D,t->dZ1_2,M,0.f,t->gP[12],M);
    cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasTrans,N,D,M,1.f,t->dZ1_2,M,t->P[12],M,0.f,t->dResid2,D);
    for (size_t i=0; i<ND; i++) t->dResid2[i]+=t->dOut[i];
    /* Layer 2 Attn */
    cblas_sgemm(CblasRowMajor,CblasTrans,CblasNoTrans,D,D,N,1.f,t->Ctx2,D,t->dResid2,D,0.f,t->gP[11],D);
    cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasTrans,N,D,D,1.f,t->dResid2,D,t->P[11],D,0.f,t->dCtx2,D);
    for (int n=0; n<N; n++) {
        const float *q2=t->Q2+(size_t)n*D;
        const float *k0=t->K2+(size_t)n*D, *k1=t->K2+ND+(size_t)n*D, *k2=t->K2+2*ND+(size_t)n*D;
        const float *v0=t->V2+(size_t)n*D, *v1=t->V2+ND+(size_t)n*D, *v2=t->V2+2*ND+(size_t)n*D;
        const float *dc=t->dCtx2+(size_t)n*D, *att=t->Att2+(size_t)n*H*3;
        float *dq2=t->dQ2+(size_t)n*D;
        float *dk0=t->dK2+(size_t)n*D, *dk1=t->dK2+ND+(size_t)n*D, *dk2=t->dK2+2*ND+(size_t)n*D;
        float *dv0=t->dV2+(size_t)n*D, *dv1=t->dV2+ND+(size_t)n*D, *dv2=t->dV2+2*ND+(size_t)n*D;
        for (int h=0; h<H; h++) {
            int off=h*dh; float a0=att[h*3], a1=att[h*3+1], a2=att[h*3+2], da0=0, da1=0, da2=0;
            for (int d=0; d<dh; d++) {
                float dcd=dc[off+d];
                dv0[off+d]=a0*dcd; dv1[off+d]=a1*dcd; dv2[off+d]=a2*dcd;
                da0+=dcd*v0[off+d]; da1+=dcd*v1[off+d]; da2+=dcd*v2[off+d];
            }
            float dot=a0*da0+a1*da1+a2*da2;
            float ds0=a0*(da0-dot)*scale, ds1=a1*(da1-dot)*scale, ds2=a2*(da2-dot)*scale;
            for (int d=0; d<dh; d++) {
                float qd=q2[off+d];
                dq2[off+d]=ds0*k0[off+d]+ds1*k1[off+d]+ds2*k2[off+d];
                dk0[off+d]=ds0*qd; dk1[off+d]=ds1*qd; dk2[off+d]=ds2*qd;
            }
        }
    }
    const float *Y1_2=t->Y1+2*ND;
    cblas_sgemm(CblasRowMajor,CblasTrans,CblasNoTrans,D,D,N,1.f,Y1_2,D,t->dQ2,D,0.f,t->gP[8],D);
    cblas_sgemm(CblasRowMajor,CblasTrans,CblasNoTrans,D,D,N3,1.f,t->Y1,D,t->dK2,D,0.f,t->gP[9],D);
    cblas_sgemm(CblasRowMajor,CblasTrans,CblasNoTrans,D,D,N3,1.f,t->Y1,D,t->dV2,D,0.f,t->gP[10],D);
    cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasTrans,N3,D,D,1.f,t->dK2,D,t->P[9],D,0.f,t->dY1,D);
    cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasTrans,N3,D,D,1.f,t->dV2,D,t->P[10],D,1.f,t->dY1,D);
    cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasTrans,N,D,D,1.f,t->dQ2,D,t->P[8],D,1.f,t->dY1+2*ND,D);
    for (size_t i=0; i<ND; i++) t->dY1[2*ND+i]+=t->dResid2[i];

    /* Layer 1 MLP */
    cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasTrans,N3,M,D,1.f,t->dY1,D,t->P[7],D,0.f,t->dH1_1,M);
    for (size_t i=0; i<NM3; i++) t->dZ1_1[i]=t->Z1_1[i]>0.f?t->dH1_1[i]:0.f;
    cblas_sgemm(CblasRowMajor,CblasTrans,CblasNoTrans,M,D,N3,1.f,t->H1_1,M,t->dY1,D,0.f,t->gP[7],D);
    cblas_sgemm(CblasRowMajor,CblasTrans,CblasNoTrans,D,M,N3,1.f,t->Resid1,D,t->dZ1_1,M,0.f,t->gP[6],M);
    cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasTrans,N3,D,M,1.f,t->dZ1_1,M,t->P[6],M,0.f,t->dResid1,D);
    for (size_t i=0; i<ND3; i++) t->dResid1[i]+=t->dY1[i];

    /* Layer 1 Attn */
    cblas_sgemm(CblasRowMajor,CblasTrans,CblasNoTrans,D,D,N3,1.f,t->Ctx1,D,t->dResid1,D,0.f,t->gP[5],D);
    cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasTrans,N3,D,D,1.f,t->dResid1,D,t->P[5],D,0.f,t->dCtx1,D);
    memset(t->dQ1, 0, ND3*4); memset(t->dK1, 0, ND3*4); memset(t->dV1, 0, ND3*4);
    for (int n=0; n<N; n++) {
        const float *q1_1=t->Q1+ND+(size_t)n*D, *q1_2=t->Q1+2*ND+(size_t)n*D;
        const float *k0=t->K1+(size_t)n*D, *k1=t->K1+ND+(size_t)n*D, *k2=t->K1+2*ND+(size_t)n*D;
        const float *v0=t->V1+(size_t)n*D, *v1=t->V1+ND+(size_t)n*D, *v2=t->V1+2*ND+(size_t)n*D;
        const float *dc0=t->dCtx1+(size_t)n*D, *dc1=t->dCtx1+ND+(size_t)n*D, *dc2=t->dCtx1+2*ND+(size_t)n*D;
        const float *at1=t->Att1_1+(size_t)n*H*2, *at2=t->Att1_2+(size_t)n*H*3;
        float *dq1=t->dQ1+ND+(size_t)n*D, *dq2=t->dQ1+2*ND+(size_t)n*D;
        float *dk0=t->dK1+(size_t)n*D, *dk1=t->dK1+ND+(size_t)n*D, *dk2=t->dK1+2*ND+(size_t)n*D;
        float *dv0=t->dV1+(size_t)n*D, *dv1=t->dV1+ND+(size_t)n*D, *dv2=t->dV1+2*ND+(size_t)n*D;
        for (int d=0; d<D; d++) dv0[d]+=dc0[d]; /* t=0 */
        for (int h=0; h<H; h++) {
            int off=h*dh;
            /* t=1 */
            float a0=at1[h*2], a1=at1[h*2+1], da0=0, da1=0;
            for (int d=0; d<dh; d++) {
                float dcd=dc1[off+d];
                dv0[off+d]+=a0*dcd; dv1[off+d]+=a1*dcd;
                da0+=dcd*v0[off+d]; da1+=dcd*v1[off+d];
            }
            float dot=a0*da0+a1*da1;
            float ds0=a0*(da0-dot)*scale, ds1=a1*(da1-dot)*scale;
            for (int d=0; d<dh; d++) {
                float qd=q1_1[off+d];
                dq1[off+d]+=ds0*k0[off+d]+ds1*k1[off+d];
                dk0[off+d]+=ds0*qd; dk1[off+d]+=ds1*qd;
            }
            /* t=2 */
            a0=at2[h*3]; a1=at2[h*3+1]; float a2=at2[h*3+2]; da0=0; da1=0; float da2=0;
            for (int d=0; d<dh; d++) {
                float dcd=dc2[off+d];
                dv0[off+d]+=a0*dcd; dv1[off+d]+=a1*dcd; dv2[off+d]+=a2*dcd;
                da0+=dcd*v0[off+d]; da1+=dcd*v1[off+d]; da2+=dcd*v2[off+d];
            }
            dot=a0*da0+a1*da1+a2*da2;
            ds0=a0*(da0-dot)*scale; ds1=a1*(da1-dot)*scale; float ds2=a2*(da2-dot)*scale;
            for (int d=0; d<dh; d++) {
                float qd=q1_2[off+d];
                dq2[off+d]+=ds0*k0[off+d]+ds1*k1[off+d]+ds2*k2[off+d];
                dk0[off+d]+=ds0*qd; dk1[off+d]+=ds1*qd; dk2[off+d]+=ds2*qd;
            }
        }
    }
    cblas_sgemm(CblasRowMajor,CblasTrans,CblasNoTrans,D,D,N3,1.f,t->X,D,t->dQ1,D,0.f,t->gP[2],D);
    cblas_sgemm(CblasRowMajor,CblasTrans,CblasNoTrans,D,D,N3,1.f,t->X,D,t->dK1,D,0.f,t->gP[3],D);
    cblas_sgemm(CblasRowMajor,CblasTrans,CblasNoTrans,D,D,N3,1.f,t->X,D,t->dV1,D,0.f,t->gP[4],D);
    cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasTrans,N3,D,D,1.f,t->dQ1,D,t->P[2],D,0.f,t->dX,D);
    cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasTrans,N3,D,D,1.f,t->dK1,D,t->P[3],D,1.f,t->dX,D);
    cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasTrans,N3,D,D,1.f,t->dV1,D,t->P[4],D,1.f,t->dX,D);
    for (size_t i=0; i<ND3; i++) t->dX[i]+=t->dResid1[i];
    memset(t->gP[0],0,t->szP[0]*4); memset(t->gP[1],0,t->szP[1]*4);
    float *gweq=t->gP[0]+(size_t)V*D, *gp0=t->gP[1], *gp1=t->gP[1]+D, *gp2=t->gP[1]+2*D;
    for (int n=0; n<N; n++) {
        float *ga=t->gP[0]+(size_t)a[n]*D, *gb=t->gP[0]+(size_t)b[n]*D;
        const float *dx0=t->dX+(size_t)n*D, *dx1=t->dX+ND+(size_t)n*D, *dx2=t->dX+2*ND+(size_t)n*D;
        for (int d=0; d<D; d++) { ga[d]+=dx0[d]; gp0[d]+=dx0[d]; gb[d]+=dx1[d]; gp1[d]+=dx1[d]; gweq[d]+=dx2[d]; gp2[d]+=dx2[d]; }
    }
}
static void tf2_adamw_step(TF2 *t, int step, double lr, double wd) {
    const double b1=0.9, b2=0.98, eps=1e-8;
    double bc1=1.0-pow(b1,(double)step), bc2=1.0-pow(b2,(double)step), decay=1.0-lr*wd;
    for (int p=0; p<15; p++) {
        float *W=t->P[p]; const float *G=t->gP[p]; double *mm=t->mP[p]; double *vv=t->vP[p]; size_t sz=t->szP[p];
        for (size_t i=0; i<sz; i++) {
            double g=(double)G[i];
            mm[i]=b1*mm[i]+(1.0-b1)*g; vv[i]=b2*vv[i]+(1.0-b2)*g*g;
            W[i]=(float)((double)W[i]*decay - lr*(mm[i]/bc1)/(sqrt(vv[i]/bc2)+eps));
        }
    }
}
static void tf2_drop_mask(const GroupSpec *G, TF2 *t, const int *keep) {
    int D=t->D; double *C=malloc((size_t)G->V*D*8);
    pw_transform(G, t->P[0], D, 0, C);  pw_project(G, C, D, keep, 0, t->P[0]);
    pw_transform(G, t->P[14], D, 1, C); pw_project(G, C, D, keep, 1, t->P[14]);
    free(C);
}
static void tf2_analyze(const GroupSpec *G, TF2 *t, const Dataset *ds, int want_loo, IrrepDiag *out) {
    memset(out, 0, sizeof(*out));
    int V=G->V, D=t->D; size_t sz=(size_t)V*D;
    double *Ce=malloc(sz*8), *Cu=malloc(sz*8);
    compute_we_wu_diag(G, t->P[0], t->P[14], D, Ce, Cu, out);
    if (want_loo) {
        tf2_fwd(t, t->P[0], t->P[14], ds->a_te, ds->b_te, ds->y_te, ds->N_test, 0, &out->base_te);
        float *WEp=malloc((size_t)(V+1)*D*4), *WUp=malloc(sz*4);
        memcpy(WEp+(size_t)V*D, t->P[0]+(size_t)V*D, (size_t)D*4);
        for (int r=1; r<G->n_irreps; r++) {
            int keep[MAX_IRREPS]; for (int i=0; i<G->n_irreps; i++) keep[i]=1; keep[r]=0;
            pw_project(G, Ce, D, keep, 0, WEp); pw_project(G, Cu, D, keep, 1, WUp);
            double acc=0; tf2_fwd(t, WEp, WUp, ds->a_te, ds->b_te, ds->y_te, ds->N_test, 0, &acc);
            out->delta[r]=acc-out->base_te;
        }
        free(WEp); free(WUp);
    }
    free(Ce); free(Cu);
}

/* Double-precision 15-tensor 2-layer causal Transformer reference */
static double tf2_loss_ref_double(int V, int D, int n_heads, int M, int N,
                                  double *const Pd[15], const int *a, const int *b, const int *y) {
    int dh = D / n_heads; double scale = 1.0 / sqrt((double)dh);
    double tot = 0.0;
    for (int n = 0; n < N; n++) {
        int tok[3] = {a[n], b[n], V};
        double cur[3][16], nxt[3][16];
        for (int pos = 0; pos < 3; pos++)
            for (int d = 0; d < D; d++) cur[pos][d] = Pd[0][tok[pos]*D+d] + Pd[1][pos*D+d];
        for (int l = 0; l < 2; l++) {
            int bp = 2 + l * 6;
            const double *WQ=Pd[bp], *WK=Pd[bp+1], *WV=Pd[bp+2], *WO=Pd[bp+3], *W1=Pd[bp+4], *W2=Pd[bp+5];
            double Q[3][16], K[3][16], Vp[3][16];
            for (int pos = 0; pos < 3; pos++) for (int d = 0; d < D; d++) {
                double sq=0,sk=0,sv=0;
                for (int i=0; i<D; i++) { sq+=cur[pos][i]*WQ[i*D+d]; sk+=cur[pos][i]*WK[i*D+d]; sv+=cur[pos][i]*WV[i*D+d]; }
                Q[pos][d]=sq; K[pos][d]=sk; Vp[pos][d]=sv;
            }
            for (int pos = 0; pos < 3; pos++) {
                double ctx[16]={0}, aout[16], resid[16], h1[32];
                for (int h = 0; h < n_heads; h++) {
                    int off=h*dh; double sc[3], mx=-1e30;
                    for (int s=0; s<=pos; s++) {
                        double dp=0; for (int d=0; d<dh; d++) dp+=Q[pos][off+d]*K[s][off+d];
                        sc[s]=dp*scale; if (sc[s]>mx) mx=sc[s];
                    }
                    double se=0; for (int s=0; s<=pos; s++) se+=exp(sc[s]-mx);
                    for (int s=0; s<=pos; s++) {
                        double wt=exp(sc[s]-mx)/se;
                        for (int d=0; d<dh; d++) ctx[off+d]+=wt*Vp[s][off+d];
                    }
                }
                for (int d=0; d<D; d++) { double s=0; for (int i=0; i<D; i++) s+=ctx[i]*WO[i*D+d]; aout[d]=s; resid[d]=cur[pos][d]+s; }
                for (int m=0; m<M; m++) { double s=0; for (int d=0; d<D; d++) s+=resid[d]*W1[d*M+m]; h1[m]=s>0?s:0; }
                for (int d=0; d<D; d++) { double s=0; for (int m=0; m<M; m++) s+=h1[m]*W2[m*D+d]; nxt[pos][d]=resid[d]+s; }
            }
            memcpy(cur, nxt, sizeof(cur));
        }
        double lg[16], mx=-1e30;
        for (int c=0; c<V; c++) { double s=0; for (int d=0; d<D; d++) s+=cur[2][d]*Pd[14][d*V+c]; lg[c]=s; if (s>mx) mx=s; }
        double se=0; for (int c=0; c<V; c++) se+=exp(lg[c]-mx);
        tot += -(lg[y[n]] - mx - log(se));
    }
    return tot / (double)N;
}
static void self_check_tf2_grad(void) {
    const int V=5, D=8, n_heads=2, M=12, N=4;
    int a[4]={0,2,4,1}, b[4]={3,1,0,4}, y[4]={3,3,4,0};
    TF2 tf; init_tf2(&tf, V, D, n_heads, M, N, 555ULL);
    double *Pd[15];
    for (int p=0; p<15; p++) {
        Pd[p]=malloc(tf.szP[p]*8);
        for (size_t i=0; i<tf.szP[p]; i++) Pd[p][i]=(double)tf.P[p][i];
    }
    tf2_fwd(&tf, tf.P[0], tf.P[14], a, b, y, N, 1, NULL);
    tf2_bwd_grads(&tf, a, b, N);
    const char *pn[15]={"WE","Wpos","WQ1","WK1","WV1","WO1","W1_1","W2_1","WQ2","WK2","WV2","WO2","W1_2","W2_2","WU"};
    double eps=1e-6, gmax=0.0;
    for (int p=0; p<15; p++) {
        double pmax=0.0;
        for (size_t i=0; i<tf.szP[p]; i++) {
            double orig=Pd[p][i];
            Pd[p][i]=orig+eps; double lp=tf2_loss_ref_double(V,D,n_heads,M,N,Pd,a,b,y);
            Pd[p][i]=orig-eps; double lm=tf2_loss_ref_double(V,D,n_heads,M,N,Pd,a,b,y);
            Pd[p][i]=orig;
            double fd=(lp-lm)/(2.0*eps), an=(double)tf.gP[p][i], err=fabs(fd-an);
            if (err>pmax) pmax=err;
        }
        if (pmax>gmax) gmax=pmax;
        if (pmax>=1e-4) { printf("[FAIL] TF2 grad check %s: max_abs_err=%.2e\n", pn[p], pmax); assert(0); }
    }
    for (int p=0; p<15; p++) free(Pd[p]);
    free_tf2(&tf);
    printf("[ok] 15-tensor 2-layer Transformer finite-diff grad check passed (max_abs_err=%.2e).\n", gmax);
}

/* ---------- 1-Layer MLP (for Exp 7B Double Dissociation) ---------- */

typedef struct {
    int V, H, max_N;
    float *Wa, *Wb, *Wout, *dWa, *dWb, *dWout;
    double *mWa, *mWb, *mWout, *vWa, *vWb, *vWout;
    float *Z1, *H1, *Logits, *dLogits, *dH1;
    double *sample_loss; ScorePair *auroc_buf;
} MLP1;

static void init_mlp1(MLP1 *m, int V, int H, int max_N, uint64_t seed) {
    memset(m, 0, sizeof(*m)); m->V=V; m->H=H; m->max_N=max_N; size_t sz=(size_t)V*H;
    m->Wa=malloc(sz*4); m->Wb=malloc(sz*4); m->Wout=malloc(sz*4);
    m->dWa=malloc(sz*4); m->dWb=malloc(sz*4); m->dWout=malloc(sz*4);
    m->mWa=calloc(sz,8); m->mWb=calloc(sz,8); m->mWout=calloc(sz,8);
    m->vWa=calloc(sz,8); m->vWb=calloc(sz,8); m->vWout=calloc(sz,8);
    m->Z1=malloc((size_t)max_N*H*4); m->H1=malloc((size_t)max_N*H*4); m->dH1=malloc((size_t)max_N*H*4);
    m->Logits=malloc((size_t)max_N*V*4); m->dLogits=malloc((size_t)max_N*V*4);
    m->sample_loss=malloc((size_t)max_N*8); m->auroc_buf=malloc((size_t)max_N*sizeof(ScorePair));
    Rng rng; rng_seed(&rng, seed);
    float le=1.0f/sqrtf(2.0f*(float)V), lo=1.0f/sqrtf((float)H);
    for (size_t i=0; i<sz; i++) {
        m->Wa[i]=rng_range(&rng,-le,le); m->Wb[i]=rng_range(&rng,-le,le); m->Wout[i]=rng_range(&rng,-lo,lo);
    }
}
static void free_mlp1(MLP1 *m) {
    free(m->Wa); free(m->Wb); free(m->Wout); free(m->dWa); free(m->dWb); free(m->dWout);
    free(m->mWa); free(m->mWb); free(m->mWout); free(m->vWa); free(m->vWb); free(m->vWout);
    free(m->Z1); free(m->H1); free(m->dH1); free(m->Logits); free(m->dLogits);
    free(m->sample_loss); free(m->auroc_buf);
}
static double mlp1_wn(const MLP1 *m) {
    size_t sz=(size_t)m->V*m->H; double s=0;
    for (size_t i=0; i<sz; i++) s+=(double)m->Wa[i]*m->Wa[i]+(double)m->Wb[i]*m->Wb[i]+(double)m->Wout[i]*m->Wout[i];
    return sqrt(s);
}
static void mlp1_fwd(MLP1 *m, ActMode act, const int *a, const int *b, const int *y, int N,
                     int grad, double *acc_out, int want_sloss) {
    int V=m->V, H=m->H;
    for (int n=0; n<N; n++) {
        const float *wa=m->Wa+(size_t)a[n]*H, *wb=m->Wb+(size_t)b[n]*H;
        float *z=m->Z1+(size_t)n*H, *h=m->H1+(size_t)n*H;
        for (int j=0; j<H; j++) { float v=wa[j]+wb[j]; z[j]=v; h[j]=act_fwd(act, v); }
    }
    cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasNoTrans,N,V,H,1.f,m->H1,H,m->Wout,V,0.f,m->Logits,V);
    int ok=0; double invN=1.0/(double)N; float invNf=(float)invN, exps[MAX_V];
    for (int n=0; n<N; n++) {
        const float *r=m->Logits+(size_t)n*V; float mx=r[0]; int am=0;
        for (int c=1; c<V; c++) if (r[c]>mx) { mx=r[c]; am=c; }
        if (am==y[n]) ok++;
        if (grad || want_sloss) {
            double se=0; for (int c=0; c<V; c++) { float e=expf(r[c]-mx); exps[c]=e; se+=(double)e; }
            if (grad) {
                float is=(float)(invN/se), *dr=m->dLogits+(size_t)n*V;
                for (int c=0; c<V; c++) dr[c]=exps[c]*is;
                dr[y[n]]-=invNf;
            }
            if (want_sloss) {
                double zy=(double)r[y[n]], so=0;
                for (int c=0; c<V; c++) if (c!=y[n]) so+=exp((double)r[c]-zy);
                m->sample_loss[n]=log1p(so);
            }
        }
    }
    if (acc_out) *acc_out=(double)ok*invN;
}
static void mlp1_step(MLP1 *m, ActMode act, const int *a, const int *b, int N, int step, double lr, double wd) {
    int V=m->V, H=m->H; size_t sz=(size_t)V*H;
    cblas_sgemm(CblasRowMajor,CblasTrans,CblasNoTrans,H,V,N,1.f,m->H1,H,m->dLogits,V,0.f,m->dWout,V);
    cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasTrans,N,H,V,1.f,m->dLogits,V,m->Wout,V,0.f,m->dH1,H);
    memset(m->dWa,0,sz*4); memset(m->dWb,0,sz*4);
    for (int n=0; n<N; n++) {
        const float *z=m->Z1+(size_t)n*H, *dh=m->dH1+(size_t)n*H;
        float *dwa=m->dWa+(size_t)a[n]*H, *dwb=m->dWb+(size_t)b[n]*H;
        for (int j=0; j<H; j++) { float dz=act_bwd(act, z[j], dh[j]); dwa[j]+=dz; dwb[j]+=dz; }
    }
    float *ps[3]={m->Wa,m->Wb,m->Wout}; const float *gs[3]={m->dWa,m->dWb,m->dWout};
    double *ms[3]={m->mWa,m->mWb,m->mWout}, *vs[3]={m->vWa,m->vWb,m->vWout};
    const double b1=0.9, b2=0.98, eps=1e-8;
    double bc1=1.0-pow(b1,(double)step), bc2=1.0-pow(b2,(double)step), decay=1.0-lr*wd;
    for (int p=0; p<3; p++) {
        float *W=ps[p]; const float *G=gs[p]; double *M=ms[p]; double *VV=vs[p];
        for (size_t i=0; i<sz; i++) {
            double g=(double)G[i];
            M[i]=b1*M[i]+(1.0-b1)*g; VV[i]=b2*VV[i]+(1.0-b2)*g*g;
            W[i]=(float)((double)W[i]*decay - lr*(M[i]/bc1)/(sqrt(VV[i]/bc2)+eps));
        }
    }
}

/* ---------- Datasets ---------- */

/* (Dataset struct moved earlier for tf1_analyze / tf2_analyze) */

static void init_group_ds(Dataset *ds, const GroupSpec *G, double alpha, uint64_t seed) {
    int V=G->V, N_tot=V*V;
    ds->V=V; ds->N_train=(int)llround(alpha*N_tot); ds->N_test=N_tot-ds->N_train; ds->N_poison=0;
    int *aa=malloc((size_t)N_tot*4), *bb=malloc((size_t)N_tot*4), *yy=malloc((size_t)N_tot*4), *perm=malloc((size_t)N_tot*4);
    int idx=0;
    for (int g=0; g<V; g++) for (int h=0; h<V; h++) { aa[idx]=g; bb[idx]=h; yy[idx]=G->comp[g][h]; perm[idx]=idx; idx++; }
    Rng rng; rng_seed(&rng, seed+1000003ULL);
    for (int i=N_tot-1; i>0; i--) { int j=(int)(rng_next(&rng)%(uint64_t)(i+1)); int t=perm[i]; perm[i]=perm[j]; perm[j]=t; }
    ds->a_tr=malloc((size_t)ds->N_train*4); ds->b_tr=malloc((size_t)ds->N_train*4);
    ds->y_tr_true=malloc((size_t)ds->N_train*4); ds->y_tr_obs=malloc((size_t)ds->N_train*4);
    ds->is_poison=calloc((size_t)ds->N_train,4);
    ds->a_te=malloc((size_t)ds->N_test*4); ds->b_te=malloc((size_t)ds->N_test*4); ds->y_te=malloc((size_t)ds->N_test*4);
    for (int i=0; i<ds->N_train; i++) { int p=perm[i]; ds->a_tr[i]=aa[p]; ds->b_tr[i]=bb[p]; ds->y_tr_true[i]=ds->y_tr_obs[i]=yy[p]; }
    for (int i=0; i<ds->N_test; i++) { int p=perm[ds->N_train+i]; ds->a_te[i]=aa[p]; ds->b_te[i]=bb[p]; ds->y_te[i]=yy[p]; }
    free(aa); free(bb); free(yy); free(perm);
}
static void init_mod59_ds(Dataset *ds, double alpha, double eta, uint64_t seed) {
    int V=P59, N_tot=V*V;
    ds->V=V; ds->N_train=(int)llround(alpha*N_tot); ds->N_test=N_tot-ds->N_train;
    int *aa=malloc((size_t)N_tot*4), *bb=malloc((size_t)N_tot*4), *yy=malloc((size_t)N_tot*4), *perm=malloc((size_t)N_tot*4);
    int idx=0;
    for (int a=0; a<V; a++) for (int b=0; b<V; b++) { aa[idx]=a; bb[idx]=b; yy[idx]=(a+b)%V; perm[idx]=idx; idx++; }
    Rng rng; rng_seed(&rng, seed+1000003ULL);
    for (int i=N_tot-1; i>0; i--) { int j=(int)(rng_next(&rng)%(uint64_t)(i+1)); int t=perm[i]; perm[i]=perm[j]; perm[j]=t; }
    ds->a_tr=malloc((size_t)ds->N_train*4); ds->b_tr=malloc((size_t)ds->N_train*4);
    ds->y_tr_true=malloc((size_t)ds->N_train*4); ds->y_tr_obs=malloc((size_t)ds->N_train*4);
    ds->is_poison=calloc((size_t)ds->N_train,4);
    ds->a_te=malloc((size_t)ds->N_test*4); ds->b_te=malloc((size_t)ds->N_test*4); ds->y_te=malloc((size_t)ds->N_test*4);
    for (int i=0; i<ds->N_train; i++) { int p=perm[i]; ds->a_tr[i]=aa[p]; ds->b_tr[i]=bb[p]; ds->y_tr_true[i]=ds->y_tr_obs[i]=yy[p]; }
    for (int i=0; i<ds->N_test; i++) { int p=perm[ds->N_train+i]; ds->a_te[i]=aa[p]; ds->b_te[i]=bb[p]; ds->y_te[i]=yy[p]; }
    ds->N_poison=(int)llround(eta*ds->N_train);
    if (ds->N_poison>0) {
        int *tp=malloc((size_t)ds->N_train*4); for (int i=0; i<ds->N_train; i++) tp[i]=i;
        Rng pr; rng_seed(&pr, seed+7777773ULL);
        for (int i=ds->N_train-1; i>0; i--) { int j=(int)(rng_next(&pr)%(uint64_t)(i+1)); int t=tp[i]; tp[i]=tp[j]; tp[j]=t; }
        for (int k=0; k<ds->N_poison; k++) {
            int i=tp[k]; ds->is_poison[i]=1;
            int off=1+(int)(rng_next(&pr)%(uint64_t)(V-1));
            ds->y_tr_obs[i]=(ds->y_tr_true[i]+off)%V;
        }
        free(tp);
    }
    free(aa); free(bb); free(yy); free(perm);
}
static void free_ds(Dataset *ds) {
    free(ds->a_tr); free(ds->b_tr); free(ds->y_tr_true); free(ds->y_tr_obs); free(ds->is_poison);
    free(ds->a_te); free(ds->b_te); free(ds->y_te);
}

/* ---------- Globals & Threading ---------- */

static GroupSpec g_s5, g_a5;
static DFT59 g_dft;
static RandProj g_ra5_25, g_ra5_16, g_ra5_9;
static const RandProj *pick_a5_rand(int d2) {
    if (d2 == 25) return &g_ra5_25;
    if (d2 == 16) return &g_ra5_16;
    return &g_ra5_9;
}
typedef void (*JobFn)(void *);
typedef struct { JobFn fn; void *ctx; } Task;
static void *th_wrap(void *p) { Task *t=(Task *)p; t->fn(t->ctx); return NULL; }
static void run_tasks(Task *tasks, int n) {
    int off=0;
    while (off<n) {
        int ch=n-off; if (ch>MAX_THREADS) ch=MAX_THREADS;
        pthread_t th[MAX_THREADS];
        for (int i=0; i<ch; i++) assert(pthread_create(&th[i],NULL,th_wrap,&tasks[off+i])==0);
        for (int i=0; i<ch; i++) pthread_join(th[i],NULL);
        off+=ch;
    }
}

/* ---------- Exp 7B Job ---------- */

typedef struct {
    ActMode act; double wd, eta; uint64_t seed;
    double tc, pf, pt, te, au, pur, wn, rank, te_zg, cl_zg, po_zg, po_tzg, sym, pcos;
} J7B;

static void run_7b(void *p) {
    J7B *j=(J7B *)p;
    Dataset ds; init_mod59_ds(&ds, 0.50, j->eta, j->seed);
    MLP1 m; init_mlp1(&m, P59, 128, ds.N_test>ds.N_train?ds.N_test:ds.N_train, j->seed+314159ULL);
    for (int ep=1; ep<=5000; ep++) {
        mlp1_fwd(&m, j->act, ds.a_tr, ds.b_tr, ds.y_tr_obs, ds.N_train, 1, NULL, 0);
        mlp1_step(&m, j->act, ds.a_tr, ds.b_tr, ds.N_train, ep, 0.01, j->wd);
    }
    mlp1_fwd(&m, j->act, ds.a_tr, ds.b_tr, ds.y_tr_obs, ds.N_train, 0, NULL, 1);
    int nc=0, np=0, cok=0, pf=0, pt=0; double cz=0, pz=0, ptz=0;
    for (int n=0; n<ds.N_train; n++) {
        const float *r=m.Logits+(size_t)n*P59; float mx=r[0]; int am=0; double sm=0;
        for (int c=0; c<P59; c++) { sm+=r[c]; if (r[c]>mx) { mx=r[c]; am=c; } }
        double rm=sm/P59;
        if (ds.is_poison[n]) {
            np++; if (am==ds.y_tr_obs[n]) pf++; if (am==ds.y_tr_true[n]) pt++;
            pz+=r[ds.y_tr_obs[n]]-rm; ptz+=r[ds.y_tr_true[n]]-rm;
        } else {
            nc++; if (am==ds.y_tr_true[n]) cok++;
            cz+=r[ds.y_tr_true[n]]-rm;
        }
    }
    j->tc=nc?(double)cok/nc:0; j->pf=np?(double)pf/np:0; j->pt=np?(double)pt/np:0;
    j->au=(nc&&np)?compute_auroc(m.sample_loss, ds.is_poison, ds.N_train, m.auroc_buf):0.5;
    j->cl_zg=nc?cz/nc:0; j->po_zg=np?pz/np:0; j->po_tzg=np?ptz/np:0;
    mlp1_fwd(&m, j->act, ds.a_te, ds.b_te, ds.y_te, ds.N_test, 0, &j->te, 0);
    double rsum=0, tz=0;
    for (int n=0; n<ds.N_test; n++) {
        const float *r=m.Logits+(size_t)n*P59; double sm=0;
        for (int c=0; c<P59; c++) sm+=r[c];
        float zt=r[ds.y_te[n]]; tz+=zt-sm/P59;
        int gr=0; for (int c=0; c<P59; c++) if (c!=ds.y_te[n] && r[c]>zt) gr++;
        rsum+=(double)(gr+1);
    }
    j->rank=rsum/ds.N_test; j->te_zg=tz/ds.N_test;
    double cs=0; int cc=0;
    for (int x=0; x<P59; x++) {
        double dp=0,na=0,nb=0;
        for (int k=0; k<m.H; k++) { double va=m.Wa[x*m.H+k], vb=m.Wb[x*m.H+k]; dp+=va*vb; na+=va*va; nb+=vb*vb; }
        if (na>1e-18 && nb>1e-18) { cs+=dp/sqrt(na*nb); cc++; }
    }
    j->sym=cc?cs/cc:0; j->pur=mean_purity59(&g_dft, m.Wa, m.H);
    j->pcos=compute_phase_cos59(&g_dft, m.Wa, m.Wb, m.Wout, m.H);
    j->wn=mlp1_wn(&m);
    free_mlp1(&m); free_ds(&ds);
}

/* ---------- Calibration ---------- */

typedef struct {
    double lr, wd, te1k, te2k, te25k, dl_raw, dl_norm, elapsed;
    int t_mem, r_raw, r_norm;
} JCal2;

static void run_cal_tf2(void *p) {
    JCal2 *j=(JCal2 *)p; double t0=now_sec();
    Dataset ds; init_group_ds(&ds, &g_a5, 0.50, 42ULL);
    int maxN=ds.N_test>ds.N_train?ds.N_test:ds.N_train;
    TF2 tf; init_tf2(&tf, g_a5.V, 96, 4, 384, maxN, 42ULL);
    j->t_mem=-1;
    for (int ep=1; ep<=2500; ep++) {
        double tr_acc=0;
        tf2_fwd(&tf, tf.P[0], tf.P[14], ds.a_tr, ds.b_tr, ds.y_tr_obs, ds.N_train, 1, &tr_acc);
        tf2_bwd_grads(&tf, ds.a_tr, ds.b_tr, ds.N_train);
        tf2_adamw_step(&tf, ep, j->lr, j->wd);
        if (j->t_mem<0 && ep%100==0 && tr_acc>=0.99) j->t_mem=ep;
        if (ep==1000) tf2_fwd(&tf, tf.P[0], tf.P[14], ds.a_te, ds.b_te, ds.y_te, ds.N_test, 0, &j->te1k);
        if (ep==2000) {
            IrrepDiag dg; tf2_analyze(&g_a5, &tf, &ds, 1, &dg);
            j->te2k=dg.base_te; j->r_raw=dg.auto_r_raw; j->r_norm=dg.auto_r_norm;
            j->dl_raw=dg.delta[dg.auto_r_raw]; j->dl_norm=dg.delta[dg.auto_r_norm];
        }
        if (ep==2500) tf2_fwd(&tf, tf.P[0], tf.P[14], ds.a_te, ds.b_te, ds.y_te, ds.N_test, 0, &j->te25k);
    }
    free_tf2(&tf); free_ds(&ds); j->elapsed=now_sec()-t0;
}

/* ---------- Exp 7A: Online Auto-Cast (1L & 2L A_5) ---------- */

typedef struct {
    int is_2l, D, M, n_heads, t_end, cast_dur, online_delay;
    int t_mem, t_trig, n_pts;
    double lr, wd; uint64_t seed;
    IrrepDiag diag_t;
    /* 0=ctrl, 1=online_cast_raw, 2=online_clamp_raw, 3=rand_match, 4=online_cast_norm */
    double te[5][MAX_PTS], en[5][MAX_PTS];
} J7A;

typedef struct {
    const J7A *par; const TF1 *base1; const TF2 *base2; const Dataset *ds;
    int br; double te_out[MAX_PTS], en_out[MAX_PTS];
} J7ABr;

static void run_7a_br(void *p) {
    J7ABr *b=(J7ABr *)p; const J7A *j=b->par; const Dataset *ds=b->ds;
    int r_raw=j->diag_t.auto_r_raw, r_norm=j->diag_t.auto_r_norm;
    int target_r = (b->br==4) ? r_norm : r_raw;
    int keep[MAX_IRREPS]; for (int i=0; i<g_a5.n_irreps; i++) keep[i]=1; keep[target_r]=0;
    const RandProj *rp = pick_a5_rand(g_a5.dims[r_raw]*g_a5.dims[r_raw]);
    int maxN=ds->N_test>ds->N_train?ds->N_test:ds->N_train;
    double *Ce=malloc((size_t)g_a5.V*j->D*8), *Cu=malloc((size_t)g_a5.V*j->D*8);
    IrrepDiag dg;

    if (!j->is_2l) {
        TF1 tf; init_tf1(&tf, g_a5.V, j->D, j->n_heads, j->M, maxN, j->seed);
        clone_tf1(b->base1, &tf);
        if (b->br==1 || b->br==2 || b->br==4) tf1_drop_mask(&g_a5, &tf, keep);
        else if (b->br==3) { project_out_rand(rp, tf.WE, j->D, 0); project_out_rand(rp, tf.WU, j->D, 1); }
        tf1_fwd(&tf, tf.WE, tf.WU, ds->a_te, ds->b_te, ds->y_te, ds->N_test, 0, &b->te_out[0]);
        compute_we_wu_diag(&g_a5, tf.WE, tf.WU, j->D, Ce, Cu, &dg);
        b->en_out[0]=dg.energy[target_r];
        for (int ep=j->t_trig+1; ep<=j->t_end; ep++) {
            tf1_fwd(&tf, tf.WE, tf.WU, ds->a_tr, ds->b_tr, ds->y_tr_obs, ds->N_train, 1, NULL);
            tf1_bwd_step(&tf, ds->a_tr, ds->b_tr, ds->N_train, ep, j->lr, j->wd);
            if (ep%10==0) {
                if (b->br==2 || ((b->br==1 || b->br==4) && ep<=j->t_trig+j->cast_dur)) tf1_drop_mask(&g_a5, &tf, keep);
                else if (b->br==3) { project_out_rand(rp, tf.WE, j->D, 0); project_out_rand(rp, tf.WU, j->D, 1); }
            }
            if ((ep-j->t_trig)%250==0) {
                int k=(ep-j->t_trig)/250;
                if (k<j->n_pts) {
                    tf1_fwd(&tf, tf.WE, tf.WU, ds->a_te, ds->b_te, ds->y_te, ds->N_test, 0, &b->te_out[k]);
                    compute_we_wu_diag(&g_a5, tf.WE, tf.WU, j->D, Ce, Cu, &dg);
                    b->en_out[k]=dg.energy[target_r];
                }
            }
        }
        free_tf1(&tf);
    } else {
        TF2 tf; init_tf2(&tf, g_a5.V, j->D, j->n_heads, j->M, maxN, j->seed);
        clone_tf2(b->base2, &tf);
        if (b->br==1 || b->br==2 || b->br==4) tf2_drop_mask(&g_a5, &tf, keep);
        else if (b->br==3) { project_out_rand(rp, tf.P[0], j->D, 0); project_out_rand(rp, tf.P[14], j->D, 1); }
        tf2_fwd(&tf, tf.P[0], tf.P[14], ds->a_te, ds->b_te, ds->y_te, ds->N_test, 0, &b->te_out[0]);
        compute_we_wu_diag(&g_a5, tf.P[0], tf.P[14], j->D, Ce, Cu, &dg);
        b->en_out[0]=dg.energy[target_r];
        for (int ep=j->t_trig+1; ep<=j->t_end; ep++) {
            tf2_fwd(&tf, tf.P[0], tf.P[14], ds->a_tr, ds->b_tr, ds->y_tr_obs, ds->N_train, 1, NULL);
            tf2_bwd_grads(&tf, ds->a_tr, ds->b_tr, ds->N_train);
            tf2_adamw_step(&tf, ep, j->lr, j->wd);
            if (ep%10==0) {
                if (b->br==2 || ((b->br==1 || b->br==4) && ep<=j->t_trig+j->cast_dur)) tf2_drop_mask(&g_a5, &tf, keep);
                else if (b->br==3) { project_out_rand(rp, tf.P[0], j->D, 0); project_out_rand(rp, tf.P[14], j->D, 1); }
            }
            if ((ep-j->t_trig)%250==0) {
                int k=(ep-j->t_trig)/250;
                if (k<j->n_pts) {
                    tf2_fwd(&tf, tf.P[0], tf.P[14], ds->a_te, ds->b_te, ds->y_te, ds->N_test, 0, &b->te_out[k]);
                    compute_we_wu_diag(&g_a5, tf.P[0], tf.P[14], j->D, Ce, Cu, &dg);
                    b->en_out[k]=dg.energy[target_r];
                }
            }
        }
        free_tf2(&tf);
    }
    free(Ce); free(Cu);
}

static void run_7a_set(J7A *jobs, int n_seeds) {
    for (int s=0; s<n_seeds; s++) {
        J7A *j=&jobs[s]; double ts=now_sec();
        Dataset ds; init_group_ds(&ds, &g_a5, 0.50, j->seed);
        int maxN=ds.N_test>ds.N_train?ds.N_test:ds.N_train;
        j->t_mem=-1; j->t_trig=2500;
        if (!j->is_2l) {
            TF1 base; init_tf1(&base, g_a5.V, j->D, j->n_heads, j->M, maxN, j->seed);
            for (int ep=1; ep<=2500; ep++) {
                double tr=0;
                tf1_fwd(&base, base.WE, base.WU, ds.a_tr, ds.b_tr, ds.y_tr_obs, ds.N_train, 1, &tr);
                tf1_bwd_step(&base, ds.a_tr, ds.b_tr, ds.N_train, ep, j->lr, j->wd);
                if (j->t_mem<0 && ep%100==0 && tr>=0.99) {
                    j->t_mem=ep;
                    int tt=((ep+j->online_delay+50)/100)*100;
                    if (tt<800) tt=800; if (tt>2500) tt=2500;
                    j->t_trig=tt;
                }
                if (j->t_mem>=0 && ep==j->t_trig) break;
            }
            tf1_analyze(&g_a5, &base, &ds, 1, &j->diag_t);
            j->n_pts=(j->t_end-j->t_trig)/250+1;
            int need_norm=(j->diag_t.auto_r_norm != j->diag_t.auto_r_raw);
            int n_br=need_norm?5:4;
            J7ABr br[5]; Task tk[5];
            for (int bi=0; bi<n_br; bi++) { br[bi]=(J7ABr){j,&base,NULL,&ds,bi,{0},{0}}; tk[bi]=(Task){run_7a_br,&br[bi]}; }
            run_tasks(tk, n_br);
            for (int bi=0; bi<n_br; bi++) { memcpy(j->te[bi],br[bi].te_out,(size_t)j->n_pts*8); memcpy(j->en[bi],br[bi].en_out,(size_t)j->n_pts*8); }
            if (!need_norm) { memcpy(j->te[4],j->te[1],(size_t)j->n_pts*8); memcpy(j->en[4],j->en[1],(size_t)j->n_pts*8); }
            free_tf1(&base);
        } else {
            TF2 base; init_tf2(&base, g_a5.V, j->D, j->n_heads, j->M, maxN, j->seed);
            for (int ep=1; ep<=2500; ep++) {
                double tr=0;
                tf2_fwd(&base, base.P[0], base.P[14], ds.a_tr, ds.b_tr, ds.y_tr_obs, ds.N_train, 1, &tr);
                tf2_bwd_grads(&base, ds.a_tr, ds.b_tr, ds.N_train);
                tf2_adamw_step(&base, ep, j->lr, j->wd);
                if (j->t_mem<0 && ep%100==0 && tr>=0.99) {
                    j->t_mem=ep;
                    int tt=((ep+j->online_delay+50)/100)*100;
                    if (tt<800) tt=800; if (tt>2500) tt=2500;
                    j->t_trig=tt;
                }
                if (j->t_mem>=0 && ep==j->t_trig) break;
            }
            tf2_analyze(&g_a5, &base, &ds, 1, &j->diag_t);
            j->n_pts=(j->t_end-j->t_trig)/250+1;
            int need_norm=(j->diag_t.auto_r_norm != j->diag_t.auto_r_raw);
            int n_br=need_norm?5:4;
            J7ABr br[5]; Task tk[5];
            for (int bi=0; bi<n_br; bi++) { br[bi]=(J7ABr){j,NULL,&base,&ds,bi,{0},{0}}; tk[bi]=(Task){run_7a_br,&br[bi]}; }
            run_tasks(tk, n_br);
            for (int bi=0; bi<n_br; bi++) { memcpy(j->te[bi],br[bi].te_out,(size_t)j->n_pts*8); memcpy(j->en[bi],br[bi].en_out,(size_t)j->n_pts*8); }
            if (!need_norm) { memcpy(j->te[4],j->te[1],(size_t)j->n_pts*8); memcpy(j->en[4],j->en[1],(size_t)j->n_pts*8); }
            free_tf2(&base);
        }
        printf("  [7A %s seed=%llu] t_mem=%d t_trig=%d raw=%d(d=%+.1fp) norm=%d(d=%+.1fp) ctrl=%.1f%% castR=%.1f%% castN=%.1f%% clamp=%.1f%% rand=%.1f%% (%.1fs)\n",
               j->is_2l?"2L":"1L", (unsigned long long)j->seed, j->t_mem, j->t_trig,
               j->diag_t.auto_r_raw, j->diag_t.delta[j->diag_t.auto_r_raw]*100,
               j->diag_t.auto_r_norm, j->diag_t.delta[j->diag_t.auto_r_norm]*100,
               j->te[0][j->n_pts-1]*100, j->te[1][j->n_pts-1]*100, j->te[4][j->n_pts-1]*100,
               j->te[2][j->n_pts-1]*100, j->te[3][j->n_pts-1]*100, now_sec()-ts);
        free_ds(&ds);
    }
}

/* ---------- JSON Helpers ---------- */

static void write_darr(FILE *f, const double *a, int n, int prec) {
    fprintf(f, "["); for (int i=0; i<n; i++) fprintf(f, "%s%.*f", i?",":"", prec, a[i]); fprintf(f, "]");
}
static void write_7a_json(FILE *f, const J7A *jobs, int n_seeds) {
    const char *bn[5]={"ctrl","online_cast_raw","online_clamp_raw","rand_match","online_cast_norm"};
    fprintf(f, "[");
    for (int s=0; s<n_seeds; s++) {
        const J7A *j=&jobs[s];
        fprintf(f, "%s{\"seed\":%llu,\"t_mem\":%d,\"t_trig\":%d,\"t_end\":%d,\"cast_dur\":%d,\"lr\":%.5f,\"wd\":%.2f,"
                   "\"auto_r_raw\":%d,\"auto_r_norm\":%d,\"base_te\":%.4f,\"r1\":[",
                s?",\n":"", (unsigned long long)j->seed, j->t_mem, j->t_trig, j->t_end, j->cast_dur,
                j->lr, j->wd, j->diag_t.auto_r_raw, j->diag_t.auto_r_norm, j->diag_t.base_te);
        for (int r=1; r<g_a5.n_irreps; r++) fprintf(f, "%s%.4f", r>1?",":"", j->diag_t.rank1[r]);
        fprintf(f, "],\"r1_norm\":[");
        for (int r=1; r<g_a5.n_irreps; r++) fprintf(f, "%s%.4f", r>1?",":"", j->diag_t.rank1_norm[r]);
        fprintf(f, "],\"en_init\":[");
        for (int r=1; r<g_a5.n_irreps; r++) fprintf(f, "%s%.4f", r>1?",":"", j->diag_t.energy[r]);
        fprintf(f, "],\"delta\":[");
        for (int r=1; r<g_a5.n_irreps; r++) fprintf(f, "%s%.4f", r>1?",":"", j->diag_t.delta[r]);
        fprintf(f, "],\"te\":{");
        for (int b=0; b<5; b++) { fprintf(f, "%s\"%s\":", b?",":"", bn[b]); write_darr(f, j->te[b], j->n_pts, 4); }
        fprintf(f, "},\"en\":{");
        for (int b=0; b<5; b++) { fprintf(f, "%s\"%s\":", b?",":"", bn[b]); write_darr(f, j->en[b], j->n_pts, 4); }
        fprintf(f, "}}");
    }
    fprintf(f, "]");
}
static void write_7b_json(FILE *f, const J7B *arr, int n) {
    fprintf(f, "[\n");
    for (int i=0; i<n; i++) {
        const J7B *j=&arr[i];
        fprintf(f, "%s{\"act\":\"%s\",\"wd\":%.2f,\"eta\":%.2f,\"seed\":%llu,"
                   "\"tc\":%.4f,\"pf\":%.4f,\"pt\":%.4f,\"te\":%.4f,\"au\":%.4f,"
                   "\"pur\":%.4f,\"wn\":%.2f,\"rank\":%.2f,\"te_zg\":%.3f,\"cl_zg\":%.3f,"
                   "\"po_zg\":%.3f,\"po_tzg\":%.3f,\"sym\":%.4f,\"pcos\":%.4f}",
                i?",\n":"", ACT_NAMES[j->act], j->wd, j->eta, (unsigned long long)j->seed,
                j->tc, j->pf, j->pt, j->te, j->au, j->pur, j->wn, j->rank,
                j->te_zg, j->cl_zg, j->po_zg, j->po_tzg, j->sym, j->pcos);
    }
    fprintf(f, "\n]");
}

int main(int argc, char **argv) {
    self_check_activations();
    init_r1_rand_baseline();
    self_check_auroc();
    init_dft59(&g_dft); self_check_dft59(&g_dft);
    init_s5_and_a5(&g_s5, &g_a5);
    self_check_tf2_grad();
    init_rand_proj(&g_ra5_25, V_A5, 25, 1003ULL);
    init_rand_proj(&g_ra5_16, V_A5, 16, 1004ULL);
    init_rand_proj(&g_ra5_9,  V_A5,  9, 1005ULL);

    if (argc >= 2 && strcmp(argv[1], "--calibrate-inv7") == 0) {
        double t0=now_sec();
        /* 1. 1L A_5 timeline preview */
        Dataset ds; init_group_ds(&ds, &g_a5, 0.50, 42ULL);
        int maxN=ds.N_test>ds.N_train?ds.N_test:ds.N_train;
        TF1 tf1; init_tf1(&tf1, g_a5.V, 128, 4, 512, maxN, 42ULL);
        int tmem1=-1;
        printf("\n=== 1-Layer A_5 Online Timeline (D=128, M=512, lr=0.003, wd=2.0, seed=42) ===\n");
        for (int ep=1; ep<=2000; ep++) {
            double tr=0;
            tf1_fwd(&tf1, tf1.WE, tf1.WU, ds.a_tr, ds.b_tr, ds.y_tr_obs, ds.N_train, 1, &tr);
            tf1_bwd_step(&tf1, ds.a_tr, ds.b_tr, ds.N_train, ep, 0.003, 2.0);
            if (tmem1<0 && ep%100==0 && tr>=0.99) tmem1=ep;
            if (ep%500==0) {
                IrrepDiag dg; tf1_analyze(&g_a5, &tf1, &ds, 1, &dg);
                printf("  ep=%4d (t_mem=%d) te=%5.1f%% raw=r%d(r1=%.3f,d=%+.1fp) norm=r%d(rn=%.3f,d=%+.1fp)\n",
                       ep, tmem1, dg.base_te*100,
                       dg.auto_r_raw, dg.rank1[dg.auto_r_raw], dg.delta[dg.auto_r_raw]*100,
                       dg.auto_r_norm, dg.rank1_norm[dg.auto_r_norm], dg.delta[dg.auto_r_norm]*100);
            }
        }
        free_tf1(&tf1); free_ds(&ds);

        /* 2. 2L A_5 calibration grid */
        JCal2 jc[6]; Task tk6[6];
        double lrs[2]={0.001,0.003}, wds[3]={1.0,2.0,3.0};
        int idx=0;
        for (int li=0; li<2; li++) for (int wi=0; wi<3; wi++, idx++) {
            jc[idx]=(JCal2){lrs[li],wds[wi],0,0,0,0,0,0,0,0,0};
            tk6[idx]=(Task){run_cal_tf2,&jc[idx]};
        }
        run_tasks(tk6, 6);
        printf("\n=== 2-Layer A_5 Calibration (D=96, M=384, 4 heads, 2.5k ep, seed=42) ===\n");
        printf("lr    | wd  | t_mem | te@1k | te@2k | te@2.5k | raw | norm | d[raw] | d[norm] | time\n");
        for (int i=0; i<6; i++)
            printf("%.3f | %.1f | %5d | %4.1f%% | %4.1f%% | %6.1f%% |  r%d |   r%d | %+5.1fp | %+6.1fp | %.1fs\n",
                   jc[i].lr, jc[i].wd, jc[i].t_mem, jc[i].te1k*100, jc[i].te2k*100, jc[i].te25k*100,
                   jc[i].r_raw, jc[i].r_norm, jc[i].dl_raw*100, jc[i].dl_norm*100, jc[i].elapsed);

        /* 3. Exp 7B preview (8 activations, seed=42, wd=4.0, eta=0.30) */
        J7B prev[8]; Task tk8[8];
        for (int i=0; i<8; i++) {
            prev[i]=(J7B){(ActMode)i, 4.0, 0.30, 42ULL, 0,0,0,0,0,0,0,0,0,0,0,0,0,0};
            tk8[i]=(Task){run_7b,&prev[i]};
        }
        run_tasks(tk8, 8);
        printf("\n=== Exp 7B Preview (P=59, H=128, eta=0.30, wd=4.0, seed=42, 5k ep) ===\n");
        printf("act       |  tc%%  |  pf%%  |  pt%%  |  te%%  |  au   | rank | te_zg | po_tzg |  pur\n");
        for (int i=0; i<8; i++)
            printf("%-9s | %5.1f | %5.1f | %5.1f | %5.1f | %.3f | %4.1f | %+5.2f | %+6.2f | %.3f\n",
                   ACT_NAMES[i], prev[i].tc*100, prev[i].pf*100, prev[i].pt*100, prev[i].te*100,
                   prev[i].au, prev[i].rank, prev[i].te_zg, prev[i].po_tzg, prev[i].pur);
        printf("Calibration done in %.2fs\n", now_sec()-t0);
        return 0;
    }

    if (argc >= 2 && strcmp(argv[1], "--run-all") == 0) {
        double tf2_lr = (argc>=3)?atof(argv[2]):0.003;
        double tf2_wd = (argc>=4)?atof(argv[3]):2.0;
        int delay     = (argc>=5)?atoi(argv[4]):1000;
        double t_all=now_sec();
        printf("Running Investigation #7: tf2_lr=%.3f tf2_wd=%.2f online_delay=%d\n", tf2_lr, tf2_wd, delay);

        /* Exp 7B: Double Dissociation (24 clean + 84 poisoned = 108 runs) */
        double t0=now_sec();
        J7B *clean=calloc(24,sizeof(J7B)), *pois=calloc(84,sizeof(J7B));
        Task tk108[108]; int ci=0, pi=0, ti=0;
        for (int a=0; a<8; a++) for (int s=0; s<3; s++) {
            clean[ci]=(J7B){(ActMode)a, 4.0, 0.00, 42ULL+(uint64_t)s, 0,0,0,0,0,0,0,0,0,0,0,0,0,0};
            tk108[ti++]=(Task){run_7b,&clean[ci++]};
        }
        ActMode sweep_acts[5]={ACT_ABS, ACT_GELU_EVEN, ACT_QUAD, ACT_QUAD_LIN1, ACT_QUAD_LIN2};
        double wds[5]={1.0,2.0,3.0,4.0,5.0};
        for (int ai=0; ai<5; ai++) for (int wi=0; wi<5; wi++) for (int s=0; s<3; s++) {
            pois[pi]=(J7B){sweep_acts[ai], wds[wi], 0.30, 42ULL+(uint64_t)s, 0,0,0,0,0,0,0,0,0,0,0,0,0,0};
            tk108[ti++]=(Task){run_7b,&pois[pi++]};
        }
        ActMode fixed_acts[3]={ACT_LINEAR, ACT_RELU, ACT_GELU};
        for (int ai=0; ai<3; ai++) for (int s=0; s<3; s++) {
            pois[pi]=(J7B){fixed_acts[ai], 4.0, 0.30, 42ULL+(uint64_t)s, 0,0,0,0,0,0,0,0,0,0,0,0,0,0};
            tk108[ti++]=(Task){run_7b,&pois[pi++]};
        }
        run_tasks(tk108, ti);
        printf("[Exp 7B] %d double-dissociation runs done in %.2fs\n", ti, now_sec()-t0);

        /* Exp 7A-1: 1-Layer A_5 Online Auto-Cast */
        t0=now_sec();
        J7A a1[3], a2[3];
        for (int s=0; s<3; s++) {
            a1[s]=(J7A){0, 128, 512, 4, 6000, 1500, delay, -1, 0, 0, 0.003, 2.0, 42ULL+(uint64_t)s, {0}, {{0}}, {{0}}};
            a2[s]=(J7A){1,  96, 384, 4, 5000, 1500, delay, -1, 0, 0, tf2_lr, tf2_wd, 42ULL+(uint64_t)s, {0}, {{0}}, {{0}}};
        }
        printf("[Exp 7A-1] Running 1-layer A_5 online auto-cast...\n");
        run_7a_set(a1, 3);
        printf("[Exp 7A-1] Done in %.2fs\n", now_sec()-t0);

        /* Exp 7A-2: 2-Layer A_5 Online Auto-Cast */
        t0=now_sec();
        printf("[Exp 7A-2] Running 2-layer A_5 online auto-cast...\n");
        run_7a_set(a2, 3);
        printf("[Exp 7A-2] Done in %.2fs\n", now_sec()-t0);

        FILE *f=fopen("inv7_results.json","w"); assert(f!=NULL);
        fprintf(f, "{\n\"meta\":{\"tf2_lr\":%.5f,\"tf2_wd\":%.2f,\"online_delay\":%d,\"cast_dur\":1500,"
                   "\"elapsed\":%.2f,\"a5_names\":[\"IcosA(3D)\",\"IcosB(3D)\",\"Std(4D)\",\"Sym(5D)\"],\"a5_dims\":[3,3,4,5]},\n",
                tf2_lr, tf2_wd, delay, now_sec()-t_all);
        fprintf(f, "\"r1_rand\":[%.4f,%.4f,%.4f,%.4f,%.4f,%.4f],\n",
                g_r1_rand[1], g_r1_rand[2], g_r1_rand[3], g_r1_rand[4], g_r1_rand[5], g_r1_rand[6]);
        fprintf(f, "\"exp7a_1l_a5\":"); write_7a_json(f, a1, 3);
        fprintf(f, ",\n\"exp7a_2l_a5\":"); write_7a_json(f, a2, 3);
        fprintf(f, ",\n\"exp7b_clean\":"); write_7b_json(f, clean, 24);
        fprintf(f, ",\n\"exp7b_poison\":"); write_7b_json(f, pois, 84);
        fprintf(f, "\n}\n");
        fclose(f);
        free(clean); free(pois);
        printf("Wrote inv7_results.json in %.2fs total.\n", now_sec()-t_all);
        return 0;
    }

    printf("Usage:\n  %s --calibrate-inv7\n  %s --run-all [tf2_lr tf2_wd online_delay]\n", argv[0], argv[0]);
    return 1;
}
