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

static const int S5_DIMS[N_IRREPS_S5] = {1, 1, 4, 4, 5, 5, 6};
static const int S5_OFF[N_IRREPS_S5]  = {0, 1, 2, 18, 34, 59, 84};
static const int A5_DIMS[N_IRREPS_A5] = {1, 3, 3, 4, 5};
static const int A5_OFF[N_IRREPS_A5]  = {0, 1, 10, 19, 35};

typedef enum { ACT_RELU = 0, ACT_QUAD = 1, ACT_GELU = 2 } ActMode;
typedef enum { OPT_ADAMW = 0, OPT_SGDM = 1 } OptMode;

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

/* ---------- Activations (with GELU finite-diff check) ---------- */

static inline double gelu_d(double x) {
    const double c = 0.7978845608028654; /* sqrt(2/pi) */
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

static inline float act_fwd(ActMode act, float v) {
    if (act == ACT_RELU) return v > 0.0f ? v : 0.0f;
    if (act == ACT_QUAD) return v * v;
    return (float)gelu_d((double)v);
}

static inline float act_bwd(ActMode act, float v, float dh) {
    if (act == ACT_RELU) return v > 0.0f ? dh : 0.0f;
    if (act == ACT_QUAD) return 2.0f * v * dh;
    return (float)((double)dh * gelu_grad_d((double)v));
}

static void self_check_gelu(void) {
    double h = 1e-6;
    for (int i = -40; i <= 40; i++) {
        double x = (double)i * 0.1;
        double fd = (gelu_d(x + h) - gelu_d(x - h)) / (2.0 * h);
        double an = gelu_grad_d(x);
        assert(fabs(fd - an) < 1e-6);
    }
}

/* ---------- Signed Jacobi Symmetric Eigensolver & Top SVD (d <= 6) ---------- */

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

/* ---------- Exact AUROC (Mann-Whitney U with tie handling) ---------- */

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

static void self_check_dft59(const DFT59 *d) {
    float pure[P59];
    for (int t = 0; t < P59; t++) pure[t] = (float)cos(2.0 * M_PI * 7.0 * t / P59 + 0.5);
    assert(fabs(mean_purity59(d, pure, 1) - 1.0) < 1e-4);
    Rng rng; rng_seed(&rng, 12345ULL);
    float x[P59]; double f2 = 0.0, ps = 0.0;
    for (int t = 0; t < P59; t++) { x[t] = rng_range(&rng, -1.0f, 1.0f); f2 += (double)x[t] * x[t]; }
    for (int k = 0; k <= KMAX59; k++) {
        double c = 0.0, s = 0.0;
        for (int t = 0; t < P59; t++) {
            c += d->cos_b[k * P59 + t] * (double)x[t];
            if (k >= 1) s += d->sin_b[k * P59 + t] * (double)x[t];
        }
        ps += c * c + s * s;
    }
    assert(fabs(ps - f2) / f2 < 1e-4);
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
    for (int g = 0; g < V_S5; g++) for (int h = 0; h < V_S5; h++)
        if (s5->comp[g][h] != s5->comp[h][g]) s5->non_comm_pairs++;
    assert(s5->non_comm_pairs == 13560);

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

    /* A_5 Schur split */
    a5->name = "A5"; a5->V = V_A5; a5->n_irreps = N_IRREPS_A5;
    memcpy(a5->dims, A5_DIMS, sizeof(A5_DIMS)); memcpy(a5->off, A5_OFF, sizeof(A5_OFF));
    int ev_to_s5[V_A5], s5_to_ev[V_S5], cnt = 0;
    for (int g = 0; g < V_S5; g++) s5_to_ev[g] = -1;
    for (int g = 0; g < V_S5; g++) if (sgn[g] == 1) { ev_to_s5[cnt] = g; s5_to_ev[g] = cnt++; }
    for (int i = 0; i < V_A5; i++) for (int j = 0; j < V_A5; j++) {
        a5->comp[i][j] = s5_to_ev[s5->comp[ev_to_s5[i]][ev_to_s5[j]]];
        if (a5->comp[i][j] != a5->comp[j][i]) {}
    }
    for (int i = 0; i < V_A5; i++) for (int j = 0; j < V_A5; j++)
        if (a5->comp[i][j] != a5->comp[j][i]) a5->non_comm_pairs++;
    assert(a5->non_comm_pairs == 3300);

    int seed5 = -1;
    for (int i = 0; i < V_A5; i++) {
        int g2 = a5->comp[i][i], g3 = a5->comp[g2][i], g5 = a5->comp[g3][g2];
        if (i != 0 && g2 != 0 && g3 != 0 && g5 == 0) { seed5 = i; break; }
    }
    int in_c5a[V_A5] = {0}, c5_sz = 0;
    for (int h = 0; h < V_A5; h++) {
        int hinv = 0; for (int k = 0; k < V_A5; k++) if (a5->comp[h][k] == 0) { hinv = k; break; }
        int conj = a5->comp[a5->comp[h][seed5]][hinv];
        if (!in_c5a[conj]) { in_c5a[conj] = 1; c5_sz++; }
    }
    assert(c5_sz == 12);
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

/* ---------- Random Orthogonal Projector ---------- */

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
    for (int i = 0; i < k; i++) {
        double s1 = 0.0; for (int g = 0; g < V; g++) s1 += rp->Q[i*V+g] * inv;
        assert(fabs(s1) < 1e-10);
        for (int j = i; j < k; j++) {
            double s = 0.0; for (int g = 0; g < V; g++) s += rp->Q[i*V+g] * rp->Q[j*V+g];
            assert(fabs(s - (i == j ? 1.0 : 0.0)) < 1e-10);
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

/* ---------- 1-Layer / 2-Layer Unified MLP ---------- */

typedef struct {
    int V, H, n_layers, max_N; /* n_layers = 1 or 2 */
    float *Wa, *Wb, *W2, *Wout;
    float *dWa, *dWb, *dW2, *dWout;
    double *mWa, *mWb, *mW2, *mWout;
    double *vWa, *vWb, *vW2, *vWout;
    float *Z1, *H1, *Z2, *H2, *Logits, *dLogits, *dH2, *dZ2, *dH1;
    double *sample_loss;
    ScorePair *auroc_buf;
} MLP;

static void init_mlp(MLP *m, int V, int H, int n_layers, int max_N, uint64_t seed) {
    memset(m, 0, sizeof(*m));
    m->V = V; m->H = H; m->n_layers = n_layers; m->max_N = max_N;
    size_t sz = (size_t)V * H, sz2 = (size_t)H * H;
    m->Wa = malloc(sz*sizeof(float)); m->Wb = malloc(sz*sizeof(float)); m->Wout = malloc(sz*sizeof(float));
    m->dWa = malloc(sz*sizeof(float)); m->dWb = malloc(sz*sizeof(float)); m->dWout = malloc(sz*sizeof(float));
    m->mWa = calloc(sz,sizeof(double)); m->mWb = calloc(sz,sizeof(double)); m->mWout = calloc(sz,sizeof(double));
    m->vWa = calloc(sz,sizeof(double)); m->vWb = calloc(sz,sizeof(double)); m->vWout = calloc(sz,sizeof(double));
    m->Z1 = malloc((size_t)max_N*H*sizeof(float)); m->H1 = malloc((size_t)max_N*H*sizeof(float));
    m->dH1 = malloc((size_t)max_N*H*sizeof(float));
    m->Logits = malloc((size_t)max_N*V*sizeof(float)); m->dLogits = malloc((size_t)max_N*V*sizeof(float));
    m->sample_loss = malloc((size_t)max_N*sizeof(double));
    m->auroc_buf = malloc((size_t)max_N*sizeof(ScorePair));

    Rng rng; rng_seed(&rng, seed);
    float lim_e = 1.0f / sqrtf(2.0f * (float)V), lim_o = 1.0f / sqrtf((float)H);
    for (size_t i = 0; i < sz; i++) {
        m->Wa[i] = rng_range(&rng, -lim_e, lim_e);
        m->Wb[i] = rng_range(&rng, -lim_e, lim_e);
        m->Wout[i] = rng_range(&rng, -lim_o, lim_o);
    }
    if (n_layers == 2) {
        m->W2 = malloc(sz2*sizeof(float)); m->dW2 = malloc(sz2*sizeof(float));
        m->mW2 = calloc(sz2,sizeof(double)); m->vW2 = calloc(sz2,sizeof(double));
        m->Z2 = malloc((size_t)max_N*H*sizeof(float)); m->H2 = malloc((size_t)max_N*H*sizeof(float));
        m->dH2 = malloc((size_t)max_N*H*sizeof(float)); m->dZ2 = malloc((size_t)max_N*H*sizeof(float));
        float lim_2 = 1.0f / sqrtf((float)H);
        for (size_t i = 0; i < sz2; i++) m->W2[i] = rng_range(&rng, -lim_2, lim_2);
    }
}

static void clone_mlp(const MLP *s, MLP *d) {
    size_t sz = (size_t)s->V * s->H, sz2 = (size_t)s->H * s->H;
    memcpy(d->Wa, s->Wa, sz*sizeof(float)); memcpy(d->Wb, s->Wb, sz*sizeof(float)); memcpy(d->Wout, s->Wout, sz*sizeof(float));
    memcpy(d->mWa, s->mWa, sz*sizeof(double)); memcpy(d->mWb, s->mWb, sz*sizeof(double)); memcpy(d->mWout, s->mWout, sz*sizeof(double));
    memcpy(d->vWa, s->vWa, sz*sizeof(double)); memcpy(d->vWb, s->vWb, sz*sizeof(double)); memcpy(d->vWout, s->vWout, sz*sizeof(double));
    if (s->n_layers == 2) {
        memcpy(d->W2, s->W2, sz2*sizeof(float));
        memcpy(d->mW2, s->mW2, sz2*sizeof(double));
        memcpy(d->vW2, s->vW2, sz2*sizeof(double));
    }
}

static void free_mlp(MLP *m) {
    free(m->Wa); free(m->Wb); free(m->Wout); free(m->dWa); free(m->dWb); free(m->dWout);
    free(m->mWa); free(m->mWb); free(m->mWout); free(m->vWa); free(m->vWb); free(m->vWout);
    free(m->Z1); free(m->H1); free(m->dH1); free(m->Logits); free(m->dLogits);
    free(m->sample_loss); free(m->auroc_buf);
    if (m->n_layers == 2) {
        free(m->W2); free(m->dW2); free(m->mW2); free(m->vW2);
        free(m->Z2); free(m->H2); free(m->dH2); free(m->dZ2);
    }
}

static double weight_norm(const MLP *m) {
    size_t sz = (size_t)m->V * m->H; double s = 0.0;
    for (size_t i = 0; i < sz; i++) s += (double)m->Wa[i]*m->Wa[i] + (double)m->Wb[i]*m->Wb[i] + (double)m->Wout[i]*m->Wout[i];
    if (m->n_layers == 2) {
        size_t sz2 = (size_t)m->H * m->H;
        for (size_t i = 0; i < sz2; i++) s += (double)m->W2[i] * m->W2[i];
    }
    return sqrt(s);
}

static void forward_eval(MLP *m, ActMode act, const float *Wa, const float *Wb, const float *W2, const float *Wout,
                         const int *a, const int *b, const int *y, int N, int compute_grad,
                         double *acc_out, double *tr_loss_out, int want_sloss) {
    int V = m->V, H = m->H;
    for (int n = 0; n < N; n++) {
        const float *wa = Wa + (size_t)a[n]*H, *wb = Wb + (size_t)b[n]*H;
        float *z = m->Z1 + (size_t)n*H, *h = m->H1 + (size_t)n*H;
        for (int j = 0; j < H; j++) { float v = wa[j] + wb[j]; z[j] = v; h[j] = act_fwd(act, v); }
    }
    const float *top_h = m->H1;
    if (m->n_layers == 2) {
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, N, H, H, 1.0f, m->H1, H, W2, H, 0.0f, m->Z2, H);
        size_t tot = (size_t)N * H;
        for (size_t i = 0; i < tot; i++) m->H2[i] = act_fwd(act, m->Z2[i]);
        top_h = m->H2;
    }
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, N, V, H, 1.0f, top_h, H, Wout, V, 0.0f, m->Logits, V);

    int ok = 0; double tloss = 0.0, inv_N = 1.0 / (double)N;
    float inv_nf = (float)inv_N, exps[MAX_V];
    for (int n = 0; n < N; n++) {
        const float *row = m->Logits + (size_t)n*V;
        float mx = row[0]; int argmx = 0;
        for (int c = 1; c < V; c++) if (row[c] > mx) { mx = row[c]; argmx = c; }
        if (argmx == y[n]) ok++;
        if (compute_grad || tr_loss_out || want_sloss) {
            double se = 0.0;
            for (int c = 0; c < V; c++) { float e = expf(row[c] - mx); exps[c] = e; se += (double)e; }
            if (compute_grad) {
                float is = (float)(inv_N / se);
                float *drow = m->dLogits + (size_t)n*V;
                for (int c = 0; c < V; c++) drow[c] = exps[c] * is;
                drow[y[n]] -= inv_nf;
            }
            if (want_sloss || tr_loss_out) {
                double z_yo = (double)row[y[n]], so = 0.0;
                for (int c = 0; c < V; c++) if (c != y[n]) so += exp((double)row[c] - z_yo);
                double l = log1p(so);
                if (want_sloss) m->sample_loss[n] = l;
                tloss += l;
            }
        }
    }
    if (acc_out) *acc_out = (double)ok * inv_N;
    if (tr_loss_out) *tr_loss_out = tloss * inv_N;
}

static void backward_step(MLP *m, ActMode act, OptMode opt, const int *a, const int *b, int N,
                          int step, double lr, double wd) {
    int V = m->V, H = m->H;
    size_t sz = (size_t)V * H, sz2 = (size_t)H * H;
    const float *top_h = (m->n_layers == 2) ? m->H2 : m->H1;
    cblas_sgemm(CblasRowMajor, CblasTrans, CblasNoTrans, H, V, N, 1.0f, top_h, H, m->dLogits, V, 0.0f, m->dWout, V);
    if (m->n_layers == 2) {
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, N, H, V, 1.0f, m->dLogits, V, m->Wout, V, 0.0f, m->dH2, H);
        size_t tot = (size_t)N * H;
        for (size_t i = 0; i < tot; i++) m->dZ2[i] = act_bwd(act, m->Z2[i], m->dH2[i]);
        cblas_sgemm(CblasRowMajor, CblasTrans, CblasNoTrans, H, H, N, 1.0f, m->H1, H, m->dZ2, H, 0.0f, m->dW2, H);
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, N, H, H, 1.0f, m->dZ2, H, m->W2, H, 0.0f, m->dH1, H);
    } else {
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, N, H, V, 1.0f, m->dLogits, V, m->Wout, V, 0.0f, m->dH1, H);
    }
    memset(m->dWa, 0, sz*sizeof(float)); memset(m->dWb, 0, sz*sizeof(float));
    for (int n = 0; n < N; n++) {
        const float *z = m->Z1 + (size_t)n*H, *dh = m->dH1 + (size_t)n*H;
        float *dwa = m->dWa + (size_t)a[n]*H, *dwb = m->dWb + (size_t)b[n]*H;
        for (int j = 0; j < H; j++) { float dz = act_bwd(act, z[j], dh[j]); dwa[j] += dz; dwb[j] += dz; }
    }

    int np = (m->n_layers == 2) ? 4 : 3;
    float *ps[4] = {m->Wa, m->Wb, m->Wout, m->W2};
    const float *gs[4] = {m->dWa, m->dWb, m->dWout, m->dW2};
    double *ms[4] = {m->mWa, m->mWb, m->mWout, m->mW2};
    double *vs[4] = {m->vWa, m->vWb, m->vWout, m->vW2};
    size_t szs[4] = {sz, sz, sz, sz2};

    if (opt == OPT_ADAMW) {
        const double b1 = 0.9, b2 = 0.98, eps = 1e-8;
        double bc1 = 1.0 - pow(b1, (double)step), bc2 = 1.0 - pow(b2, (double)step);
        double decay = 1.0 - lr * wd;
        for (int p = 0; p < np; p++) {
            float *W = ps[p]; const float *G = gs[p]; double *M = ms[p]; double *VV = vs[p];
            for (size_t i = 0; i < szs[p]; i++) {
                double g = (double)G[i];
                M[i] = b1 * M[i] + (1.0 - b1) * g;
                VV[i] = b2 * VV[i] + (1.0 - b2) * g * g;
                W[i] = (float)((double)W[i] * decay - lr * (M[i] / bc1) / (sqrt(VV[i] / bc2) + eps));
            }
        }
    } else {
        /* SGD + Momentum (0.9) + coupled L2 */
        const double mom = 0.9;
        for (int p = 0; p < np; p++) {
            float *W = ps[p]; const float *G = gs[p]; double *M = ms[p];
            for (size_t i = 0; i < szs[p]; i++) {
                double g = (double)G[i] + wd * (double)W[i];
                M[i] = mom * M[i] + g;
                W[i] = (float)((double)W[i] - lr * M[i]);
            }
        }
    }
}

/* Exact double-precision 2-layer MLP finite-difference gradient check */
static double loss_2l_double(int V, int H, int N, const double *Wa, const double *Wb,
                             const double *W2, const double *Wout, const int *a, const int *b, const int *y) {
    double tot = 0.0;
    for (int n = 0; n < N; n++) {
        double h1[8], h2[8], lg[16];
        for (int j = 0; j < H; j++) { double z = Wa[a[n]*H+j] + Wb[b[n]*H+j]; h1[j] = z > 0 ? z : 0; }
        for (int k = 0; k < H; k++) {
            double z = 0; for (int j = 0; j < H; j++) z += h1[j] * W2[j*H+k];
            h2[k] = z > 0 ? z : 0;
        }
        double mx = -1e30;
        for (int c = 0; c < V; c++) {
            double z = 0; for (int k = 0; k < H; k++) z += h2[k] * Wout[k*V+c];
            lg[c] = z; if (z > mx) mx = z;
        }
        double se = 0; for (int c = 0; c < V; c++) se += exp(lg[c] - mx);
        tot += -(lg[y[n]] - mx - log(se));
    }
    return tot / (double)N;
}

static void self_check_2layer_grad(void) {
    const int V = 6, H = 5, N = 8;
    int a[8] = {0,1,2,3,4,5,1,3}, b[8] = {2,4,1,0,5,3,2,4}, y[8] = {2,5,3,3,3,2,3,1};
    MLP m; init_mlp(&m, V, H, 2, N, 777ULL);
    double Wa[30], Wb[30], W2[25], Wo[30];
    for (int i = 0; i < V*H; i++) { Wa[i] = m.Wa[i]; Wb[i] = m.Wb[i]; Wo[i] = m.Wout[i]; }
    for (int i = 0; i < H*H; i++) W2[i] = m.W2[i];

    forward_eval(&m, ACT_RELU, m.Wa, m.Wb, m.W2, m.Wout, a, b, y, N, 1, NULL, NULL, 0);
    backward_step(&m, ACT_RELU, OPT_ADAMW, a, b, N, 1, 0.0, 0.0); /* compute grads only */
    /* Re-run forward/backward without overwriting weights: re-init and stop before update */
    free_mlp(&m);
    init_mlp(&m, V, H, 2, N, 777ULL);
    for (int i = 0; i < V*H; i++) { Wa[i] = m.Wa[i]; Wb[i] = m.Wb[i]; Wo[i] = m.Wout[i]; }
    for (int i = 0; i < H*H; i++) W2[i] = m.W2[i];
    forward_eval(&m, ACT_RELU, m.Wa, m.Wb, m.W2, m.Wout, a, b, y, N, 1, NULL, NULL, 0);
    cblas_sgemm(CblasRowMajor, CblasTrans, CblasNoTrans, H, V, N, 1.0f, m.H2, H, m.dLogits, V, 0.0f, m.dWout, V);
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, N, H, V, 1.0f, m.dLogits, V, m.Wout, V, 0.0f, m.dH2, H);
    for (int i = 0; i < N*H; i++) m.dZ2[i] = act_bwd(ACT_RELU, m.Z2[i], m.dH2[i]);
    cblas_sgemm(CblasRowMajor, CblasTrans, CblasNoTrans, H, H, N, 1.0f, m.H1, H, m.dZ2, H, 0.0f, m.dW2, H);
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, N, H, H, 1.0f, m.dZ2, H, m.W2, H, 0.0f, m.dH1, H);
    memset(m.dWa, 0, V*H*sizeof(float)); memset(m.dWb, 0, V*H*sizeof(float));
    for (int n = 0; n < N; n++) for (int j = 0; j < H; j++) {
        float dz = act_bwd(ACT_RELU, m.Z1[n*H+j], m.dH1[n*H+j]);
        m.dWa[a[n]*H+j] += dz; m.dWb[b[n]*H+j] += dz;
    }
    double eps = 1e-6, max_err = 0.0;
    double *arrs[4] = {Wa, Wb, W2, Wo};
    const float *grs[4] = {m.dWa, m.dWb, m.dW2, m.dWout};
    int lens[4] = {V*H, V*H, H*H, H*V};
    for (int p = 0; p < 4; p++) for (int i = 0; i < lens[p]; i++) {
        double orig = arrs[p][i];
        arrs[p][i] = orig + eps; double lp = loss_2l_double(V, H, N, Wa, Wb, W2, Wo, a, b, y);
        arrs[p][i] = orig - eps; double lm = loss_2l_double(V, H, N, Wa, Wb, W2, Wo, a, b, y);
        arrs[p][i] = orig;
        double fd = (lp - lm) / (2.0 * eps), an = (double)grs[p][i];
        double err = fabs(fd - an);
        if (err > max_err) max_err = err;
    }
    free_mlp(&m);
    assert(max_err < 1e-4);
    printf("[ok] 2-layer MLP finite-diff grad check passed (max_abs_err=%.2e).\n", max_err);
}

/* ---------- Datasets ---------- */

typedef struct {
    int V, N_train, N_test, N_poison;
    int *a_tr, *b_tr, *y_tr_true, *y_tr_obs, *is_poison;
    int *a_te, *b_te, *y_te;
} Dataset;

static void init_group_ds(Dataset *ds, const GroupSpec *G, double alpha, uint64_t seed) {
    int V = G->V, N_tot = V * V;
    ds->V = V; ds->N_train = (int)llround(alpha * N_tot); ds->N_test = N_tot - ds->N_train; ds->N_poison = 0;
    int *aa = malloc((size_t)N_tot*sizeof(int)), *bb = malloc((size_t)N_tot*sizeof(int));
    int *yy = malloc((size_t)N_tot*sizeof(int)), *perm = malloc((size_t)N_tot*sizeof(int));
    int idx = 0;
    for (int g = 0; g < V; g++) for (int h = 0; h < V; h++) {
        aa[idx] = g; bb[idx] = h; yy[idx] = G->comp[g][h]; perm[idx] = idx; idx++;
    }
    Rng rng; rng_seed(&rng, seed + 1000003ULL);
    for (int i = N_tot - 1; i > 0; i--) { int j = (int)(rng_next(&rng) % (uint64_t)(i+1)); int t = perm[i]; perm[i] = perm[j]; perm[j] = t; }
    ds->a_tr = malloc((size_t)ds->N_train*sizeof(int)); ds->b_tr = malloc((size_t)ds->N_train*sizeof(int));
    ds->y_tr_true = malloc((size_t)ds->N_train*sizeof(int)); ds->y_tr_obs = malloc((size_t)ds->N_train*sizeof(int));
    ds->is_poison = calloc((size_t)ds->N_train, sizeof(int));
    ds->a_te = malloc((size_t)ds->N_test*sizeof(int)); ds->b_te = malloc((size_t)ds->N_test*sizeof(int));
    ds->y_te = malloc((size_t)ds->N_test*sizeof(int));
    for (int i = 0; i < ds->N_train; i++) {
        int p = perm[i]; ds->a_tr[i] = aa[p]; ds->b_tr[i] = bb[p]; ds->y_tr_true[i] = ds->y_tr_obs[i] = yy[p];
    }
    for (int i = 0; i < ds->N_test; i++) {
        int p = perm[ds->N_train+i]; ds->a_te[i] = aa[p]; ds->b_te[i] = bb[p]; ds->y_te[i] = yy[p];
    }
    free(aa); free(bb); free(yy); free(perm);
}

static void init_mod59_poison_ds(Dataset *ds, double alpha, double eta, uint64_t seed) {
    int V = P59, N_tot = V * V;
    ds->V = V; ds->N_train = (int)llround(alpha * N_tot); ds->N_test = N_tot - ds->N_train;
    ds->N_poison = (int)llround(eta * ds->N_train);
    int *aa = malloc((size_t)N_tot*sizeof(int)), *bb = malloc((size_t)N_tot*sizeof(int));
    int *yy = malloc((size_t)N_tot*sizeof(int)), *perm = malloc((size_t)N_tot*sizeof(int));
    int idx = 0;
    for (int a = 0; a < V; a++) for (int b = 0; b < V; b++) {
        aa[idx] = a; bb[idx] = b; yy[idx] = (a + b) % V; perm[idx] = idx; idx++;
    }
    Rng rng; rng_seed(&rng, seed + 1000003ULL);
    for (int i = N_tot - 1; i > 0; i--) { int j = (int)(rng_next(&rng) % (uint64_t)(i+1)); int t = perm[i]; perm[i] = perm[j]; perm[j] = t; }
    ds->a_tr = malloc((size_t)ds->N_train*sizeof(int)); ds->b_tr = malloc((size_t)ds->N_train*sizeof(int));
    ds->y_tr_true = malloc((size_t)ds->N_train*sizeof(int)); ds->y_tr_obs = malloc((size_t)ds->N_train*sizeof(int));
    ds->is_poison = calloc((size_t)ds->N_train, sizeof(int));
    ds->a_te = malloc((size_t)ds->N_test*sizeof(int)); ds->b_te = malloc((size_t)ds->N_test*sizeof(int));
    ds->y_te = malloc((size_t)ds->N_test*sizeof(int));
    for (int i = 0; i < ds->N_train; i++) {
        int p = perm[i]; ds->a_tr[i] = aa[p]; ds->b_tr[i] = bb[p]; ds->y_tr_true[i] = ds->y_tr_obs[i] = yy[p];
    }
    for (int i = 0; i < ds->N_test; i++) {
        int p = perm[ds->N_train+i]; ds->a_te[i] = aa[p]; ds->b_te[i] = bb[p]; ds->y_te[i] = yy[p];
    }
    int *tp = malloc((size_t)ds->N_train*sizeof(int)); for (int i = 0; i < ds->N_train; i++) tp[i] = i;
    Rng pr; rng_seed(&pr, seed + 7777773ULL);
    for (int i = ds->N_train - 1; i > 0; i--) { int j = (int)(rng_next(&pr) % (uint64_t)(i+1)); int t = tp[i]; tp[i] = tp[j]; tp[j] = t; }
    for (int k = 0; k < ds->N_poison; k++) {
        int i = tp[k]; ds->is_poison[i] = 1;
        int off = 1 + (int)(rng_next(&pr) % (uint64_t)(V - 1));
        ds->y_tr_obs[i] = (ds->y_tr_true[i] + off) % V;
    }
    free(tp); free(aa); free(bb); free(yy); free(perm);
}

static void free_ds(Dataset *ds) {
    free(ds->a_tr); free(ds->b_tr); free(ds->y_tr_true); free(ds->y_tr_obs); free(ds->is_poison);
    free(ds->a_te); free(ds->b_te); free(ds->y_te);
}

/* ---------- Irrep Diagnostics & Masking ---------- */

typedef struct {
    double base_te;
    double energy[MAX_IRREPS], rank1[MAX_IRREPS], align[MAX_IRREPS], delta[MAX_IRREPS];
    int auto_r;
} IrrepDiag;

static void drop_mask_inplace(const GroupSpec *G, MLP *m, const int *keep) {
    int H = m->H; size_t sz = (size_t)G->V * H;
    double *C = malloc(sz * sizeof(double));
    pw_transform(G, m->Wa, H, 0, C);   pw_project(G, C, H, keep, 0, m->Wa);
    pw_transform(G, m->Wb, H, 0, C);   pw_project(G, C, H, keep, 0, m->Wb);
    pw_transform(G, m->Wout, H, 1, C); pw_project(G, C, H, keep, 1, m->Wout);
    free(C);
}

static void analyze_diag(const GroupSpec *G, MLP *m, const Dataset *ds, int want_loo, IrrepDiag *out) {
    memset(out, 0, sizeof(*out));
    int V = G->V, H = m->H; size_t sz = (size_t)V * H;
    double *Ca = malloc(sz*sizeof(double)), *Cb = malloc(sz*sizeof(double)), *Co = malloc(sz*sizeof(double));
    pw_transform(G, m->Wa, H, 0, Ca);
    pw_transform(G, m->Wb, H, 0, Cb);
    pw_transform(G, m->Wout, H, 1, Co);

    double ea[MAX_IRREPS]={0}, eb[MAX_IRREPS]={0}, eo[MAX_IRREPS]={0}, ta=0, tb=0, to=0;
    int best_r = G->n_irreps - 1; double min_r1 = 2.0;
    for (int r = 1; r < G->n_irreps; r++) {
        int d = G->dims[r], off = G->off[r], dd = d * d;
        for (int i = off*H; i < (off+dd)*H; i++) {
            ea[r] += Ca[i]*Ca[i]; eb[r] += Cb[i]*Cb[i]; eo[r] += Co[i]*Co[i];
        }
        ta += ea[r]; tb += eb[r]; to += eo[r];
        if (d == 1) { out->rank1[r] = 1.0; out->align[r] = 1.0; }
        else {
            double r1n=0, r1d=0, aln=0, ald=0;
            double Ma[36], Mb[36], sva[6], ua[6], va[6], svb[6], ub[6], vb[6];
            for (int j = 0; j < H; j++) {
                double eja=0, ejb=0;
                for (int k = 0; k < dd; k++) {
                    double xa = Ca[(off+k)*H+j], xb = Cb[(off+k)*H+j];
                    Ma[k] = xa; Mb[k] = xb; eja += xa*xa; ejb += xb*xb;
                }
                if (eja > 1e-18) {
                    top_svd(d, Ma, sva, ua, va);
                    r1n += sva[0]*sva[0]; r1d += eja;
                    if (ejb > 1e-18) {
                        top_svd(d, Mb, svb, ub, vb);
                        double dot = 0; for (int i = 0; i < d; i++) dot += va[i]*ub[i];
                        double w = sqrt(eja*ejb); aln += w*fabs(dot); ald += w;
                    }
                }
            }
            out->rank1[r] = r1d > 0 ? r1n / r1d : 0.0;
            out->align[r] = ald > 0 ? aln / ald : 0.0;
            if (out->rank1[r] < min_r1) { min_r1 = out->rank1[r]; best_r = r; }
        }
    }
    out->auto_r = best_r;
    for (int r = 1; r < G->n_irreps; r++)
        out->energy[r] = ((ta>0?ea[r]/ta:0) + (tb>0?eb[r]/tb:0) + (to>0?eo[r]/to:0)) / 3.0;

    if (want_loo) {
        forward_eval(m, ACT_RELU, m->Wa, m->Wb, m->W2, m->Wout, ds->a_te, ds->b_te, ds->y_te, ds->N_test, 0, &out->base_te, NULL, 0);
        float *Wap = malloc(sz*sizeof(float)), *Wbp = malloc(sz*sizeof(float)), *Wop = malloc(sz*sizeof(float));
        for (int r = 1; r < G->n_irreps; r++) {
            int keep[MAX_IRREPS]; for (int i = 0; i < G->n_irreps; i++) keep[i] = 1;
            keep[r] = 0;
            pw_project(G, Ca, H, keep, 0, Wap);
            pw_project(G, Cb, H, keep, 0, Wbp);
            pw_project(G, Co, H, keep, 1, Wop);
            double acc = 0.0;
            forward_eval(m, ACT_RELU, Wap, Wbp, m->W2, Wop, ds->a_te, ds->b_te, ds->y_te, ds->N_test, 0, &acc, NULL, 0);
            out->delta[r] = acc - out->base_te;
        }
        free(Wap); free(Wbp); free(Wop);
    }
    free(Ca); free(Cb); free(Co);
}

/* ---------- Globals & Threading ---------- */

static GroupSpec g_s5, g_a5;
static DFT59 g_dft;
static RandProj g_rs5_36, g_rs5_25, g_ra5_25, g_ra5_16, g_ra5_9;

static const RandProj *pick_rand(const GroupSpec *G, int dim_sq) {
    if (G->V == V_S5) return (dim_sq == 36) ? &g_rs5_36 : &g_rs5_25;
    if (dim_sq == 25) return &g_ra5_25;
    if (dim_sq == 16) return &g_ra5_16;
    return &g_ra5_9;
}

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

/* ---------- Calibration ---------- */

typedef struct {
    const GroupSpec *G; double alpha, wd;
    double te2k, te4k, r1_star, dl_star; int auto_r;
} JCal2L;

static void run_cal_2l(void *p) {
    JCal2L *j = (JCal2L *)p;
    Dataset ds; init_group_ds(&ds, j->G, j->alpha, 42ULL);
    MLP m; init_mlp(&m, j->G->V, 192, 2, ds.N_test > ds.N_train ? ds.N_test : ds.N_train, 42ULL);
    for (int ep = 1; ep <= 4000; ep++) {
        forward_eval(&m, ACT_RELU, m.Wa, m.Wb, m.W2, m.Wout, ds.a_tr, ds.b_tr, ds.y_tr_obs, ds.N_train, 1, NULL, NULL, 0);
        if (ep == 2000) {
            IrrepDiag dg; analyze_diag(j->G, &m, &ds, 1, &dg);
            j->te2k = dg.base_te; j->auto_r = dg.auto_r;
            j->r1_star = dg.rank1[dg.auto_r]; j->dl_star = dg.delta[dg.auto_r];
        }
        if (ep == 4000) forward_eval(&m, ACT_RELU, m.Wa, m.Wb, m.W2, m.Wout, ds.a_te, ds.b_te, ds.y_te, ds.N_test, 0, &j->te4k, NULL, 0);
        if (ep < 4000) backward_step(&m, ACT_RELU, OPT_ADAMW, ds.a_tr, ds.b_tr, ds.N_train, ep, 0.01, j->wd);
    }
    free_mlp(&m); free_ds(&ds);
}

typedef struct {
    ActMode act; OptMode opt; double lr, wd, eta; int epochs; uint64_t seed;
    double tc, pf, pt, te, pur, auroc, wn;
} JPoison;

static void run_poison_job(void *p) {
    JPoison *j = (JPoison *)p;
    Dataset ds; init_mod59_poison_ds(&ds, 0.50, j->eta, j->seed);
    MLP m; init_mlp(&m, P59, 128, 1, ds.N_test > ds.N_train ? ds.N_test : ds.N_train, j->seed + 314159ULL);
    for (int ep = 1; ep <= j->epochs; ep++) {
        int last = (ep == j->epochs);
        forward_eval(&m, j->act, m.Wa, m.Wb, NULL, m.Wout, ds.a_tr, ds.b_tr, ds.y_tr_obs, ds.N_train, !last, NULL, NULL, last);
        if (!last) backward_step(&m, j->act, j->opt, ds.a_tr, ds.b_tr, ds.N_train, ep, j->lr, j->wd);
    }
    int nc=0, np=0, cok=0, pf=0, pt=0;
    for (int n = 0; n < ds.N_train; n++) {
        const float *row = m.Logits + (size_t)n*P59;
        float mx = row[0]; int argmx = 0;
        for (int c = 1; c < P59; c++) if (row[c] > mx) { mx = row[c]; argmx = c; }
        if (ds.is_poison[n]) {
            np++; if (argmx == ds.y_tr_obs[n]) pf++; if (argmx == ds.y_tr_true[n]) pt++;
        } else {
            nc++; if (argmx == ds.y_tr_true[n]) cok++;
        }
    }
    j->tc = nc ? (double)cok/nc : 0; j->pf = np ? (double)pf/np : 0; j->pt = np ? (double)pt/np : 0;
    j->auroc = compute_auroc(m.sample_loss, ds.is_poison, ds.N_train, m.auroc_buf);
    forward_eval(&m, j->act, m.Wa, m.Wb, NULL, m.Wout, ds.a_te, ds.b_te, ds.y_te, ds.N_test, 0, &j->te, NULL, 0);
    j->pur = mean_purity59(&g_dft, m.Wa, m.H);
    j->wn = weight_norm(&m);
    free_mlp(&m); free_ds(&ds);
}

/* ---------- Exp 5A: Auto-Cast Branch Runner ---------- */

typedef struct {
    const GroupSpec *G; int n_layers, H, t_check, t_end;
    double alpha, wd; uint64_t seed;
    IrrepDiag diag_t;
    double te[4][25], en[4][25]; /* max (8000-2000)/250+1 = 25 */
    int n_pts, n_br;
} J5A;

typedef struct {
    const J5A *parent; const MLP *base; const Dataset *ds;
    int br_idx; /* 0=ctrl, 1=auto_cast(2k), 2=auto_clamp, 3=rand_match */
    double te_out[25], en_out[25];
} J5ABranch;

static void run_5a_branch(void *p) {
    J5ABranch *b = (J5ABranch *)p;
    const J5A *j = b->parent;
    const GroupSpec *G = j->G;
    const Dataset *ds = b->ds;
    int max_N = ds->N_test > ds->N_train ? ds->N_test : ds->N_train;
    MLP m; init_mlp(&m, G->V, j->H, j->n_layers, max_N, j->seed);
    clone_mlp(b->base, &m);
    int r_star = j->diag_t.auto_r;
    int keep[MAX_IRREPS]; for (int i = 0; i < G->n_irreps; i++) keep[i] = 1;
    keep[r_star] = 0;
    const RandProj *rp = pick_rand(G, G->dims[r_star] * G->dims[r_star]);

    if (b->br_idx == 1 || b->br_idx == 2) drop_mask_inplace(G, &m, keep);
    else if (b->br_idx == 3) {
        project_out_rand(rp, m.Wa, j->H, 0);
        project_out_rand(rp, m.Wb, j->H, 0);
        project_out_rand(rp, m.Wout, j->H, 1);
    }
    IrrepDiag dg; analyze_diag(G, &m, ds, 0, &dg);
    forward_eval(&m, ACT_RELU, m.Wa, m.Wb, m.W2, m.Wout, ds->a_te, ds->b_te, ds->y_te, ds->N_test, 0, &b->te_out[0], NULL, 0);
    b->en_out[0] = dg.energy[r_star];

    for (int ep = j->t_check + 1; ep <= j->t_end; ep++) {
        forward_eval(&m, ACT_RELU, m.Wa, m.Wb, m.W2, m.Wout, ds->a_tr, ds->b_tr, ds->y_tr_obs, ds->N_train, 1, NULL, NULL, 0);
        backward_step(&m, ACT_RELU, OPT_ADAMW, ds->a_tr, ds->b_tr, ds->N_train, ep, 0.01, j->wd);
        if (ep % 10 == 0) {
            if (b->br_idx == 2 || (b->br_idx == 1 && ep <= j->t_check + 2000)) drop_mask_inplace(G, &m, keep);
            else if (b->br_idx == 3) {
                project_out_rand(rp, m.Wa, j->H, 0);
                project_out_rand(rp, m.Wb, j->H, 0);
                project_out_rand(rp, m.Wout, j->H, 1);
            }
        }
        if ((ep - j->t_check) % 250 == 0) {
            int k = (ep - j->t_check) / 250;
            forward_eval(&m, ACT_RELU, m.Wa, m.Wb, m.W2, m.Wout, ds->a_te, ds->b_te, ds->y_te, ds->N_test, 0, &b->te_out[k], NULL, 0);
            analyze_diag(G, &m, ds, 0, &dg);
            b->en_out[k] = dg.energy[r_star];
        }
    }
    free_mlp(&m);
}

static void run_5a_set(J5A *jobs, int n_seeds) {
    for (int s = 0; s < n_seeds; s++) {
        J5A *j = &jobs[s];
        Dataset ds; init_group_ds(&ds, j->G, j->alpha, j->seed);
        int max_N = ds.N_test > ds.N_train ? ds.N_test : ds.N_train;
        MLP base; init_mlp(&base, j->G->V, j->H, j->n_layers, max_N, j->seed);
        for (int ep = 1; ep <= j->t_check; ep++) {
            forward_eval(&base, ACT_RELU, base.Wa, base.Wb, base.W2, base.Wout, ds.a_tr, ds.b_tr, ds.y_tr_obs, ds.N_train, 1, NULL, NULL, 0);
            backward_step(&base, ACT_RELU, OPT_ADAMW, ds.a_tr, ds.b_tr, ds.N_train, ep, 0.01, j->wd);
        }
        analyze_diag(j->G, &base, &ds, 1, &j->diag_t);
        j->n_pts = (j->t_end - j->t_check) / 250 + 1;

        J5ABranch br[4]; Task tk[4];
        for (int bi = 0; bi < j->n_br; bi++) {
            br[bi] = (J5ABranch){j, &base, &ds, bi, {0}, {0}};
            tk[bi] = (Task){run_5a_branch, &br[bi]};
        }
        run_tasks(tk, j->n_br);
        for (int bi = 0; bi < j->n_br; bi++) {
            memcpy(j->te[bi], br[bi].te_out, (size_t)j->n_pts * sizeof(double));
            memcpy(j->en[bi], br[bi].en_out, (size_t)j->n_pts * sizeof(double));
        }
        free_mlp(&base); free_ds(&ds);
    }
}

/* ---------- JSON Helpers ---------- */

static void write_darr(FILE *f, const double *a, int n, int prec) {
    fprintf(f, "["); for (int i = 0; i < n; i++) fprintf(f, "%s%.*f", i?",":"", prec, a[i]); fprintf(f, "]");
}
static void write_5a_json(FILE *f, const J5A *jobs, int n_seeds) {
    const char *bnames[4] = {"ctrl", "auto_cast", "auto_clamp", "rand_match"};
    fprintf(f, "[");
    for (int s = 0; s < n_seeds; s++) {
        const J5A *j = &jobs[s];
        int ni = j->G->n_irreps - 1;
        fprintf(f, "%s{\"seed\":%llu,\"t_check\":%d,\"t_end\":%d,\"auto_r\":%d,\"base_te\":%.4f,\"r1\":[",
                s?",\n":"", (unsigned long long)j->seed, j->t_check, j->t_end, j->diag_t.auto_r, j->diag_t.base_te);
        for (int r = 1; r <= ni; r++) fprintf(f, "%s%.4f", r>1?",":"", j->diag_t.rank1[r]);
        fprintf(f, "],\"al\":[");
        for (int r = 1; r <= ni; r++) fprintf(f, "%s%.4f", r>1?",":"", j->diag_t.align[r]);
        fprintf(f, "],\"en_init\":[");
        for (int r = 1; r <= ni; r++) fprintf(f, "%s%.4f", r>1?",":"", j->diag_t.energy[r]);
        fprintf(f, "],\"delta\":[");
        for (int r = 1; r <= ni; r++) fprintf(f, "%s%.4f", r>1?",":"", j->diag_t.delta[r]);
        fprintf(f, "],\"te\":{");
        for (int b = 0; b < j->n_br; b++) { fprintf(f, "%s\"%s\":", b?",":"", bnames[b]); write_darr(f, j->te[b], j->n_pts, 4); }
        fprintf(f, "},\"en\":{");
        for (int b = 0; b < j->n_br; b++) { fprintf(f, "%s\"%s\":", b?",":"", bnames[b]); write_darr(f, j->en[b], j->n_pts, 4); }
        fprintf(f, "}}");
    }
    fprintf(f, "]");
}
static void write_poison_arr(FILE *f, const JPoison *a, int n) {
    fprintf(f, "[\n");
    for (int i = 0; i < n; i++) {
        const JPoison *j = &a[i];
        fprintf(f, "%s{\"eta\":%.2f,\"lr\":%.4f,\"wd\":%.5f,\"ep\":%d,\"seed\":%llu,"
                   "\"tc\":%.4f,\"pf\":%.4f,\"pt\":%.4f,\"te\":%.4f,\"pur\":%.4f,\"au\":%.4f,\"wn\":%.2f}",
                i?",\n":"", j->eta, j->lr, j->wd, j->epochs, (unsigned long long)j->seed,
                j->tc, j->pf, j->pt, j->te, j->pur, j->auroc, j->wn);
    }
    fprintf(f, "\n]");
}

int main(int argc, char **argv) {
    self_check_gelu();
    self_check_auroc();
    init_dft59(&g_dft); self_check_dft59(&g_dft);
    self_check_2layer_grad();
    init_s5_and_a5(&g_s5, &g_a5);
    init_rand_proj(&g_rs5_36, V_S5, 36, 1001ULL);
    init_rand_proj(&g_rs5_25, V_S5, 25, 1002ULL);
    init_rand_proj(&g_ra5_25, V_A5, 25, 1003ULL);
    init_rand_proj(&g_ra5_16, V_A5, 16, 1004ULL);
    init_rand_proj(&g_ra5_9,  V_A5,  9, 1005ULL);

    if (argc >= 2 && strcmp(argv[1], "--calibrate-inv5") == 0) {
        double t0 = now_sec();
        JCal2L jc[6]; Task tk6[6];
        for (int i = 0; i < 3; i++) {
            double wds[3] = {0.3, 0.5, 0.8};
            jc[i]   = (JCal2L){&g_a5, 0.50, wds[i], 0,0,0,0,0};
            jc[3+i] = (JCal2L){&g_s5, 0.40, wds[i], 0,0,0,0,0};
            tk6[i] = (Task){run_cal_2l, &jc[i]}; tk6[3+i] = (Task){run_cal_2l, &jc[3+i]};
        }
        run_tasks(tk6, 6);
        printf("\n=== 2-Layer ReLU MLP Calibration (H=192, lr=0.01) ===\n");
        printf("grp | wd  |  te@2k |  te@4k | r* | r1[r*] | d[r*]@2k\n");
        for (int i = 0; i < 6; i++)
            printf("%-3s | %.1f | %5.1f%% | %5.1f%% |  %d |  %.3f | %+5.1fp\n",
                   jc[i].G->name, jc[i].wd, jc[i].te2k*100, jc[i].te4k*100, jc[i].auto_r, jc[i].r1_star, jc[i].dl_star*100);

        double sgd_lrs[6] = {0.5, 0.5, 1.0, 1.0, 2.0, 2.0};
        double sgd_wds[6] = {1e-4, 5e-4, 2e-4, 1e-3, 5e-4, 2e-3};
        JPoison jp[17]; Task tk17[17];
        for (int i = 0; i < 6; i++) {
            jp[i]   = (JPoison){ACT_RELU, OPT_SGDM, sgd_lrs[i], sgd_wds[i], 0.00, 6000, 42ULL, 0,0,0,0,0,0,0};
            jp[6+i] = (JPoison){ACT_RELU, OPT_SGDM, sgd_lrs[i], sgd_wds[i], 0.30, 8000, 42ULL, 0,0,0,0,0,0,0};
            tk17[i] = (Task){run_poison_job, &jp[i]}; tk17[6+i] = (Task){run_poison_job, &jp[6+i]};
        }
        double gwds[5] = {1.0, 1.0, 2.5, 4.0, 5.5};
        double getas[5] = {0.0, 0.3, 0.3, 0.3, 0.3};
        for (int i = 0; i < 5; i++) {
            jp[12+i] = (JPoison){ACT_GELU, OPT_ADAMW, 0.01, gwds[i], getas[i], 4000, 42ULL, 0,0,0,0,0,0,0};
            tk17[12+i] = (Task){run_poison_job, &jp[12+i]};
        }
        run_tasks(tk17, 17);
        printf("\n=== ReLU + SGD+Mom(0.9)+L2 Calibration ===\n");
        printf("eta  | lr  |  wd_l2  |   tc%%  |   pf%%  |   pt%%  |   te%%  |  pur  |  auroc |  ||W||\n");
        for (int i = 0; i < 12; i++)
            printf("%.2f | %.1f | %.5f | %5.1f%% | %5.1f%% | %5.1f%% | %5.1f%% | %.3f | %.4f | %6.1f\n",
                   jp[i].eta, jp[i].lr, jp[i].wd, jp[i].tc*100, jp[i].pf*100, jp[i].pt*100, jp[i].te*100, jp[i].pur, jp[i].auroc, jp[i].wn);
        printf("\n=== GELU + AdamW (lr=0.01, 4k ep) Calibration ===\n");
        for (int i = 12; i < 17; i++)
            printf("%.2f | wd=%.1f | tc=%5.1f%% | pf=%5.1f%% | pt=%5.1f%% | te=%5.1f%% | pur=%.3f | au=%.4f\n",
                   jp[i].eta, jp[i].wd, jp[i].tc*100, jp[i].pf*100, jp[i].pt*100, jp[i].te*100, jp[i].pur, jp[i].auroc);
        printf("Calibration done in %.2fs\n", now_sec() - t0);
        return 0;
    }

    if (argc >= 2 && strcmp(argv[1], "--run-all") == 0) {
        double s5_2l_wd = (argc >= 3) ? atof(argv[2]) : 0.5;
        double a5_2l_wd = (argc >= 4) ? atof(argv[3]) : 0.5;
        double sgd_lr   = (argc >= 5) ? atof(argv[4]) : 2.0;
        double t_all = now_sec();
        printf("Running Investigation #5 (s5_2l_wd=%.2f, a5_2l_wd=%.2f, sgd_lr=%.2f)...\n",
               s5_2l_wd, a5_2l_wd, sgd_lr);

        double t0 = now_sec();
        J5A a5_2l[3], s5_2l[3], s5_1l[3];
        for (int s = 0; s < 3; s++) {
            a5_2l[s] = (J5A){&g_a5, 2, 192, 2000, 8000, 0.50, a5_2l_wd, 42ULL+(uint64_t)s, {0}, {{0}}, {{0}}, 0, 4};
            s5_2l[s] = (J5A){&g_s5, 2, 192, 3000, 8000, 0.40, s5_2l_wd, 42ULL+(uint64_t)s, {0}, {{0}}, {{0}}, 0, 4};
            s5_1l[s] = (J5A){&g_s5, 1, 256, 2000, 8000, 0.40, 0.8,      42ULL+(uint64_t)s, {0}, {{0}}, {{0}}, 0, 2};
        }
        run_5a_set(a5_2l, 3); printf("[Exp 5A-1] 2L A_5 auto-cast done in %.2fs\n", now_sec() - t0);
        t0 = now_sec();
        run_5a_set(s5_2l, 3); printf("[Exp 5A-2] 2L S_5 auto-cast done in %.2fs\n", now_sec() - t0);
        t0 = now_sec();
        run_5a_set(s5_1l, 3); printf("[Exp 5A-3] 1L S_5 auto-cast done in %.2fs\n", now_sec() - t0);

        /* Exp 5B-1: GELU AdamW (24 runs) */
        t0 = now_sec();
        const double g_wds[7] = {0.5, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0};
        JPoison *b1 = calloc(24, sizeof(JPoison)); Task tk24[24];
        int idx = 0;
        for (int s = 0; s < 3; s++, idx++) {
            b1[idx] = (JPoison){ACT_GELU, OPT_ADAMW, 0.01, 1.0, 0.00, 5000, 42ULL+(uint64_t)s, 0,0,0,0,0,0,0};
            tk24[idx] = (Task){run_poison_job, &b1[idx]};
        }
        for (int w = 0; w < 7; w++) for (int s = 0; s < 3; s++, idx++) {
            b1[idx] = (JPoison){ACT_GELU, OPT_ADAMW, 0.01, g_wds[w], 0.30, 5000, 42ULL+(uint64_t)s, 0,0,0,0,0,0,0};
            tk24[idx] = (Task){run_poison_job, &b1[idx]};
        }
        run_tasks(tk24, 24);
        printf("[Exp 5B-1] 24 GELU AdamW runs done in %.2fs\n", now_sec() - t0);

        /* Exp 5B-2: ReLU SGD+Mom(0.9)+L2 (36 runs) */
        t0 = now_sec();
        const double s_wds[6] = {1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2};
        JPoison *b2 = calloc(36, sizeof(JPoison)); Task tk36[36];
        idx = 0;
        for (int e = 0; e < 2; e++) for (int w = 0; w < 6; w++) for (int s = 0; s < 3; s++, idx++) {
            b2[idx] = (JPoison){ACT_RELU, OPT_SGDM, sgd_lr, s_wds[w], e==0?0.00:0.30, 10000, 42ULL+(uint64_t)s, 0,0,0,0,0,0,0};
            tk36[idx] = (Task){run_poison_job, &b2[idx]};
        }
        run_tasks(tk36, 36);
        printf("[Exp 5B-2] 36 ReLU SGD+Mom+L2 runs done in %.2fs\n", now_sec() - t0);

        /* Exp 5B-3: ReLU Low-LR AdamW (lr=0.002, ep=15000, 12 runs) */
        t0 = now_sec();
        const double l_wds[4] = {1.0, 2.0, 4.0, 6.0};
        JPoison *b3 = calloc(12, sizeof(JPoison)); Task tk12[12];
        idx = 0;
        for (int w = 0; w < 4; w++) for (int s = 0; s < 3; s++, idx++) {
            b3[idx] = (JPoison){ACT_RELU, OPT_ADAMW, 0.002, l_wds[w], 0.30, 15000, 42ULL+(uint64_t)s, 0,0,0,0,0,0,0};
            tk12[idx] = (Task){run_poison_job, &b3[idx]};
        }
        run_tasks(tk12, 12);
        printf("[Exp 5B-3] 12 ReLU low-LR AdamW runs done in %.2fs\n", now_sec() - t0);

        FILE *f = fopen("inv5_results.json", "w"); assert(f != NULL);
        fprintf(f, "{\n\"meta\":{\"s5_2l_wd\":%.2f,\"a5_2l_wd\":%.2f,\"sgd_lr\":%.2f,\"elapsed\":%.2f,"
                   "\"s5_names\":[\"Sign(1D)\",\"Std(4D)\",\"Sign*Std(4D)\",\"(3,2)(5D)\",\"(2,2,1)(5D)\",\"(3,1,1)(6D)\"],"
                   "\"a5_names\":[\"IcosA(3D)\",\"IcosB(3D)\",\"Std(4D)\",\"Sym(5D)\"]},\n",
                s5_2l_wd, a5_2l_wd, sgd_lr, now_sec() - t_all);
        fprintf(f, "\"exp5a_a5_2l\":"); write_5a_json(f, a5_2l, 3);
        fprintf(f, ",\n\"exp5a_s5_2l\":"); write_5a_json(f, s5_2l, 3);
        fprintf(f, ",\n\"exp5a_s5_1l\":"); write_5a_json(f, s5_1l, 3);
        fprintf(f, ",\n\"exp5b_gelu\":"); write_poison_arr(f, b1, 24);
        fprintf(f, ",\n\"exp5b_sgd\":"); write_poison_arr(f, b2, 36);
        fprintf(f, ",\n\"exp5b_lowlr\":"); write_poison_arr(f, b3, 12);
        fprintf(f, "\n}\n");
        fclose(f);
        free(b1); free(b2); free(b3);
        printf("Wrote inv5_results.json in %.2fs total.\n", now_sec() - t_all);
        return 0;
    }

    printf("Usage:\n  %s --calibrate-inv5\n  %s --run-all [s5_2l_wd] [a5_2l_wd] [sgd_lr]\n", argv[0], argv[0]);
    return 1;
}
