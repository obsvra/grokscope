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
typedef enum {
    POISON_NONE = 0,
    POISON_EXCL = 1,     /* y_obs != y_true */
    POISON_SYM  = 2,     /* unordered pairs {(a,b),(b,a)} share same poison flag & label */
    POISON_INCL = 3      /* y_obs uniform in {0..V-1} */
} PoisonMode;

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

/* ---------- Activations ---------- */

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
        assert(fabs(fd - gelu_grad_d(x)) < 1e-6);
    }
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
        double pb = pcb * pcb + psb * psb;
        double po = pco * pco + pso * pso;
        if (pb < 1e-10 || po < 1e-10) continue;
        double pa = atan2(-psa, pca);
        double phb = atan2(-psb, pcb);
        double pho = atan2(-pso, pco);
        double w = sqrt(best_p * pb * po);
        csum += w * cos(pho - (pa + phb));
        wsum += w;
    }
    return wsum > 1e-12 ? csum / wsum : 0.0;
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
    /* Verify phase coherence = +1 on ideal additive sinusoid cos(k(a+b-c)) */
    float wa[P59], wb[P59], wo[P59];
    for (int t = 0; t < P59; t++) {
        double ang = 2.0 * M_PI * 5.0 * t / P59 + 0.3;
        wa[t] = (float)cos(ang);
        wb[t] = (float)cos(2.0 * M_PI * 5.0 * t / P59 - 0.1);
        wo[t] = (float)cos(2.0 * M_PI * 5.0 * t / P59 + 0.2);
    }
    assert(fabs(compute_phase_cos59(d, wa, wb, wo, 1) - 1.0) < 1e-3);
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

/* ---------- 1-Layer Causal Multi-Head Transformer (no LayerNorm) ---------- */
/* Sequence: [a, b, =] -> logits at pos 2. 9 tensors: WE, Wpos, WQ, WK, WV, WO, W1, W2, WU. */

typedef struct {
    int V, D, n_heads, dh, M, max_N;
    /* 9 parameters */
    float *WE, *Wpos, *WQ, *WK, *WV, *WO, *W1, *W2, *WU;
    float *gWE, *gWpos, *gWQ, *gWK, *gWV, *gWO, *gW1, *gW2, *gWU;
    double *mP[9], *vP[9];
    size_t szP[9];
    float *P[9], *gP[9];
    /* Activations & scratch (size max_N) */
    float *X0, *X1, *X2;          /* [N, D] */
    float *Q2;                    /* [N, D] */
    float *K0, *K1, *K2;          /* [N, D] */
    float *V0, *V1, *V2;          /* [N, D] */
    float *Attn;                  /* [N, n_heads, 3] */
    float *Ctx;                   /* [N, D] */
    float *Aout;                  /* [N, D] */
    float *Resid;                 /* [N, D] */
    float *Z1, *H1;               /* [N, M] */
    float *Out;                   /* [N, D] */
    float *Logits, *dLogits;      /* [N, V] */
    /* Backward scratch */
    float *dOut, *dH1, *dZ1, *dResid, *dAout, *dCtx, *dQ2, *dK0, *dK1, *dK2, *dV0, *dV1, *dV2;
    float *dX0, *dX1, *dX2;
} Transformer;

static void init_tf(Transformer *t, int V, int D, int n_heads, int M, int max_N, uint64_t seed) {
    assert(D % n_heads == 0);
    memset(t, 0, sizeof(*t));
    t->V = V; t->D = D; t->n_heads = n_heads; t->dh = D / n_heads; t->M = M; t->max_N = max_N;

    t->szP[0] = (size_t)(V + 1) * D; /* WE */
    t->szP[1] = (size_t)3 * D;       /* Wpos */
    t->szP[2] = (size_t)D * D;       /* WQ */
    t->szP[3] = (size_t)D * D;       /* WK */
    t->szP[4] = (size_t)D * D;       /* WV */
    t->szP[5] = (size_t)D * D;       /* WO */
    t->szP[6] = (size_t)D * M;       /* W1 */
    t->szP[7] = (size_t)M * D;       /* W2 */
    t->szP[8] = (size_t)D * V;       /* WU */

    for (int i = 0; i < 9; i++) {
        t->P[i]  = malloc(t->szP[i] * sizeof(float));
        t->gP[i] = malloc(t->szP[i] * sizeof(float));
        t->mP[i] = calloc(t->szP[i], sizeof(double));
        t->vP[i] = calloc(t->szP[i], sizeof(double));
    }
    t->WE = t->P[0]; t->Wpos = t->P[1]; t->WQ = t->P[2]; t->WK = t->P[3];
    t->WV = t->P[4]; t->WO = t->P[5];   t->W1 = t->P[6]; t->W2 = t->P[7]; t->WU = t->P[8];
    t->gWE = t->gP[0]; t->gWpos = t->gP[1]; t->gWQ = t->gP[2]; t->gWK = t->gP[3];
    t->gWV = t->gP[4]; t->gWO = t->gP[5];   t->gW1 = t->gP[6]; t->gW2 = t->gP[7]; t->gWU = t->gP[8];

    Rng rng; rng_seed(&rng, seed);
    float sD = 1.0f / sqrtf((float)D), sM = 1.0f / sqrtf((float)M);
    for (size_t i = 0; i < t->szP[0]; i++) t->WE[i]   = rng_normal(&rng, sD);
    for (size_t i = 0; i < t->szP[1]; i++) t->Wpos[i] = rng_normal(&rng, sD);
    for (int p = 2; p <= 5; p++)
        for (size_t i = 0; i < t->szP[p]; i++) t->P[p][i] = rng_normal(&rng, sD);
    for (size_t i = 0; i < t->szP[6]; i++) t->W1[i] = rng_normal(&rng, sD);
    for (size_t i = 0; i < t->szP[7]; i++) t->W2[i] = rng_normal(&rng, sM);
    for (size_t i = 0; i < t->szP[8]; i++) t->WU[i] = rng_normal(&rng, sD);

    size_t ND = (size_t)max_N * D, NM = (size_t)max_N * M, NV = (size_t)max_N * V;
    t->X0 = malloc(ND*sizeof(float)); t->X1 = malloc(ND*sizeof(float)); t->X2 = malloc(ND*sizeof(float));
    t->Q2 = malloc(ND*sizeof(float));
    t->K0 = malloc(ND*sizeof(float)); t->K1 = malloc(ND*sizeof(float)); t->K2 = malloc(ND*sizeof(float));
    t->V0 = malloc(ND*sizeof(float)); t->V1 = malloc(ND*sizeof(float)); t->V2 = malloc(ND*sizeof(float));
    t->Attn = malloc((size_t)max_N * n_heads * 3 * sizeof(float));
    t->Ctx = malloc(ND*sizeof(float)); t->Aout = malloc(ND*sizeof(float)); t->Resid = malloc(ND*sizeof(float));
    t->Z1 = malloc(NM*sizeof(float)); t->H1 = malloc(NM*sizeof(float));
    t->Out = malloc(ND*sizeof(float));
    t->Logits = malloc(NV*sizeof(float)); t->dLogits = malloc(NV*sizeof(float));
    t->dOut = malloc(ND*sizeof(float)); t->dH1 = malloc(NM*sizeof(float)); t->dZ1 = malloc(NM*sizeof(float));
    t->dResid = malloc(ND*sizeof(float)); t->dAout = malloc(ND*sizeof(float)); t->dCtx = malloc(ND*sizeof(float));
    t->dQ2 = malloc(ND*sizeof(float));
    t->dK0 = malloc(ND*sizeof(float)); t->dK1 = malloc(ND*sizeof(float)); t->dK2 = malloc(ND*sizeof(float));
    t->dV0 = malloc(ND*sizeof(float)); t->dV1 = malloc(ND*sizeof(float)); t->dV2 = malloc(ND*sizeof(float));
    t->dX0 = malloc(ND*sizeof(float)); t->dX1 = malloc(ND*sizeof(float)); t->dX2 = malloc(ND*sizeof(float));
}

static void clone_tf(const Transformer *s, Transformer *d) {
    for (int i = 0; i < 9; i++) {
        memcpy(d->P[i],  s->P[i],  s->szP[i] * sizeof(float));
        memcpy(d->mP[i], s->mP[i], s->szP[i] * sizeof(double));
        memcpy(d->vP[i], s->vP[i], s->szP[i] * sizeof(double));
    }
}

static void free_tf(Transformer *t) {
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

static void tf_forward(Transformer *t, const float *WE_in, const float *WU_in,
                       const int *a, const int *b, const int *y, int N,
                       int compute_dlogits, double *acc_out, double *loss_out) {
    int V = t->V, D = t->D, H = t->n_heads, dh = t->dh, M = t->M;
    const float *p0 = t->Wpos, *p1 = t->Wpos + D, *p2 = t->Wpos + 2 * D;
    const float *weq = WE_in + (size_t)V * D;
    for (int n = 0; n < N; n++) {
        const float *ea = WE_in + (size_t)a[n] * D;
        const float *eb = WE_in + (size_t)b[n] * D;
        float *x0 = t->X0 + (size_t)n * D;
        float *x1 = t->X1 + (size_t)n * D;
        float *x2 = t->X2 + (size_t)n * D;
        for (int d = 0; d < D; d++) {
            x0[d] = ea[d] + p0[d];
            x1[d] = eb[d] + p1[d];
            x2[d] = weq[d] + p2[d];
        }
    }
    /* Q at pos 2; K, V at pos 0, 1, 2 */
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, N, D, D, 1.0f, t->X2, D, t->WQ, D, 0.0f, t->Q2, D);
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, N, D, D, 1.0f, t->X0, D, t->WK, D, 0.0f, t->K0, D);
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, N, D, D, 1.0f, t->X1, D, t->WK, D, 0.0f, t->K1, D);
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, N, D, D, 1.0f, t->X2, D, t->WK, D, 0.0f, t->K2, D);
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, N, D, D, 1.0f, t->X0, D, t->WV, D, 0.0f, t->V0, D);
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, N, D, D, 1.0f, t->X1, D, t->WV, D, 0.0f, t->V1, D);
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, N, D, D, 1.0f, t->X2, D, t->WV, D, 0.0f, t->V2, D);

    float scale = 1.0f / sqrtf((float)dh);
    for (int n = 0; n < N; n++) {
        const float *q2 = t->Q2 + (size_t)n * D;
        const float *k0 = t->K0 + (size_t)n * D, *k1 = t->K1 + (size_t)n * D, *k2 = t->K2 + (size_t)n * D;
        const float *v0 = t->V0 + (size_t)n * D, *v1 = t->V1 + (size_t)n * D, *v2 = t->V2 + (size_t)n * D;
        float *ctx = t->Ctx + (size_t)n * D;
        float *att = t->Attn + (size_t)n * H * 3;
        for (int h = 0; h < H; h++) {
            int off = h * dh;
            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f;
            for (int d = 0; d < dh; d++) {
                float qd = q2[off + d];
                s0 += qd * k0[off + d];
                s1 += qd * k1[off + d];
                s2 += qd * k2[off + d];
            }
            s0 *= scale; s1 *= scale; s2 *= scale;
            float mx = s0 > s1 ? s0 : s1; if (s2 > mx) mx = s2;
            float e0 = expf(s0 - mx), e1 = expf(s1 - mx), e2 = expf(s2 - mx);
            float inv = 1.0f / (e0 + e1 + e2);
            float a0 = e0 * inv, a1 = e1 * inv, a2 = e2 * inv;
            att[h * 3 + 0] = a0; att[h * 3 + 1] = a1; att[h * 3 + 2] = a2;
            for (int d = 0; d < dh; d++)
                ctx[off + d] = a0 * v0[off + d] + a1 * v1[off + d] + a2 * v2[off + d];
        }
    }

    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, N, D, D, 1.0f, t->Ctx, D, t->WO, D, 0.0f, t->Aout, D);
    size_t ND = (size_t)N * D;
    for (size_t i = 0; i < ND; i++) t->Resid[i] = t->X2[i] + t->Aout[i];
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, N, M, D, 1.0f, t->Resid, D, t->W1, M, 0.0f, t->Z1, M);
    size_t NM = (size_t)N * M;
    for (size_t i = 0; i < NM; i++) t->H1[i] = t->Z1[i] > 0.0f ? t->Z1[i] : 0.0f;
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, N, D, M, 1.0f, t->H1, M, t->W2, D, 0.0f, t->Out, D);
    for (size_t i = 0; i < ND; i++) t->Out[i] += t->Resid[i];
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, N, V, D, 1.0f, t->Out, D, WU_in, V, 0.0f, t->Logits, V);

    int ok = 0; double tloss = 0.0, inv_N = 1.0 / (double)N;
    float inv_nf = (float)inv_N, exps[MAX_V];
    for (int n = 0; n < N; n++) {
        const float *row = t->Logits + (size_t)n * V;
        float mx = row[0]; int argmx = 0;
        for (int c = 1; c < V; c++) if (row[c] > mx) { mx = row[c]; argmx = c; }
        if (argmx == y[n]) ok++;
        if (compute_dlogits || loss_out) {
            double se = 0.0;
            for (int c = 0; c < V; c++) { float e = expf(row[c] - mx); exps[c] = e; se += (double)e; }
            if (compute_dlogits) {
                float is = (float)(inv_N / se);
                float *drow = t->dLogits + (size_t)n * V;
                for (int c = 0; c < V; c++) drow[c] = exps[c] * is;
                drow[y[n]] -= inv_nf;
            }
            if (loss_out) {
                double zy = (double)row[y[n]], so = 0.0;
                for (int c = 0; c < V; c++) if (c != y[n]) so += exp((double)row[c] - zy);
                tloss += log1p(so);
            }
        }
    }
    if (acc_out) *acc_out = (double)ok * inv_N;
    if (loss_out) *loss_out = tloss * inv_N;
}

static void tf_backward_grads(Transformer *t, const int *a, const int *b, int N) {
    int V = t->V, D = t->D, H = t->n_heads, dh = t->dh, M = t->M;
    /* Unembedding */
    cblas_sgemm(CblasRowMajor, CblasTrans, CblasNoTrans, D, V, N, 1.0f, t->Out, D, t->dLogits, V, 0.0f, t->gWU, V);
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, N, D, V, 1.0f, t->dLogits, V, t->WU, V, 0.0f, t->dOut, D);
    /* MLP */
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, N, M, D, 1.0f, t->dOut, D, t->W2, D, 0.0f, t->dH1, M);
    size_t NM = (size_t)N * M;
    for (size_t i = 0; i < NM; i++) t->dZ1[i] = t->Z1[i] > 0.0f ? t->dH1[i] : 0.0f;
    cblas_sgemm(CblasRowMajor, CblasTrans, CblasNoTrans, M, D, N, 1.0f, t->H1, M, t->dOut, D, 0.0f, t->gW2, D);
    cblas_sgemm(CblasRowMajor, CblasTrans, CblasNoTrans, D, M, N, 1.0f, t->Resid, D, t->dZ1, M, 0.0f, t->gW1, M);
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, N, D, M, 1.0f, t->dZ1, M, t->W1, M, 0.0f, t->dResid, D);
    size_t ND = (size_t)N * D;
    for (size_t i = 0; i < ND; i++) t->dResid[i] += t->dOut[i];
    /* Attention output projection */
    cblas_sgemm(CblasRowMajor, CblasTrans, CblasNoTrans, D, D, N, 1.0f, t->Ctx, D, t->dResid, D, 0.0f, t->gWO, D);
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, N, D, D, 1.0f, t->dResid, D, t->WO, D, 0.0f, t->dCtx, D);
    /* Causal Multi-Head Attention backward */
    float scale = 1.0f / sqrtf((float)dh);
    for (int n = 0; n < N; n++) {
        const float *q2 = t->Q2 + (size_t)n * D;
        const float *k0 = t->K0 + (size_t)n * D, *k1 = t->K1 + (size_t)n * D, *k2 = t->K2 + (size_t)n * D;
        const float *v0 = t->V0 + (size_t)n * D, *v1 = t->V1 + (size_t)n * D, *v2 = t->V2 + (size_t)n * D;
        const float *dc = t->dCtx + (size_t)n * D;
        const float *att = t->Attn + (size_t)n * H * 3;
        float *dq2 = t->dQ2 + (size_t)n * D;
        float *dk0 = t->dK0 + (size_t)n * D, *dk1 = t->dK1 + (size_t)n * D, *dk2 = t->dK2 + (size_t)n * D;
        float *dv0 = t->dV0 + (size_t)n * D, *dv1 = t->dV1 + (size_t)n * D, *dv2 = t->dV2 + (size_t)n * D;
        for (int h = 0; h < H; h++) {
            int off = h * dh;
            float a0 = att[h * 3 + 0], a1 = att[h * 3 + 1], a2 = att[h * 3 + 2];
            float da0 = 0.0f, da1 = 0.0f, da2 = 0.0f;
            for (int d = 0; d < dh; d++) {
                float dcd = dc[off + d];
                dv0[off + d] = a0 * dcd;
                dv1[off + d] = a1 * dcd;
                dv2[off + d] = a2 * dcd;
                da0 += dcd * v0[off + d];
                da1 += dcd * v1[off + d];
                da2 += dcd * v2[off + d];
            }
            float dot = a0 * da0 + a1 * da1 + a2 * da2;
            float ds0 = a0 * (da0 - dot) * scale;
            float ds1 = a1 * (da1 - dot) * scale;
            float ds2 = a2 * (da2 - dot) * scale;
            for (int d = 0; d < dh; d++) {
                float qd = q2[off + d];
                dq2[off + d] = ds0 * k0[off + d] + ds1 * k1[off + d] + ds2 * k2[off + d];
                dk0[off + d] = ds0 * qd;
                dk1[off + d] = ds1 * qd;
                dk2[off + d] = ds2 * qd;
            }
        }
    }
    /* WQ, WK, WV grads */
    cblas_sgemm(CblasRowMajor, CblasTrans, CblasNoTrans, D, D, N, 1.0f, t->X2, D, t->dQ2, D, 0.0f, t->gWQ, D);
    cblas_sgemm(CblasRowMajor, CblasTrans, CblasNoTrans, D, D, N, 1.0f, t->X0, D, t->dK0, D, 0.0f, t->gWK, D);
    cblas_sgemm(CblasRowMajor, CblasTrans, CblasNoTrans, D, D, N, 1.0f, t->X1, D, t->dK1, D, 1.0f, t->gWK, D);
    cblas_sgemm(CblasRowMajor, CblasTrans, CblasNoTrans, D, D, N, 1.0f, t->X2, D, t->dK2, D, 1.0f, t->gWK, D);
    cblas_sgemm(CblasRowMajor, CblasTrans, CblasNoTrans, D, D, N, 1.0f, t->X0, D, t->dV0, D, 0.0f, t->gWV, D);
    cblas_sgemm(CblasRowMajor, CblasTrans, CblasNoTrans, D, D, N, 1.0f, t->X1, D, t->dV1, D, 1.0f, t->gWV, D);
    cblas_sgemm(CblasRowMajor, CblasTrans, CblasNoTrans, D, D, N, 1.0f, t->X2, D, t->dV2, D, 1.0f, t->gWV, D);
    /* dX0, dX1, dX2 */
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, N, D, D, 1.0f, t->dK0, D, t->WK, D, 0.0f, t->dX0, D);
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, N, D, D, 1.0f, t->dV0, D, t->WV, D, 1.0f, t->dX0, D);
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, N, D, D, 1.0f, t->dK1, D, t->WK, D, 0.0f, t->dX1, D);
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, N, D, D, 1.0f, t->dV1, D, t->WV, D, 1.0f, t->dX1, D);
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, N, D, D, 1.0f, t->dQ2, D, t->WQ, D, 0.0f, t->dX2, D);
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, N, D, D, 1.0f, t->dK2, D, t->WK, D, 1.0f, t->dX2, D);
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, N, D, D, 1.0f, t->dV2, D, t->WV, D, 1.0f, t->dX2, D);
    for (size_t i = 0; i < ND; i++) t->dX2[i] += t->dResid[i];
    /* gWE, gWpos */
    memset(t->gWE, 0, t->szP[0] * sizeof(float));
    memset(t->gWpos, 0, t->szP[1] * sizeof(float));
    float *gweq = t->gWE + (size_t)V * D;
    float *gp0 = t->gWpos, *gp1 = t->gWpos + D, *gp2 = t->gWpos + 2 * D;
    for (int n = 0; n < N; n++) {
        float *ga = t->gWE + (size_t)a[n] * D;
        float *gb = t->gWE + (size_t)b[n] * D;
        const float *dx0 = t->dX0 + (size_t)n * D;
        const float *dx1 = t->dX1 + (size_t)n * D;
        const float *dx2 = t->dX2 + (size_t)n * D;
        for (int d = 0; d < D; d++) {
            ga[d] += dx0[d]; gp0[d] += dx0[d];
            gb[d] += dx1[d]; gp1[d] += dx1[d];
            gweq[d] += dx2[d]; gp2[d] += dx2[d];
        }
    }
}

static void tf_adamw_step(Transformer *t, int step, double lr, double wd) {
    const double b1 = 0.9, b2 = 0.98, eps = 1e-8;
    double bc1 = 1.0 - pow(b1, (double)step), bc2 = 1.0 - pow(b2, (double)step);
    double decay = 1.0 - lr * wd;
    for (int p = 0; p < 9; p++) {
        float *W = t->P[p]; const float *G = t->gP[p]; double *mm = t->mP[p]; double *vv = t->vP[p];
        size_t sz = t->szP[p];
        for (size_t i = 0; i < sz; i++) {
            double g = (double)G[i];
            mm[i] = b1 * mm[i] + (1.0 - b1) * g;
            vv[i] = b2 * vv[i] + (1.0 - b2) * g * g;
            W[i] = (float)((double)W[i] * decay - lr * (mm[i] / bc1) / (sqrt(vv[i] / bc2) + eps));
        }
    }
}

/* Full naive double-precision reference loss for ALL 3 positions (causal mask) */
static double tf_loss_ref_double(int V, int D, int n_heads, int M, int N,
                                 double *const Pd[9], const int *a, const int *b, const int *y) {
    int dh = D / n_heads;
    double scale = 1.0 / sqrt((double)dh);
    const double *WE = Pd[0], *Wpos = Pd[1], *WQ = Pd[2], *WK = Pd[3], *WV = Pd[4];
    const double *WO = Pd[5], *W1 = Pd[6], *W2 = Pd[7], *WU = Pd[8];
    double tot = 0.0;
    for (int n = 0; n < N; n++) {
        int tok[3] = {a[n], b[n], V};
        double X[3][16], Q[3][16], K[3][16], Vp[3][16];
        for (int pos = 0; pos < 3; pos++) {
            for (int d = 0; d < D; d++) X[pos][d] = WE[tok[pos]*D + d] + Wpos[pos*D + d];
            for (int d = 0; d < D; d++) {
                double sq = 0, sk = 0, sv = 0;
                for (int i = 0; i < D; i++) {
                    sq += X[pos][i] * WQ[i*D + d];
                    sk += X[pos][i] * WK[i*D + d];
                    sv += X[pos][i] * WV[i*D + d];
                }
                Q[pos][d] = sq; K[pos][d] = sk; Vp[pos][d] = sv;
            }
        }
        /* Full causal forward at pos = 0,1,2; evaluate logits at pos = 2 */
        double out2[16] = {0};
        for (int pos = 0; pos < 3; pos++) {
            double ctx[16] = {0}, aout[16], resid[16], h1[32];
            for (int h = 0; h < n_heads; h++) {
                int off = h * dh;
                double sc[3], mx = -1e30;
                for (int t2 = 0; t2 <= pos; t2++) {
                    double s = 0; for (int d = 0; d < dh; d++) s += Q[pos][off+d] * K[t2][off+d];
                    sc[t2] = s * scale; if (sc[t2] > mx) mx = sc[t2];
                }
                double se = 0; for (int t2 = 0; t2 <= pos; t2++) se += exp(sc[t2] - mx);
                for (int t2 = 0; t2 <= pos; t2++) {
                    double wt = exp(sc[t2] - mx) / se;
                    for (int d = 0; d < dh; d++) ctx[off+d] += wt * Vp[t2][off+d];
                }
            }
            for (int d = 0; d < D; d++) {
                double s = 0; for (int i = 0; i < D; i++) s += ctx[i] * WO[i*D + d];
                aout[d] = s; resid[d] = X[pos][d] + aout[d];
            }
            for (int m = 0; m < M; m++) {
                double s = 0; for (int d = 0; d < D; d++) s += resid[d] * W1[d*M + m];
                h1[m] = s > 0 ? s : 0;
            }
            if (pos == 2) {
                for (int d = 0; d < D; d++) {
                    double s = 0; for (int m = 0; m < M; m++) s += h1[m] * W2[m*D + d];
                    out2[d] = resid[d] + s;
                }
            }
        }
        double lg[16], mx = -1e30;
        for (int c = 0; c < V; c++) {
            double s = 0; for (int d = 0; d < D; d++) s += out2[d] * WU[d*V + c];
            lg[c] = s; if (s > mx) mx = s;
        }
        double se = 0; for (int c = 0; c < V; c++) se += exp(lg[c] - mx);
        tot += -(lg[y[n]] - mx - log(se));
    }
    return tot / (double)N;
}

static void self_check_transformer_grad(void) {
    const int V = 5, D = 8, n_heads = 2, M = 12, N = 6;
    int a[6] = {0,1,2,3,4,2}, b[6] = {3,2,4,0,1,2}, y[6] = {3,3,1,3,0,4};
    Transformer tf; init_tf(&tf, V, D, n_heads, M, N, 999ULL);
    double *Pd[9];
    for (int p = 0; p < 9; p++) {
        Pd[p] = malloc(tf.szP[p] * sizeof(double));
        for (size_t i = 0; i < tf.szP[p]; i++) Pd[p][i] = (double)tf.P[p][i];
    }
    tf_forward(&tf, tf.WE, tf.WU, a, b, y, N, 1, NULL, NULL);
    tf_backward_grads(&tf, a, b, N);
    const char *pnames[9] = {"WE","Wpos","WQ","WK","WV","WO","W1","W2","WU"};
    double eps = 1e-6, global_max = 0.0;
    for (int p = 0; p < 9; p++) {
        double pmax = 0.0;
        for (size_t i = 0; i < tf.szP[p]; i++) {
            double orig = Pd[p][i];
            Pd[p][i] = orig + eps; double lp = tf_loss_ref_double(V, D, n_heads, M, N, Pd, a, b, y);
            Pd[p][i] = orig - eps; double lm = tf_loss_ref_double(V, D, n_heads, M, N, Pd, a, b, y);
            Pd[p][i] = orig;
            double fd = (lp - lm) / (2.0 * eps), an = (double)tf.gP[p][i];
            double err = fabs(fd - an);
            if (err > pmax) pmax = err;
        }
        if (pmax > global_max) global_max = pmax;
        if (pmax >= 1e-4) {
            printf("[FAIL] Transformer grad check %s: max_abs_err=%.2e\n", pnames[p], pmax);
            assert(0);
        }
    }
    for (int p = 0; p < 9; p++) free(Pd[p]);
    free_tf(&tf);
    printf("[ok] 9-tensor Transformer finite-diff grad check passed (max_abs_err=%.2e).\n", global_max);
}

/* ---------- Unified 1-Layer MLP (for Exp 6B) ---------- */

typedef struct {
    int V, H, max_N;
    float *Wa, *Wb, *Wout, *dWa, *dWb, *dWout;
    double *mWa, *mWb, *mWout, *vWa, *vWb, *vWout;
    float *Z1, *H1, *Logits, *dLogits, *dH1;
    double *sample_loss;
    ScorePair *auroc_buf;
} MLP1;

static void init_mlp1(MLP1 *m, int V, int H, int max_N, uint64_t seed) {
    memset(m, 0, sizeof(*m));
    m->V = V; m->H = H; m->max_N = max_N;
    size_t sz = (size_t)V * H;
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
}
static void free_mlp1(MLP1 *m) {
    free(m->Wa); free(m->Wb); free(m->Wout); free(m->dWa); free(m->dWb); free(m->dWout);
    free(m->mWa); free(m->mWb); free(m->mWout); free(m->vWa); free(m->vWb); free(m->vWout);
    free(m->Z1); free(m->H1); free(m->dH1); free(m->Logits); free(m->dLogits);
    free(m->sample_loss); free(m->auroc_buf);
}
static double mlp1_wn(const MLP1 *m) {
    size_t sz = (size_t)m->V * m->H; double s = 0.0;
    for (size_t i = 0; i < sz; i++)
        s += (double)m->Wa[i]*m->Wa[i] + (double)m->Wb[i]*m->Wb[i] + (double)m->Wout[i]*m->Wout[i];
    return sqrt(s);
}
static void mlp1_fwd(MLP1 *m, ActMode act, const int *a, const int *b, const int *y, int N,
                     int compute_grad, double *acc_out, int want_sloss) {
    int V = m->V, H = m->H;
    for (int n = 0; n < N; n++) {
        const float *wa = m->Wa + (size_t)a[n]*H, *wb = m->Wb + (size_t)b[n]*H;
        float *z = m->Z1 + (size_t)n*H, *h = m->H1 + (size_t)n*H;
        for (int j = 0; j < H; j++) { float v = wa[j] + wb[j]; z[j] = v; h[j] = act_fwd(act, v); }
    }
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, N, V, H, 1.0f, m->H1, H, m->Wout, V, 0.0f, m->Logits, V);
    int ok = 0; double inv_N = 1.0 / (double)N; float inv_nf = (float)inv_N, exps[MAX_V];
    for (int n = 0; n < N; n++) {
        const float *row = m->Logits + (size_t)n*V;
        float mx = row[0]; int argmx = 0;
        for (int c = 1; c < V; c++) if (row[c] > mx) { mx = row[c]; argmx = c; }
        if (argmx == y[n]) ok++;
        if (compute_grad || want_sloss) {
            double se = 0.0;
            for (int c = 0; c < V; c++) { float e = expf(row[c] - mx); exps[c] = e; se += (double)e; }
            if (compute_grad) {
                float is = (float)(inv_N / se);
                float *drow = m->dLogits + (size_t)n*V;
                for (int c = 0; c < V; c++) drow[c] = exps[c] * is;
                drow[y[n]] -= inv_nf;
            }
            if (want_sloss) {
                double z_yo = (double)row[y[n]], so = 0.0;
                for (int c = 0; c < V; c++) if (c != y[n]) so += exp((double)row[c] - z_yo);
                m->sample_loss[n] = log1p(so);
            }
        }
    }
    if (acc_out) *acc_out = (double)ok * inv_N;
}
static void mlp1_step(MLP1 *m, ActMode act, OptMode opt, const int *a, const int *b, int N,
                      int step, double lr, double wd) {
    int V = m->V, H = m->H; size_t sz = (size_t)V * H;
    cblas_sgemm(CblasRowMajor, CblasTrans, CblasNoTrans, H, V, N, 1.0f, m->H1, H, m->dLogits, V, 0.0f, m->dWout, V);
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, N, H, V, 1.0f, m->dLogits, V, m->Wout, V, 0.0f, m->dH1, H);
    memset(m->dWa, 0, sz*sizeof(float)); memset(m->dWb, 0, sz*sizeof(float));
    for (int n = 0; n < N; n++) {
        const float *z = m->Z1 + (size_t)n*H, *dh = m->dH1 + (size_t)n*H;
        float *dwa = m->dWa + (size_t)a[n]*H, *dwb = m->dWb + (size_t)b[n]*H;
        for (int j = 0; j < H; j++) { float dz = act_bwd(act, z[j], dh[j]); dwa[j] += dz; dwb[j] += dz; }
    }
    float *ps[3] = {m->Wa, m->Wb, m->Wout};
    const float *gs[3] = {m->dWa, m->dWb, m->dWout};
    double *ms[3] = {m->mWa, m->mWb, m->mWout};
    double *vs[3] = {m->vWa, m->vWb, m->vWout};
    if (opt == OPT_ADAMW) {
        const double b1 = 0.9, b2 = 0.98, eps = 1e-8;
        double bc1 = 1.0 - pow(b1, (double)step), bc2 = 1.0 - pow(b2, (double)step);
        double decay = 1.0 - lr * wd;
        for (int p = 0; p < 3; p++) {
            float *W = ps[p]; const float *G = gs[p]; double *M = ms[p]; double *VV = vs[p];
            for (size_t i = 0; i < sz; i++) {
                double g = (double)G[i];
                M[i] = b1 * M[i] + (1.0 - b1) * g;
                VV[i] = b2 * VV[i] + (1.0 - b2) * g * g;
                W[i] = (float)((double)W[i] * decay - lr * (M[i] / bc1) / (sqrt(VV[i] / bc2) + eps));
            }
        }
    } else {
        const double mom = 0.9;
        for (int p = 0; p < 3; p++) {
            float *W = ps[p]; const float *G = gs[p]; double *M = ms[p];
            for (size_t i = 0; i < sz; i++) {
                double g = (double)G[i] + wd * (double)W[i];
                M[i] = mom * M[i] + g;
                W[i] = (float)((double)W[i] - lr * M[i]);
            }
        }
    }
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

static void init_mod59_ds(Dataset *ds, double alpha, double eta, PoisonMode pmode, int asym, uint64_t seed) {
    int V = P59, N_tot = V * V;
    ds->V = V; ds->N_train = (int)llround(alpha * N_tot); ds->N_test = N_tot - ds->N_train;
    int *aa = malloc((size_t)N_tot*sizeof(int)), *bb = malloc((size_t)N_tot*sizeof(int));
    int *yy = malloc((size_t)N_tot*sizeof(int)), *perm = malloc((size_t)N_tot*sizeof(int));
    int idx = 0;
    for (int a = 0; a < V; a++) for (int b = 0; b < V; b++) {
        aa[idx] = a; bb[idx] = b;
        yy[idx] = asym ? (2 * a + 3 * b) % V : (a + b) % V;
        perm[idx] = idx; idx++;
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

    Rng pr; rng_seed(&pr, seed + 7777773ULL);
    ds->N_poison = 0;
    if (pmode == POISON_EXCL || pmode == POISON_INCL) {
        int target = (int)llround(eta * ds->N_train);
        int *tp = malloc((size_t)ds->N_train*sizeof(int)); for (int i = 0; i < ds->N_train; i++) tp[i] = i;
        for (int i = ds->N_train - 1; i > 0; i--) { int j = (int)(rng_next(&pr) % (uint64_t)(i+1)); int t = tp[i]; tp[i] = tp[j]; tp[j] = t; }
        for (int k = 0; k < target; k++) {
            int i = tp[k]; ds->is_poison[i] = 1; ds->N_poison++;
            if (pmode == POISON_EXCL) {
                int off = 1 + (int)(rng_next(&pr) % (uint64_t)(V - 1));
                ds->y_tr_obs[i] = (ds->y_tr_true[i] + off) % V;
            } else {
                ds->y_tr_obs[i] = (int)(rng_next(&pr) % (uint64_t)V);
            }
        }
        free(tp);
    } else if (pmode == POISON_SYM) {
        /* Assign poison flag and identical wrong label per unordered pair {a, b} */
        int pair_p[P59][P59]; memset(pair_p, 0, sizeof(pair_p));
        int pair_y[P59][P59]; memset(pair_y, 0, sizeof(pair_y));
        int n_pairs = P59 * (P59 + 1) / 2;
        int *ui = malloc((size_t)n_pairs*sizeof(int)), *uj = malloc((size_t)n_pairs*sizeof(int)), *up = malloc((size_t)n_pairs*sizeof(int));
        int c = 0;
        for (int a = 0; a < P59; a++) for (int b = a; b < P59; b++) { ui[c] = a; uj[c] = b; up[c] = c; c++; }
        for (int i = n_pairs - 1; i > 0; i--) { int j = (int)(rng_next(&pr) % (uint64_t)(i+1)); int t = up[i]; up[i] = up[j]; up[j] = t; }
        int target_pairs = (int)llround(eta * n_pairs);
        for (int k = 0; k < target_pairs; k++) {
            int id = up[k]; int a = ui[id], b = uj[id];
            int ytrue = (a + b) % V;
            int off = 1 + (int)(rng_next(&pr) % (uint64_t)(V - 1));
            int ybad = (ytrue + off) % V;
            pair_p[a][b] = pair_p[b][a] = 1;
            pair_y[a][b] = pair_y[b][a] = ybad;
        }
        for (int i = 0; i < ds->N_train; i++) {
            int a = ds->a_tr[i], b = ds->b_tr[i];
            if (pair_p[a][b]) { ds->is_poison[i] = 1; ds->y_tr_obs[i] = pair_y[a][b]; ds->N_poison++; }
        }
        free(ui); free(uj); free(up);
    }
    free(aa); free(bb); free(yy); free(perm);
}

static void free_ds(Dataset *ds) {
    free(ds->a_tr); free(ds->b_tr); free(ds->y_tr_true); free(ds->y_tr_obs); free(ds->is_poison);
    free(ds->a_te); free(ds->b_te); free(ds->y_te);
}

/* ---------- Irrep Diagnostics & Weight-Only SVD on Transformer W_E ---------- */

typedef struct {
    double base_te;
    double energy[MAX_IRREPS], rank1[MAX_IRREPS], align[MAX_IRREPS], delta[MAX_IRREPS];
    int auto_r;
} IrrepDiag;

static void tf_drop_mask_inplace(const GroupSpec *G, Transformer *t, const int *keep) {
    int D = t->D; size_t sz = (size_t)G->V * D;
    double *C = malloc(sz * sizeof(double));
    pw_transform(G, t->WE, D, 0, C); pw_project(G, C, D, keep, 0, t->WE);
    pw_transform(G, t->WU, D, 1, C); pw_project(G, C, D, keep, 1, t->WU);
    free(C);
}

static void tf_analyze_diag(const GroupSpec *G, Transformer *t, const Dataset *ds, int want_loo, IrrepDiag *out) {
    memset(out, 0, sizeof(*out));
    int V = G->V, D = t->D; size_t sz = (size_t)V * D;
    double *Ce = malloc(sz * sizeof(double)), *Cu = malloc(sz * sizeof(double));
    pw_transform(G, t->WE, D, 0, Ce);
    pw_transform(G, t->WU, D, 1, Cu);

    double ee[MAX_IRREPS]={0}, eu[MAX_IRREPS]={0}, te=0, tu=0;
    int best_r = G->n_irreps - 1; double min_r1 = 2.0;
    for (int r = 1; r < G->n_irreps; r++) {
        int d = G->dims[r], off = G->off[r], dd = d * d;
        for (int i = off*D; i < (off+dd)*D; i++) { ee[r] += Ce[i]*Ce[i]; eu[r] += Cu[i]*Cu[i]; }
        te += ee[r]; tu += eu[r];
        if (d == 1) { out->rank1[r] = 1.0; out->align[r] = 1.0; }
        else {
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
            out->align[r] = ald > 0 ? aln / ald : 0.0;
            if (out->rank1[r] < min_r1) { min_r1 = out->rank1[r]; best_r = r; }
        }
    }
    out->auto_r = best_r;
    for (int r = 1; r < G->n_irreps; r++)
        out->energy[r] = 0.5 * ((te>0?ee[r]/te:0) + (tu>0?eu[r]/tu:0));

    if (want_loo) {
        tf_forward(t, t->WE, t->WU, ds->a_te, ds->b_te, ds->y_te, ds->N_test, 0, &out->base_te, NULL);
        float *WEp = malloc((size_t)(V + 1) * D * sizeof(float));
        float *WUp = malloc(sz * sizeof(float));
        memcpy(WEp + (size_t)V * D, t->WE + (size_t)V * D, (size_t)D * sizeof(float));
        for (int r = 1; r < G->n_irreps; r++) {
            int keep[MAX_IRREPS]; for (int i = 0; i < G->n_irreps; i++) keep[i] = 1;
            keep[r] = 0;
            pw_project(G, Ce, D, keep, 0, WEp);
            pw_project(G, Cu, D, keep, 1, WUp);
            double acc = 0.0;
            tf_forward(t, WEp, WUp, ds->a_te, ds->b_te, ds->y_te, ds->N_test, 0, &acc, NULL);
            out->delta[r] = acc - out->base_te;
        }
        free(WEp); free(WUp);
    }
    free(Ce); free(Cu);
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

/* ---------- Calibration (Transformer on A_5 & S_5) ---------- */

typedef struct {
    const GroupSpec *G; double alpha, lr, wd;
    double te1k, te2k, te3k, r1_star, dl_star, elapsed;
    int auto_r;
} JCalTF;

static void run_cal_tf(void *p) {
    JCalTF *j = (JCalTF *)p;
    double t0 = now_sec();
    Dataset ds; init_group_ds(&ds, j->G, j->alpha, 42ULL);
    int max_N = ds.N_test > ds.N_train ? ds.N_test : ds.N_train;
    Transformer tf; init_tf(&tf, j->G->V, 128, 4, 512, max_N, 42ULL);
    for (int ep = 1; ep <= 3000; ep++) {
        tf_forward(&tf, tf.WE, tf.WU, ds.a_tr, ds.b_tr, ds.y_tr_obs, ds.N_train, 1, NULL, NULL);
        tf_backward_grads(&tf, ds.a_tr, ds.b_tr, ds.N_train);
        tf_adamw_step(&tf, ep, j->lr, j->wd);
        if (ep == 1000) tf_forward(&tf, tf.WE, tf.WU, ds.a_te, ds.b_te, ds.y_te, ds.N_test, 0, &j->te1k, NULL);
        if (ep == 2000) {
            IrrepDiag dg; tf_analyze_diag(j->G, &tf, &ds, 1, &dg);
            j->te2k = dg.base_te; j->auto_r = dg.auto_r;
            j->r1_star = dg.rank1[dg.auto_r]; j->dl_star = dg.delta[dg.auto_r];
        }
        if (ep == 3000) tf_forward(&tf, tf.WE, tf.WU, ds.a_te, ds.b_te, ds.y_te, ds.N_test, 0, &j->te3k, NULL);
    }
    free_tf(&tf); free_ds(&ds);
    j->elapsed = now_sec() - t0;
}

/* ---------- Exp 6A: Transformer Auto-Cast ---------- */

#define MAX_TF_PTS 25
typedef struct {
    const GroupSpec *G; int D, M, n_heads, t_check, t_end, cast_dur;
    double alpha, lr, wd; uint64_t seed;
    IrrepDiag diag_t;
    double te[4][MAX_TF_PTS], en[4][MAX_TF_PTS];
    int n_pts;
} J6A;

typedef struct {
    const J6A *parent; const Transformer *base; const Dataset *ds;
    int br_idx; /* 0=ctrl, 1=auto_cast, 2=auto_clamp, 3=rand_match */
    double te_out[MAX_TF_PTS], en_out[MAX_TF_PTS];
} J6ABranch;

static void run_6a_branch(void *p) {
    J6ABranch *b = (J6ABranch *)p;
    const J6A *j = b->parent;
    const GroupSpec *G = j->G;
    const Dataset *ds = b->ds;
    int max_N = ds->N_test > ds->N_train ? ds->N_test : ds->N_train;
    Transformer tf; init_tf(&tf, G->V, j->D, j->n_heads, j->M, max_N, j->seed);
    clone_tf(b->base, &tf);
    int r_star = j->diag_t.auto_r;
    int keep[MAX_IRREPS]; for (int i = 0; i < G->n_irreps; i++) keep[i] = 1;
    keep[r_star] = 0;
    const RandProj *rp = pick_rand(G, G->dims[r_star] * G->dims[r_star]);

    if (b->br_idx == 1 || b->br_idx == 2) tf_drop_mask_inplace(G, &tf, keep);
    else if (b->br_idx == 3) {
        project_out_rand(rp, tf.WE, j->D, 0);
        project_out_rand(rp, tf.WU, j->D, 1);
    }
    IrrepDiag dg; tf_analyze_diag(G, &tf, ds, 0, &dg);
    tf_forward(&tf, tf.WE, tf.WU, ds->a_te, ds->b_te, ds->y_te, ds->N_test, 0, &b->te_out[0], NULL);
    b->en_out[0] = dg.energy[r_star];

    for (int ep = j->t_check + 1; ep <= j->t_end; ep++) {
        tf_forward(&tf, tf.WE, tf.WU, ds->a_tr, ds->b_tr, ds->y_tr_obs, ds->N_train, 1, NULL, NULL);
        tf_backward_grads(&tf, ds->a_tr, ds->b_tr, ds->N_train);
        tf_adamw_step(&tf, ep, j->lr, j->wd);
        if (ep % 10 == 0) {
            if (b->br_idx == 2 || (b->br_idx == 1 && ep <= j->t_check + j->cast_dur))
                tf_drop_mask_inplace(G, &tf, keep);
            else if (b->br_idx == 3) {
                project_out_rand(rp, tf.WE, j->D, 0);
                project_out_rand(rp, tf.WU, j->D, 1);
            }
        }
        if ((ep - j->t_check) % 250 == 0) {
            int k = (ep - j->t_check) / 250;
            tf_forward(&tf, tf.WE, tf.WU, ds->a_te, ds->b_te, ds->y_te, ds->N_test, 0, &b->te_out[k], NULL);
            tf_analyze_diag(G, &tf, ds, 0, &dg);
            b->en_out[k] = dg.energy[r_star];
        }
    }
    free_tf(&tf);
}

static void run_6a_set(J6A *jobs, int n_seeds) {
    for (int s = 0; s < n_seeds; s++) {
        J6A *j = &jobs[s];
        double ts = now_sec();
        Dataset ds; init_group_ds(&ds, j->G, j->alpha, j->seed);
        int max_N = ds.N_test > ds.N_train ? ds.N_test : ds.N_train;
        Transformer base; init_tf(&base, j->G->V, j->D, j->n_heads, j->M, max_N, j->seed);
        for (int ep = 1; ep <= j->t_check; ep++) {
            tf_forward(&base, base.WE, base.WU, ds.a_tr, ds.b_tr, ds.y_tr_obs, ds.N_train, 1, NULL, NULL);
            tf_backward_grads(&base, ds.a_tr, ds.b_tr, ds.N_train);
            tf_adamw_step(&base, ep, j->lr, j->wd);
        }
        tf_analyze_diag(j->G, &base, &ds, 1, &j->diag_t);
        j->n_pts = (j->t_end - j->t_check) / 250 + 1;

        J6ABranch br[4]; Task tk[4];
        for (int bi = 0; bi < 4; bi++) {
            br[bi] = (J6ABranch){j, &base, &ds, bi, {0}, {0}};
            tk[bi] = (Task){run_6a_branch, &br[bi]};
        }
        run_tasks(tk, 4);
        for (int bi = 0; bi < 4; bi++) {
            memcpy(j->te[bi], br[bi].te_out, (size_t)j->n_pts * sizeof(double));
            memcpy(j->en[bi], br[bi].en_out, (size_t)j->n_pts * sizeof(double));
        }
        printf("  [6A %s seed=%llu] r*=%d (r1=%.3f, d=%+.1fp) ctrl=%.1f%% cast=%.1f%% clamp=%.1f%% rand=%.1f%% (%.1fs)\n",
               j->G->name, (unsigned long long)j->seed, j->diag_t.auto_r, j->diag_t.rank1[j->diag_t.auto_r],
               j->diag_t.delta[j->diag_t.auto_r]*100.0,
               j->te[0][j->n_pts-1]*100.0, j->te[1][j->n_pts-1]*100.0,
               j->te[2][j->n_pts-1]*100.0, j->te[3][j->n_pts-1]*100.0, now_sec() - ts);
        free_tf(&base); free_ds(&ds);
    }
}

/* ---------- Exp 6B: Anti-Addition Autopsy & Causal Controls ---------- */

typedef struct {
    int ep;
    double tc, pf, pt, te, au, pur, wn;
    double te_true_rank_mean;
    double te_true_zgap;
    double tr_cl_zgap;
    double tr_po_zgap;
    double tr_po_true_zgap;
    double te_match_comm_cl; /* among test (a,b) whose twin (b,a) is clean in train */
    double te_match_comm_po; /* among test (a,b) whose twin (b,a) is poisoned in train */
    double sym_wa_wb_cos;
    double phase_cos_mean;
} AutopsySnap;

static void record_autopsy(MLP1 *m, ActMode act, const Dataset *ds, int ep, AutopsySnap *sn) {
    int V = P59, H = m->H;
    memset(sn, 0, sizeof(*sn));
    sn->ep = ep;
    /* Build reverse-lookup map of training set (a,b) -> index */
    int tr_map[P59][P59];
    for (int a = 0; a < P59; a++) for (int b = 0; b < P59; b++) tr_map[a][b] = -1;
    for (int n = 0; n < ds->N_train; n++) tr_map[ds->a_tr[n]][ds->b_tr[n]] = n;

    /* Train pass */
    mlp1_fwd(m, act, ds->a_tr, ds->b_tr, ds->y_tr_obs, ds->N_train, 0, NULL, 1);
    int nc=0, np=0, cok=0, pf=0, pt=0;
    double cl_zsum = 0.0, po_zsum = 0.0, po_tzsum = 0.0;
    for (int n = 0; n < ds->N_train; n++) {
        const float *row = m->Logits + (size_t)n * V;
        float mx = row[0]; int argmx = 0; double rsum = 0.0;
        for (int c = 0; c < V; c++) { rsum += (double)row[c]; if (row[c] > mx) { mx = row[c]; argmx = c; } }
        double rmean = rsum / (double)V;
        if (ds->is_poison[n]) {
            np++;
            if (argmx == ds->y_tr_obs[n]) pf++;
            if (argmx == ds->y_tr_true[n]) pt++;
            po_zsum  += (double)row[ds->y_tr_obs[n]]  - rmean;
            po_tzsum += (double)row[ds->y_tr_true[n]] - rmean;
        } else {
            nc++;
            if (argmx == ds->y_tr_true[n]) cok++;
            cl_zsum += (double)row[ds->y_tr_true[n]] - rmean;
        }
    }
    sn->tc = nc ? (double)cok / nc : 0.0;
    sn->pf = np ? (double)pf / np : 0.0;
    sn->pt = np ? (double)pt / np : 0.0;
    sn->au = (nc && np) ? compute_auroc(m->sample_loss, ds->is_poison, ds->N_train, m->auroc_buf) : 0.5;
    sn->tr_cl_zgap = nc ? cl_zsum / nc : 0.0;
    sn->tr_po_zgap = np ? po_zsum / np : 0.0;
    sn->tr_po_true_zgap = np ? po_tzsum / np : 0.0;

    /* Test pass */
    mlp1_fwd(m, act, ds->a_te, ds->b_te, ds->y_te, ds->N_test, 0, &sn->te, 0);
    double rnk_sum = 0.0, tz_sum = 0.0;
    int mcl_hit = 0, mcl_tot = 0, mpo_hit = 0, mpo_tot = 0;
    for (int n = 0; n < ds->N_test; n++) {
        const float *row = m->Logits + (size_t)n * V;
        float mx = row[0]; int argmx = 0; double rsum = 0.0;
        for (int c = 0; c < V; c++) { rsum += (double)row[c]; if (row[c] > mx) { mx = row[c]; argmx = c; } }
        double rmean = rsum / (double)V;
        float ztrue = row[ds->y_te[n]];
        tz_sum += (double)ztrue - rmean;
        int greater = 0;
        for (int c = 0; c < V; c++) if (c != ds->y_te[n] && row[c] > ztrue) greater++;
        rnk_sum += (double)(greater + 1);
        int rev = tr_map[ds->b_te[n]][ds->a_te[n]];
        if (rev >= 0) {
            if (ds->is_poison[rev]) { mpo_tot++; if (argmx == ds->y_tr_obs[rev]) mpo_hit++; }
            else                    { mcl_tot++; if (argmx == ds->y_tr_obs[rev]) mcl_hit++; }
        }
    }
    sn->te_true_rank_mean = rnk_sum / (double)ds->N_test;
    sn->te_true_zgap = tz_sum / (double)ds->N_test;
    sn->te_match_comm_cl = mcl_tot ? (double)mcl_hit / mcl_tot : 0.0;
    sn->te_match_comm_po = mpo_tot ? (double)mpo_hit / mpo_tot : 0.0;

    /* Symmetry & spectral phase diagnostics */
    double csum = 0.0; int ccnt = 0;
    for (int x = 0; x < V; x++) {
        double dot = 0.0, na = 0.0, nb = 0.0;
        for (int j = 0; j < H; j++) {
            double va = (double)m->Wa[x*H+j], vb = (double)m->Wb[x*H+j];
            dot += va*vb; na += va*va; nb += vb*vb;
        }
        if (na > 1e-18 && nb > 1e-18) { csum += dot / sqrt(na * nb); ccnt++; }
    }
    sn->sym_wa_wb_cos = ccnt ? csum / ccnt : 0.0;
    sn->pur = mean_purity59(&g_dft, m->Wa, H);
    sn->phase_cos_mean = compute_phase_cos59(&g_dft, m->Wa, m->Wb, m->Wout, H);
    sn->wn = mlp1_wn(m);
}

#define N_SNAP_EPS 8
static const int SNAP_EPS[N_SNAP_EPS] = {50, 100, 200, 500, 1000, 2000, 3500, 5000};

typedef struct {
    uint64_t seed;
    AutopsySnap snaps[N_SNAP_EPS];
} J6B1;

static void run_6b1(void *p) {
    J6B1 *j = (J6B1 *)p;
    Dataset ds; init_mod59_ds(&ds, 0.50, 0.30, POISON_EXCL, 0, j->seed);
    MLP1 m; init_mlp1(&m, P59, 128, ds.N_test > ds.N_train ? ds.N_test : ds.N_train, j->seed + 314159ULL);
    int si = 0;
    for (int ep = 1; ep <= 5000; ep++) {
        mlp1_fwd(&m, ACT_GELU, ds.a_tr, ds.b_tr, ds.y_tr_obs, ds.N_train, 1, NULL, 0);
        mlp1_step(&m, ACT_GELU, OPT_ADAMW, ds.a_tr, ds.b_tr, ds.N_train, ep, 0.01, 4.0);
        if (si < N_SNAP_EPS && ep == SNAP_EPS[si]) {
            record_autopsy(&m, ACT_GELU, &ds, ep, &j->snaps[si]);
            si++;
        }
    }
    free_mlp1(&m); free_ds(&ds);
}

typedef struct {
    const char *label;
    ActMode act; OptMode opt; PoisonMode pmode;
    int asym, epochs; double lr, wd, eta; uint64_t seed;
    AutopsySnap final_sn;
} J6B2;

static void run_6b2(void *p) {
    J6B2 *j = (J6B2 *)p;
    Dataset ds; init_mod59_ds(&ds, 0.50, j->eta, j->pmode, j->asym, j->seed);
    MLP1 m; init_mlp1(&m, P59, 128, ds.N_test > ds.N_train ? ds.N_test : ds.N_train, j->seed + 314159ULL);
    for (int ep = 1; ep <= j->epochs; ep++) {
        mlp1_fwd(&m, j->act, ds.a_tr, ds.b_tr, ds.y_tr_obs, ds.N_train, 1, NULL, 0);
        mlp1_step(&m, j->act, j->opt, ds.a_tr, ds.b_tr, ds.N_train, ep, j->lr, j->wd);
    }
    record_autopsy(&m, j->act, &ds, j->epochs, &j->final_sn);
    free_mlp1(&m); free_ds(&ds);
}

/* ---------- JSON Helpers ---------- */

static void write_darr(FILE *f, const double *a, int n, int prec) {
    fprintf(f, "["); for (int i = 0; i < n; i++) fprintf(f, "%s%.*f", i?",":"", prec, a[i]); fprintf(f, "]");
}
static void write_6a_json(FILE *f, const J6A *jobs, int n_seeds) {
    const char *bnames[4] = {"ctrl", "auto_cast", "auto_clamp", "rand_match"};
    fprintf(f, "[");
    for (int s = 0; s < n_seeds; s++) {
        const J6A *j = &jobs[s];
        int ni = j->G->n_irreps - 1;
        fprintf(f, "%s{\"seed\":%llu,\"t_check\":%d,\"t_end\":%d,\"cast_dur\":%d,\"lr\":%.5f,\"wd\":%.2f,"
                   "\"auto_r\":%d,\"base_te\":%.4f,\"r1\":[",
                s?",\n":"", (unsigned long long)j->seed, j->t_check, j->t_end, j->cast_dur,
                j->lr, j->wd, j->diag_t.auto_r, j->diag_t.base_te);
        for (int r = 1; r <= ni; r++) fprintf(f, "%s%.4f", r>1?",":"", j->diag_t.rank1[r]);
        fprintf(f, "],\"al\":[");
        for (int r = 1; r <= ni; r++) fprintf(f, "%s%.4f", r>1?",":"", j->diag_t.align[r]);
        fprintf(f, "],\"en_init\":[");
        for (int r = 1; r <= ni; r++) fprintf(f, "%s%.4f", r>1?",":"", j->diag_t.energy[r]);
        fprintf(f, "],\"delta\":[");
        for (int r = 1; r <= ni; r++) fprintf(f, "%s%.4f", r>1?",":"", j->diag_t.delta[r]);
        fprintf(f, "],\"te\":{");
        for (int b = 0; b < 4; b++) { fprintf(f, "%s\"%s\":", b?",":"", bnames[b]); write_darr(f, j->te[b], j->n_pts, 4); }
        fprintf(f, "},\"en\":{");
        for (int b = 0; b < 4; b++) { fprintf(f, "%s\"%s\":", b?",":"", bnames[b]); write_darr(f, j->en[b], j->n_pts, 4); }
        fprintf(f, "}}");
    }
    fprintf(f, "]");
}
static void write_snap_json(FILE *f, const AutopsySnap *sn, const char *extra_kv) {
    fprintf(f, "{%s\"ep\":%d,\"tc\":%.4f,\"pf\":%.4f,\"pt\":%.4f,\"te\":%.4f,\"au\":%.4f,"
               "\"pur\":%.4f,\"wn\":%.2f,\"rank\":%.2f,\"te_zg\":%.3f,\"cl_zg\":%.3f,"
               "\"po_zg\":%.3f,\"po_tzg\":%.3f,\"m_cl\":%.4f,\"m_po\":%.4f,\"sym\":%.4f,\"pcos\":%.4f}",
            extra_kv ? extra_kv : "",
            sn->ep, sn->tc, sn->pf, sn->pt, sn->te, sn->au,
            sn->pur, sn->wn, sn->te_true_rank_mean, sn->te_true_zgap,
            sn->tr_cl_zgap, sn->tr_po_zgap, sn->tr_po_true_zgap,
            sn->te_match_comm_cl, sn->te_match_comm_po, sn->sym_wa_wb_cos, sn->phase_cos_mean);
}

int main(int argc, char **argv) {
    self_check_gelu();
    self_check_auroc();
    init_dft59(&g_dft); self_check_dft59(&g_dft);
    init_s5_and_a5(&g_s5, &g_a5);
    self_check_transformer_grad();
    init_rand_proj(&g_rs5_36, V_S5, 36, 1001ULL);
    init_rand_proj(&g_rs5_25, V_S5, 25, 1002ULL);
    init_rand_proj(&g_ra5_25, V_A5, 25, 1003ULL);
    init_rand_proj(&g_ra5_16, V_A5, 16, 1004ULL);
    init_rand_proj(&g_ra5_9,  V_A5,  9, 1005ULL);

    if (argc >= 2 && strcmp(argv[1], "--calibrate-inv6") == 0) {
        double t0 = now_sec();
        JCalTF jc[8]; Task tk[8];
        double lrs[2] = {0.001, 0.003}, wds[3] = {0.5, 1.0, 2.0};
        int idx = 0;
        for (int li = 0; li < 2; li++) for (int wi = 0; wi < 3; wi++, idx++) {
            jc[idx] = (JCalTF){&g_a5, 0.50, lrs[li], wds[wi], 0,0,0,0,0,0,0};
            tk[idx] = (Task){run_cal_tf, &jc[idx]};
        }
        double swds[2] = {1.0, 2.0};
        for (int wi = 0; wi < 2; wi++, idx++) {
            jc[idx] = (JCalTF){&g_s5, 0.40, 0.003, swds[wi], 0,0,0,0,0,0,0};
            tk[idx] = (Task){run_cal_tf, &jc[idx]};
        }
        run_tasks(tk, 8);
        printf("\n=== 1-Layer Transformer Calibration (D=128, M=512, H=4, 3k ep, seed=42) ===\n");
        printf("grp | lr    | wd  |  te@1k |  te@2k |  te@3k | r* | r1[r*] | LOO_d[r*] | time\n");
        for (int i = 0; i < 8; i++) {
            printf("%-3s | %.3f | %.1f | %5.1f%% | %5.1f%% | %5.1f%% |  %d |  %.3f | %+6.1fp   | %.1fs\n",
                   jc[i].G->name, jc[i].lr, jc[i].wd,
                   jc[i].te1k*100, jc[i].te2k*100, jc[i].te3k*100,
                   jc[i].auto_r, jc[i].r1_star, jc[i].dl_star*100, jc[i].elapsed);
        }
        printf("Calibration done in %.2fs\n", now_sec() - t0);
        return 0;
    }

    if (argc >= 2 && strcmp(argv[1], "--run-all") == 0) {
        double a5_lr = (argc >= 3) ? atof(argv[2]) : 0.003;
        double a5_wd = (argc >= 4) ? atof(argv[3]) : 1.0;
        int    a5_tc = (argc >= 5) ? atoi(argv[4]) : 2000;
        double s5_lr = (argc >= 6) ? atof(argv[5]) : 0.003;
        double s5_wd = (argc >= 7) ? atof(argv[6]) : 1.0;
        int    s5_tc = (argc >= 8) ? atoi(argv[7]) : 2000;
        double t_all = now_sec();
        printf("Running Investigation #6: A5(lr=%.3f,wd=%.2f,tc=%d) S5(lr=%.3f,wd=%.2f,tc=%d)\n",
               a5_lr, a5_wd, a5_tc, s5_lr, s5_wd, s5_tc);

        /* Exp 6B runs super fast — kick off right alongside/before 6A */
        double t0 = now_sec();
        J6B1 b1[3]; Task tkb[24];
        for (int s = 0; s < 3; s++) {
            b1[s].seed = 42ULL + (uint64_t)s;
            tkb[s] = (Task){run_6b1, &b1[s]};
        }
        J6B2 b2[21];
        const char *cnames[7] = {
            "gelu_clean", "gelu_p30_excl", "gelu_p30_sym",
            "gelu_p30_asym", "gelu_p30_incl", "gelu_p100", "relu_sgd_p30"
        };
        int bi = 0;
        for (int s = 0; s < 3; s++) {
            uint64_t sd = 42ULL + (uint64_t)s;
            b2[bi++] = (J6B2){cnames[0], ACT_GELU, OPT_ADAMW, POISON_NONE, 0, 5000,  0.01, 4.0,   0.00, sd, {0}};
            b2[bi++] = (J6B2){cnames[1], ACT_GELU, OPT_ADAMW, POISON_EXCL, 0, 5000,  0.01, 4.0,   0.30, sd, {0}};
            b2[bi++] = (J6B2){cnames[2], ACT_GELU, OPT_ADAMW, POISON_SYM,  0, 5000,  0.01, 4.0,   0.30, sd, {0}};
            b2[bi++] = (J6B2){cnames[3], ACT_GELU, OPT_ADAMW, POISON_EXCL, 1, 5000,  0.01, 4.0,   0.30, sd, {0}};
            b2[bi++] = (J6B2){cnames[4], ACT_GELU, OPT_ADAMW, POISON_INCL, 0, 5000,  0.01, 4.0,   0.30, sd, {0}};
            b2[bi++] = (J6B2){cnames[5], ACT_GELU, OPT_ADAMW, POISON_EXCL, 0, 5000,  0.01, 4.0,   1.00, sd, {0}};
            b2[bi++] = (J6B2){cnames[6], ACT_RELU, OPT_SGDM,  POISON_EXCL, 0, 10000, 2.00, 0.003, 0.30, sd, {0}};
        }
        for (int i = 0; i < 21; i++) tkb[3 + i] = (Task){run_6b2, &b2[i]};
        run_tasks(tkb, 24);
        printf("[Exp 6B] Trajectory autopsy (3 seeds) + 7 causal controls (21 runs) done in %.2fs\n", now_sec() - t0);

        /* Exp 6A: Transformer Auto-Cast on A_5 and S_5 */
        t0 = now_sec();
        J6A a5_jobs[3], s5_jobs[3];
        for (int s = 0; s < 3; s++) {
            a5_jobs[s] = (J6A){&g_a5, 128, 512, 4, a5_tc, 6000, 1500, 0.50, a5_lr, a5_wd, 42ULL+(uint64_t)s, {0}, {{0}}, {{0}}, 0};
            s5_jobs[s] = (J6A){&g_s5, 128, 512, 4, s5_tc, 6000, 1500, 0.40, s5_lr, s5_wd, 42ULL+(uint64_t)s, {0}, {{0}}, {{0}}, 0};
        }
        printf("[Exp 6A-1] Running Transformer auto-cast on A_5...\n");
        run_6a_set(a5_jobs, 3);
        printf("[Exp 6A-1] A_5 done in %.2fs\n", now_sec() - t0);

        t0 = now_sec();
        printf("[Exp 6A-2] Running Transformer auto-cast on S_5...\n");
        run_6a_set(s5_jobs, 3);
        printf("[Exp 6A-2] S_5 done in %.2fs\n", now_sec() - t0);

        FILE *f = fopen("inv6_results.json", "w"); assert(f != NULL);
        fprintf(f, "{\n\"meta\":{\"a5_lr\":%.5f,\"a5_wd\":%.2f,\"a5_tc\":%d,"
                   "\"s5_lr\":%.5f,\"s5_wd\":%.2f,\"s5_tc\":%d,"
                   "\"D\":128,\"M\":512,\"n_heads\":4,\"cast_dur\":1500,\"t_end\":6000,"
                   "\"elapsed\":%.2f,"
                   "\"s5_names\":[\"Sign(1D)\",\"Std(4D)\",\"Sign*Std(4D)\",\"(3,2)(5D)\",\"(2,2,1)(5D)\",\"(3,1,1)(6D)\"],"
                   "\"a5_names\":[\"IcosA(3D)\",\"IcosB(3D)\",\"Std(4D)\",\"Sym(5D)\"]},\n",
                a5_lr, a5_wd, a5_tc, s5_lr, s5_wd, s5_tc, now_sec() - t_all);
        fprintf(f, "\"exp6a_a5\":"); write_6a_json(f, a5_jobs, 3);
        fprintf(f, ",\n\"exp6a_s5\":"); write_6a_json(f, s5_jobs, 3);
        fprintf(f, ",\n\"exp6b_traj\":[");
        for (int s = 0; s < 3; s++) {
            fprintf(f, "%s{\"seed\":%llu,\"snaps\":[", s?",\n":"", (unsigned long long)b1[s].seed);
            for (int k = 0; k < N_SNAP_EPS; k++) {
                if (k) fprintf(f, ",");
                write_snap_json(f, &b1[s].snaps[k], NULL);
            }
            fprintf(f, "]}");
        }
        fprintf(f, "],\n\"exp6b_controls\":[");
        for (int i = 0; i < 21; i++) {
            char extra[96];
            snprintf(extra, sizeof(extra), "\"cond\":\"%s\",\"seed\":%llu,\"eta\":%.2f,",
                     b2[i].label, (unsigned long long)b2[i].seed, b2[i].eta);
            if (i) fprintf(f, ",\n");
            write_snap_json(f, &b2[i].final_sn, extra);
        }
        fprintf(f, "]\n}\n");
        fclose(f);
        printf("Wrote inv6_results.json in %.2fs total.\n", now_sec() - t_all);
        return 0;
    }

    printf("Usage:\n  %s --calibrate-inv6\n  %s --run-all [a5_lr a5_wd a5_tc s5_lr s5_wd s5_tc]\n", argv[0], argv[0]);
    return 1;
}
