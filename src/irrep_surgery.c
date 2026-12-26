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
#define N_IRREPS_S5 7
#define V_A5 60
#define N_IRREPS_A5 5
#define MAX_V 120
#define MAX_IRREPS 7
#define MAX_D 6
#define MAX_THREADS 8

static const int S5_DIMS[N_IRREPS_S5] = {1, 1, 4, 4, 5, 5, 6};
static const int S5_OFF[N_IRREPS_S5]  = {0, 1, 2, 18, 34, 59, 84};
static const int A5_DIMS[N_IRREPS_A5] = {1, 3, 3, 4, 5};
static const int A5_OFF[N_IRREPS_A5]  = {0, 1, 10, 19, 35};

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

/* ---------- Generic Finite Group + Peter-Weyl Spec ---------- */

typedef struct {
    const char *name;
    int V, n_irreps, non_comm_pairs;
    int dims[MAX_IRREPS];
    int off[MAX_IRREPS];
    int comp[MAX_V][MAX_V];
    double Phi[MAX_V * MAX_V]; /* V x V row-major orthonormal basis */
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

static void check_rep_all(int V, const int comp[MAX_V][MAX_V], int d, const double *R_all) {
    int dd = d * d;
    for (int g = 0; g < V; g++) {
        const double *R = R_all + g * dd;
        for (int i = 0; i < d; i++) for (int j = 0; j < d; j++) {
            double s = 0.0;
            for (int r = 0; r < d; r++) s += R[r * d + i] * R[r * d + j];
            assert(fabs(s - (i == j ? 1.0 : 0.0)) < 1e-10);
        }
    }
    for (int g = 0; g < V; g++) for (int h = 0; h < V; h++) {
        const double *Rg = R_all + g * dd, *Rh = R_all + h * dd, *Rgh = R_all + comp[g][h] * dd;
        for (int i = 0; i < d; i++) for (int j = 0; j < d; j++) {
            double s = 0.0;
            for (int k = 0; k < d; k++) s += Rg[i * d + k] * Rh[k * d + j];
            assert(fabs(s - Rgh[i * d + j]) < 1e-10);
        }
    }
}

static double check_phi_orth(const GroupSpec *G) {
    int V = G->V;
    double max_err = 0.0;
    for (int i = 0; i < V; i++) for (int j = i; j < V; j++) {
        double s = 0.0;
        for (int g = 0; g < V; g++) s += G->Phi[i * V + g] * G->Phi[j * V + g];
        double e = fabs(s - (i == j ? 1.0 : 0.0));
        if (e > max_err) max_err = e;
    }
    assert(max_err < 1e-10);
    return max_err;
}

static void init_s5_and_a5(GroupSpec *s5, GroupSpec *a5) {
    memset(s5, 0, sizeof(*s5));
    memset(a5, 0, sizeof(*a5));

    int perms[V_S5][5], sgn[V_S5];
    int p[5] = {0, 1, 2, 3, 4};
    for (int g = 0; g < V_S5; g++) {
        int inv = 0;
        for (int i = 0; i < 5; i++) {
            perms[g][i] = p[i];
            for (int j = i + 1; j < 5; j++) if (p[i] > p[j]) inv++;
        }
        sgn[g] = (inv % 2 == 0) ? 1 : -1;
        int i = 3;
        while (i >= 0 && p[i] >= p[i + 1]) i--;
        if (i >= 0) {
            int j = 4; while (p[j] <= p[i]) j--;
            int t = p[i]; p[i] = p[j]; p[j] = t;
            for (int l = i + 1, r = 4; l < r; l++, r--) { t = p[l]; p[l] = p[r]; p[r] = t; }
        }
    }

    s5->name = "S5"; s5->V = V_S5; s5->n_irreps = N_IRREPS_S5;
    memcpy(s5->dims, S5_DIMS, sizeof(S5_DIMS));
    memcpy(s5->off, S5_OFF, sizeof(S5_OFF));
    for (int g = 0; g < V_S5; g++) for (int h = 0; h < V_S5; h++) {
        int q[5]; for (int x = 0; x < 5; x++) q[x] = perms[g][perms[h][x]];
        s5->comp[g][h] = find_perm_s5(perms, q);
    }
    for (int g = 0; g < V_S5; g++) for (int h = 0; h < V_S5; h++)
        if (s5->comp[g][h] != s5->comp[h][g]) s5->non_comm_pairs++;
    assert(s5->non_comm_pairs == 13560);

    /* Helmert Q_std (5x4) -> R_std (4D) */
    double Q_std[5][4] = {0};
    for (int m = 0; m < 4; m++) {
        double nrm = sqrt((double)((m + 1) * (m + 2)));
        for (int i = 0; i <= m; i++) Q_std[i][m] = 1.0 / nrm;
        Q_std[m + 1][m] = -(double)(m + 1) / nrm;
    }
    double R_std[V_S5][16], R_32[V_S5][25], R_311[V_S5][36];
    for (int g = 0; g < V_S5; g++) for (int r = 0; r < 4; r++) for (int c = 0; c < 4; c++) {
        double s = 0.0;
        for (int x = 0; x < 5; x++) s += Q_std[perms[g][x]][r] * Q_std[x][c];
        R_std[g][r * 4 + c] = s;
    }

    /* (3,2) 5D from 10 unordered pairs */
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
        double s = 0.0;
        for (int u = 0; u < 10; u++) {
            int gu = pair_id[perms[g][pair_i[u]]][perms[g][pair_j[u]]];
            s += B[5 + r][gu] * B[5 + c][u];
        }
        R_32[g][r * 5 + c] = s;
    }

    /* (3,1,1) 6D = exterior square Lambda^2(Std) */
    int ea[6], eb[6], ne = 0;
    for (int a = 0; a < 4; a++) for (int b = a + 1; b < 4; b++) { ea[ne] = a; eb[ne] = b; ne++; }
    for (int g = 0; g < V_S5; g++) {
        const double *R = R_std[g];
        for (int r = 0; r < 6; r++) for (int c = 0; c < 6; c++) {
            R_311[g][r * 6 + c] =
                R[ea[r] * 4 + ea[c]] * R[eb[r] * 4 + eb[c]] -
                R[ea[r] * 4 + eb[c]] * R[eb[r] * 4 + ea[c]];
        }
    }

    for (int g = 0; g < V_S5; g++) {
        double s1 = sqrt(1.0 / V_S5), s4 = sqrt(4.0 / V_S5), s5sc = sqrt(5.0 / V_S5), s6 = sqrt(6.0 / V_S5);
        s5->Phi[0 * V_S5 + g] = s1;
        s5->Phi[1 * V_S5 + g] = s1 * (double)sgn[g];
        for (int i = 0; i < 16; i++) {
            s5->Phi[(S5_OFF[2] + i) * V_S5 + g] = s4 * R_std[g][i];
            s5->Phi[(S5_OFF[3] + i) * V_S5 + g] = s4 * (double)sgn[g] * R_std[g][i];
        }
        for (int i = 0; i < 25; i++) {
            s5->Phi[(S5_OFF[4] + i) * V_S5 + g] = s5sc * R_32[g][i];
            s5->Phi[(S5_OFF[5] + i) * V_S5 + g] = s5sc * (double)sgn[g] * R_32[g][i];
        }
        for (int i = 0; i < 36; i++) s5->Phi[(S5_OFF[6] + i) * V_S5 + g] = s6 * R_311[g][i];
    }
    double e_s5 = check_phi_orth(s5);

    /* ---------- Build A_5 (60 even permutations) & Schur-split R_311 -> 3D + 3D ---------- */
    a5->name = "A5"; a5->V = V_A5; a5->n_irreps = N_IRREPS_A5;
    memcpy(a5->dims, A5_DIMS, sizeof(A5_DIMS));
    memcpy(a5->off, A5_OFF, sizeof(A5_OFF));
    int ev_to_s5[V_A5], s5_to_ev[V_S5];
    for (int g = 0; g < V_S5; g++) s5_to_ev[g] = -1;
    int cnt = 0;
    for (int g = 0; g < V_S5; g++) if (sgn[g] == 1) { ev_to_s5[cnt] = g; s5_to_ev[g] = cnt; cnt++; }
    assert(cnt == V_A5);

    for (int i = 0; i < V_A5; i++) for (int j = 0; j < V_A5; j++) {
        int prod = s5->comp[ev_to_s5[i]][ev_to_s5[j]];
        a5->comp[i][j] = s5_to_ev[prod];
        assert(a5->comp[i][j] >= 0);
    }
    for (int i = 0; i < V_A5; i++) for (int j = 0; j < V_A5; j++)
        if (a5->comp[i][j] != a5->comp[j][i]) a5->non_comm_pairs++;
    assert(a5->non_comm_pairs == 3300);

    /* Find one 5-cycle conjugacy class C_5a in A_5 (size 12, closed under inverses) */
    int seed5 = -1;
    for (int i = 0; i < V_A5; i++) {
        int g2 = a5->comp[i][i], g3 = a5->comp[g2][i], g5 = a5->comp[g3][g2];
        if (i != 0 && g2 != 0 && g3 != 0 && g5 == 0) { seed5 = i; break; }
    }
    assert(seed5 >= 0);
    int in_c5a[V_A5] = {0}, c5_sz = 0;
    for (int h = 0; h < V_A5; h++) {
        int hinv = -1;
        for (int k = 0; k < V_A5; k++) if (a5->comp[h][k] == 0) { hinv = k; break; }
        int conj = a5->comp[a5->comp[h][seed5]][hinv];
        if (!in_c5a[conj]) { in_c5a[conj] = 1; c5_sz++; }
    }
    assert(c5_sz == 12);

    /* Symmetric class sum M = sum_{g in C_5a} R_311(g) */
    double M[36] = {0};
    for (int i = 0; i < V_A5; i++) if (in_c5a[i]) {
        const double *R = R_311[ev_to_s5[i]];
        for (int k = 0; k < 36; k++) M[k] += R[k];
    }
    for (int r = 0; r < 6; r++) for (int c = r + 1; c < 6; c++)
        assert(fabs(M[r * 6 + c] - M[c * 6 + r]) < 1e-10);

    double evals[6], Vmat[36];
    jacobi_eigen_sym(6, M, evals, Vmat);
    double phi_gold = 0.5 * (1.0 + sqrt(5.0));
    double lam_hi = 4.0 * phi_gold, lam_lo = 4.0 * (1.0 - phi_gold);
    for (int i = 0; i < 3; i++) assert(fabs(evals[i] - lam_hi) < 1e-7);
    for (int i = 3; i < 6; i++) assert(fabs(evals[i] - lam_lo) < 1e-7);

    double R_iA[V_A5][9], R_iB[V_A5][9], R_a4[V_A5][16], R_a5[V_A5][25];
    for (int i = 0; i < V_A5; i++) {
        const double *R6 = R_311[ev_to_s5[i]];
        /* Q_A = cols 0..2, Q_B = cols 3..5 */
        for (int r = 0; r < 3; r++) for (int c = 0; c < 3; c++) {
            double sA = 0.0, sB = 0.0;
            for (int u = 0; u < 6; u++) for (int v = 0; v < 6; v++) {
                sA += Vmat[u * 6 + r] * R6[u * 6 + v] * Vmat[v * 6 + c];
                sB += Vmat[u * 6 + (3 + r)] * R6[u * 6 + v] * Vmat[v * 6 + (3 + c)];
            }
            R_iA[i][r * 3 + c] = sA;
            R_iB[i][r * 3 + c] = sB;
        }
        memcpy(R_a4[i], R_std[ev_to_s5[i]], 16 * sizeof(double));
        memcpy(R_a5[i], R_32[ev_to_s5[i]], 25 * sizeof(double));
    }

    check_rep_all(V_A5, a5->comp, 3, &R_iA[0][0]);
    check_rep_all(V_A5, a5->comp, 3, &R_iB[0][0]);
    check_rep_all(V_A5, a5->comp, 4, &R_a4[0][0]);
    check_rep_all(V_A5, a5->comp, 5, &R_a5[0][0]);

    for (int i = 0; i < V_A5; i++) {
        double s1 = sqrt(1.0 / V_A5), s3 = sqrt(3.0 / V_A5), s4 = sqrt(4.0 / V_A5), s5sc = sqrt(5.0 / V_A5);
        a5->Phi[0 * V_A5 + i] = s1;
        for (int k = 0; k < 9; k++) {
            a5->Phi[(A5_OFF[1] + k) * V_A5 + i] = s3 * R_iA[i][k];
            a5->Phi[(A5_OFF[2] + k) * V_A5 + i] = s3 * R_iB[i][k];
        }
        for (int k = 0; k < 16; k++) a5->Phi[(A5_OFF[3] + k) * V_A5 + i] = s4 * R_a4[i][k];
        for (int k = 0; k < 25; k++) a5->Phi[(A5_OFF[4] + k) * V_A5 + i] = s5sc * R_a5[i][k];
    }
    double e_a5 = check_phi_orth(a5);
    printf("[ok] S_5 (120, %d non-comm, err=%.1e) & A_5 (60, %d non-comm, 3D+3D Schur split [%.3f, %.3f], err=%.1e) verified.\n",
           s5->non_comm_pairs, e_s5, a5->non_comm_pairs, evals[0], evals[3], e_a5);
}

/* ---------- Random Orthogonal Subspace Projector (orthogonal to constant 1) ---------- */

typedef struct {
    int V, k;
    double *Q; /* k x V orthonormal rows, each orthogonal to 1 */
} RandProj;

static void init_rand_proj(RandProj *rp, int V, int k, uint64_t seed) {
    rp->V = V; rp->k = k;
    rp->Q = malloc((size_t)k * V * sizeof(double));
    double inv_sqrt_v = 1.0 / sqrt((double)V);
    Rng rng; rng_seed(&rng, seed);

    for (int r = 0; r < k; r++) {
        double *row = rp->Q + (size_t)r * V;
        for (int pass_try = 0; pass_try < 5; pass_try++) {
            for (int i = 0; i < V; i++) row[i] = rng_uniform(&rng) - 0.5;
            for (int pass = 0; pass < 2; pass++) {
                double dot1 = 0.0;
                for (int i = 0; i < V; i++) dot1 += row[i] * inv_sqrt_v;
                for (int i = 0; i < V; i++) row[i] -= dot1 * inv_sqrt_v;
                for (int prev = 0; prev < r; prev++) {
                    const double *pr = rp->Q + (size_t)prev * V;
                    double dot = 0.0;
                    for (int i = 0; i < V; i++) dot += row[i] * pr[i];
                    for (int i = 0; i < V; i++) row[i] -= dot * pr[i];
                }
            }
            double nrm = 0.0;
            for (int i = 0; i < V; i++) nrm += row[i] * row[i];
            nrm = sqrt(nrm);
            if (nrm > 1e-6) { for (int i = 0; i < V; i++) row[i] /= nrm; break; }
        }
    }
    /* Self-check Q*Q^T = I_k and Q*1 = 0 */
    double max_qq = 0.0, max_q1 = 0.0;
    for (int i = 0; i < k; i++) {
        double s1 = 0.0;
        for (int g = 0; g < V; g++) s1 += rp->Q[i * V + g] * inv_sqrt_v;
        if (fabs(s1) > max_q1) max_q1 = fabs(s1);
        for (int j = i; j < k; j++) {
            double s = 0.0;
            for (int g = 0; g < V; g++) s += rp->Q[i * V + g] * rp->Q[j * V + g];
            double e = fabs(s - (i == j ? 1.0 : 0.0));
            if (e > max_qq) max_qq = e;
        }
    }
    assert(max_qq < 1e-10 && max_q1 < 1e-10);
}

static void free_rand_proj(RandProj *rp) { free(rp->Q); }

static void project_out_rand(const RandProj *rp, float *M, int H, int transpose_M) {
    int V = rp->V, k = rp->k;
    double *X = malloc((size_t)V * H * sizeof(double));
    double *P = malloc((size_t)k * H * sizeof(double));
    if (!transpose_M) {
        for (int i = 0; i < V * H; i++) X[i] = (double)M[i];
    } else {
        for (int j = 0; j < H; j++) for (int g = 0; g < V; g++) X[g * H + j] = (double)M[j * V + g];
    }
    cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, k, H, V, 1.0, rp->Q, V, X, H, 0.0, P, H);
    cblas_dgemm(CblasRowMajor, CblasTrans, CblasNoTrans, V, H, k, -1.0, rp->Q, V, P, H, 1.0, X, H);
    if (!transpose_M) {
        for (int i = 0; i < V * H; i++) M[i] = (float)X[i];
    } else {
        for (int j = 0; j < H; j++) for (int g = 0; g < V; g++) M[j * V + g] = (float)X[g * H + j];
    }
    free(X); free(P);
}

/* ---------- Peter-Weyl Transform & Masking ---------- */

static void pw_transform(const GroupSpec *G, const float *M, int H, int transpose_M, double *C_out) {
    int V = G->V;
    double *X = malloc((size_t)V * H * sizeof(double));
    if (!transpose_M) {
        for (int i = 0; i < V * H; i++) X[i] = (double)M[i];
    } else {
        for (int j = 0; j < H; j++) for (int g = 0; g < V; g++) X[g * H + j] = (double)M[j * V + g];
    }
    cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, V, H, V, 1.0, G->Phi, V, X, H, 0.0, C_out, H);
    free(X);
}

static void pw_project(const GroupSpec *G, const double *C_in, int H, const int *keep, int transpose_M, float *M_out) {
    int V = G->V;
    double *Cm = calloc((size_t)V * H, sizeof(double));
    for (int r = 0; r < G->n_irreps; r++) {
        if (!keep[r]) continue;
        int off = G->off[r], sz = G->dims[r] * G->dims[r];
        memcpy(Cm + (size_t)off * H, C_in + (size_t)off * H, (size_t)sz * H * sizeof(double));
    }
    double *Xr = malloc((size_t)V * H * sizeof(double));
    cblas_dgemm(CblasRowMajor, CblasTrans, CblasNoTrans, V, H, V, 1.0, G->Phi, V, Cm, H, 0.0, Xr, H);
    if (!transpose_M) {
        for (int i = 0; i < V * H; i++) M_out[i] = (float)Xr[i];
    } else {
        for (int j = 0; j < H; j++) for (int g = 0; g < V; g++) M_out[j * V + g] = (float)Xr[g * H + j];
    }
    free(Cm); free(Xr);
}

/* ---------- Dataset & MLP ---------- */

typedef struct {
    int V, N_train, N_test;
    int *a_tr, *b_tr, *y_tr, *a_te, *b_te, *y_te;
} Dataset;

static void init_ds(Dataset *ds, const GroupSpec *G, double alpha, uint64_t seed) {
    int V = G->V, N_tot = V * V;
    ds->V = V;
    ds->N_train = (int)llround(alpha * (double)N_tot);
    ds->N_test = N_tot - ds->N_train;
    int *aa = malloc((size_t)N_tot * sizeof(int));
    int *bb = malloc((size_t)N_tot * sizeof(int));
    int *yy = malloc((size_t)N_tot * sizeof(int));
    int *perm = malloc((size_t)N_tot * sizeof(int));
    int idx = 0;
    for (int g = 0; g < V; g++) for (int h = 0; h < V; h++) {
        aa[idx] = g; bb[idx] = h; yy[idx] = G->comp[g][h]; perm[idx] = idx; idx++;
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
    free(aa); free(bb); free(yy); free(perm);
}

static void free_ds(Dataset *ds) {
    free(ds->a_tr); free(ds->b_tr); free(ds->y_tr);
    free(ds->a_te); free(ds->b_te); free(ds->y_te);
}

typedef struct {
    int V, H, max_N;
    float *Wa, *Wb, *Wout, *dWa, *dWb, *dWout;
    double *mWa, *mWb, *mWout, *vWa, *vWb, *vWout;
    float *Z, *Hact, *Logits, *dLogits, *dH;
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
    Rng rng; rng_seed(&rng, seed);
    float lim_e = 1.0f / sqrtf(2.0f * (float)V), lim_o = 1.0f / sqrtf((float)H);
    for (size_t i = 0; i < sz; i++) {
        m->Wa[i] = rng_range(&rng, -lim_e, lim_e);
        m->Wb[i] = rng_range(&rng, -lim_e, lim_e);
        m->Wout[i] = rng_range(&rng, -lim_o, lim_o);
    }
}

static void clone_mlp(const MLP *src, MLP *dst) {
    size_t sz = (size_t)src->V * src->H;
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

static void forward_eval(MLP *m, ActMode act, const float *Wa, const float *Wb, const float *Wout,
                         const int *a, const int *b, const int *y, int N, int compute_grad, double *acc_out) {
    int V = m->V, H = m->H;
    for (int n = 0; n < N; n++) {
        const float *wa = Wa + (size_t)a[n] * H, *wb = Wb + (size_t)b[n] * H;
        float *z = m->Z + (size_t)n * H, *h = m->Hact + (size_t)n * H;
        for (int j = 0; j < H; j++) {
            float v = wa[j] + wb[j];
            z[j] = v;
            h[j] = (act == ACT_QUAD) ? (v * v) : ((v > 0.0f) ? v : 0.0f);
        }
    }
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, N, V, H, 1.0f, m->Hact, H, Wout, V, 0.0f, m->Logits, V);
    int ok = 0;
    double inv_N = 1.0 / (double)N;
    float inv_nf = (float)inv_N, exps[MAX_V];
    for (int n = 0; n < N; n++) {
        const float *row = m->Logits + (size_t)n * V;
        float mx = row[0]; int argmx = 0;
        for (int c = 1; c < V; c++) if (row[c] > mx) { mx = row[c]; argmx = c; }
        if (argmx == y[n]) ok++;
        if (compute_grad) {
            double se = 0.0;
            for (int c = 0; c < V; c++) { float e = expf(row[c] - mx); exps[c] = e; se += (double)e; }
            float is = (float)(inv_N / se);
            float *drow = m->dLogits + (size_t)n * V;
            for (int c = 0; c < V; c++) drow[c] = exps[c] * is;
            drow[y[n]] -= inv_nf;
        }
    }
    if (acc_out) *acc_out = (double)ok * inv_N;
}

static void backward_adamw(MLP *m, ActMode act, const int *a, const int *b, int N, int step, double lr, double wd) {
    int V = m->V, H = m->H; size_t sz = (size_t)V * H;
    cblas_sgemm(CblasRowMajor, CblasTrans, CblasNoTrans, H, V, N, 1.0f, m->Hact, H, m->dLogits, V, 0.0f, m->dWout, V);
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, N, H, V, 1.0f, m->dLogits, V, m->Wout, V, 0.0f, m->dH, H);
    memset(m->dWa, 0, sz * sizeof(float));
    memset(m->dWb, 0, sz * sizeof(float));
    for (int n = 0; n < N; n++) {
        const float *z = m->Z + (size_t)n * H, *dh = m->dH + (size_t)n * H;
        float *dwa = m->dWa + (size_t)a[n] * H, *dwb = m->dWb + (size_t)b[n] * H;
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

static void drop_mask_inplace(const GroupSpec *G, MLP *m, const int *keep) {
    int H = m->H; size_t sz = (size_t)G->V * H;
    double *C = malloc(sz * sizeof(double));
    pw_transform(G, m->Wa, H, 0, C);   pw_project(G, C, H, keep, 0, m->Wa);
    pw_transform(G, m->Wb, H, 0, C);   pw_project(G, C, H, keep, 0, m->Wb);
    pw_transform(G, m->Wout, H, 1, C); pw_project(G, C, H, keep, 1, m->Wout);
    free(C);
}

/* ---------- Weight-Only & LOO Irrep Diagnostics ---------- */

typedef struct {
    double base_te;
    double energy[MAX_IRREPS];
    double rank1[MAX_IRREPS];
    double align[MAX_IRREPS];
    double delta[MAX_IRREPS];
} IrrepDiag;

static void analyze_irrep_diag(const GroupSpec *G, MLP *m, ActMode act, const Dataset *ds,
                               int want_loo, IrrepDiag *out) {
    memset(out, 0, sizeof(*out));
    int V = G->V, H = m->H; size_t sz = (size_t)V * H;
    double *Ca = malloc(sz * sizeof(double));
    double *Cb = malloc(sz * sizeof(double));
    double *Co = malloc(sz * sizeof(double));
    pw_transform(G, m->Wa, H, 0, Ca);
    pw_transform(G, m->Wb, H, 0, Cb);
    pw_transform(G, m->Wout, H, 1, Co);

    double ea[MAX_IRREPS] = {0}, eb[MAX_IRREPS] = {0}, eo[MAX_IRREPS] = {0};
    double ta = 0, tb = 0, to = 0;
    for (int r = 1; r < G->n_irreps; r++) {
        int d = G->dims[r], off = G->off[r], dd = d * d;
        for (int i = off * H; i < (off + dd) * H; i++) {
            ea[r] += Ca[i] * Ca[i]; eb[r] += Cb[i] * Cb[i]; eo[r] += Co[i] * Co[i];
        }
        ta += ea[r]; tb += eb[r]; to += eo[r];

        if (d == 1) {
            out->rank1[r] = 1.0; out->align[r] = 1.0;
        } else {
            double r1_num = 0.0, r1_den = 0.0, al_num = 0.0, al_den = 0.0;
            double Ma[MAX_D * MAX_D], Mb[MAX_D * MAX_D];
            double sva[MAX_D], ua[MAX_D], va[MAX_D], svb[MAX_D], ub[MAX_D], vb[MAX_D];
            for (int j = 0; j < H; j++) {
                double eja = 0.0, ejb = 0.0;
                for (int k = 0; k < dd; k++) {
                    double xa = Ca[(off + k) * H + j], xb = Cb[(off + k) * H + j];
                    Ma[k] = xa; Mb[k] = xb;
                    eja += xa * xa; ejb += xb * xb;
                }
                if (eja > 1e-18) {
                    top_svd(d, Ma, sva, ua, va);
                    r1_num += sva[0] * sva[0];
                    r1_den += eja;
                    if (ejb > 1e-18) {
                        top_svd(d, Mb, svb, ub, vb);
                        double dot = 0.0;
                        for (int i = 0; i < d; i++) dot += va[i] * ub[i];
                        double w = sqrt(eja * ejb);
                        al_num += w * fabs(dot);
                        al_den += w;
                    }
                }
            }
            out->rank1[r] = r1_den > 0 ? r1_num / r1_den : 0.0;
            out->align[r] = al_den > 0 ? al_num / al_den : 0.0;
        }
    }
    for (int r = 1; r < G->n_irreps; r++) {
        out->energy[r] = ((ta > 0 ? ea[r]/ta : 0) + (tb > 0 ? eb[r]/tb : 0) + (to > 0 ? eo[r]/to : 0)) / 3.0;
    }

    if (want_loo) {
        forward_eval(m, act, m->Wa, m->Wb, m->Wout, ds->a_te, ds->b_te, ds->y_te, ds->N_test, 0, &out->base_te);
        float *Wap = malloc(sz * sizeof(float)), *Wbp = malloc(sz * sizeof(float)), *Wop = malloc(sz * sizeof(float));
        for (int r = 1; r < G->n_irreps; r++) {
            int keep[MAX_IRREPS]; for (int i = 0; i < G->n_irreps; i++) keep[i] = 1;
            keep[r] = 0;
            pw_project(G, Ca, H, keep, 0, Wap);
            pw_project(G, Cb, H, keep, 0, Wbp);
            pw_project(G, Co, H, keep, 1, Wop);
            double acc = 0.0;
            forward_eval(m, act, Wap, Wbp, Wop, ds->a_te, ds->b_te, ds->y_te, ds->N_test, 0, &acc);
            out->delta[r] = acc - out->base_te;
        }
        free(Wap); free(Wbp); free(Wop);
    }
    free(Ca); free(Cb); free(Co);
}

/* ---------- Globals & Threading ---------- */

static GroupSpec g_s5, g_a5;
static RandProj g_rand36, g_rand25;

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

/* ---------- Calibration Mode: A_5 ---------- */

typedef struct {
    ActMode act; int H; double alpha, wd;
    double te2k, te4k, te6k, d5_4k, al5_4k, al3_4k;
} JCalA5;

static void run_cal_a5(void *p) {
    JCalA5 *j = (JCalA5 *)p;
    Dataset ds; init_ds(&ds, &g_a5, j->alpha, 42ULL);
    MLP m; init_mlp(&m, g_a5.V, j->H, ds.N_test > ds.N_train ? ds.N_test : ds.N_train, 42ULL);
    for (int ep = 1; ep <= 6000; ep++) {
        forward_eval(&m, j->act, m.Wa, m.Wb, m.Wout, ds.a_tr, ds.b_tr, ds.y_tr, ds.N_train, 1, NULL);
        if (ep == 2000) forward_eval(&m, j->act, m.Wa, m.Wb, m.Wout, ds.a_te, ds.b_te, ds.y_te, ds.N_test, 0, &j->te2k);
        if (ep == 4000) {
            IrrepDiag dg; analyze_irrep_diag(&g_a5, &m, j->act, &ds, 1, &dg);
            j->te4k = dg.base_te; j->d5_4k = dg.delta[4]; j->al5_4k = dg.align[4]; j->al3_4k = dg.align[1];
        }
        if (ep == 6000) forward_eval(&m, j->act, m.Wa, m.Wb, m.Wout, ds.a_te, ds.b_te, ds.y_te, ds.N_test, 0, &j->te6k);
        if (ep < 6000) backward_adamw(&m, j->act, ds.a_tr, ds.b_tr, ds.N_train, ep, 0.01, j->wd);
    }
    free_mlp(&m); free_ds(&ds);
}

/* ---------- Exp 4A: S_5 Temporary Cast & Timing Sweep (10,000 ep) ---------- */

#define N4A_PTS 41 /* ep 0, 250, ..., 10000 */
typedef struct {
    int mode; /* 0=ctrl, 1=clamp_0, 2=cast_0_3k, 3=cast_1k_3k, 4=cast_4k_6k */
    uint64_t seed;
    double te[N4A_PTS], en6[N4A_PTS];
    double fin_r1_6, fin_al_6;
    int tg95;
} J4A;

static void run_4a(void *p) {
    J4A *j = (J4A *)p;
    Dataset ds; init_ds(&ds, &g_s5, 0.40, j->seed);
    MLP m; init_mlp(&m, g_s5.V, 256, ds.N_test > ds.N_train ? ds.N_test : ds.N_train, j->seed);
    int keep_no6[MAX_IRREPS] = {1,1,1,1,1,1,0};
    j->tg95 = -1;
    IrrepDiag dg;
    analyze_irrep_diag(&g_s5, &m, ACT_RELU, &ds, 0, &dg);
    forward_eval(&m, ACT_RELU, m.Wa, m.Wb, m.Wout, ds.a_te, ds.b_te, ds.y_te, ds.N_test, 0, &j->te[0]);
    j->en6[0] = dg.energy[6];

    for (int ep = 1; ep <= 10000; ep++) {
        forward_eval(&m, ACT_RELU, m.Wa, m.Wb, m.Wout, ds.a_tr, ds.b_tr, ds.y_tr, ds.N_train, 1, NULL);
        backward_adamw(&m, ACT_RELU, ds.a_tr, ds.b_tr, ds.N_train, ep, 0.01, 0.8);

        int do_clamp = 0;
        if (j->mode == 1) do_clamp = 1;
        else if (j->mode == 2 && ep <= 3000) do_clamp = 1;
        else if (j->mode == 3 && ep >= 1000 && ep <= 3000) do_clamp = 1;
        else if (j->mode == 4 && ep >= 4000 && ep <= 6000) do_clamp = 1;
        if (do_clamp && (ep % 10 == 0 || ep == 1 || ep == 1000 || ep == 4000)) {
            drop_mask_inplace(&g_s5, &m, keep_no6);
        }
        if (ep % 250 == 0) {
            int k = ep / 250;
            forward_eval(&m, ACT_RELU, m.Wa, m.Wb, m.Wout, ds.a_te, ds.b_te, ds.y_te, ds.N_test, 0, &j->te[k]);
            analyze_irrep_diag(&g_s5, &m, ACT_RELU, &ds, 0, &dg);
            j->en6[k] = dg.energy[6];
            if (j->tg95 < 0 && j->te[k] >= 0.95) j->tg95 = ep;
            if (ep == 10000) { j->fin_r1_6 = dg.rank1[6]; j->fin_al_6 = dg.align[6]; }
        }
    }
    free_mlp(&m); free_ds(&ds);
}

/* ---------- Exp 4B: S_5 Causal Controls & Weight-Only Diagnosis (ep 4000 -> 8000) ---------- */

#define N4B_PTS 17 /* ep 4000, 4250, ..., 8000 */
typedef struct {
    uint64_t seed;
    IrrepDiag diag4k;
    double te[5][N4B_PTS]; /* 0=ctrl, 1=clamp_6d, 2=clamp_5d_one, 3=clamp_5d_both, 4=clamp_rand36 */
} J4B;

static void run_4b(void *p) {
    J4B *j = (J4B *)p;
    Dataset ds; init_ds(&ds, &g_s5, 0.40, j->seed);
    int max_N = ds.N_test > ds.N_train ? ds.N_test : ds.N_train;
    MLP base; init_mlp(&base, g_s5.V, 256, max_N, j->seed);
    for (int ep = 1; ep <= 4000; ep++) {
        forward_eval(&base, ACT_RELU, base.Wa, base.Wb, base.Wout, ds.a_tr, ds.b_tr, ds.y_tr, ds.N_train, 1, NULL);
        backward_adamw(&base, ACT_RELU, ds.a_tr, ds.b_tr, ds.N_train, ep, 0.01, 0.8);
    }
    analyze_irrep_diag(&g_s5, &base, ACT_RELU, &ds, 1, &j->diag4k);

    int masks[4][MAX_IRREPS] = {
        {1,1,1,1,1,1,1}, /* ctrl */
        {1,1,1,1,1,1,0}, /* 6D (36) */
        {1,1,1,1,0,1,1}, /* one 5D (25) */
        {1,1,1,1,0,0,1}, /* both 5D (50) */
    };
    for (int c = 0; c < 5; c++) {
        MLP m; init_mlp(&m, g_s5.V, 256, max_N, j->seed);
        clone_mlp(&base, &m);
        if (c == 4) {
            project_out_rand(&g_rand36, m.Wa, 256, 0);
            project_out_rand(&g_rand36, m.Wb, 256, 0);
            project_out_rand(&g_rand36, m.Wout, 256, 1);
        } else if (c > 0) drop_mask_inplace(&g_s5, &m, masks[c]);
        forward_eval(&m, ACT_RELU, m.Wa, m.Wb, m.Wout, ds.a_te, ds.b_te, ds.y_te, ds.N_test, 0, &j->te[c][0]);
        for (int ep = 4001; ep <= 8000; ep++) {
            forward_eval(&m, ACT_RELU, m.Wa, m.Wb, m.Wout, ds.a_tr, ds.b_tr, ds.y_tr, ds.N_train, 1, NULL);
            backward_adamw(&m, ACT_RELU, ds.a_tr, ds.b_tr, ds.N_train, ep, 0.01, 0.8);
            if (ep % 10 == 0) {
                if (c == 4) {
                    project_out_rand(&g_rand36, m.Wa, 256, 0);
                    project_out_rand(&g_rand36, m.Wb, 256, 0);
                    project_out_rand(&g_rand36, m.Wout, 256, 1);
                } else if (c > 0) drop_mask_inplace(&g_s5, &m, masks[c]);
            }
            if ((ep - 4000) % 250 == 0) {
                forward_eval(&m, ACT_RELU, m.Wa, m.Wb, m.Wout, ds.a_te, ds.b_te, ds.y_te, ds.N_test, 0, &j->te[c][(ep - 4000) / 250]);
            }
        }
        free_mlp(&m);
    }
    free_mlp(&base); free_ds(&ds);
}

/* ---------- Exp 4C: A_5 5-Seed LOO-Irrep + Weight-Only Trajectories ---------- */

typedef struct {
    ActMode act; double wd; int epochs; uint64_t seed;
    int cks[8];
    IrrepDiag snaps[8];
} J4C;

static void run_4c(void *p) {
    J4C *j = (J4C *)p;
    Dataset ds; init_ds(&ds, &g_a5, 0.50, j->seed);
    MLP m; init_mlp(&m, g_a5.V, 256, ds.N_test > ds.N_train ? ds.N_test : ds.N_train, j->seed);
    for (int ep = 1; ep <= j->epochs; ep++) {
        forward_eval(&m, j->act, m.Wa, m.Wb, m.Wout, ds.a_tr, ds.b_tr, ds.y_tr, ds.N_train, 1, NULL);
        for (int k = 0; k < 8; k++) if (ep == j->cks[k])
            analyze_irrep_diag(&g_a5, &m, j->act, &ds, 1, &j->snaps[k]);
        if (ep < j->epochs) backward_adamw(&m, j->act, ds.a_tr, ds.b_tr, ds.N_train, ep, 0.01, j->wd);
    }
    free_mlp(&m); free_ds(&ds);
}

/* ---------- Exp 4D: A_5 Surgical Sym(5D) Intervention & Controls ---------- */

typedef struct {
    double wd; int t_surg; uint64_t seed; int n_pts;
    IrrepDiag diag_t;
    double te[5][33];   /* max (8000-0)/250+1 = 33 */
    double en5[5][33];
} J4D;

static void run_4d(void *p) {
    J4D *j = (J4D *)p;
    Dataset ds; init_ds(&ds, &g_a5, 0.50, j->seed);
    int max_N = ds.N_test > ds.N_train ? ds.N_test : ds.N_train;
    MLP base; init_mlp(&base, g_a5.V, 256, max_N, j->seed);
    for (int ep = 1; ep <= j->t_surg; ep++) {
        forward_eval(&base, ACT_RELU, base.Wa, base.Wb, base.Wout, ds.a_tr, ds.b_tr, ds.y_tr, ds.N_train, 1, NULL);
        backward_adamw(&base, ACT_RELU, ds.a_tr, ds.b_tr, ds.N_train, ep, 0.01, j->wd);
    }
    analyze_irrep_diag(&g_a5, &base, ACT_RELU, &ds, 1, &j->diag_t);
    int keep_no5[MAX_IRREPS] = {1,1,1,1,0};
    int keep_no4[MAX_IRREPS] = {1,1,1,0,1};
    j->n_pts = (8000 - j->t_surg) / 250 + 1;

    for (int c = 0; c < 5; c++) { /* 0=ctrl, 1=clamp_5d, 2=cast_5d(2k), 3=clamp_4d, 4=rand25 */
        MLP m; init_mlp(&m, g_a5.V, 256, max_N, j->seed);
        clone_mlp(&base, &m);
        if (c == 1 || c == 2) drop_mask_inplace(&g_a5, &m, keep_no5);
        else if (c == 3) drop_mask_inplace(&g_a5, &m, keep_no4);
        else if (c == 4) {
            project_out_rand(&g_rand25, m.Wa, 256, 0);
            project_out_rand(&g_rand25, m.Wb, 256, 0);
            project_out_rand(&g_rand25, m.Wout, 256, 1);
        }
        IrrepDiag dg; analyze_irrep_diag(&g_a5, &m, ACT_RELU, &ds, 0, &dg);
        forward_eval(&m, ACT_RELU, m.Wa, m.Wb, m.Wout, ds.a_te, ds.b_te, ds.y_te, ds.N_test, 0, &j->te[c][0]);
        j->en5[c][0] = dg.energy[4];

        for (int ep = j->t_surg + 1; ep <= 8000; ep++) {
            forward_eval(&m, ACT_RELU, m.Wa, m.Wb, m.Wout, ds.a_tr, ds.b_tr, ds.y_tr, ds.N_train, 1, NULL);
            backward_adamw(&m, ACT_RELU, ds.a_tr, ds.b_tr, ds.N_train, ep, 0.01, j->wd);
            if (ep % 10 == 0) {
                if (c == 1 || (c == 2 && ep <= j->t_surg + 2000)) drop_mask_inplace(&g_a5, &m, keep_no5);
                else if (c == 3) drop_mask_inplace(&g_a5, &m, keep_no4);
                else if (c == 4) {
                    project_out_rand(&g_rand25, m.Wa, 256, 0);
                    project_out_rand(&g_rand25, m.Wb, 256, 0);
                    project_out_rand(&g_rand25, m.Wout, 256, 1);
                }
            }
            if ((ep - j->t_surg) % 250 == 0) {
                int k = (ep - j->t_surg) / 250;
                forward_eval(&m, ACT_RELU, m.Wa, m.Wb, m.Wout, ds.a_te, ds.b_te, ds.y_te, ds.N_test, 0, &j->te[c][k]);
                analyze_irrep_diag(&g_a5, &m, ACT_RELU, &ds, 0, &dg);
                j->en5[c][k] = dg.energy[4];
            }
        }
        free_mlp(&m);
    }
    free_mlp(&base); free_ds(&ds);
}

/* ---------- JSON Helpers ---------- */

static void write_darr(FILE *f, const double *a, int s, int e, int prec) {
    fprintf(f, "[");
    for (int i = s; i <= e; i++) fprintf(f, "%s%.*f", i > s ? "," : "", prec, a[i]);
    fprintf(f, "]");
}

static void write_diag(FILE *f, const GroupSpec *G, const IrrepDiag *d) {
    fprintf(f, "{\"te\":%.4f,\"energy\":", d->base_te);
    write_darr(f, d->energy, 1, G->n_irreps - 1, 4);
    fprintf(f, ",\"rank1\":"); write_darr(f, d->rank1, 1, G->n_irreps - 1, 4);
    fprintf(f, ",\"align\":"); write_darr(f, d->align, 1, G->n_irreps - 1, 4);
    fprintf(f, ",\"delta\":"); write_darr(f, d->delta, 1, G->n_irreps - 1, 4);
    fprintf(f, "}");
}

int main(int argc, char **argv) {
    init_s5_and_a5(&g_s5, &g_a5);
    init_rand_proj(&g_rand36, V_S5, 36, 20261225ULL);
    init_rand_proj(&g_rand25, V_A5, 25, 20261226ULL);

    if (argc >= 2 && strcmp(argv[1], "--calibrate-a5") == 0) {
        double t0 = now_sec();
        JCalA5 jc[8]; Task tk[8];
        ActMode acts[8] = {ACT_RELU, ACT_RELU, ACT_RELU, ACT_RELU, ACT_RELU, ACT_RELU, ACT_QUAD, ACT_QUAD};
        int Hs[8]       = {256, 256, 256, 256, 256, 256, 128, 256};
        double als[8]   = {0.40, 0.40, 0.50, 0.50, 0.60, 0.60, 0.50, 0.40};
        double wds[8]   = {0.8,  1.2,  0.8,  1.2,  0.8,  1.2,  1.0,  1.0};
        for (int i = 0; i < 8; i++) {
            jc[i] = (JCalA5){acts[i], Hs[i], als[i], wds[i], 0, 0, 0, 0, 0, 0};
            tk[i] = (Task){run_cal_a5, &jc[i]};
        }
        run_tasks(tk, 8);
        printf("act  |  H  | alp  | wd  |  ep2k  |  ep4k  |  ep6k  | d5D@4k | al5D  | al3D\n");
        printf("-----+-----+------+-----+--------+--------+--------+--------+-------+------\n");
        for (int i = 0; i < 8; i++) {
            printf("%-4s | %3d | %.2f | %.1f | %5.1f%% | %5.1f%% | %5.1f%% | %+5.1fp | %.3f | %.3f\n",
                   jc[i].act == ACT_RELU ? "relu" : "quad", jc[i].H, jc[i].alpha, jc[i].wd,
                   jc[i].te2k * 100, jc[i].te4k * 100, jc[i].te6k * 100,
                   jc[i].d5_4k * 100, jc[i].al5_4k, jc[i].al3_4k);
        }
        printf("A_5 calibration done in %.2fs\n", now_sec() - t0);
        free_rand_proj(&g_rand36); free_rand_proj(&g_rand25);
        return 0;
    }

    if (argc >= 2 && strcmp(argv[1], "--run-all") == 0) {
        double a5_wd = (argc >= 3) ? atof(argv[2]) : 0.8;
        int a5_tsurg = (argc >= 4) ? atoi(argv[3]) : 3000;
        double t_all = now_sec();
        printf("Running Investigation #4 suite (a5_wd_relu=%.2f, a5_tsurg=%d)...\n", a5_wd, a5_tsurg);

        /* Exp 4A: 15 runs (5 regimes x 3 seeds, 10k ep) */
        double t0 = now_sec();
        J4A *j4a = calloc(15, sizeof(J4A));
        Task tk15[15];
        int idx = 0;
        for (int md = 0; md < 5; md++) for (int s = 0; s < 3; s++, idx++) {
            j4a[idx].mode = md; j4a[idx].seed = 42ULL + (uint64_t)s;
            tk15[idx] = (Task){run_4a, &j4a[idx]};
        }
        run_tasks(tk15, 15);
        printf("[Exp 4A] 15 S_5 temporary-cast runs (10k ep) done in %.2fs\n", now_sec() - t0);

        /* Exp 4B: 3 seeds x 5 control branches */
        t0 = now_sec();
        J4B *j4b = calloc(3, sizeof(J4B));
        Task tk3[3];
        for (int s = 0; s < 3; s++) { j4b[s].seed = 42ULL + (uint64_t)s; tk3[s] = (Task){run_4b, &j4b[s]}; }
        run_tasks(tk3, 3);
        printf("[Exp 4B] 3 S_5 causal-control branch sets done in %.2fs\n", now_sec() - t0);

        /* Exp 4C: 10 A_5 trajectory runs */
        t0 = now_sec();
        const int a5_qcks[8] = {100, 200, 300, 400, 600, 800, 1200, 2000};
        const int a5_rcks[8] = {500, 1000, 1500, 2000, 3000, 4000, 6000, 8000};
        J4C *j4c = calloc(10, sizeof(J4C));
        Task tk10[10];
        for (int s = 0; s < 5; s++) {
            j4c[s].act = ACT_QUAD; j4c[s].wd = 1.0; j4c[s].epochs = 2000; j4c[s].seed = 42ULL + (uint64_t)s;
            memcpy(j4c[s].cks, a5_qcks, sizeof(a5_qcks));
            tk10[s] = (Task){run_4c, &j4c[s]};
            j4c[5 + s].act = ACT_RELU; j4c[5 + s].wd = a5_wd; j4c[5 + s].epochs = 8000; j4c[5 + s].seed = 42ULL + (uint64_t)s;
            memcpy(j4c[5 + s].cks, a5_rcks, sizeof(a5_rcks));
            tk10[5 + s] = (Task){run_4c, &j4c[5 + s]};
        }
        run_tasks(tk10, 10);
        printf("[Exp 4C] 10 A_5 5-seed LOO-irrep trajectory runs done in %.2fs\n", now_sec() - t0);

        /* Exp 4D: 3 seeds x 5 A_5 surgery branches */
        t0 = now_sec();
        J4D *j4d = calloc(3, sizeof(J4D));
        for (int s = 0; s < 3; s++) {
            j4d[s].wd = a5_wd; j4d[s].t_surg = a5_tsurg; j4d[s].seed = 42ULL + (uint64_t)s;
            tk3[s] = (Task){run_4d, &j4d[s]};
        }
        run_tasks(tk3, 3);
        printf("[Exp 4D] 3 A_5 Sym(5D) surgical-control branch sets done in %.2fs\n", now_sec() - t0);

        FILE *f = fopen("irrep_surgery_results.json", "w");
        assert(f != NULL);
        const char *m4a[5] = {"ctrl", "clamp_0", "cast_0_3000", "cast_1000_3000", "cast_4000_6000"};
        const char *m4b[5] = {"ctrl", "clamp_6d", "clamp_5d_one", "clamp_5d_both", "clamp_rand36"};
        const char *m4d[5] = {"ctrl", "clamp_5d", "cast_5d", "clamp_4d", "clamp_rand25"};
        fprintf(f, "{\n\"meta\":{\"s5_H\":256,\"s5_wd\":0.8,\"s5_alpha\":0.40,\"a5_H\":256,\"a5_alpha\":0.50,\"a5_wd_relu\":%.2f,\"a5_tsurg\":%d,\"lr\":0.01,"
                   "\"s5_names\":[\"Sign(1D)\",\"Std(4D)\",\"Sign*Std(4D)\",\"(3,2)(5D)\",\"(2,2,1)(5D)\",\"(3,1,1)(6D)\"],"
                   "\"a5_names\":[\"IcosA(3D)\",\"IcosB(3D)\",\"Std(4D)\",\"Sym(5D)\"],\"elapsed\":%.2f},\n",
                a5_wd, a5_tsurg, now_sec() - t_all);

        fprintf(f, "\"exp4a_s5_casts\":[\n");
        for (int i = 0; i < 15; i++) {
            fprintf(f, "%s{\"mode\":\"%s\",\"seed\":%llu,\"tg95\":%d,\"fin_r1_6\":%.4f,\"fin_al_6\":%.4f,\"te\":",
                    i ? ",\n" : "", m4a[j4a[i].mode], (unsigned long long)j4a[i].seed, j4a[i].tg95, j4a[i].fin_r1_6, j4a[i].fin_al_6);
            write_darr(f, j4a[i].te, 0, N4A_PTS - 1, 4);
            fprintf(f, ",\"en6\":"); write_darr(f, j4a[i].en6, 0, N4A_PTS - 1, 4);
            fprintf(f, "}");
        }
        fprintf(f, "\n],\n\"exp4b_s5_controls\":[\n");
        for (int s = 0; s < 3; s++) {
            fprintf(f, "%s{\"seed\":%llu,\"diag4k\":", s ? ",\n" : "", (unsigned long long)j4b[s].seed);
            write_diag(f, &g_s5, &j4b[s].diag4k);
            fprintf(f, ",\"branches\":{");
            for (int c = 0; c < 5; c++) {
                fprintf(f, "%s\"%s\":", c ? "," : "", m4b[c]);
                write_darr(f, j4b[s].te[c], 0, N4B_PTS - 1, 4);
            }
            fprintf(f, "}}");
        }
        fprintf(f, "\n],\n\"exp4c_a5_quad\":[\n");
        for (int s = 0; s < 5; s++) {
            fprintf(f, "%s{\"seed\":%llu,\"snaps\":[", s ? ",\n" : "", (unsigned long long)j4c[s].seed);
            for (int k = 0; k < 8; k++) {
                fprintf(f, "%s{\"ep\":%d,\"d\":", k ? "," : "", j4c[s].cks[k]);
                write_diag(f, &g_a5, &j4c[s].snaps[k]);
                fprintf(f, "}");
            }
            fprintf(f, "]}");
        }
        fprintf(f, "\n],\n\"exp4c_a5_relu\":[\n");
        for (int s = 0; s < 5; s++) {
            fprintf(f, "%s{\"seed\":%llu,\"snaps\":[", s ? ",\n" : "", (unsigned long long)j4c[5 + s].seed);
            for (int k = 0; k < 8; k++) {
                fprintf(f, "%s{\"ep\":%d,\"d\":", k ? "," : "", j4c[5 + s].cks[k]);
                write_diag(f, &g_a5, &j4c[5 + s].snaps[k]);
                fprintf(f, "}");
            }
            fprintf(f, "]}");
        }
        fprintf(f, "\n],\n\"exp4d_a5_controls\":[\n");
        for (int s = 0; s < 3; s++) {
            fprintf(f, "%s{\"seed\":%llu,\"t_surg\":%d,\"diag_t\":", s ? ",\n" : "", (unsigned long long)j4d[s].seed, j4d[s].t_surg);
            write_diag(f, &g_a5, &j4d[s].diag_t);
            fprintf(f, ",\"te\":{");
            for (int c = 0; c < 5; c++) {
                fprintf(f, "%s\"%s\":", c ? "," : "", m4d[c]);
                write_darr(f, j4d[s].te[c], 0, j4d[s].n_pts - 1, 4);
            }
            fprintf(f, "},\"en5\":{");
            for (int c = 0; c < 5; c++) {
                fprintf(f, "%s\"%s\":", c ? "," : "", m4d[c]);
                write_darr(f, j4d[s].en5[c], 0, j4d[s].n_pts - 1, 4);
            }
            fprintf(f, "}}");
        }
        fprintf(f, "\n]}\n");
        fclose(f);

        free(j4a); free(j4b); free(j4c); free(j4d);
        free_rand_proj(&g_rand36); free_rand_proj(&g_rand25);
        printf("Wrote irrep_surgery_results.json in %.2fs total.\n", now_sec() - t_all);
        return 0;
    }

    printf("Usage:\n  %s --calibrate-a5\n  %s --run-all [a5_wd_relu] [a5_tsurg]\n", argv[0], argv[0]);
    free_rand_proj(&g_rand36); free_rand_proj(&g_rand25);
    return 1;
}
