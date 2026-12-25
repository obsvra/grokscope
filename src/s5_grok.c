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
#define MAX_H 384
#define MAX_TRAJ 600
#define MAX_SNAPS 40

static const int IRREP_DIMS[N_IRREPS] = {1, 1, 4, 4, 5, 5, 6};
static const int IRREP_OFF[N_IRREPS]  = {0, 1, 2, 18, 34, 59, 84};
/* Expected |dot(u, v)| for two random unit vectors in R^d (indexed by d = 0..6) */
static const double RAND_DOT_EXP[7] = {0, 1.0, 0.6366, 0.5000, 0.4244, 0.3750, 0.3395};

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

/* ---------- Jacobi Symmetric Eigensolver & SVD for small d <= 6 ---------- */

static void jacobi_eigen(int d, const double *A_in, double *evals, double *evecs_cols) {
    double A[MAX_D][MAX_D], V[MAX_D][MAX_D];
    for (int i = 0; i < d; i++) {
        for (int j = 0; j < d; j++) {
            A[i][j] = A_in[i * d + j];
            V[i][j] = (i == j) ? 1.0 : 0.0;
        }
    }
    for (int iter = 0; iter < 120; iter++) {
        int p = 0, q = 1;
        double mx = 0.0;
        for (int i = 0; i < d; i++)
            for (int j = i + 1; j < d; j++)
                if (fabs(A[i][j]) > mx) { mx = fabs(A[i][j]); p = i; q = j; }
        if (mx < 1e-14) break;
        double diff = A[q][q] - A[p][p];
        double t;
        if (fabs(A[p][q]) < fabs(diff) * 1e-15) {
            t = A[p][q] / diff;
        } else {
            double phi = diff / (2.0 * A[p][q]);
            t = 1.0 / (fabs(phi) + sqrt(phi * phi + 1.0));
            if (phi < 0.0) t = -t;
        }
        double c = 1.0 / sqrt(1.0 + t * t);
        double s = t * c;
        double tau = s / (1.0 + c);
        double apq = A[p][q];
        A[p][q] = 0.0; A[q][p] = 0.0;
        A[p][p] -= t * apq;
        A[q][q] += t * apq;
        for (int r = 0; r < d; r++) {
            if (r == p || r == q) continue;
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
    for (int i = 0; i < d; i++) { evals[i] = A[i][i] > 0.0 ? A[i][i] : 0.0; order[i] = i; }
    for (int i = 1; i < d; i++) {
        int key = order[i]; double kv = evals[key]; int j = i - 1;
        while (j >= 0 && evals[order[j]] < kv) { order[j + 1] = order[j]; j--; }
        order[j + 1] = key;
    }
    double tmp_ev[MAX_D];
    for (int i = 0; i < d; i++) {
        int col = order[i];
        tmp_ev[i] = evals[col];
        for (int r = 0; r < d; r++) evecs_cols[r * d + i] = V[r][col];
    }
    for (int i = 0; i < d; i++) evals[i] = tmp_ev[i];
}

/* Computes singular values (desc) and top left/right singular vectors u1, v1 for d x d matrix M */
static void top_svd(int d, const double *M, double *sv_out, double *u1_out, double *v1_out) {
    double MtM[MAX_D * MAX_D];
    for (int i = 0; i < d; i++) {
        for (int j = 0; j < d; j++) {
            double s = 0.0;
            for (int r = 0; r < d; r++) s += M[r * d + i] * M[r * d + j];
            MtM[i * d + j] = s;
        }
    }
    double evals[MAX_D], V[MAX_D * MAX_D];
    jacobi_eigen(d, MtM, evals, V);
    for (int i = 0; i < d; i++) sv_out[i] = sqrt(evals[i]);
    for (int i = 0; i < d; i++) v1_out[i] = V[i * d + 0];
    double s1 = sv_out[0];
    if (s1 > 1e-12) {
        for (int r = 0; r < d; r++) {
            double sum = 0.0;
            for (int c = 0; c < d; c++) sum += M[r * d + c] * v1_out[c];
            u1_out[r] = sum / s1;
        }
    } else {
        for (int r = 0; r < d; r++) u1_out[r] = (r == 0) ? 1.0 : 0.0;
    }
}

/* ---------- S_5 Group & Exact 7-Irrep Peter-Weyl Basis ---------- */

typedef struct {
    int perm[V_S5][5];
    int sgn[V_S5];
    int comp[V_S5][V_S5];
    int non_comm_pairs;
    /* Flattened 120 x 120 orthonormal Peter-Weyl basis: Phi[basis_idx * 120 + g] */
    double Phi[V_S5 * V_S5];
    /* Store R_rho[g] for verification */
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
    assert(0 && "permutation not found");
    return -1;
}

static void generate_perms_lex(S5Group *s5) {
    int p[5] = {0, 1, 2, 3, 4};
    for (int g = 0; g < V_S5; g++) {
        int inv = 0;
        for (int i = 0; i < 5; i++) {
            s5->perm[g][i] = p[i];
            for (int j = i + 1; j < 5; j++) if (p[i] > p[j]) inv++;
        }
        s5->sgn[g] = (inv % 2 == 0) ? 1 : -1;
        /* next_permutation */
        int i = 3;
        while (i >= 0 && p[i] >= p[i + 1]) i--;
        if (i >= 0) {
            int j = 4;
            while (p[j] <= p[i]) j--;
            int t = p[i]; p[i] = p[j]; p[j] = t;
            for (int l = i + 1, r = 4; l < r; l++, r--) { t = p[l]; p[l] = p[r]; p[r] = t; }
        }
    }
}

static void init_s5(S5Group *s5) {
    memset(s5, 0, sizeof(*s5));
    generate_perms_lex(s5);

    /* Cayley table: (g o h)(x) = g(h(x)) */
    s5->non_comm_pairs = 0;
    for (int g = 0; g < V_S5; g++) {
        for (int h = 0; h < V_S5; h++) {
            int p[5];
            for (int x = 0; x < 5; x++) p[x] = s5->perm[g][s5->perm[h][x]];
            s5->comp[g][h] = find_perm(s5, p);
        }
    }
    for (int g = 0; g < V_S5; g++)
        for (int h = 0; h < V_S5; h++)
            if (s5->comp[g][h] != s5->comp[h][g]) s5->non_comm_pairs++;

    /* 1. Helmert basis Q_std (5 x 4) */
    double Q_std[5][4] = {0};
    for (int m = 0; m < 4; m++) {
        double nrm = sqrt((double)((m + 1) * (m + 2)));
        for (int i = 0; i <= m; i++) Q_std[i][m] = 1.0 / nrm;
        Q_std[m + 1][m] = -(double)(m + 1) / nrm;
    }
    for (int g = 0; g < V_S5; g++) {
        for (int r = 0; r < 4; r++) {
            for (int c = 0; c < 4; c++) {
                double sum = 0.0;
                for (int x = 0; x < 5; x++) sum += Q_std[s5->perm[g][x]][r] * Q_std[x][c];
                s5->R_std[g][r * 4 + c] = sum;
            }
        }
    }

    /* 2. Irrep (3,2) (5D) from 10 unordered pairs {i < j} */
    int pair_i[10], pair_j[10], pair_id[5][5];
    int np = 0;
    for (int i = 0; i < 5; i++) for (int j = i + 1; j < 5; j++) {
        pair_i[np] = i; pair_j[np] = j;
        pair_id[i][j] = pair_id[j][i] = np;
        np++;
    }
    assert(np == 10);

    double B[10][10]; /* columns: 5 invariant subspace vectors + 5 orthogonal complement */
    int n_basis = 0;
    /* v0 = constant */
    for (int u = 0; u < 10; u++) B[n_basis][u] = 1.0;
    n_basis++;
    /* v1..v4 = Q_std[i][m] + Q_std[j][m] */
    for (int m = 0; m < 4; m++) {
        for (int u = 0; u < 10; u++) B[n_basis][u] = Q_std[pair_i[u]][m] + Q_std[pair_j[u]][m];
        n_basis++;
    }
    /* Orthonormalize the 5 known vectors (double modified Gram-Schmidt) */
    for (int b = 0; b < 5; b++) {
        for (int pass = 0; pass < 2; pass++) {
            for (int prev = 0; prev < b; prev++) {
                double dot = 0.0;
                for (int u = 0; u < 10; u++) dot += B[b][u] * B[prev][u];
                for (int u = 0; u < 10; u++) B[b][u] -= dot * B[prev][u];
            }
        }
        double nrm = 0.0;
        for (int u = 0; u < 10; u++) nrm += B[b][u] * B[b][u];
        nrm = sqrt(nrm);
        assert(nrm > 1e-6);
        for (int u = 0; u < 10; u++) B[b][u] /= nrm;
    }
    /* Find 5D orthogonal complement */
    for (int cand = 0; cand < 10 && n_basis < 10; cand++) {
        double v[10] = {0}; v[cand] = 1.0;
        for (int pass = 0; pass < 2; pass++) {
            for (int prev = 0; prev < n_basis; prev++) {
                double dot = 0.0;
                for (int u = 0; u < 10; u++) dot += v[u] * B[prev][u];
                for (int u = 0; u < 10; u++) v[u] -= dot * B[prev][u];
            }
        }
        double nrm = 0.0;
        for (int u = 0; u < 10; u++) nrm += v[u] * v[u];
        nrm = sqrt(nrm);
        if (nrm > 1e-5) {
            for (int u = 0; u < 10; u++) B[n_basis][u] = v[u] / nrm;
            n_basis++;
        }
    }
    assert(n_basis == 10);
    /* Q_32 is B[5..9] */
    for (int g = 0; g < V_S5; g++) {
        for (int r = 0; r < 5; r++) {
            for (int c = 0; c < 5; c++) {
                double sum = 0.0;
                for (int u = 0; u < 10; u++) {
                    int gu = pair_id[s5->perm[g][pair_i[u]]][s5->perm[g][pair_j[u]]];
                    sum += B[5 + r][gu] * B[5 + c][u];
                }
                s5->R_32[g][r * 5 + c] = sum;
            }
        }
    }

    /* 3. Irrep (3,1,1) (6D) = exterior square Lambda^2(Std) */
    int ea[6], eb[6], ne = 0;
    for (int a = 0; a < 4; a++) for (int b = a + 1; b < 4; b++) { ea[ne] = a; eb[ne] = b; ne++; }
    assert(ne == 6);
    for (int g = 0; g < V_S5; g++) {
        const double *R = s5->R_std[g];
        for (int r = 0; r < 6; r++) {
            for (int c = 0; c < 6; c++) {
                s5->R_311[g][r * 6 + c] =
                    R[ea[r] * 4 + ea[c]] * R[eb[r] * 4 + eb[c]] -
                    R[ea[r] * 4 + eb[c]] * R[eb[r] * 4 + ea[c]];
            }
        }
    }

    /* 4. Assemble exact 120 x 120 orthonormal Peter-Weyl basis Phi */
    for (int g = 0; g < V_S5; g++) {
        double s1 = sqrt(1.0 / (double)V_S5);
        double s4 = sqrt(4.0 / (double)V_S5);
        double s5sc = sqrt(5.0 / (double)V_S5);
        double s6 = sqrt(6.0 / (double)V_S5);
        s5->Phi[0 * V_S5 + g] = s1 * 1.0;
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
}

static void check_rep_hom_orth(const S5Group *s5, int d, const double *R_all) {
    int dd = d * d;
    for (int g = 0; g < V_S5; g++) {
        const double *R = R_all + g * dd;
        for (int i = 0; i < d; i++) {
            for (int j = 0; j < d; j++) {
                double s = 0.0;
                for (int r = 0; r < d; r++) s += R[r * d + i] * R[r * d + j];
                double tgt = (i == j) ? 1.0 : 0.0;
                assert(fabs(s - tgt) < 1e-10);
            }
        }
    }
    for (int g = 0; g < V_S5; g++) {
        for (int h = 0; h < V_S5; h++) {
            const double *Rg = R_all + g * dd;
            const double *Rh = R_all + h * dd;
            const double *Rgh = R_all + s5->comp[g][h] * dd;
            for (int i = 0; i < d; i++) {
                for (int j = 0; j < d; j++) {
                    double s = 0.0;
                    for (int k = 0; k < d; k++) s += Rg[i * d + k] * Rh[k * d + j];
                    assert(fabs(s - Rgh[i * d + j]) < 1e-10);
                }
            }
        }
    }
}

static void self_check_s5(const S5Group *s5) {
    check_rep_hom_orth(s5, 4, &s5->R_std[0][0]);
    check_rep_hom_orth(s5, 5, &s5->R_32[0][0]);
    check_rep_hom_orth(s5, 6, &s5->R_311[0][0]);

    /* Verify Phi * Phi^T = I_120 */
    double max_err = 0.0;
    for (int i = 0; i < V_S5; i++) {
        for (int j = i; j < V_S5; j++) {
            double s = 0.0;
            for (int g = 0; g < V_S5; g++) s += s5->Phi[i * V_S5 + g] * s5->Phi[j * V_S5 + g];
            double err = fabs(s - (i == j ? 1.0 : 0.0));
            if (err > max_err) max_err = err;
        }
    }
    assert(max_err < 1e-10);

    /* Verify Jacobi SVD on rank-1 4x4 matrix u v^T */
    double u[4] = {0.6, -0.8, 0.0, 0.0}, v[4] = {0.5, 0.5, -0.5, 0.5};
    double M[16];
    for (int i = 0; i < 4; i++) for (int j = 0; j < 4; j++) M[i * 4 + j] = 3.5 * u[i] * v[j];
    double sv[4], u1[4], v1[4];
    top_svd(4, M, sv, u1, v1);
    double s2 = sv[0]*sv[0] + sv[1]*sv[1] + sv[2]*sv[2] + sv[3]*sv[3];
    assert(fabs(sv[0]*sv[0] / s2 - 1.0) < 1e-8);
    double dotv = 0.0; for (int i = 0; i < 4; i++) dotv += v1[i] * v[i];
    assert(fabs(fabs(dotv) - 1.0) < 1e-6);

    printf("[ok] S_5 (120 perms, %d non-commuting pairs), all 7 irreps, Phi*Phi^T=I (err=%.1e), and Jacobi SVD passed.\n",
           s5->non_comm_pairs, max_err);
}

/* ---------- Peter-Weyl Transform & Projection ---------- */

static void pw_transform(const S5Group *s5, const float *M, int H, int transpose_M, double *C_out) {
    /* C_out is (120, H) row-major */
    double *X = malloc((size_t)V_S5 * H * sizeof(double));
    if (!transpose_M) {
        for (int i = 0; i < V_S5 * H; i++) X[i] = (double)M[i];
    } else {
        for (int j = 0; j < H; j++)
            for (int g = 0; g < V_S5; g++)
                X[g * H + j] = (double)M[j * V_S5 + g];
    }
    cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                V_S5, H, V_S5, 1.0, s5->Phi, V_S5, X, H, 0.0, C_out, H);
    free(X);
}

static void pw_project(const S5Group *s5, const double *C_in, int H, const int keep_irrep[N_IRREPS],
                       int transpose_M, float *M_out) {
    double *C_mask = calloc((size_t)V_S5 * H, sizeof(double));
    for (int r = 0; r < N_IRREPS; r++) {
        if (!keep_irrep[r]) continue;
        int off = IRREP_OFF[r], sz = IRREP_DIMS[r] * IRREP_DIMS[r];
        memcpy(C_mask + (size_t)off * H, C_in + (size_t)off * H, (size_t)sz * H * sizeof(double));
    }
    double *Xrec = malloc((size_t)V_S5 * H * sizeof(double));
    cblas_dgemm(CblasRowMajor, CblasTrans, CblasNoTrans,
                V_S5, H, V_S5, 1.0, s5->Phi, V_S5, C_mask, H, 0.0, Xrec, H);
    if (!transpose_M) {
        for (int i = 0; i < V_S5 * H; i++) M_out[i] = (float)Xrec[i];
    } else {
        for (int j = 0; j < H; j++)
            for (int g = 0; g < V_S5; g++)
                M_out[j * V_S5 + g] = (float)Xrec[g * H + j];
    }
    free(C_mask);
    free(Xrec);
}

/* ---------- Dataset (S_5 multiplication, 14400 pairs) ---------- */

typedef struct {
    int N_total, N_train, N_test;
    int *a_tr, *b_tr, *y_tr;
    int *a_te, *b_te, *y_te;
    int n_noncomm_te;
} Dataset;

static void init_dataset(Dataset *ds, const S5Group *s5, double alpha, uint64_t seed) {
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
    ds->n_noncomm_te = 0;
    for (int i = 0; i < ds->N_test; i++) {
        int p = perm[ds->N_train + i];
        ds->a_te[i] = aa[p]; ds->b_te[i] = bb[p]; ds->y_te[i] = yy[p];
        if (s5->comp[aa[p]][bb[p]] != s5->comp[bb[p]][aa[p]]) ds->n_noncomm_te++;
    }
    free(aa); free(bb); free(yy); free(perm);
}

static void free_dataset(Dataset *ds) {
    free(ds->a_tr); free(ds->b_tr); free(ds->y_tr);
    free(ds->a_te); free(ds->b_te); free(ds->y_te);
}

/* ---------- 1-Layer MLP ---------- */

typedef struct {
    int V, H, max_N;
    float *Wa, *Wb, *Wout;
    float *dWa, *dWb, *dWout;
    double *mWa, *mWb, *mWout;
    double *vWa, *vWb, *vWout;
    float *Z, *Hact, *Logits, *dLogits, *dH;
} MLP;

static void init_mlp(MLP *m, int H, int max_N, uint64_t seed) {
    int V = V_S5; m->V = V; m->H = H; m->max_N = max_N;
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
    float exps[V_S5];
    for (int n = 0; n < N; n++) {
        const float *row = m->Logits + (size_t)n * V;
        float mx = row[0]; int argmx = 0;
        for (int c = 1; c < V; c++) if (row[c] > mx) { mx = row[c]; argmx = c; }
        if (argmx == y[n]) correct++;
        double sum_exp = 0.0;
        for (int c = 0; c < V; c++) {
            float e = expf(row[c] - mx);
            exps[c] = e;
            sum_exp += (double)e;
        }
        double inv_sum = 1.0 / sum_exp;
        double pt = (double)exps[y[n]] * inv_sum;
        total_loss += -log(pt > 1e-30 ? pt : 1e-30);
        if (compute_grad) {
            float *drow = m->dLogits + (size_t)n * V;
            float inv_s = (float)(inv_sum * inv_N);
            float inv_nf = (float)inv_N;
            for (int c = 0; c < V; c++) drow[c] = exps[c] * inv_s;
            drow[y[n]] -= inv_nf;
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

static double weight_norm(const MLP *m) {
    size_t sz = (size_t)m->V * m->H; double s = 0.0;
    for (size_t i = 0; i < sz; i++) {
        double a = m->Wa[i], b = m->Wb[i], o = m->Wout[i];
        s += a * a + b * b + o * o;
    }
    return sqrt(s);
}

/* ---------- Experiment Metrics ---------- */

typedef struct {
    int epoch;
    double tr_acc, te_acc, wnorm, irrep_purity;
    double irrep_energy[N_IRREPS];
} TrajPt;

typedef struct {
    int neuron_idx, irrep, dim;
    double purity, norm_a;
    double sv_a[MAX_D], sv_b[MAX_D], sv_c[MAX_D];
    double rank1_a, rank1_b, rank1_c;
    double inner_align, outer_u_align, outer_v_align;
    double A[MAX_D * MAX_D], B[MAX_D * MAX_D], C[MAX_D * MAX_D];
} SVDNeuron;

typedef struct {
    int H, epochs;
    ActMode act;
    double wd, lr;
    int t_mem, t_pur50, t_grok50, t_grok95, delay;
    double final_tr_acc, final_te_acc, swap_acc, swap_noncomm_acc, wnorm;
    double irrep_energy[N_IRREPS]; /* normalized over rho = 1..6 */
    double irrep_purity;
    int dom_counts[N_IRREPS];
    /* SVD smoking gun */
    int n_svd_neurons;
    double mean_rank1_a, mean_rank1_b, mean_rank1_c;
    double mean_inner_align, mean_outer_u, mean_outer_v;
    int align_hist[10]; /* bins [0.0..0.1), ..., [0.9..1.0] */
    int n_top_svd;
    SVDNeuron top_svd[4];
    /* Causal irrep ablation */
    int ranked[N_IRREPS - 1]; /* rho in 1..6 sorted desc */
    double keep_single[N_IRREPS];
    double drop_single[N_IRREPS];
    double keep_top_k[N_IRREPS]; /* 0..6 */
    double drop_top_k[N_IRREPS]; /* 0..6 */
    double combo_sign_std, combo_std_sstd, combo_4d_sign, combo_5ds, combo_6d, combo_no6d;
    /* Trajectory */
    int n_traj;
    TrajPt traj[MAX_TRAJ];
} S5Result;

static void compute_irrep_stats(const S5Group *s5, const MLP *m,
                                double *Ca, double *Cb, double *Co,
                                double comb_e[N_IRREPS], double *mean_pur_out,
                                int dom_counts[N_IRREPS]) {
    int H = m->H;
    pw_transform(s5, m->Wa,   H, 0, Ca);
    pw_transform(s5, m->Wb,   H, 0, Cb);
    pw_transform(s5, m->Wout, H, 1, Co);

    double ea[N_IRREPS] = {0}, eb[N_IRREPS] = {0}, eo[N_IRREPS] = {0};
    double tot_a = 0.0, tot_b = 0.0, tot_o = 0.0;
    for (int r = 1; r < N_IRREPS; r++) {
        int off = IRREP_OFF[r], sz = IRREP_DIMS[r] * IRREP_DIMS[r];
        for (int i = 0; i < sz; i++) {
            int row = (off + i) * H;
            for (int j = 0; j < H; j++) {
                ea[r] += Ca[row + j] * Ca[row + j];
                eb[r] += Cb[row + j] * Cb[row + j];
                eo[r] += Co[row + j] * Co[row + j];
            }
        }
        tot_a += ea[r]; tot_b += eb[r]; tot_o += eo[r];
    }
    comb_e[0] = 0.0;
    for (int r = 1; r < N_IRREPS; r++) {
        double na = tot_a > 1e-30 ? ea[r] / tot_a : 0.0;
        double nb = tot_b > 1e-30 ? eb[r] / tot_b : 0.0;
        double no = tot_o > 1e-30 ? eo[r] / tot_o : 0.0;
        comb_e[r] = (na + nb + no) / 3.0;
    }

    if (dom_counts) memset(dom_counts, 0, N_IRREPS * sizeof(int));
    double max_nrm = 0.0;
    double nrms[MAX_H], purs[MAX_H];
    for (int j = 0; j < H; j++) {
        double ac = 0.0, best_e = -1.0; int best_r = 1;
        for (int r = 1; r < N_IRREPS; r++) {
            int off = IRREP_OFF[r], sz = IRREP_DIMS[r] * IRREP_DIMS[r];
            double er = 0.0;
            for (int i = 0; i < sz; i++) { double v = Ca[(off + i) * H + j]; er += v * v; }
            ac += er;
            if (er > best_e) { best_e = er; best_r = r; }
        }
        nrms[j] = sqrt(ac);
        if (nrms[j] > max_nrm) max_nrm = nrms[j];
        purs[j] = ac > 1e-18 ? best_e / ac : 0.0;
        if (dom_counts) dom_counts[best_r]++;
    }
    double psum = 0.0; int cnt = 0;
    for (int j = 0; j < H; j++) if (nrms[j] > 0.01 * max_nrm) { psum += purs[j]; cnt++; }
    *mean_pur_out = cnt ? psum / cnt : 0.0;
}

static void analyze_svd(const MLP *m, const double *Ca, const double *Cb, const double *Co, S5Result *res) {
    int H = m->H;
    memset(res->align_hist, 0, sizeof(res->align_hist));
    double r1a_sum = 0, r1b_sum = 0, r1c_sum = 0;
    double ia_sum = 0, ou_sum = 0, ov_sum = 0;
    int cnt = 0;

    SVDNeuron best_cand[4];
    double best_sc[4] = {-1, -1, -1, -1};
    int n_best = 0;

    double max_nrm = 0.0;
    double nrms[MAX_H];
    for (int j = 0; j < H; j++) {
        double ac = 0.0;
        for (int r = 1; r < N_IRREPS; r++) {
            int off = IRREP_OFF[r], sz = IRREP_DIMS[r] * IRREP_DIMS[r];
            for (int i = 0; i < sz; i++) { double v = Ca[(off + i) * H + j]; ac += v * v; }
        }
        nrms[j] = sqrt(ac);
        if (nrms[j] > max_nrm) max_nrm = nrms[j];
    }

    for (int j = 0; j < H; j++) {
        if (nrms[j] <= 0.10 * max_nrm) continue;
        double ac = 0.0, best_e = -1.0; int best_r = 1;
        for (int r = 1; r < N_IRREPS; r++) {
            int off = IRREP_OFF[r], sz = IRREP_DIMS[r] * IRREP_DIMS[r];
            double er = 0.0;
            for (int i = 0; i < sz; i++) { double v = Ca[(off + i) * H + j]; er += v * v; }
            ac += er;
            if (er > best_e) { best_e = er; best_r = r; }
        }
        double pur = ac > 1e-18 ? best_e / ac : 0.0;
        if (pur < 0.50 || IRREP_DIMS[best_r] < 4) continue;

        int d = IRREP_DIMS[best_r], off = IRREP_OFF[best_r];
        SVDNeuron sn;
        memset(&sn, 0, sizeof(sn));
        sn.neuron_idx = j; sn.irrep = best_r; sn.dim = d; sn.purity = pur; sn.norm_a = nrms[j];
        for (int i = 0; i < d * d; i++) {
            sn.A[i] = Ca[(off + i) * H + j];
            sn.B[i] = Cb[(off + i) * H + j];
            sn.C[i] = Co[(off + i) * H + j];
        }
        double ua[MAX_D], va[MAX_D], ub[MAX_D], vb[MAX_D], uc[MAX_D], vc[MAX_D];
        top_svd(d, sn.A, sn.sv_a, ua, va);
        top_svd(d, sn.B, sn.sv_b, ub, vb);
        top_svd(d, sn.C, sn.sv_c, uc, vc);

        double sa2 = 0, sb2 = 0, sc2 = 0;
        for (int i = 0; i < d; i++) { sa2 += sn.sv_a[i]*sn.sv_a[i]; sb2 += sn.sv_b[i]*sn.sv_b[i]; sc2 += sn.sv_c[i]*sn.sv_c[i]; }
        sn.rank1_a = sa2 > 1e-20 ? (sn.sv_a[0]*sn.sv_a[0]) / sa2 : 0.0;
        sn.rank1_b = sb2 > 1e-20 ? (sn.sv_b[0]*sn.sv_b[0]) / sb2 : 0.0;
        sn.rank1_c = sc2 > 1e-20 ? (sn.sv_c[0]*sn.sv_c[0]) / sc2 : 0.0;

        double dot_in = 0, dot_u = 0, dot_v = 0;
        for (int i = 0; i < d; i++) {
            dot_in += va[i] * ub[i];
            dot_u  += ua[i] * uc[i];
            dot_v  += vb[i] * vc[i];
        }
        sn.inner_align = fabs(dot_in);
        sn.outer_u_align = fabs(dot_u);
        sn.outer_v_align = fabs(dot_v);

        r1a_sum += sn.rank1_a; r1b_sum += sn.rank1_b; r1c_sum += sn.rank1_c;
        ia_sum += sn.inner_align; ou_sum += sn.outer_u_align; ov_sum += sn.outer_v_align;
        int bi = (int)floor(sn.inner_align * 10.0);
        if (bi < 0) bi = 0; if (bi > 9) bi = 9;
        res->align_hist[bi]++;
        cnt++;

        /* Keep top 4 neurons (preferring Std 4D / highest purity * inner_align) */
        double sc = sn.purity * sn.inner_align * sn.rank1_a + (best_r == 2 ? 0.05 : 0.0);
        int slot = -1;
        if (n_best < 4) { slot = n_best++; }
        else {
            int worst = 0;
            for (int k = 1; k < 4; k++) if (best_sc[k] < best_sc[worst]) worst = k;
            if (sc > best_sc[worst]) slot = worst;
        }
        if (slot >= 0) { best_cand[slot] = sn; best_sc[slot] = sc; }
    }

    res->n_svd_neurons = cnt;
    if (cnt > 0) {
        res->mean_rank1_a = r1a_sum / cnt; res->mean_rank1_b = r1b_sum / cnt; res->mean_rank1_c = r1c_sum / cnt;
        res->mean_inner_align = ia_sum / cnt; res->mean_outer_u = ou_sum / cnt; res->mean_outer_v = ov_sum / cnt;
    }
    /* Sort top_svd desc by score */
    for (int i = 0; i < n_best; i++) {
        for (int j = i + 1; j < n_best; j++) {
            if (best_sc[j] > best_sc[i]) {
                double ts = best_sc[i]; best_sc[i] = best_sc[j]; best_sc[j] = ts;
                SVDNeuron tn = best_cand[i]; best_cand[i] = best_cand[j]; best_cand[j] = tn;
            }
        }
    }
    res->n_top_svd = n_best;
    for (int i = 0; i < n_best; i++) res->top_svd[i] = best_cand[i];
}

static double eval_subset(const S5Group *s5, MLP *m, ActMode act, const Dataset *ds,
                          const double *Ca, const double *Cb, const double *Co,
                          const int keep[N_IRREPS], float *Wa_p, float *Wb_p, float *Wo_p) {
    pw_project(s5, Ca, m->H, keep, 0, Wa_p);
    pw_project(s5, Cb, m->H, keep, 0, Wb_p);
    pw_project(s5, Co, m->H, keep, 1, Wo_p);
    double loss, acc;
    forward_eval(m, act, Wa_p, Wb_p, Wo_p, ds->a_te, ds->b_te, ds->y_te, ds->N_test, 0, &loss, &acc);
    return acc;
}

static void run_ablations(const S5Group *s5, MLP *m, ActMode act, const Dataset *ds,
                          const double *Ca, const double *Cb, const double *Co, S5Result *res) {
    size_t sz = (size_t)V_S5 * m->H;
    float *Wa_p = malloc(sz * sizeof(float));
    float *Wb_p = malloc(sz * sizeof(float));
    float *Wo_p = malloc(sz * sizeof(float));

    for (int i = 0; i < 6; i++) res->ranked[i] = i + 1;
    for (int i = 1; i < 6; i++) {
        int key = res->ranked[i]; double ke = res->irrep_energy[key]; int j = i - 1;
        while (j >= 0 && res->irrep_energy[res->ranked[j]] < ke) { res->ranked[j + 1] = res->ranked[j]; j--; }
        res->ranked[j + 1] = key;
    }

    int keep[N_IRREPS];
    for (int r = 1; r < N_IRREPS; r++) {
        memset(keep, 0, sizeof(keep)); keep[0] = 1; keep[r] = 1;
        res->keep_single[r] = eval_subset(s5, m, act, ds, Ca, Cb, Co, keep, Wa_p, Wb_p, Wo_p);
        for (int k = 0; k < N_IRREPS; k++) keep[k] = 1;
        keep[r] = 0;
        res->drop_single[r] = eval_subset(s5, m, act, ds, Ca, Cb, Co, keep, Wa_p, Wb_p, Wo_p);
    }
    for (int K = 0; K <= 6; K++) {
        memset(keep, 0, sizeof(keep)); keep[0] = 1;
        for (int i = 0; i < K; i++) keep[res->ranked[i]] = 1;
        res->keep_top_k[K] = eval_subset(s5, m, act, ds, Ca, Cb, Co, keep, Wa_p, Wb_p, Wo_p);
        for (int k = 0; k < N_IRREPS; k++) keep[k] = 1;
        for (int i = 0; i < K; i++) keep[res->ranked[i]] = 0;
        res->drop_top_k[K] = eval_subset(s5, m, act, ds, Ca, Cb, Co, keep, Wa_p, Wb_p, Wo_p);
    }
    int c1[7]={1,1,1,0,0,0,0}, c2[7]={1,0,1,1,0,0,0}, c3[7]={1,1,1,1,0,0,0};
    int c4[7]={1,0,0,0,1,1,0}, c5[7]={1,0,0,0,0,0,1}, c6[7]={1,1,1,1,1,1,0};
    res->combo_sign_std = eval_subset(s5, m, act, ds, Ca, Cb, Co, c1, Wa_p, Wb_p, Wo_p);
    res->combo_std_sstd = eval_subset(s5, m, act, ds, Ca, Cb, Co, c2, Wa_p, Wb_p, Wo_p);
    res->combo_4d_sign  = eval_subset(s5, m, act, ds, Ca, Cb, Co, c3, Wa_p, Wb_p, Wo_p);
    res->combo_5ds      = eval_subset(s5, m, act, ds, Ca, Cb, Co, c4, Wa_p, Wb_p, Wo_p);
    res->combo_6d       = eval_subset(s5, m, act, ds, Ca, Cb, Co, c5, Wa_p, Wb_p, Wo_p);
    res->combo_no6d     = eval_subset(s5, m, act, ds, Ca, Cb, Co, c6, Wa_p, Wb_p, Wo_p);

    free(Wa_p); free(Wb_p); free(Wo_p);
}

static void run_s5_exp(const S5Group *s5, ActMode act, int H, double wd, double lr,
                       int epochs, uint64_t seed, int log_every, int full_details, S5Result *res) {
    memset(res, 0, sizeof(*res));
    res->H = H; res->act = act; res->wd = wd; res->lr = lr; res->epochs = epochs;
    res->t_mem = res->t_pur50 = res->t_grok50 = res->t_grok95 = res->delay = -1;

    Dataset ds; init_dataset(&ds, s5, 0.40, seed);
    MLP m; init_mlp(&m, H, ds.N_test, seed); /* max_N = N_test (8640 > 5760) */

    double *Ca = malloc((size_t)V_S5 * H * sizeof(double));
    double *Cb = malloc((size_t)V_S5 * H * sizeof(double));
    double *Co = malloc((size_t)V_S5 * H * sizeof(double));

    for (int ep = 0; ep <= epochs; ep++) {
        double tr_loss, tr_acc;
        forward_eval(&m, act, m.Wa, m.Wb, m.Wout, ds.a_tr, ds.b_tr, ds.y_tr,
                     ds.N_train, ep < epochs ? 1 : 0, &tr_loss, &tr_acc);
        if (ep % log_every == 0 || ep == epochs) {
            double te_loss, te_acc;
            forward_eval(&m, act, m.Wa, m.Wb, m.Wout, ds.a_te, ds.b_te, ds.y_te,
                         ds.N_test, 0, &te_loss, &te_acc);
            double wnorm = weight_norm(&m);
            double ce[N_IRREPS], pur = 0.0;
            compute_irrep_stats(s5, &m, Ca, Cb, Co, ce, &pur, NULL);

            if (res->t_mem < 0 && tr_acc >= 0.99) res->t_mem = ep;
            if (res->t_pur50 < 0 && pur >= 0.50) res->t_pur50 = ep;
            if (res->t_grok50 < 0 && te_acc >= 0.50) res->t_grok50 = ep;
            if (res->t_grok95 < 0 && te_acc >= 0.95) res->t_grok95 = ep;

            if (full_details && res->n_traj < MAX_TRAJ) {
                TrajPt *tp = &res->traj[res->n_traj++];
                tp->epoch = ep; tp->tr_acc = tr_acc; tp->te_acc = te_acc;
                tp->wnorm = wnorm; tp->irrep_purity = pur;
                for (int r = 0; r < N_IRREPS; r++) tp->irrep_energy[r] = ce[r];
            }
            res->final_tr_acc = tr_acc; res->final_te_acc = te_acc;
            res->wnorm = wnorm; res->irrep_purity = pur;
        }
        if (ep < epochs) backward_adamw(&m, act, ds.a_tr, ds.b_tr, ds.N_train, ep + 1, lr, wd);
    }
    res->delay = (res->t_grok95 >= 0 && res->t_mem >= 0) ? (res->t_grok95 - res->t_mem) : -1;

    /* Final stats + SVD */
    compute_irrep_stats(s5, &m, Ca, Cb, Co, res->irrep_energy, &res->irrep_purity, res->dom_counts);
    analyze_svd(&m, Ca, Cb, Co, res);

    /* Order-swap non-commutativity test */
    double sw_loss, sw_acc;
    forward_eval(&m, act, m.Wa, m.Wb, m.Wout, ds.b_te, ds.a_te, ds.y_te, ds.N_test, 0, &sw_loss, &sw_acc);
    res->swap_acc = sw_acc;
    int nc_ok = 0;
    for (int n = 0; n < ds.N_test; n++) {
        if (s5->comp[ds.a_te[n]][ds.b_te[n]] == s5->comp[ds.b_te[n]][ds.a_te[n]]) continue;
        const float *row = m.Logits + (size_t)n * V_S5;
        float mx = row[0]; int arg = 0;
        for (int c = 1; c < V_S5; c++) if (row[c] > mx) { mx = row[c]; arg = c; }
        if (arg == ds.y_te[n]) nc_ok++;
    }
    res->swap_noncomm_acc = ds.n_noncomm_te ? (double)nc_ok / ds.n_noncomm_te : 0.0;

    if (full_details) {
        run_ablations(s5, &m, act, &ds, Ca, Cb, Co, res);
    } else {
        /* Still compute leave-one-irrep-out for the width sweep */
        size_t sz = (size_t)V_S5 * H;
        float *Wa_p = malloc(sz * sizeof(float)), *Wb_p = malloc(sz * sizeof(float)), *Wo_p = malloc(sz * sizeof(float));
        int keep[N_IRREPS];
        for (int r = 1; r < N_IRREPS; r++) {
            for (int k = 0; k < N_IRREPS; k++) keep[k] = 1;
            keep[r] = 0;
            res->drop_single[r] = eval_subset(s5, &m, act, &ds, Ca, Cb, Co, keep, Wa_p, Wb_p, Wo_p);
        }
        free(Wa_p); free(Wb_p); free(Wo_p);
    }

    free(Ca); free(Cb); free(Co);
    free_mlp(&m); free_dataset(&ds);
}

/* ---------- Pthread Wrapper ---------- */

typedef struct {
    const S5Group *s5;
    ActMode act;
    int H, epochs, log_every, full_details;
    double wd, lr;
    uint64_t seed;
    S5Result *out;
} Job;

static void *worker(void *arg) {
    Job *j = (Job *)arg;
    run_s5_exp(j->s5, j->act, j->H, j->wd, j->lr, j->epochs, j->seed, j->log_every, j->full_details, j->out);
    return NULL;
}

/* ---------- JSON Serialization ---------- */

static void wdarr(FILE *f, const double *a, int s, int e, int prec) {
    fprintf(f, "[");
    for (int i = s; i <= e; i++) fprintf(f, "%s%.*f", i > s ? "," : "", prec, isfinite(a[i]) ? a[i] : 0.0);
    fprintf(f, "]");
}
static void wiarr(FILE *f, const int *a, int s, int e) {
    fprintf(f, "[");
    for (int i = s; i <= e; i++) fprintf(f, "%s%d", i > s ? "," : "", a[i]);
    fprintf(f, "]");
}

static void write_s5_json(FILE *f, const S5Result *r, int full) {
    fprintf(f, "{\"H\":%d,\"act\":\"%s\",\"wd\":%.4g,\"lr\":%.4g,\"epochs\":%d,",
            r->H, r->act == ACT_QUAD ? "quad" : "relu", r->wd, r->lr, r->epochs);
    fprintf(f, "\"t_mem\":%d,\"t_pur50\":%d,\"t_grok50\":%d,\"t_grok95\":%d,\"delay\":%d,",
            r->t_mem, r->t_pur50, r->t_grok50, r->t_grok95, r->delay);
    fprintf(f, "\"tr\":%.4f,\"te\":%.4f,\"swap\":%.4f,\"swap_nc\":%.4f,\"wn\":%.3f,\"pur\":%.4f,",
            r->final_tr_acc, r->final_te_acc, r->swap_acc, r->swap_noncomm_acc, r->wnorm, r->irrep_purity);
    fprintf(f, "\"energy\":"); wdarr(f, r->irrep_energy, 1, 6, 4);
    fprintf(f, ",\"dom_counts\":"); wiarr(f, r->dom_counts, 1, 6);
    fprintf(f, ",\"drop_single\":"); wdarr(f, r->drop_single, 1, 6, 4);
    fprintf(f, ",\"svd\":{\"n\":%d,\"r1a\":%.4f,\"r1b\":%.4f,\"r1c\":%.4f,\"inner\":%.4f,\"outer_u\":%.4f,\"outer_v\":%.4f,\"hist\":",
            r->n_svd_neurons, r->mean_rank1_a, r->mean_rank1_b, r->mean_rank1_c,
            r->mean_inner_align, r->mean_outer_u, r->mean_outer_v);
    wiarr(f, r->align_hist, 0, 9);
    fprintf(f, "}");
    if (full) {
        fprintf(f, ",\"keep_single\":"); wdarr(f, r->keep_single, 1, 6, 4);
        fprintf(f, ",\"ranked\":"); wiarr(f, r->ranked, 0, 5);
        fprintf(f, ",\"keep_k\":"); wdarr(f, r->keep_top_k, 0, 6, 4);
        fprintf(f, ",\"drop_k\":"); wdarr(f, r->drop_top_k, 0, 6, 4);
        fprintf(f, ",\"combos\":{\"sign_std\":%.4f,\"std_sstd\":%.4f,\"f4d_sign\":%.4f,\"only5d\":%.4f,\"only6d\":%.4f,\"no6d\":%.4f}",
                r->combo_sign_std, r->combo_std_sstd, r->combo_4d_sign, r->combo_5ds, r->combo_6d, r->combo_no6d);
        fprintf(f, ",\"top_svd\":[");
        for (int i = 0; i < r->n_top_svd; i++) {
            const SVDNeuron *sn = &r->top_svd[i];
            int d = sn->dim;
            fprintf(f, "%s{\"idx\":%d,\"irrep\":%d,\"d\":%d,\"pur\":%.4f,\"r1a\":%.4f,\"r1b\":%.4f,\"r1c\":%.4f,\"in\":%.4f,\"ou\":%.4f,\"ov\":%.4f,\"sva\":",
                    i ? "," : "", sn->neuron_idx, sn->irrep, d, sn->purity,
                    sn->rank1_a, sn->rank1_b, sn->rank1_c,
                    sn->inner_align, sn->outer_u_align, sn->outer_v_align);
            wdarr(f, sn->sv_a, 0, d - 1, 3);
            fprintf(f, ",\"svb\":"); wdarr(f, sn->sv_b, 0, d - 1, 3);
            fprintf(f, ",\"svc\":"); wdarr(f, sn->sv_c, 0, d - 1, 3);
            fprintf(f, ",\"A\":"); wdarr(f, sn->A, 0, d*d - 1, 3);
            fprintf(f, ",\"B\":"); wdarr(f, sn->B, 0, d*d - 1, 3);
            fprintf(f, ",\"C\":"); wdarr(f, sn->C, 0, d*d - 1, 3);
            fprintf(f, "}");
        }
        fprintf(f, "],\"traj\":{\"ep\":[");
        for (int i = 0; i < r->n_traj; i++) fprintf(f, "%s%d", i ? "," : "", r->traj[i].epoch);
        fprintf(f, "],\"tr\":[");
        for (int i = 0; i < r->n_traj; i++) fprintf(f, "%s%.4f", i ? "," : "", r->traj[i].tr_acc);
        fprintf(f, "],\"te\":[");
        for (int i = 0; i < r->n_traj; i++) fprintf(f, "%s%.4f", i ? "," : "", r->traj[i].te_acc);
        fprintf(f, "],\"wn\":[");
        for (int i = 0; i < r->n_traj; i++) fprintf(f, "%s%.2f", i ? "," : "", r->traj[i].wnorm);
        fprintf(f, "],\"pur\":[");
        for (int i = 0; i < r->n_traj; i++) fprintf(f, "%s%.4f", i ? "," : "", r->traj[i].irrep_purity);
        fprintf(f, "],\"e\":[");
        for (int r_i = 1; r_i < N_IRREPS; r_i++) {
            fprintf(f, "%s[", r_i > 1 ? "," : "");
            for (int i = 0; i < r->n_traj; i++) fprintf(f, "%s%.4f", i ? "," : "", r->traj[i].irrep_energy[r_i]);
            fprintf(f, "]");
        }
        fprintf(f, "]}}");
    } else {
        fprintf(f, "}");
    }
}

/* ---------- Main ---------- */

int main(int argc, char **argv) {
    S5Group *s5 = malloc(sizeof(S5Group));
    init_s5(s5);
    self_check_s5(s5);

    if (argc >= 2 && strcmp(argv[1], "--calibrate") == 0) {
        Job jobs[6];
        S5Result *res = calloc(6, sizeof(S5Result));
        jobs[0] = (Job){s5, ACT_QUAD, 128, 1500, 50, 0, 0.5, 0.01, 42ULL, &res[0]};
        jobs[1] = (Job){s5, ACT_QUAD, 128, 1500, 50, 0, 1.0, 0.01, 42ULL, &res[1]};
        jobs[2] = (Job){s5, ACT_QUAD, 256, 1500, 50, 0, 0.5, 0.01, 42ULL, &res[2]};
        jobs[3] = (Job){s5, ACT_QUAD, 256, 1500, 50, 0, 1.0, 0.01, 42ULL, &res[3]};
        jobs[4] = (Job){s5, ACT_RELU, 256, 2000, 50, 0, 0.5, 0.01, 42ULL, &res[4]};
        jobs[5] = (Job){s5, ACT_RELU, 256, 2000, 50, 0, 0.8, 0.01, 42ULL, &res[5]};
        double t0 = now_sec();
        pthread_t th[6];
        for (int i = 0; i < 6; i++) pthread_create(&th[i], NULL, worker, &jobs[i]);
        for (int i = 0; i < 6; i++) pthread_join(th[i], NULL);
        printf("[calibrate] 6 runs done in %.2fs\n", now_sec() - t0);
        printf("cfg               |  Tmem  Tg95 |   test  swapNC |   pur |   r1a  inner  out_u  out_v |  S1    4D   s4D   5Da   5Db    6D\n");
        for (int i = 0; i < 6; i++) {
            S5Result *r = &res[i];
            printf("%-4s H=%3d wd=%.1f | %5d %5d | %6.4f  %6.4f | %5.3f | %5.3f  %5.3f  %5.3f  %5.3f | %.2f  %.2f  %.2f  %.2f  %.2f  %.2f\n",
                   r->act == ACT_QUAD ? "QUAD" : "RELU", r->H, r->wd,
                   r->t_mem, r->t_grok95, r->final_te_acc, r->swap_noncomm_acc, r->irrep_purity,
                   r->mean_rank1_a, r->mean_inner_align, r->mean_outer_u, r->mean_outer_v,
                   r->irrep_energy[1], r->irrep_energy[2], r->irrep_energy[3],
                   r->irrep_energy[4], r->irrep_energy[5], r->irrep_energy[6]);
        }
        free(res); free(s5);
        return 0;
    }

    if (argc >= 2 && strcmp(argv[1], "--run-all") == 0) {
        double wd_q = (argc >= 3) ? atof(argv[2]) : 1.0;
        int ep_q    = (argc >= 4) ? atoi(argv[3]) : 1500;
        double wd_r = (argc >= 5) ? atof(argv[4]) : 0.8;
        int ep_r    = (argc >= 6) ? atoi(argv[5]) : 2500;
        double t0 = now_sec();

        S5Result *exp_q = calloc(1, sizeof(S5Result));
        S5Result *exp_r = calloc(1, sizeof(S5Result));
        const int Hs[7] = {32, 64, 96, 128, 192, 256, 384};
        S5Result *ws[7];
        for (int i = 0; i < 7; i++) ws[i] = calloc(1, sizeof(S5Result));

        Job jobs[9];
        jobs[0] = (Job){s5, ACT_QUAD, 256, ep_q, 25, 1, wd_q, 0.01, 42ULL, exp_q};
        jobs[1] = (Job){s5, ACT_RELU, 256, ep_r, 50, 1, wd_r, 0.01, 42ULL, exp_r};
        for (int i = 0; i < 7; i++)
            jobs[2 + i] = (Job){s5, ACT_QUAD, Hs[i], ep_q, 50, 0, wd_q, 0.01, 42ULL, ws[i]};

        printf("[1/2] Running Exp A (QUAD 256), Exp B (RELU 256), + 7 width-sweep runs (H=32..384)...\n");
        pthread_t th[9];
        /* Run in 2 waves: 5 then 4 to avoid excessive RAM pressure */
        for (int i = 0; i < 5; i++) pthread_create(&th[i], NULL, worker, &jobs[i]);
        for (int i = 0; i < 5; i++) pthread_join(th[i], NULL);
        for (int i = 5; i < 9; i++) pthread_create(&th[i], NULL, worker, &jobs[i]);
        for (int i = 5; i < 9; i++) pthread_join(th[i], NULL);
        double elapsed = now_sec() - t0;

        const char *out_path = "s5_results.json";
        FILE *f = fopen(out_path, "w");
        assert(f != NULL);
        fprintf(f, "{\n");
        fprintf(f, "  \"meta\": {\"group\":\"S5\",\"order\":%d,\"non_comm_pairs\":%d,\"alpha\":0.40,\"lr\":0.01,\"wd_quad\":%.4g,\"ep_quad\":%d,\"wd_relu\":%.4g,\"ep_relu\":%d,\"elapsed_sec\":%.2f,\"irrep_names\":[\"Sign(1D)\",\"Std(4D)\",\"Sign*Std(4D)\",\"(3,2)(5D)\",\"(2,2,1)(5D)\",\"(3,1,1)(6D)\"],\"irrep_dims\":[1,4,4,5,5,6],\"uniform_energy\":[%.4f,%.4f,%.4f,%.4f,%.4f,%.4f],\"rand_dot\":[%.3f,%.3f,%.3f]},\n",
                V_S5, s5->non_comm_pairs, wd_q, ep_q, wd_r, ep_r, elapsed,
                1.0/119.0, 16.0/119.0, 16.0/119.0, 25.0/119.0, 25.0/119.0, 36.0/119.0,
                RAND_DOT_EXP[4], RAND_DOT_EXP[5], RAND_DOT_EXP[6]);
        fprintf(f, "  \"exp_quad\": "); write_s5_json(f, exp_q, 1); fprintf(f, ",\n");
        fprintf(f, "  \"exp_relu\": "); write_s5_json(f, exp_r, 1); fprintf(f, ",\n");
        fprintf(f, "  \"width_sweep\": [\n");
        for (int i = 0; i < 7; i++) {
            fprintf(f, "    "); write_s5_json(f, ws[i], 0); fprintf(f, "%s\n", i < 6 ? "," : "");
            free(ws[i]);
        }
        fprintf(f, "  ]\n}\n");
        fclose(f);
        printf("[2/2] Wrote %s in %.2fs | QUAD test=%.4f pur=%.3f inner=%.3f | RELU test=%.4f pur=%.3f inner=%.3f\n",
               out_path, elapsed,
               exp_q->final_te_acc, exp_q->irrep_purity, exp_q->mean_inner_align,
               exp_r->final_te_acc, exp_r->irrep_purity, exp_r->mean_inner_align);
        free(exp_q); free(exp_r); free(s5);
        return 0;
    }

    printf("Usage: %s --calibrate | --run-all [wd_q] [ep_q] [wd_r] [ep_r]\n", argv[0]);
    free(s5);
    return 1;
}
