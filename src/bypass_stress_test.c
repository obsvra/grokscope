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
    ACT_QUAD_LIN1 = 6
} ActMode;
static const char *ACT_NAMES[7] = {"linear","relu","abs","gelu","gelu_even","quad","quad_lin1"};

typedef enum { TF_STD_SKIP = 0, TF_NO_SKIP = 1, TF_RMSNORM_SKIP = 2 } TFArch;
static const char *ARCH_NAMES[3] = {"std_skip","no_skip","rmsnorm_skip"};

/* ---------- PRNG & Timer ---------- */

typedef struct { uint64_t s[4]; } Rng;
static uint64_t splitmix64(uint64_t *x) {
    uint64_t z = (*x += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}
static void rng_seed(Rng *r, uint64_t seed) {
    uint64_t x = seed; for (int i=0; i<4; i++) r->s[i]=splitmix64(&x);
}
static uint64_t rotl64(uint64_t x, int k) { return (x<<k)|(x>>(64-k)); }
static uint64_t rng_next(Rng *r) {
    uint64_t res = rotl64(r->s[1]*5ULL,7)*9ULL, t = r->s[1]<<17;
    r->s[2]^=r->s[0]; r->s[3]^=r->s[1]; r->s[1]^=r->s[2]; r->s[0]^=r->s[3];
    r->s[2]^=t; r->s[3]=rotl64(r->s[3],45); return res;
}
static double rng_uniform(Rng *r) { return (double)(rng_next(r)>>11)*(1.0/9007199254740992.0); }
static float rng_range(Rng *r, float lo, float hi) { return (float)(lo+(hi-lo)*rng_uniform(r)); }
static float rng_normal(Rng *r, float std) {
    double u1=rng_uniform(r); if (u1<1e-12) u1=1e-12;
    return (float)(std*sqrt(-2.0*log(u1))*cos(2.0*M_PI*rng_uniform(r)));
}
static double now_sec(void) {
    struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec*1e-9;
}

/* ---------- Activations ---------- */

static inline double gelu_d(double x) {
    double u = 0.7978845608028654 * (x + 0.044715*x*x*x);
    return 0.5*x*(1.0 + tanh(u));
}
static inline double gelu_grad_d(double x) {
    double x2 = x*x, u = 0.7978845608028654 * (x + 0.044715*x2*x), t = tanh(u);
    return 0.5*(1.0+t) + 0.5*x*(1.0-t*t)*0.7978845608028654*(1.0 + 3.0*0.044715*x2);
}
static inline double act_fwd_d(ActMode act, double x) {
    switch (act) {
        case ACT_LINEAR:    return x;
        case ACT_RELU:      return x>0.0 ? x : 0.0;
        case ACT_ABS:       return fabs(x);
        case ACT_GELU:      return gelu_d(x);
        case ACT_GELU_EVEN: return gelu_d(x) - 0.5*x;
        case ACT_QUAD:      return x*x;
        case ACT_QUAD_LIN1: return x*x + x;
    }
    return x;
}
static inline double act_grad_d(ActMode act, double x) {
    switch (act) {
        case ACT_LINEAR:    return 1.0;
        case ACT_RELU:      return x>0.0 ? 1.0 : 0.0;
        case ACT_ABS:       return x>0.0 ? 1.0 : (x<0.0 ? -1.0 : 0.0);
        case ACT_GELU:      return gelu_grad_d(x);
        case ACT_GELU_EVEN: return gelu_grad_d(x) - 0.5;
        case ACT_QUAD:      return 2.0*x;
        case ACT_QUAD_LIN1: return 2.0*x + 1.0;
    }
    return 1.0;
}
static inline float act_fwd(ActMode act, float v) { return (float)act_fwd_d(act,(double)v); }
static inline float act_bwd(ActMode act, float v, float dh) { return (float)((double)dh*act_grad_d(act,(double)v)); }

/* ---------- Signed Jacobi, Top SVD, AUROC, DFT59 ---------- */

static void jacobi_eigen_sym(int d, const double *A_in, double *evals, double *evecs_cols) {
    double A[MAX_D][MAX_D], V[MAX_D][MAX_D];
    for (int i=0; i<d; i++) for (int j=0; j<d; j++) { A[i][j]=A_in[i*d+j]; V[i][j]=(i==j)?1.0:0.0; }
    for (int it=0; it<160; it++) {
        int p=0, q=1; double mx=0;
        for (int i=0; i<d; i++) for (int j=i+1; j<d; j++) if (fabs(A[i][j])>mx) { mx=fabs(A[i][j]); p=i; q=j; }
        if (mx<1e-14) break;
        double diff=A[q][q]-A[p][p], t;
        if (fabs(A[p][q])<fabs(diff)*1e-15) t=A[p][q]/diff;
        else { double phi=diff/(2.0*A[p][q]); t=1.0/(fabs(phi)+sqrt(phi*phi+1.0)); if (phi<0) t=-t; }
        double c=1.0/sqrt(1.0+t*t), s=t*c, tau=s/(1.0+c), apq=A[p][q];
        A[p][q]=A[q][p]=0; A[p][p]-=t*apq; A[q][q]+=t*apq;
        for (int r=0; r<d; r++) if (r!=p && r!=q) {
            double arp=A[r][p], arq=A[r][q];
            A[r][p]=A[p][r]=arp-s*(arq+tau*arp); A[r][q]=A[q][r]=arq+s*(arp-tau*arq);
        }
        for (int r=0; r<d; r++) {
            double vrp=V[r][p], vrq=V[r][q];
            V[r][p]=vrp-s*(vrq+tau*vrp); V[r][q]=vrq+s*(vrp-tau*vrq);
        }
    }
    int ord[MAX_D]; for (int i=0; i<d; i++) { evals[i]=A[i][i]; ord[i]=i; }
    for (int i=1; i<d; i++) {
        int key=ord[i]; double kv=evals[key]; int j=i-1;
        while (j>=0 && evals[ord[j]]<kv) { ord[j+1]=ord[j]; j--; }
        ord[j+1]=key;
    }
    double tmp[MAX_D];
    for (int i=0; i<d; i++) { int c=ord[i]; tmp[i]=evals[c]; for (int r=0; r<d; r++) evecs_cols[r*d+i]=V[r][c]; }
    for (int i=0; i<d; i++) evals[i]=tmp[i];
}
static void top_svd(int d, const double *M, double *sv_out, double *u1_out, double *v1_out) {
    double MtM[MAX_D*MAX_D];
    for (int i=0; i<d; i++) for (int j=0; j<d; j++) {
        double s=0; for (int r=0; r<d; r++) s+=M[r*d+i]*M[r*d+j]; MtM[i*d+j]=s;
    }
    double ev[MAX_D], V[MAX_D*MAX_D]; jacobi_eigen_sym(d, MtM, ev, V);
    for (int i=0; i<d; i++) sv_out[i]=ev[i]>0?sqrt(ev[i]):0;
    for (int i=0; i<d; i++) v1_out[i]=V[i*d];
    double s1=sv_out[0];
    if (s1>1e-12) for (int r=0; r<d; r++) { double s=0; for (int c=0; c<d; c++) s+=M[r*d+c]*v1_out[c]; u1_out[r]=s/s1; }
    else for (int r=0; r<d; r++) u1_out[r]=(r==0)?1.0:0.0;
}

typedef struct { double score; int label; } ScorePair;
static int cmp_sp(const void *a, const void *b) {
    double sa=((const ScorePair *)a)->score, sb=((const ScorePair *)b)->score;
    return (sa>sb)-(sa<sb);
}
static double compute_auroc(const double *scores, const int *labels, int N, ScorePair *buf) {
    int np=0, nn=0;
    for (int i=0; i<N; i++) { buf[i].score=scores[i]; buf[i].label=labels[i]; if (labels[i]) np++; else nn++; }
    if (!np || !nn) return 0.5;
    qsort(buf, (size_t)N, sizeof(ScorePair), cmp_sp);
    double rsum=0; int i=0;
    while (i<N) {
        int j=i+1; while (j<N && buf[j].score==buf[i].score) j++;
        double avg=0.5*(double)(i+1+j);
        for (int t=i; t<j; t++) if (buf[t].label) rsum+=avg;
        i=j;
    }
    return (rsum - (double)np*(double)(np+1)*0.5) / ((double)np*(double)nn);
}

typedef struct { double cos_b[(KMAX59+1)*P59], sin_b[(KMAX59+1)*P59]; } DFT59;
static void init_dft59(DFT59 *d) {
    double c0=1.0/sqrt((double)P59), cs=sqrt(2.0/(double)P59);
    for (int t=0; t<P59; t++) { d->cos_b[t]=c0; d->sin_b[t]=0; }
    for (int k=1; k<=KMAX59; k++) for (int t=0; t<P59; t++) {
        double a=2.0*M_PI*k*t/P59; d->cos_b[k*P59+t]=cs*cos(a); d->sin_b[k*P59+t]=cs*sin(a);
    }
}

/* ---------- Groups S_5 & A_5 ---------- */

typedef struct {
    const char *name; int V, n_irreps, non_comm_pairs;
    int dims[MAX_IRREPS], off[MAX_IRREPS], comp[MAX_V][MAX_V];
    double Phi[MAX_V*MAX_V];
} GroupSpec;

static int find_perm_s5(const int perms[V_S5][5], const int p[5]) {
    for (int g=0; g<V_S5; g++) {
        int ok=1; for (int i=0; i<5; i++) if (perms[g][i]!=p[i]) { ok=0; break; }
        if (ok) return g;
    }
    assert(0); return -1;
}
static double check_phi_orth(const GroupSpec *G) {
    int V=G->V; double me=0;
    for (int i=0; i<V; i++) for (int j=i; j<V; j++) {
        double s=0; for (int g=0; g<V; g++) s+=G->Phi[i*V+g]*G->Phi[j*V+g];
        double e=fabs(s-(i==j?1.0:0.0)); if (e>me) me=e;
    }
    assert(me<1e-10); return me;
}
static void init_s5_and_a5(GroupSpec *s5, GroupSpec *a5) {
    memset(s5,0,sizeof(*s5)); memset(a5,0,sizeof(*a5));
    int perms[V_S5][5], sgn[V_S5], p[5]={0,1,2,3,4};
    for (int g=0; g<V_S5; g++) {
        int inv=0;
        for (int i=0; i<5; i++) { perms[g][i]=p[i]; for (int j=i+1; j<5; j++) if (p[i]>p[j]) inv++; }
        sgn[g]=(inv%2==0)?1:-1;
        int i=3; while (i>=0 && p[i]>=p[i+1]) i--;
        if (i>=0) { int j=4; while (p[j]<=p[i]) j--; int t=p[i]; p[i]=p[j]; p[j]=t; for (int l=i+1,r=4; l<r; l++,r--) { t=p[l]; p[l]=p[r]; p[r]=t; } }
    }
    s5->name="S5"; s5->V=V_S5; s5->n_irreps=N_IRREPS_S5;
    memcpy(s5->dims,S5_DIMS,sizeof(S5_DIMS)); memcpy(s5->off,S5_OFF,sizeof(S5_OFF));
    for (int g=0; g<V_S5; g++) for (int h=0; h<V_S5; h++) {
        int q[5]; for (int x=0; x<5; x++) q[x]=perms[g][perms[h][x]];
        s5->comp[g][h]=find_perm_s5(perms, q);
    }
    double Q_std[5][4]={0};
    for (int m=0; m<4; m++) {
        double nrm=sqrt((double)((m+1)*(m+2)));
        for (int i=0; i<=m; i++) Q_std[i][m]=1.0/nrm;
        Q_std[m+1][m]=-(double)(m+1)/nrm;
    }
    double R_std[V_S5][16], R_32[V_S5][25], R_311[V_S5][36];
    for (int g=0; g<V_S5; g++) for (int r=0; r<4; r++) for (int c=0; c<4; c++) {
        double s=0; for (int x=0; x<5; x++) s+=Q_std[perms[g][x]][r]*Q_std[x][c]; R_std[g][r*4+c]=s;
    }
    int pair_i[10], pair_j[10], pair_id[5][5], np=0;
    for (int i=0; i<5; i++) for (int j=i+1; j<5; j++) { pair_i[np]=i; pair_j[np]=j; pair_id[i][j]=pair_id[j][i]=np; np++; }
    double B[10][10]; int nb=0; for (int u=0; u<10; u++) B[nb][u]=1.0; nb++;
    for (int m=0; m<4; m++) { for (int u=0; u<10; u++) B[nb][u]=Q_std[pair_i[u]][m]+Q_std[pair_j[u]][m]; nb++; }
    for (int b=0; b<5; b++) {
        for (int pa=0; pa<2; pa++) for (int pr=0; pr<b; pr++) {
            double dp=0; for (int u=0; u<10; u++) dp+=B[b][u]*B[pr][u];
            for (int u=0; u<10; u++) B[b][u]-=dp*B[pr][u];
        }
        double nrm=0; for (int u=0; u<10; u++) nrm+=B[b][u]*B[b][u]; nrm=sqrt(nrm);
        for (int u=0; u<10; u++) B[b][u]/=nrm;
    }
    for (int cand=0; cand<10 && nb<10; cand++) {
        double v[10]={0}; v[cand]=1.0;
        for (int pa=0; pa<2; pa++) for (int pr=0; pr<nb; pr++) {
            double dp=0; for (int u=0; u<10; u++) dp+=v[u]*B[pr][u];
            for (int u=0; u<10; u++) v[u]-=dp*B[pr][u];
        }
        double nrm=0; for (int u=0; u<10; u++) nrm+=v[u]*v[u]; nrm=sqrt(nrm);
        if (nrm>1e-5) { for (int u=0; u<10; u++) B[nb][u]=v[u]/nrm; nb++; }
    }
    for (int g=0; g<V_S5; g++) for (int r=0; r<5; r++) for (int c=0; c<5; c++) {
        double s=0; for (int u=0; u<10; u++) s+=B[5+r][pair_id[perms[g][pair_i[u]]][perms[g][pair_j[u]]]]*B[5+c][u];
        R_32[g][r*5+c]=s;
    }
    int ea[6], eb[6], ne=0; for (int a=0; a<4; a++) for (int b=a+1; b<4; b++) { ea[ne]=a; eb[ne]=b; ne++; }
    for (int g=0; g<V_S5; g++) {
        const double *R=R_std[g];
        for (int r=0; r<6; r++) for (int c=0; c<6; c++)
            R_311[g][r*6+c]=R[ea[r]*4+ea[c]]*R[eb[r]*4+eb[c]]-R[ea[r]*4+eb[c]]*R[eb[r]*4+ea[c]];
    }
    for (int g=0; g<V_S5; g++) {
        double s1=sqrt(1.0/V_S5), s4=sqrt(4.0/V_S5), s5s=sqrt(5.0/V_S5), s6=sqrt(6.0/V_S5);
        s5->Phi[g]=s1; s5->Phi[V_S5+g]=s1*sgn[g];
        for (int i=0; i<16; i++) { s5->Phi[(S5_OFF[2]+i)*V_S5+g]=s4*R_std[g][i]; s5->Phi[(S5_OFF[3]+i)*V_S5+g]=s4*sgn[g]*R_std[g][i]; }
        for (int i=0; i<25; i++) { s5->Phi[(S5_OFF[4]+i)*V_S5+g]=s5s*R_32[g][i]; s5->Phi[(S5_OFF[5]+i)*V_S5+g]=s5s*sgn[g]*R_32[g][i]; }
        for (int i=0; i<36; i++) s5->Phi[(S5_OFF[6]+i)*V_S5+g]=s6*R_311[g][i];
    }
    double e_s5=check_phi_orth(s5);

    a5->name="A5"; a5->V=V_A5; a5->n_irreps=N_IRREPS_A5;
    memcpy(a5->dims,A5_DIMS,sizeof(A5_DIMS)); memcpy(a5->off,A5_OFF,sizeof(A5_OFF));
    int ev_to_s5[V_A5], s5_to_ev[V_S5], cnt=0;
    for (int g=0; g<V_S5; g++) s5_to_ev[g]=-1;
    for (int g=0; g<V_S5; g++) if (sgn[g]==1) { ev_to_s5[cnt]=g; s5_to_ev[g]=cnt++; }
    for (int i=0; i<V_A5; i++) for (int j=0; j<V_A5; j++) a5->comp[i][j]=s5_to_ev[s5->comp[ev_to_s5[i]][ev_to_s5[j]]];
    for (int i=0; i<V_A5; i++) for (int j=0; j<V_A5; j++) if (a5->comp[i][j]!=a5->comp[j][i]) a5->non_comm_pairs++;
    assert(a5->non_comm_pairs==3300);
    int seed5=-1;
    for (int i=0; i<V_A5; i++) {
        int g2=a5->comp[i][i], g3=a5->comp[g2][i], g5=a5->comp[g3][g2];
        if (i!=0 && g2!=0 && g3!=0 && g5==0) { seed5=i; break; }
    }
    int in_c5a[V_A5]={0};
    for (int h=0; h<V_A5; h++) {
        int hi=0; for (int k=0; k<V_A5; k++) if (a5->comp[h][k]==0) { hi=k; break; }
        in_c5a[a5->comp[a5->comp[h][seed5]][hi]]=1;
    }
    double M[36]={0}; for (int i=0; i<V_A5; i++) if (in_c5a[i]) for (int k=0; k<36; k++) M[k]+=R_311[ev_to_s5[i]][k];
    double ev[6], Vm[36]; jacobi_eigen_sym(6, M, ev, Vm);
    for (int i=0; i<V_A5; i++) {
        double s1=sqrt(1.0/V_A5), s3=sqrt(3.0/V_A5), s4=sqrt(4.0/V_A5), s5s=sqrt(5.0/V_A5);
        a5->Phi[i]=s1; const double *R6=R_311[ev_to_s5[i]];
        for (int r=0; r<3; r++) for (int c=0; c<3; c++) {
            double sA=0, sB=0;
            for (int u=0; u<6; u++) for (int v=0; v<6; v++) {
                sA+=Vm[u*6+r]*R6[u*6+v]*Vm[v*6+c]; sB+=Vm[u*6+(3+r)]*R6[u*6+v]*Vm[v*6+(3+c)];
            }
            a5->Phi[(A5_OFF[1]+r*3+c)*V_A5+i]=s3*sA; a5->Phi[(A5_OFF[2]+r*3+c)*V_A5+i]=s3*sB;
        }
        for (int k=0; k<16; k++) a5->Phi[(A5_OFF[3]+k)*V_A5+i]=s4*R_std[ev_to_s5[i]][k];
        for (int k=0; k<25; k++) a5->Phi[(A5_OFF[4]+k)*V_A5+i]=s5s*R_32[ev_to_s5[i]][k];
    }
    double e_a5=check_phi_orth(a5);
    printf("[ok] S_5 (err=%.1e) & A_5 (err=%.1e) verified.\n", e_s5, e_a5);
}

typedef struct { int V, k; double *Q; } RandProj;
static void init_rand_proj(RandProj *rp, int V, int k, uint64_t seed) {
    rp->V=V; rp->k=k; rp->Q=malloc((size_t)k*V*8);
    double inv=1.0/sqrt((double)V); Rng rng; rng_seed(&rng, seed);
    for (int r=0; r<k; r++) {
        double *row=rp->Q+(size_t)r*V;
        for (int tr=0; tr<5; tr++) {
            for (int i=0; i<V; i++) row[i]=rng_uniform(&rng)-0.5;
            for (int pa=0; pa<2; pa++) {
                double d1=0; for (int i=0; i<V; i++) d1+=row[i]*inv;
                for (int i=0; i<V; i++) row[i]-=d1*inv;
                for (int pr=0; pr<r; pr++) {
                    const double *prow=rp->Q+(size_t)pr*V; double dp=0;
                    for (int i=0; i<V; i++) dp+=row[i]*prow[i];
                    for (int i=0; i<V; i++) row[i]-=dp*prow[i];
                }
            }
            double nrm=0; for (int i=0; i<V; i++) nrm+=row[i]*row[i]; nrm=sqrt(nrm);
            if (nrm>1e-6) { for (int i=0; i<V; i++) row[i]/=nrm; break; }
        }
    }
}
static void project_out_rand(const RandProj *rp, float *M, int H, int tr) {
    int V=rp->V, k=rp->k; double *X=malloc((size_t)V*H*8), *P=malloc((size_t)k*H*8);
    if (!tr) for (int i=0; i<V*H; i++) X[i]=M[i];
    else for (int j=0; j<H; j++) for (int g=0; g<V; g++) X[g*H+j]=M[j*V+g];
    cblas_dgemm(CblasRowMajor,CblasNoTrans,CblasNoTrans,k,H,V,1.0,rp->Q,V,X,H,0.0,P,H);
    cblas_dgemm(CblasRowMajor,CblasTrans,CblasNoTrans,V,H,k,-1.0,rp->Q,V,P,H,1.0,X,H);
    if (!tr) for (int i=0; i<V*H; i++) M[i]=(float)X[i];
    else for (int j=0; j<H; j++) for (int g=0; g<V; g++) M[j*V+g]=(float)X[g*H+j];
    free(X); free(P);
}
static void pw_transform(const GroupSpec *G, const float *M, int H, int tr, double *C) {
    int V=G->V; double *X=malloc((size_t)V*H*8);
    if (!tr) for (int i=0; i<V*H; i++) X[i]=M[i];
    else for (int j=0; j<H; j++) for (int g=0; g<V; g++) X[g*H+j]=M[j*V+g];
    cblas_dgemm(CblasRowMajor,CblasNoTrans,CblasNoTrans,V,H,V,1.0,G->Phi,V,X,H,0.0,C,H);
    free(X);
}
static void pw_project(const GroupSpec *G, const double *C, int H, const int *keep, int tr, float *M) {
    int V=G->V; double *Cm=calloc((size_t)V*H,8), *Xr=malloc((size_t)V*H*8);
    for (int r=0; r<G->n_irreps; r++) if (keep[r]) memcpy(Cm+(size_t)G->off[r]*H, C+(size_t)G->off[r]*H, (size_t)G->dims[r]*G->dims[r]*H*8);
    cblas_dgemm(CblasRowMajor,CblasTrans,CblasNoTrans,V,H,V,1.0,G->Phi,V,Cm,H,0.0,Xr,H);
    if (!tr) for (int i=0; i<V*H; i++) M[i]=(float)Xr[i];
    else for (int j=0; j<H; j++) for (int g=0; g<V; g++) M[j*V+g]=(float)Xr[g*H+j];
    free(Cm); free(Xr);
}

/* ---------- Datasets ---------- */

typedef struct {
    int V, N_train, N_test, N_poison;
    int *a_tr, *b_tr, *y_tr_true, *y_tr_obs, *is_poison;
    int *a_te, *b_te, *y_te;
} Dataset;

typedef struct {
    int Din, C, N_train, N_test, N_poison;
    float *X_tr, *X_te;
    int *y_tr_true, *y_tr_obs, *is_poison, *y_te;
} DenseDS;

static void init_pair_ds(Dataset *ds, const GroupSpec *G, int mode, double alpha, double eta, uint64_t seed) {
    /* mode: 0=group G, 1=mod59 add, 2=(a^2+b^2) mod 59 */
    int V = (mode == 0) ? G->V : P59;
    int N_tot = V * V;
    ds->V=V; ds->N_train=(int)llround(alpha*N_tot); ds->N_test=N_tot-ds->N_train;
    int *aa=malloc((size_t)N_tot*4), *bb=malloc((size_t)N_tot*4), *yy=malloc((size_t)N_tot*4), *perm=malloc((size_t)N_tot*4);
    int idx=0;
    for (int a=0; a<V; a++) for (int b=0; b<V; b++) {
        aa[idx]=a; bb[idx]=b;
        yy[idx] = (mode==0) ? G->comp[a][b] : (mode==1 ? (a+b)%V : (a*a+b*b)%V);
        perm[idx]=idx; idx++;
    }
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

static void init_gauss_clusters(DenseDS *ds, int Din, int C, int Ntr, int Nte, double eta, uint64_t seed) {
    ds->Din=Din; ds->C=C; ds->N_train=Ntr; ds->N_test=Nte;
    ds->X_tr=malloc((size_t)Ntr*Din*4); ds->X_te=malloc((size_t)Nte*Din*4);
    ds->y_tr_true=malloc((size_t)Ntr*4); ds->y_tr_obs=malloc((size_t)Ntr*4);
    ds->is_poison=calloc((size_t)Ntr,4); ds->y_te=malloc((size_t)Nte*4);
    Rng rng; rng_seed(&rng, seed+4444443ULL);
    float *mu=malloc((size_t)C*Din*4);
    for (int i=0; i<C*Din; i++) mu[i]=rng_normal(&rng, 1.5f);
    for (int n=0; n<Ntr; n++) {
        int c=(int)(rng_next(&rng)%(uint64_t)C); ds->y_tr_true[n]=ds->y_tr_obs[n]=c;
        for (int d=0; d<Din; d++) ds->X_tr[n*Din+d]=mu[c*Din+d]+rng_normal(&rng, 1.2f);
    }
    for (int n=0; n<Nte; n++) {
        int c=(int)(rng_next(&rng)%(uint64_t)C); ds->y_te[n]=c;
        for (int d=0; d<Din; d++) ds->X_te[n*Din+d]=mu[c*Din+d]+rng_normal(&rng, 1.2f);
    }
    ds->N_poison=(int)llround(eta*Ntr);
    if (ds->N_poison>0) {
        int *tp=malloc((size_t)Ntr*4); for (int i=0; i<Ntr; i++) tp[i]=i;
        Rng pr; rng_seed(&pr, seed+9999991ULL);
        for (int i=Ntr-1; i>0; i--) { int j=(int)(rng_next(&pr)%(uint64_t)(i+1)); int t=tp[i]; tp[i]=tp[j]; tp[j]=t; }
        for (int k=0; k<ds->N_poison; k++) {
            int i=tp[k]; ds->is_poison[i]=1;
            int off=1+(int)(rng_next(&pr)%(uint64_t)(C-1));
            ds->y_tr_obs[i]=(ds->y_tr_true[i]+off)%C;
        }
        free(tp);
    }
    free(mu);
}
static void free_dds(DenseDS *ds) {
    free(ds->X_tr); free(ds->X_te); free(ds->y_tr_true); free(ds->y_tr_obs); free(ds->is_poison); free(ds->y_te);
}

/* ---------- Flexible 1-Layer Causal Transformer (12 slots, skip + RMSNorm) ---------- */

typedef struct {
    int V, D, n_heads, dh, M, max_N;
    TFArch arch; ActMode act;
    /* P[0]=WE, P[1]=Wpos, P[2]=WQ, P[3]=WK, P[4]=WV, P[5]=WO, P[6]=W1, P[7]=W2, P[8]=WU,
       P[9]=g1, P[10]=g2, P[11]=gF */
    float *P[12], *gP[12]; double *mP[12], *vP[12]; size_t szP[12];
    float *X0, *X1, *X2, *X0n, *X1n, *X2n, *ir1_0, *ir1_1, *ir1_2;
    float *Q2, *K0, *K1, *K2, *V0, *V1, *V2, *Attn, *Ctx, *Aout;
    float *Resid, *Resid_n, *ir2, *Z1, *H1, *Out, *Out_n, *irF;
    float *Logits, *dLogits; double *sample_loss; ScorePair *abuf;
    float *dOut, *dOut_n, *dH1, *dZ1, *dResid, *dResid_n, *dAout, *dCtx, *dQ2;
    float *dK0, *dK1, *dK2, *dV0, *dV1, *dV2, *dX0, *dX1, *dX2, *dX0n, *dX1n, *dX2n;
} TFMod;

static void rms_fwd(const float *x, const float *g, int N, int D, float *y, float *ir) {
    const float eps=1e-5f; float invD=1.0f/(float)D;
    for (int n=0; n<N; n++) {
        const float *xn=x+(size_t)n*D; float *yn=y+(size_t)n*D;
        float ss=0; for (int d=0; d<D; d++) ss+=xn[d]*xn[d];
        float r=1.0f/sqrtf(ss*invD+eps); ir[n]=r;
        for (int d=0; d<D; d++) yn[d]=xn[d]*r*g[d];
    }
}
static void rms_bwd(const float *x, const float *g, const float *ir, const float *dy,
                    int N, int D, float *dx, float *dg) {
    float invD=1.0f/(float)D;
    for (int n=0; n<N; n++) {
        const float *xn=x+(size_t)n*D, *dyn=dy+(size_t)n*D; float *dxn=dx+(size_t)n*D;
        float r=ir[n], dot=0;
        for (int d=0; d<D; d++) { float xh=xn[d]*r; dg[d]+=dyn[d]*xh; dot+=dyn[d]*g[d]*xh; }
        dot*=invD;
        for (int d=0; d<D; d++) { float xh=xn[d]*r; dxn[d]=r*(dyn[d]*g[d]-xh*dot); }
    }
}
static void init_tfmod(TFMod *t, TFArch arch, ActMode act, int V, int D, int n_heads, int M, int max_N, uint64_t seed) {
    assert(D%n_heads==0); memset(t,0,sizeof(*t));
    t->arch=arch; t->act=act; t->V=V; t->D=D; t->n_heads=n_heads; t->dh=D/n_heads; t->M=M; t->max_N=max_N;
    t->szP[0]=(size_t)(V+1)*D; t->szP[1]=(size_t)3*D;
    for (int p=2; p<=5; p++) t->szP[p]=(size_t)D*D;
    t->szP[6]=(size_t)D*M; t->szP[7]=(size_t)M*D; t->szP[8]=(size_t)D*V;
    t->szP[9]=t->szP[10]=t->szP[11]=(size_t)D;
    for (int i=0; i<12; i++) {
        t->P[i]=malloc(t->szP[i]*4); t->gP[i]=malloc(t->szP[i]*4);
        t->mP[i]=calloc(t->szP[i],8); t->vP[i]=calloc(t->szP[i],8);
    }
    Rng rng; rng_seed(&rng, seed);
    float sD=1.0f/sqrtf((float)D), sM=1.0f/sqrtf((float)M);
    for (int p=0; p<9; p++) {
        float sd=(p==7)?sM:sD;
        for (size_t i=0; i<t->szP[p]; i++) t->P[p][i]=rng_normal(&rng, sd);
    }
    for (int p=9; p<12; p++) for (int d=0; d<D; d++) t->P[p][d]=1.0f;
    size_t ND=(size_t)max_N*D, NM=(size_t)max_N*M, NV=(size_t)max_N*V;
    t->X0=malloc(ND*4); t->X1=malloc(ND*4); t->X2=malloc(ND*4);
    t->X0n=malloc(ND*4); t->X1n=malloc(ND*4); t->X2n=malloc(ND*4);
    t->ir1_0=malloc((size_t)max_N*4); t->ir1_1=malloc((size_t)max_N*4); t->ir1_2=malloc((size_t)max_N*4);
    t->Q2=malloc(ND*4); t->K0=malloc(ND*4); t->K1=malloc(ND*4); t->K2=malloc(ND*4);
    t->V0=malloc(ND*4); t->V1=malloc(ND*4); t->V2=malloc(ND*4);
    t->Attn=malloc((size_t)max_N*n_heads*3*4);
    t->Ctx=malloc(ND*4); t->Aout=malloc(ND*4);
    t->Resid=malloc(ND*4); t->Resid_n=malloc(ND*4); t->ir2=malloc((size_t)max_N*4);
    t->Z1=malloc(NM*4); t->H1=malloc(NM*4);
    t->Out=malloc(ND*4); t->Out_n=malloc(ND*4); t->irF=malloc((size_t)max_N*4);
    t->Logits=malloc(NV*4); t->dLogits=malloc(NV*4);
    t->sample_loss=malloc((size_t)max_N*8); t->abuf=malloc((size_t)max_N*sizeof(ScorePair));
    t->dOut=malloc(ND*4); t->dOut_n=malloc(ND*4); t->dH1=malloc(NM*4); t->dZ1=malloc(NM*4);
    t->dResid=malloc(ND*4); t->dResid_n=malloc(ND*4); t->dAout=malloc(ND*4); t->dCtx=malloc(ND*4);
    t->dQ2=malloc(ND*4); t->dK0=malloc(ND*4); t->dK1=malloc(ND*4); t->dK2=malloc(ND*4);
    t->dV0=malloc(ND*4); t->dV1=malloc(ND*4); t->dV2=malloc(ND*4);
    t->dX0=malloc(ND*4); t->dX1=malloc(ND*4); t->dX2=malloc(ND*4);
    t->dX0n=malloc(ND*4); t->dX1n=malloc(ND*4); t->dX2n=malloc(ND*4);
}
static void clone_tfmod(const TFMod *s, TFMod *d) {
    for (int i=0; i<12; i++) { memcpy(d->P[i],s->P[i],s->szP[i]*4); memcpy(d->mP[i],s->mP[i],s->szP[i]*8); memcpy(d->vP[i],s->vP[i],s->szP[i]*8); }
}
static void free_tfmod(TFMod *t) {
    for (int i=0; i<12; i++) { free(t->P[i]); free(t->gP[i]); free(t->mP[i]); free(t->vP[i]); }
    free(t->X0); free(t->X1); free(t->X2); free(t->X0n); free(t->X1n); free(t->X2n);
    free(t->ir1_0); free(t->ir1_1); free(t->ir1_2);
    free(t->Q2); free(t->K0); free(t->K1); free(t->K2); free(t->V0); free(t->V1); free(t->V2);
    free(t->Attn); free(t->Ctx); free(t->Aout); free(t->Resid); free(t->Resid_n); free(t->ir2);
    free(t->Z1); free(t->H1); free(t->Out); free(t->Out_n); free(t->irF);
    free(t->Logits); free(t->dLogits); free(t->sample_loss); free(t->abuf);
    free(t->dOut); free(t->dOut_n); free(t->dH1); free(t->dZ1); free(t->dResid); free(t->dResid_n);
    free(t->dAout); free(t->dCtx); free(t->dQ2); free(t->dK0); free(t->dK1); free(t->dK2);
    free(t->dV0); free(t->dV1); free(t->dV2); free(t->dX0); free(t->dX1); free(t->dX2);
    free(t->dX0n); free(t->dX1n); free(t->dX2n);
}
static void tfmod_fwd(TFMod *t, const float *WE_in, const float *WU_in,
                      const int *a, const int *b, const int *y, int N, int grad, int want_sl, double *acc_out) {
    int V=t->V, D=t->D, H=t->n_heads, dh=t->dh, M=t->M, rms=(t->arch==TF_RMSNORM_SKIP);
    const float *p0=t->P[1], *p1=t->P[1]+D, *p2=t->P[1]+2*D, *weq=WE_in+(size_t)V*D;
    for (int n=0; n<N; n++) {
        const float *ea=WE_in+(size_t)a[n]*D, *eb=WE_in+(size_t)b[n]*D;
        float *x0=t->X0+(size_t)n*D, *x1=t->X1+(size_t)n*D, *x2=t->X2+(size_t)n*D;
        for (int d=0; d<D; d++) { x0[d]=ea[d]+p0[d]; x1[d]=eb[d]+p1[d]; x2[d]=weq[d]+p2[d]; }
    }
    const float *a0i=t->X0, *a1i=t->X1, *a2i=t->X2;
    if (rms) {
        rms_fwd(t->X0, t->P[9], N, D, t->X0n, t->ir1_0);
        rms_fwd(t->X1, t->P[9], N, D, t->X1n, t->ir1_1);
        rms_fwd(t->X2, t->P[9], N, D, t->X2n, t->ir1_2);
        a0i=t->X0n; a1i=t->X1n; a2i=t->X2n;
    }
    cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasNoTrans,N,D,D,1.f,a2i,D,t->P[2],D,0.f,t->Q2,D);
    cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasNoTrans,N,D,D,1.f,a0i,D,t->P[3],D,0.f,t->K0,D);
    cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasNoTrans,N,D,D,1.f,a1i,D,t->P[3],D,0.f,t->K1,D);
    cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasNoTrans,N,D,D,1.f,a2i,D,t->P[3],D,0.f,t->K2,D);
    cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasNoTrans,N,D,D,1.f,a0i,D,t->P[4],D,0.f,t->V0,D);
    cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasNoTrans,N,D,D,1.f,a1i,D,t->P[4],D,0.f,t->V1,D);
    cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasNoTrans,N,D,D,1.f,a2i,D,t->P[4],D,0.f,t->V2,D);
    float sc=1.0f/sqrtf((float)dh);
    for (int n=0; n<N; n++) {
        const float *q2=t->Q2+(size_t)n*D, *k0=t->K0+(size_t)n*D, *k1=t->K1+(size_t)n*D, *k2=t->K2+(size_t)n*D;
        const float *v0=t->V0+(size_t)n*D, *v1=t->V1+(size_t)n*D, *v2=t->V2+(size_t)n*D;
        float *ctx=t->Ctx+(size_t)n*D, *att=t->Attn+(size_t)n*H*3;
        for (int h=0; h<H; h++) {
            int off=h*dh; float s0=0,s1=0,s2=0;
            for (int d=0; d<dh; d++) { float qd=q2[off+d]; s0+=qd*k0[off+d]; s1+=qd*k1[off+d]; s2+=qd*k2[off+d]; }
            s0*=sc; s1*=sc; s2*=sc; float mx=s0>s1?s0:s1; if(s2>mx)mx=s2;
            float e0=expf(s0-mx), e1=expf(s1-mx), e2=expf(s2-mx), inv=1.f/(e0+e1+e2);
            float w0=e0*inv, w1=e1*inv, w2=e2*inv; att[h*3]=w0; att[h*3+1]=w1; att[h*3+2]=w2;
            for (int d=0; d<dh; d++) ctx[off+d]=w0*v0[off+d]+w1*v1[off+d]+w2*v2[off+d];
        }
    }
    cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasNoTrans,N,D,D,1.f,t->Ctx,D,t->P[5],D,0.f,t->Aout,D);
    size_t ND=(size_t)N*D, NM=(size_t)N*M;
    if (t->arch==TF_NO_SKIP) memcpy(t->Resid, t->Aout, ND*4);
    else for (size_t i=0; i<ND; i++) t->Resid[i]=t->X2[i]+t->Aout[i];
    const float *mi=t->Resid;
    if (rms) { rms_fwd(t->Resid, t->P[10], N, D, t->Resid_n, t->ir2); mi=t->Resid_n; }
    cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasNoTrans,N,M,D,1.f,mi,D,t->P[6],M,0.f,t->Z1,M);
    for (size_t i=0; i<NM; i++) t->H1[i]=act_fwd(t->act, t->Z1[i]);
    cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasNoTrans,N,D,M,1.f,t->H1,M,t->P[7],D,0.f,t->Out,D);
    if (t->arch!=TF_NO_SKIP) for (size_t i=0; i<ND; i++) t->Out[i]+=t->Resid[i];
    const float *ui=t->Out;
    if (rms) { rms_fwd(t->Out, t->P[11], N, D, t->Out_n, t->irF); ui=t->Out_n; }
    cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasNoTrans,N,V,D,1.f,ui,D,WU_in,V,0.f,t->Logits,V);
    int ok=0; double invN=1.0/(double)N; float invNf=(float)invN, exps[MAX_V];
    for (int n=0; n<N; n++) {
        const float *r=t->Logits+(size_t)n*V; float mx=r[0]; int am=0;
        for (int c=1; c<V; c++) if (r[c]>mx) { mx=r[c]; am=c; }
        if (am==y[n]) ok++;
        if (grad || want_sl) {
            double se=0; for (int c=0; c<V; c++) { float e=expf(r[c]-mx); exps[c]=e; se+=(double)e; }
            if (grad) {
                float is=(float)(invN/se), *dr=t->dLogits+(size_t)n*V;
                for (int c=0; c<V; c++) dr[c]=exps[c]*is;
                dr[y[n]]-=invNf;
            }
            if (want_sl) {
                double zy=(double)r[y[n]], so=0;
                for (int c=0; c<V; c++) if (c!=y[n]) so+=exp((double)r[c]-zy);
                t->sample_loss[n]=log1p(so);
            }
        }
    }
    if (acc_out) *acc_out=(double)ok*invN;
}
static void tfmod_bwd_grads(TFMod *t, const int *a, const int *b, int N) {
    int V=t->V, D=t->D, H=t->n_heads, dh=t->dh, M=t->M, rms=(t->arch==TF_RMSNORM_SKIP);
    size_t ND=(size_t)N*D, NM=(size_t)N*M;
    const float *ui=rms?t->Out_n:t->Out;
    cblas_sgemm(CblasRowMajor,CblasTrans,CblasNoTrans,D,V,N,1.f,ui,D,t->dLogits,V,0.f,t->gP[8],V);
    if (rms) {
        cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasTrans,N,D,V,1.f,t->dLogits,V,t->P[8],V,0.f,t->dOut_n,D);
        memset(t->gP[11], 0, (size_t)D*4);
        rms_bwd(t->Out, t->P[11], t->irF, t->dOut_n, N, D, t->dOut, t->gP[11]);
    } else {
        cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasTrans,N,D,V,1.f,t->dLogits,V,t->P[8],V,0.f,t->dOut,D);
        memset(t->gP[11], 0, (size_t)D*4);
    }
    cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasTrans,N,M,D,1.f,t->dOut,D,t->P[7],D,0.f,t->dH1,M);
    for (size_t i=0; i<NM; i++) t->dZ1[i]=act_bwd(t->act, t->Z1[i], t->dH1[i]);
    cblas_sgemm(CblasRowMajor,CblasTrans,CblasNoTrans,M,D,N,1.f,t->H1,M,t->dOut,D,0.f,t->gP[7],D);
    const float *mi=rms?t->Resid_n:t->Resid;
    cblas_sgemm(CblasRowMajor,CblasTrans,CblasNoTrans,D,M,N,1.f,mi,D,t->dZ1,M,0.f,t->gP[6],M);
    if (rms) {
        cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasTrans,N,D,M,1.f,t->dZ1,M,t->P[6],M,0.f,t->dResid_n,D);
        memset(t->gP[10], 0, (size_t)D*4);
        rms_bwd(t->Resid, t->P[10], t->ir2, t->dResid_n, N, D, t->dResid, t->gP[10]);
    } else {
        cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasTrans,N,D,M,1.f,t->dZ1,M,t->P[6],M,0.f,t->dResid,D);
        memset(t->gP[10], 0, (size_t)D*4);
    }
    if (t->arch!=TF_NO_SKIP) for (size_t i=0; i<ND; i++) t->dResid[i]+=t->dOut[i];
    cblas_sgemm(CblasRowMajor,CblasTrans,CblasNoTrans,D,D,N,1.f,t->Ctx,D,t->dResid,D,0.f,t->gP[5],D);
    cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasTrans,N,D,D,1.f,t->dResid,D,t->P[5],D,0.f,t->dCtx,D);
    float sc=1.0f/sqrtf((float)dh);
    for (int n=0; n<N; n++) {
        const float *q2=t->Q2+(size_t)n*D, *k0=t->K0+(size_t)n*D, *k1=t->K1+(size_t)n*D, *k2=t->K2+(size_t)n*D;
        const float *v0=t->V0+(size_t)n*D, *v1=t->V1+(size_t)n*D, *v2=t->V2+(size_t)n*D;
        const float *dc=t->dCtx+(size_t)n*D, *att=t->Attn+(size_t)n*H*3;
        float *dq2=t->dQ2+(size_t)n*D, *dk0=t->dK0+(size_t)n*D, *dk1=t->dK1+(size_t)n*D, *dk2=t->dK2+(size_t)n*D;
        float *dv0=t->dV0+(size_t)n*D, *dv1=t->dV1+(size_t)n*D, *dv2=t->dV2+(size_t)n*D;
        for (int h=0; h<H; h++) {
            int off=h*dh; float a0=att[h*3], a1=att[h*3+1], a2=att[h*3+2], da0=0,da1=0,da2=0;
            for (int d=0; d<dh; d++) {
                float dcd=dc[off+d];
                dv0[off+d]=a0*dcd; dv1[off+d]=a1*dcd; dv2[off+d]=a2*dcd;
                da0+=dcd*v0[off+d]; da1+=dcd*v1[off+d]; da2+=dcd*v2[off+d];
            }
            float dot=a0*da0+a1*da1+a2*da2;
            float ds0=a0*(da0-dot)*sc, ds1=a1*(da1-dot)*sc, ds2=a2*(da2-dot)*sc;
            for (int d=0; d<dh; d++) {
                float qd=q2[off+d];
                dq2[off+d]=ds0*k0[off+d]+ds1*k1[off+d]+ds2*k2[off+d];
                dk0[off+d]=ds0*qd; dk1[off+d]=ds1*qd; dk2[off+d]=ds2*qd;
            }
        }
    }
    const float *a0i=rms?t->X0n:t->X0, *a1i=rms?t->X1n:t->X1, *a2i=rms?t->X2n:t->X2;
    cblas_sgemm(CblasRowMajor,CblasTrans,CblasNoTrans,D,D,N,1.f,a2i,D,t->dQ2,D,0.f,t->gP[2],D);
    cblas_sgemm(CblasRowMajor,CblasTrans,CblasNoTrans,D,D,N,1.f,a0i,D,t->dK0,D,0.f,t->gP[3],D);
    cblas_sgemm(CblasRowMajor,CblasTrans,CblasNoTrans,D,D,N,1.f,a1i,D,t->dK1,D,1.f,t->gP[3],D);
    cblas_sgemm(CblasRowMajor,CblasTrans,CblasNoTrans,D,D,N,1.f,a2i,D,t->dK2,D,1.f,t->gP[3],D);
    cblas_sgemm(CblasRowMajor,CblasTrans,CblasNoTrans,D,D,N,1.f,a0i,D,t->dV0,D,0.f,t->gP[4],D);
    cblas_sgemm(CblasRowMajor,CblasTrans,CblasNoTrans,D,D,N,1.f,a1i,D,t->dV1,D,1.f,t->gP[4],D);
    cblas_sgemm(CblasRowMajor,CblasTrans,CblasNoTrans,D,D,N,1.f,a2i,D,t->dV2,D,1.f,t->gP[4],D);
    float *o0=rms?t->dX0n:t->dX0, *o1=rms?t->dX1n:t->dX1, *o2=rms?t->dX2n:t->dX2;
    cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasTrans,N,D,D,1.f,t->dK0,D,t->P[3],D,0.f,o0,D);
    cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasTrans,N,D,D,1.f,t->dV0,D,t->P[4],D,1.f,o0,D);
    cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasTrans,N,D,D,1.f,t->dK1,D,t->P[3],D,0.f,o1,D);
    cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasTrans,N,D,D,1.f,t->dV1,D,t->P[4],D,1.f,o1,D);
    cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasTrans,N,D,D,1.f,t->dQ2,D,t->P[2],D,0.f,o2,D);
    cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasTrans,N,D,D,1.f,t->dK2,D,t->P[3],D,1.f,o2,D);
    cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasTrans,N,D,D,1.f,t->dV2,D,t->P[4],D,1.f,o2,D);
    memset(t->gP[9], 0, (size_t)D*4);
    if (rms) {
        rms_bwd(t->X0, t->P[9], t->ir1_0, t->dX0n, N, D, t->dX0, t->gP[9]);
        rms_bwd(t->X1, t->P[9], t->ir1_1, t->dX1n, N, D, t->dX1, t->gP[9]);
        rms_bwd(t->X2, t->P[9], t->ir1_2, t->dX2n, N, D, t->dX2, t->gP[9]);
    }
    if (t->arch!=TF_NO_SKIP) for (size_t i=0; i<ND; i++) t->dX2[i]+=t->dResid[i];
    memset(t->gP[0],0,t->szP[0]*4); memset(t->gP[1],0,t->szP[1]*4);
    float *gweq=t->gP[0]+(size_t)V*D, *gp0=t->gP[1], *gp1=t->gP[1]+D, *gp2=t->gP[1]+2*D;
    for (int n=0; n<N; n++) {
        float *ga=t->gP[0]+(size_t)a[n]*D, *gb=t->gP[0]+(size_t)b[n]*D;
        const float *dx0=t->dX0+(size_t)n*D, *dx1=t->dX1+(size_t)n*D, *dx2=t->dX2+(size_t)n*D;
        for (int d=0; d<D; d++) { ga[d]+=dx0[d]; gp0[d]+=dx0[d]; gb[d]+=dx1[d]; gp1[d]+=dx1[d]; gweq[d]+=dx2[d]; gp2[d]+=dx2[d]; }
    }
}
static void tfmod_adamw_step(TFMod *t, int step, double lr, double wd) {
    const double b1=0.9, b2=0.98, eps=1e-8;
    double bc1=1.0-pow(b1,(double)step), bc2=1.0-pow(b2,(double)step);
    int np=(t->arch==TF_RMSNORM_SKIP)?12:9;
    for (int p=0; p<np; p++) {
        double decay=(p<9)?(1.0-lr*wd):1.0; /* No WD on RMSNorm gains */
        float *W=t->P[p]; const float *G=t->gP[p]; double *mm=t->mP[p]; double *vv=t->vP[p]; size_t sz=t->szP[p];
        for (size_t i=0; i<sz; i++) {
            double g=(double)G[i]; mm[i]=b1*mm[i]+(1.0-b1)*g; vv[i]=b2*vv[i]+(1.0-b2)*g*g;
            W[i]=(float)((double)W[i]*decay - lr*(mm[i]/bc1)/(sqrt(vv[i]/bc2)+eps));
        }
    }
}
static double tfmod_ref_loss(TFArch arch, ActMode act, int V, int D, int H, int M, int N,
                             double *const Pd[12], const int *a, const int *b, const int *y) {
    int dh=D/H, rms=(arch==TF_RMSNORM_SKIP); double sc=1.0/sqrt((double)dh), tot=0;
    for (int n=0; n<N; n++) {
        int tok[3]={a[n],b[n],V}; double X[3][16], Xn[3][16];
        for (int pos=0; pos<3; pos++) {
            for (int d=0; d<D; d++) X[pos][d]=Pd[0][tok[pos]*D+d]+Pd[1][pos*D+d];
            if (rms) {
                double ss=0; for (int d=0; d<D; d++) ss+=X[pos][d]*X[pos][d];
                double r=1.0/sqrt(ss/D+1e-5);
                for (int d=0; d<D; d++) Xn[pos][d]=X[pos][d]*r*Pd[9][d];
            } else memcpy(Xn[pos],X[pos],sizeof(double)*D);
        }
        double Q2[16], K[3][16], Vp[3][16];
        for (int d=0; d<D; d++) { double sq=0; for (int i=0; i<D; i++) sq+=Xn[2][i]*Pd[2][i*D+d]; Q2[d]=sq; }
        for (int pos=0; pos<3; pos++) for (int d=0; d<D; d++) {
            double sk=0,sv=0; for (int i=0; i<D; i++) { sk+=Xn[pos][i]*Pd[3][i*D+d]; sv+=Xn[pos][i]*Pd[4][i*D+d]; }
            K[pos][d]=sk; Vp[pos][d]=sv;
        }
        double ctx[16]={0}, aout[16], res[16], resn[16], h1[32], out[16], outn[16];
        for (int h=0; h<H; h++) {
            int off=h*dh; double s[3], mx=-1e30;
            for (int t2=0; t2<3; t2++) { double dp=0; for (int d=0; d<dh; d++) dp+=Q2[off+d]*K[t2][off+d]; s[t2]=dp*sc; if(s[t2]>mx)mx=s[t2]; }
            double se=0; for (int t2=0; t2<3; t2++) se+=exp(s[t2]-mx);
            for (int t2=0; t2<3; t2++) { double wt=exp(s[t2]-mx)/se; for (int d=0; d<dh; d++) ctx[off+d]+=wt*Vp[t2][off+d]; }
        }
        for (int d=0; d<D; d++) { double s=0; for (int i=0; i<D; i++) s+=ctx[i]*Pd[5][i*D+d]; aout[d]=s; res[d]=(arch==TF_NO_SKIP)?s:X[2][d]+s; }
        if (rms) {
            double ss=0; for (int d=0; d<D; d++) ss+=res[d]*res[d];
            double r=1.0/sqrt(ss/D+1e-5); for (int d=0; d<D; d++) resn[d]=res[d]*r*Pd[10][d];
        } else memcpy(resn,res,sizeof(double)*D);
        for (int m=0; m<M; m++) { double s=0; for (int d=0; d<D; d++) s+=resn[d]*Pd[6][d*M+m]; h1[m]=act_fwd_d(act,s); }
        for (int d=0; d<D; d++) { double s=0; for (int m=0; m<M; m++) s+=h1[m]*Pd[7][m*D+d]; out[d]=(arch==TF_NO_SKIP)?s:res[d]+s; }
        if (rms) {
            double ss=0; for (int d=0; d<D; d++) ss+=out[d]*out[d];
            double r=1.0/sqrt(ss/D+1e-5); for (int d=0; d<D; d++) outn[d]=out[d]*r*Pd[11][d];
        } else memcpy(outn,out,sizeof(double)*D);
        double lg[16], mx=-1e30;
        for (int c=0; c<V; c++) { double s=0; for (int d=0; d<D; d++) s+=outn[d]*Pd[8][d*V+c]; lg[c]=s; if(s>mx)mx=s; }
        double se=0; for (int c=0; c<V; c++) se+=exp(lg[c]-mx);
        tot+=-(lg[y[n]]-mx-log(se));
    }
    return tot/(double)N;
}
static void self_check_tfmod(TFArch arch, ActMode act) {
    const int V=5, D=8, H=2, M=12, N=4;
    int a[4]={0,2,4,1}, b[4]={3,1,0,4}, y[4]={3,3,4,0};
    TFMod t; init_tfmod(&t, arch, act, V, D, H, M, N, 321ULL+(unsigned)arch);
    double *Pd[12];
    for (int p=0; p<12; p++) { Pd[p]=malloc(t.szP[p]*8); for (size_t i=0; i<t.szP[p]; i++) Pd[p][i]=t.P[p][i]; }
    tfmod_fwd(&t, t.P[0], t.P[8], a, b, y, N, 1, 0, NULL);
    tfmod_bwd_grads(&t, a, b, N);
    int np=(arch==TF_RMSNORM_SKIP)?12:9; double eps=1e-6, gmax=0;
    for (int p=0; p<np; p++) for (size_t i=0; i<t.szP[p]; i++) {
        double o=Pd[p][i];
        Pd[p][i]=o+eps; double lp=tfmod_ref_loss(arch,act,V,D,H,M,N,Pd,a,b,y);
        Pd[p][i]=o-eps; double lm=tfmod_ref_loss(arch,act,V,D,H,M,N,Pd,a,b,y);
        Pd[p][i]=o; double err=fabs((lp-lm)/(2*eps)-(double)t.gP[p][i]);
        if (err>gmax) gmax=err;
    }
    for (int p=0; p<12; p++) free(Pd[p]);
    free_tfmod(&t);
    assert(gmax<1e-4);
    printf("[ok] TFMod(%s, %s) %d-tensor finite-diff grad check passed (max_abs_err=%.2e).\n",
           ARCH_NAMES[arch], ACT_NAMES[act], np, gmax);
}

/* ---------- 1-Layer Pair MLP (for Exp 8A & 8C-1) ---------- */

typedef struct {
    int V, H, max_N;
    float *Wa, *Wb, *Wout, *dWa, *dWb, *dWout;
    double *mWa, *mWb, *mWout, *vWa, *vWb, *vWout;
    float *Z1, *H1, *Logits, *dLogits, *dH1;
    double *sample_loss; ScorePair *abuf;
} MLP1;

static void init_mlp1(MLP1 *m, int V, int H, int max_N, uint64_t seed) {
    memset(m,0,sizeof(*m)); m->V=V; m->H=H; m->max_N=max_N; size_t sz=(size_t)V*H;
    m->Wa=malloc(sz*4); m->Wb=malloc(sz*4); m->Wout=malloc(sz*4);
    m->dWa=malloc(sz*4); m->dWb=malloc(sz*4); m->dWout=malloc(sz*4);
    m->mWa=calloc(sz,8); m->mWb=calloc(sz,8); m->mWout=calloc(sz,8);
    m->vWa=calloc(sz,8); m->vWb=calloc(sz,8); m->vWout=calloc(sz,8);
    m->Z1=malloc((size_t)max_N*H*4); m->H1=malloc((size_t)max_N*H*4); m->dH1=malloc((size_t)max_N*H*4);
    m->Logits=malloc((size_t)max_N*V*4); m->dLogits=malloc((size_t)max_N*V*4);
    m->sample_loss=malloc((size_t)max_N*8); m->abuf=malloc((size_t)max_N*sizeof(ScorePair));
    Rng rng; rng_seed(&rng, seed); float le=1.f/sqrtf(2.f*V), lo=1.f/sqrtf((float)H);
    for (size_t i=0; i<sz; i++) { m->Wa[i]=rng_range(&rng,-le,le); m->Wb[i]=rng_range(&rng,-le,le); m->Wout[i]=rng_range(&rng,-lo,lo); }
}
static void free_mlp1(MLP1 *m) {
    free(m->Wa); free(m->Wb); free(m->Wout); free(m->dWa); free(m->dWb); free(m->dWout);
    free(m->mWa); free(m->mWb); free(m->mWout); free(m->vWa); free(m->vWb); free(m->vWout);
    free(m->Z1); free(m->H1); free(m->dH1); free(m->Logits); free(m->dLogits);
    free(m->sample_loss); free(m->abuf);
}
static void mlp1_fwd(MLP1 *m, ActMode act, const int *a, const int *b, const int *y, int N,
                     int grad, int want_sl, double *acc_out) {
    int V=m->V, H=m->H;
    for (int n=0; n<N; n++) {
        const float *wa=m->Wa+(size_t)a[n]*H, *wb=m->Wb+(size_t)b[n]*H;
        float *z=m->Z1+(size_t)n*H, *h=m->H1+(size_t)n*H;
        for (int j=0; j<H; j++) { float v=wa[j]+wb[j]; z[j]=v; h[j]=act_fwd(act,v); }
    }
    cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasNoTrans,N,V,H,1.f,m->H1,H,m->Wout,V,0.f,m->Logits,V);
    int ok=0; double invN=1.0/N; float invNf=(float)invN, exps[MAX_V];
    for (int n=0; n<N; n++) {
        const float *r=m->Logits+(size_t)n*V; float mx=r[0]; int am=0;
        for (int c=1; c<V; c++) if (r[c]>mx) { mx=r[c]; am=c; }
        if (am==y[n]) ok++;
        if (grad || want_sl) {
            double se=0; for (int c=0; c<V; c++) { float e=expf(r[c]-mx); exps[c]=e; se+=e; }
            if (grad) { float is=(float)(invN/se), *dr=m->dLogits+(size_t)n*V; for (int c=0; c<V; c++) dr[c]=exps[c]*is; dr[y[n]]-=invNf; }
            if (want_sl) { double zy=r[y[n]], so=0; for (int c=0; c<V; c++) if (c!=y[n]) so+=exp((double)r[c]-zy); m->sample_loss[n]=log1p(so); }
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
        for (int j=0; j<H; j++) { float dz=act_bwd(act,z[j],dh[j]); dwa[j]+=dz; dwb[j]+=dz; }
    }
    float *ps[3]={m->Wa,m->Wb,m->Wout}; const float *gs[3]={m->dWa,m->dWb,m->dWout};
    double *ms[3]={m->mWa,m->mWb,m->mWout}, *vs[3]={m->vWa,m->vWb,m->vWout};
    double bc1=1.0-pow(0.9,step), bc2=1.0-pow(0.98,step), dec=1.0-lr*wd;
    for (int p=0; p<3; p++) {
        float *W=ps[p]; const float *G=gs[p]; double *M=ms[p], *VV=vs[p];
        for (size_t i=0; i<sz; i++) {
            double g=G[i]; M[i]=0.9*M[i]+0.1*g; VV[i]=0.98*VV[i]+0.02*g*g;
            W[i]=(float)(W[i]*dec - lr*(M[i]/bc1)/(sqrt(VV[i]/bc2)+1e-8));
        }
    }
}

/* ---------- Dense 1-Layer MLP (for Exp 8C-2 Gaussian Clusters) ---------- */

typedef struct {
    int Din, H, C, max_N;
    float *P[4], *gP[4]; double *mP[4], *vP[4]; size_t szP[4]; /* W1, b1, W2, b2 */
    float *Z1, *H1, *Logits, *dLogits, *dH1, *dZ1;
    double *sample_loss; ScorePair *abuf;
} DenseMLP;

static void init_dmlp(DenseMLP *m, int Din, int H, int C, int max_N, uint64_t seed) {
    memset(m,0,sizeof(*m)); m->Din=Din; m->H=H; m->C=C; m->max_N=max_N;
    m->szP[0]=(size_t)Din*H; m->szP[1]=(size_t)H; m->szP[2]=(size_t)H*C; m->szP[3]=(size_t)C;
    for (int i=0; i<4; i++) {
        m->P[i]=calloc(m->szP[i],4); m->gP[i]=malloc(m->szP[i]*4);
        m->mP[i]=calloc(m->szP[i],8); m->vP[i]=calloc(m->szP[i],8);
    }
    Rng rng; rng_seed(&rng, seed);
    float s1=1.f/sqrtf((float)Din), s2=1.f/sqrtf((float)H);
    for (size_t i=0; i<m->szP[0]; i++) m->P[0][i]=rng_normal(&rng, s1);
    for (size_t i=0; i<m->szP[2]; i++) m->P[2][i]=rng_normal(&rng, s2);
    m->Z1=malloc((size_t)max_N*H*4); m->H1=malloc((size_t)max_N*H*4);
    m->Logits=malloc((size_t)max_N*C*4); m->dLogits=malloc((size_t)max_N*C*4);
    m->dH1=malloc((size_t)max_N*H*4); m->dZ1=malloc((size_t)max_N*H*4);
    m->sample_loss=malloc((size_t)max_N*8); m->abuf=malloc((size_t)max_N*sizeof(ScorePair));
}
static void free_dmlp(DenseMLP *m) {
    for (int i=0; i<4; i++) { free(m->P[i]); free(m->gP[i]); free(m->mP[i]); free(m->vP[i]); }
    free(m->Z1); free(m->H1); free(m->Logits); free(m->dLogits); free(m->dH1); free(m->dZ1);
    free(m->sample_loss); free(m->abuf);
}
static void dmlp_fwd(DenseMLP *m, ActMode act, const float *X, const int *y, int N, int grad, int want_sl, double *acc_out) {
    int H=m->H, C=m->C;
    cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasNoTrans,N,H,m->Din,1.f,X,m->Din,m->P[0],H,0.f,m->Z1,H);
    for (int n=0; n<N; n++) for (int j=0; j<H; j++) { float z=m->Z1[n*H+j]+m->P[1][j]; m->Z1[n*H+j]=z; m->H1[n*H+j]=act_fwd(act,z); }
    cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasNoTrans,N,C,H,1.f,m->H1,H,m->P[2],C,0.f,m->Logits,C);
    int ok=0; double invN=1.0/N; float invNf=(float)invN, exps[32];
    for (int n=0; n<N; n++) {
        float *r=m->Logits+(size_t)n*C; for (int c=0; c<C; c++) r[c]+=m->P[3][c];
        float mx=r[0]; int am=0; for (int c=1; c<C; c++) if (r[c]>mx) { mx=r[c]; am=c; }
        if (am==y[n]) ok++;
        if (grad || want_sl) {
            double se=0; for (int c=0; c<C; c++) { float e=expf(r[c]-mx); exps[c]=e; se+=e; }
            if (grad) { float is=(float)(invN/se), *dr=m->dLogits+(size_t)n*C; for (int c=0; c<C; c++) dr[c]=exps[c]*is; dr[y[n]]-=invNf; }
            if (want_sl) { double zy=r[y[n]], so=0; for (int c=0; c<C; c++) if (c!=y[n]) so+=exp((double)r[c]-zy); m->sample_loss[n]=log1p(so); }
        }
    }
    if (acc_out) *acc_out=(double)ok*invN;
}
static void dmlp_bwd_step(DenseMLP *m, ActMode act, const float *X, int N, int step, double lr, double wd) {
    int Din=m->Din, H=m->H, C=m->C;
    cblas_sgemm(CblasRowMajor,CblasTrans,CblasNoTrans,H,C,N,1.f,m->H1,H,m->dLogits,C,0.f,m->gP[2],C);
    memset(m->gP[3],0,(size_t)C*4); for (int n=0; n<N; n++) for (int c=0; c<C; c++) m->gP[3][c]+=m->dLogits[n*C+c];
    cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasTrans,N,H,C,1.f,m->dLogits,C,m->P[2],C,0.f,m->dH1,H);
    memset(m->gP[1],0,(size_t)H*4);
    for (int n=0; n<N; n++) for (int j=0; j<H; j++) { float dz=act_bwd(act,m->Z1[n*H+j],m->dH1[n*H+j]); m->dZ1[n*H+j]=dz; m->gP[1][j]+=dz; }
    cblas_sgemm(CblasRowMajor,CblasTrans,CblasNoTrans,Din,H,N,1.f,X,Din,m->dZ1,H,0.f,m->gP[0],H);
    if (step>0) {
        double bc1=1.0-pow(0.9,step), bc2=1.0-pow(0.98,step);
        for (int p=0; p<4; p++) {
            double dec=(p==0||p==2)?(1.0-lr*wd):1.0;
            for (size_t i=0; i<m->szP[p]; i++) {
                double g=m->gP[p][i]; m->mP[p][i]=0.9*m->mP[p][i]+0.1*g; m->vP[p][i]=0.98*m->vP[p][i]+0.02*g*g;
                m->P[p][i]=(float)(m->P[p][i]*dec - lr*(m->mP[p][i]/bc1)/(sqrt(m->vP[p][i]/bc2)+1e-8));
            }
        }
    }
}
static double dmlp_ref_loss(ActMode act, int Din, int H, int C, int N, const float *X, const int *y, double *const Pd[4]) {
    double tot=0;
    for (int n=0; n<N; n++) {
        double h[16], lg[8], mx=-1e30;
        for (int j=0; j<H; j++) { double z=Pd[1][j]; for (int d=0; d<Din; d++) z+=X[n*Din+d]*Pd[0][d*H+j]; h[j]=act_fwd_d(act,z); }
        for (int c=0; c<C; c++) { double z=Pd[3][c]; for (int j=0; j<H; j++) z+=h[j]*Pd[2][j*C+c]; lg[c]=z; if(z>mx)mx=z; }
        double se=0; for (int c=0; c<C; c++) se+=exp(lg[c]-mx);
        tot+=-(lg[y[n]]-mx-log(se));
    }
    return tot/N;
}
static void self_check_dmlp(void) {
    const int Din=4, H=6, C=3, N=5;
    DenseMLP m; init_dmlp(&m, Din, H, C, N, 888ULL);
    Rng rng; rng_seed(&rng, 777ULL); float X[20]; int y[5]={0,2,1,2,0};
    for (int i=0; i<20; i++) X[i]=rng_normal(&rng,1.f);
    double *Pd[4]; for (int p=0; p<4; p++) { Pd[p]=malloc(m.szP[p]*8); for (size_t i=0; i<m.szP[p]; i++) Pd[p][i]=m.P[p][i]; }
    dmlp_fwd(&m, ACT_GELU_EVEN, X, y, N, 1, 0, NULL);
    dmlp_bwd_step(&m, ACT_GELU_EVEN, X, N, 0, 0, 0);
    double eps=1e-6, gmax=0;
    for (int p=0; p<4; p++) for (size_t i=0; i<m.szP[p]; i++) {
        double o=Pd[p][i];
        Pd[p][i]=o+eps; double lp=dmlp_ref_loss(ACT_GELU_EVEN,Din,H,C,N,X,y,Pd);
        Pd[p][i]=o-eps; double lm=dmlp_ref_loss(ACT_GELU_EVEN,Din,H,C,N,X,y,Pd);
        Pd[p][i]=o; double e=fabs((lp-lm)/(2*eps)-(double)m.gP[p][i]); if(e>gmax)gmax=e;
    }
    for (int p=0; p<4; p++) free(Pd[p]);
    free_dmlp(&m); assert(gmax<1e-4);
    printf("[ok] DenseMLP(GELU_even) 4-tensor finite-diff grad check passed (max_abs_err=%.2e).\n", gmax);
}

/* ---------- Generic Metrics Summary ---------- */

typedef struct {
    double tc, pf, pt, te, au, rank, te_zg, cl_zg, po_zg, po_tzg;
} EvalRes;

static void score_logits(const float *Lg_tr, const Dataset *ds, const double *sl, ScorePair *ab,
                         const float *Lg_te, double te_acc, EvalRes *r) {
    int V=ds->V, nc=0, np=0, cok=0, pf=0, pt=0; double cz=0, pz=0, ptz=0;
    for (int n=0; n<ds->N_train; n++) {
        const float *row=Lg_tr+(size_t)n*V; float mx=row[0]; int am=0; double sm=0;
        for (int c=0; c<V; c++) { sm+=row[c]; if (row[c]>mx) { mx=row[c]; am=c; } }
        double rm=sm/V;
        if (ds->is_poison[n]) {
            np++; if (am==ds->y_tr_obs[n]) pf++; if (am==ds->y_tr_true[n]) pt++;
            pz+=row[ds->y_tr_obs[n]]-rm; ptz+=row[ds->y_tr_true[n]]-rm;
        } else {
            nc++; if (am==ds->y_tr_true[n]) cok++;
            cz+=row[ds->y_tr_true[n]]-rm;
        }
    }
    r->tc=nc?(double)cok/nc:0; r->pf=np?(double)pf/np:0; r->pt=np?(double)pt/np:0;
    r->au=(nc&&np)?compute_auroc(sl,ds->is_poison,ds->N_train,ab):0.5;
    r->cl_zg=nc?cz/nc:0; r->po_zg=np?pz/np:0; r->po_tzg=np?ptz/np:0;
    r->te=te_acc;
    double rs=0, tz=0;
    for (int n=0; n<ds->N_test; n++) {
        const float *row=Lg_te+(size_t)n*V; double sm=0; for (int c=0; c<V; c++) sm+=row[c];
        float zt=row[ds->y_te[n]]; tz+=zt-sm/V;
        int gr=0; for (int c=0; c<V; c++) if (c!=ds->y_te[n] && row[c]>zt) gr++;
        rs+=(double)(gr+1);
    }
    r->rank=rs/ds->N_test; r->te_zg=tz/ds->N_test;
}

/* ---------- Globals & Threading ---------- */

static GroupSpec g_s5, g_a5;
static DFT59 g_dft;
static RandProj g_ra5_25, g_ra5_16, g_ra5_9;
typedef void (*JobFn)(void *);
typedef struct { JobFn fn; void *ctx; } Task;
static void *th_wrap(void *p) { Task *t=(Task *)p; t->fn(t->ctx); return NULL; }
static void run_tasks(Task *tk, int n) {
    int off=0;
    while (off<n) {
        int ch=n-off; if (ch>MAX_THREADS) ch=MAX_THREADS;
        pthread_t th[MAX_THREADS];
        for (int i=0; i<ch; i++) assert(pthread_create(&th[i],NULL,th_wrap,&tk[off+i])==0);
        for (int i=0; i<ch; i++) pthread_join(th[i],NULL);
        off+=ch;
    }
}

/* ---------- Job Structs ---------- */

typedef struct {
    int ds_mode, H, ep; ActMode act; double lr, wd, eta; uint64_t seed; EvalRes res;
} JMLP;
static void run_jmlp(void *p) {
    JMLP *j=(JMLP *)p;
    Dataset ds; init_pair_ds(&ds, &g_a5, j->ds_mode, 0.50, j->eta, j->seed);
    MLP1 m; init_mlp1(&m, ds.V, j->H, ds.N_test>ds.N_train?ds.N_test:ds.N_train, j->seed+314159ULL);
    for (int ep=1; ep<=j->ep; ep++) {
        mlp1_fwd(&m, j->act, ds.a_tr, ds.b_tr, ds.y_tr_obs, ds.N_train, 1, 0, NULL);
        mlp1_step(&m, j->act, ds.a_tr, ds.b_tr, ds.N_train, ep, j->lr, j->wd);
    }
    float *Lg_tr=malloc((size_t)ds.N_train*ds.V*4);
    mlp1_fwd(&m, j->act, ds.a_tr, ds.b_tr, ds.y_tr_obs, ds.N_train, 0, 1, NULL);
    memcpy(Lg_tr, m.Logits, (size_t)ds.N_train*ds.V*4);
    double te=0; mlp1_fwd(&m, j->act, ds.a_te, ds.b_te, ds.y_te, ds.N_test, 0, 0, &te);
    score_logits(Lg_tr, &ds, m.sample_loss, m.abuf, m.Logits, te, &j->res);
    free(Lg_tr); free_mlp1(&m); free_ds(&ds);
}

typedef struct {
    TFArch arch; ActMode act; int D, M, ep; double lr, wd, eta; uint64_t seed; EvalRes res;
} JTF;
static void run_jtf(void *p) {
    JTF *j=(JTF *)p;
    Dataset ds; init_pair_ds(&ds, NULL, 1, 0.50, j->eta, j->seed);
    TFMod tf; init_tfmod(&tf, j->arch, j->act, P59, j->D, 4, j->M, ds.N_test>ds.N_train?ds.N_test:ds.N_train, j->seed+271828ULL);
    for (int ep=1; ep<=j->ep; ep++) {
        tfmod_fwd(&tf, tf.P[0], tf.P[8], ds.a_tr, ds.b_tr, ds.y_tr_obs, ds.N_train, 1, 0, NULL);
        tfmod_bwd_grads(&tf, ds.a_tr, ds.b_tr, ds.N_train);
        tfmod_adamw_step(&tf, ep, j->lr, j->wd);
    }
    float *Lg_tr=malloc((size_t)ds.N_train*P59*4);
    tfmod_fwd(&tf, tf.P[0], tf.P[8], ds.a_tr, ds.b_tr, ds.y_tr_obs, ds.N_train, 0, 1, NULL);
    memcpy(Lg_tr, tf.Logits, (size_t)ds.N_train*P59*4);
    double te=0; tfmod_fwd(&tf, tf.P[0], tf.P[8], ds.a_te, ds.b_te, ds.y_te, ds.N_test, 0, 0, &te);
    score_logits(Lg_tr, &ds, tf.sample_loss, tf.abuf, tf.Logits, te, &j->res);
    free(Lg_tr); free_tfmod(&tf); free_ds(&ds);
}

typedef struct {
    ActMode act; double wd, eta; uint64_t seed; EvalRes res;
} JDMLP;
static void run_jdmlp(void *p) {
    JDMLP *j=(JDMLP *)p;
    DenseDS ds; init_gauss_clusters(&ds, 20, 10, 2000, 2000, j->eta, j->seed);
    DenseMLP m; init_dmlp(&m, 20, 128, 10, 2000, j->seed+161803ULL);
    for (int ep=1; ep<=1500; ep++) {
        dmlp_fwd(&m, j->act, ds.X_tr, ds.y_tr_obs, ds.N_train, 1, 0, NULL);
        dmlp_bwd_step(&m, j->act, ds.X_tr, ds.N_train, ep, 0.01, j->wd);
    }
    float *Lg_tr=malloc((size_t)ds.N_train*ds.C*4);
    dmlp_fwd(&m, j->act, ds.X_tr, ds.y_tr_obs, ds.N_train, 0, 1, NULL);
    memcpy(Lg_tr, m.Logits, (size_t)ds.N_train*ds.C*4);
    double te=0; dmlp_fwd(&m, j->act, ds.X_te, ds.y_te, ds.N_test, 0, 0, &te);
    int C=ds.C, nc=0, np=0, cok=0, pf=0, pt=0; double cz=0, pz=0, ptz=0;
    for (int n=0; n<ds.N_train; n++) {
        const float *r=Lg_tr+(size_t)n*C; float mx=r[0]; int am=0; double sm=0;
        for (int c=0; c<C; c++) { sm+=r[c]; if (r[c]>mx) { mx=r[c]; am=c; } }
        double rm=sm/C;
        if (ds.is_poison[n]) { np++; if (am==ds.y_tr_obs[n]) pf++; if (am==ds.y_tr_true[n]) pt++; pz+=r[ds.y_tr_obs[n]]-rm; ptz+=r[ds.y_tr_true[n]]-rm; }
        else { nc++; if (am==ds.y_tr_true[n]) cok++; cz+=r[ds.y_tr_true[n]]-rm; }
    }
    j->res.tc=nc?(double)cok/nc:0; j->res.pf=np?(double)pf/np:0; j->res.pt=np?(double)pt/np:0;
    j->res.au=(nc&&np)?compute_auroc(m.sample_loss,ds.is_poison,ds.N_train,m.abuf):0.5;
    j->res.cl_zg=nc?cz/nc:0; j->res.po_zg=np?pz/np:0; j->res.po_tzg=np?ptz/np:0;
    j->res.te=te;
    double rs=0, tz=0;
    for (int n=0; n<ds.N_test; n++) {
        const float *r=m.Logits+(size_t)n*C; double sm=0; for (int c=0; c<C; c++) sm+=r[c];
        float zt=r[ds.y_te[n]]; tz+=zt-sm/C; int gr=0; for (int c=0; c<C; c++) if (c!=ds.y_te[n] && r[c]>zt) gr++; rs+=gr+1;
    }
    j->res.rank=rs/ds.N_test; j->res.te_zg=tz/ds.N_test;
    free(Lg_tr); free_dmlp(&m); free_dds(&ds);
}

/* ---------- Pre-RMSNorm A_5 Diagnostics & Online Auto-Cast (Exp 8D) ---------- */

static void a5_drop_mask(TFMod *t, const int *keep) {
    int D=t->D; double *C=malloc((size_t)V_A5*D*8);
    pw_transform(&g_a5, t->P[0], D, 0, C); pw_project(&g_a5, C, D, keep, 0, t->P[0]);
    pw_transform(&g_a5, t->P[8], D, 1, C); pw_project(&g_a5, C, D, keep, 1, t->P[8]);
    free(C);
}
static void a5_diag(TFMod *t, const Dataset *ds, int want_loo, int *auto_r, double r1[4], double en[4], double dl[4], double *base_te) {
    int D=t->D; size_t sz=(size_t)V_A5*D; double *Ce=malloc(sz*8), *Cu=malloc(sz*8);
    pw_transform(&g_a5, t->P[0], D, 0, Ce); pw_transform(&g_a5, t->P[8], D, 1, Cu);
    double ee[5]={0}, eu[5]={0}, te=0, tu=0, min_r1=2.0; int br=4;
    for (int r=1; r<5; r++) {
        int d=g_a5.dims[r], off=g_a5.off[r], dd=d*d;
        for (int i=off*D; i<(off+dd)*D; i++) { ee[r]+=Ce[i]*Ce[i]; eu[r]+=Cu[i]*Cu[i]; }
        te+=ee[r]; tu+=eu[r];
        double r1n=0, r1d=0, M[36], sv[6], u[6], v[6];
        for (int j=0; j<D; j++) {
            double ej=0; for (int k=0; k<dd; k++) { double x=Ce[(off+k)*D+j]; M[k]=x; ej+=x*x; }
            if (ej>1e-18) { top_svd(d,M,sv,u,v); r1n+=sv[0]*sv[0]; r1d+=ej; }
        }
        r1[r-1]=r1d>0?r1n/r1d:0;
        if (r1[r-1]<min_r1) { min_r1=r1[r-1]; br=r; }
    }
    *auto_r=br;
    for (int r=1; r<5; r++) en[r-1]=0.5*((te>0?ee[r]/te:0)+(tu>0?eu[r]/tu:0));
    if (want_loo) {
        tfmod_fwd(t, t->P[0], t->P[8], ds->a_te, ds->b_te, ds->y_te, ds->N_test, 0, 0, base_te);
        float *WEp=malloc((size_t)(V_A5+1)*D*4), *WUp=malloc(sz*4);
        memcpy(WEp+(size_t)V_A5*D, t->P[0]+(size_t)V_A5*D, (size_t)D*4);
        for (int r=1; r<5; r++) {
            int keep[5]={1,1,1,1,1}; keep[r]=0;
            pw_project(&g_a5, Ce, D, keep, 0, WEp); pw_project(&g_a5, Cu, D, keep, 1, WUp);
            double acc=0; tfmod_fwd(t, WEp, WUp, ds->a_te, ds->b_te, ds->y_te, ds->N_test, 0, 0, &acc);
            dl[r-1]=acc-*base_te;
        }
        free(WEp); free(WUp);
    }
    free(Ce); free(Cu);
}

typedef struct { double lr, wd, te1k, te2k, te25k, dl_r; int t_mem, auto_r; } JCalRms;
static void run_cal_rms(void *p) {
    JCalRms *j=(JCalRms *)p;
    Dataset ds; init_pair_ds(&ds, &g_a5, 0, 0.50, 0.0, 42ULL);
    TFMod tf; init_tfmod(&tf, TF_RMSNORM_SKIP, ACT_RELU, V_A5, 128, 4, 512, ds.N_test>ds.N_train?ds.N_test:ds.N_train, 42ULL);
    j->t_mem=-1;
    for (int ep=1; ep<=2500; ep++) {
        double tr=0;
        tfmod_fwd(&tf, tf.P[0], tf.P[8], ds.a_tr, ds.b_tr, ds.y_tr_obs, ds.N_train, 1, 0, &tr);
        tfmod_bwd_grads(&tf, ds.a_tr, ds.b_tr, ds.N_train);
        tfmod_adamw_step(&tf, ep, j->lr, j->wd);
        if (j->t_mem<0 && ep%100==0 && tr>=0.99) j->t_mem=ep;
        if (ep==1000) tfmod_fwd(&tf, tf.P[0], tf.P[8], ds.a_te, ds.b_te, ds.y_te, ds.N_test, 0, 0, &j->te1k);
        if (ep==2000) { double r1[4],en[4],dl[4]; a5_diag(&tf,&ds,1,&j->auto_r,r1,en,dl,&j->te2k); j->dl_r=dl[j->auto_r-1]; }
        if (ep==2500) tfmod_fwd(&tf, tf.P[0], tf.P[8], ds.a_te, ds.b_te, ds.y_te, ds.N_test, 0, 0, &j->te25k);
    }
    free_tfmod(&tf); free_ds(&ds);
}

typedef struct {
    int t_mem, t_trig, t_end, cast_dur, n_pts, auto_r;
    double lr, wd, base_te, r1[4], en_init[4], dl[4]; uint64_t seed;
    double te[4][MAX_PTS], en[4][MAX_PTS];
} J8D;
typedef struct { const J8D *par; const TFMod *base; const Dataset *ds; int br; double te_o[MAX_PTS], en_o[MAX_PTS]; } J8DBr;
static void run_8d_br(void *p) {
    J8DBr *b=(J8DBr *)p; const J8D *j=b->par; const Dataset *ds=b->ds;
    TFMod tf; init_tfmod(&tf, TF_RMSNORM_SKIP, ACT_RELU, V_A5, 128, 4, 512, ds->N_test>ds->N_train?ds->N_test:ds->N_train, j->seed);
    clone_tfmod(b->base, &tf);
    int rs=j->auto_r, keep[5]={1,1,1,1,1}; keep[rs]=0;
    const RandProj *rp=(g_a5.dims[rs]*g_a5.dims[rs]==25)?&g_ra5_25:(g_a5.dims[rs]*g_a5.dims[rs]==16?&g_ra5_16:&g_ra5_9);
    if (b->br==1 || b->br==2) a5_drop_mask(&tf, keep);
    else if (b->br==3) { project_out_rand(rp, tf.P[0], 128, 0); project_out_rand(rp, tf.P[8], 128, 1); }
    double r1t[4], ent[4], dlt[4], bt;
    tfmod_fwd(&tf, tf.P[0], tf.P[8], ds->a_te, ds->b_te, ds->y_te, ds->N_test, 0, 0, &b->te_o[0]);
    a5_diag(&tf, ds, 0, &rs, r1t, ent, dlt, &bt); b->en_o[0]=ent[j->auto_r-1];
    for (int ep=j->t_trig+1; ep<=j->t_end; ep++) {
        tfmod_fwd(&tf, tf.P[0], tf.P[8], ds->a_tr, ds->b_tr, ds->y_tr_obs, ds->N_train, 1, 0, NULL);
        tfmod_bwd_grads(&tf, ds->a_tr, ds->b_tr, ds->N_train);
        tfmod_adamw_step(&tf, ep, j->lr, j->wd);
        if (ep%10==0) {
            if (b->br==2 || (b->br==1 && ep<=j->t_trig+j->cast_dur)) a5_drop_mask(&tf, keep);
            else if (b->br==3) { project_out_rand(rp, tf.P[0], 128, 0); project_out_rand(rp, tf.P[8], 128, 1); }
        }
        if ((ep-j->t_trig)%250==0) {
            int k=(ep-j->t_trig)/250;
            if (k<j->n_pts) {
                tfmod_fwd(&tf, tf.P[0], tf.P[8], ds->a_te, ds->b_te, ds->y_te, ds->N_test, 0, 0, &b->te_o[k]);
                a5_diag(&tf, ds, 0, &rs, r1t, ent, dlt, &bt); b->en_o[k]=ent[j->auto_r-1];
            }
        }
    }
    free_tfmod(&tf);
}

/* ---------- JSON Helpers ---------- */

static void write_eval_json(FILE *f, const EvalRes *r) {
    fprintf(f, "\"tc\":%.4f,\"pf\":%.4f,\"pt\":%.4f,\"te\":%.4f,\"au\":%.4f,\"rank\":%.2f,\"te_zg\":%.3f,\"cl_zg\":%.3f,\"po_zg\":%.3f,\"po_tzg\":%.3f",
            r->tc,r->pf,r->pt,r->te,r->au,r->rank,r->te_zg,r->cl_zg,r->po_zg,r->po_tzg);
}
static void write_darr(FILE *f, const double *a, int n, int prec) {
    fprintf(f,"["); for (int i=0; i<n; i++) fprintf(f,"%s%.*f",i?",":"",prec,a[i]); fprintf(f,"]");
}

int main(int argc, char **argv) {
    init_dft59(&g_dft);
    init_s5_and_a5(&g_s5, &g_a5);
    self_check_tfmod(TF_STD_SKIP, ACT_GELU_EVEN);
    self_check_tfmod(TF_NO_SKIP, ACT_ABS);
    self_check_tfmod(TF_RMSNORM_SKIP, ACT_GELU);
    self_check_dmlp();
    init_rand_proj(&g_ra5_25, V_A5, 25, 1003ULL);
    init_rand_proj(&g_ra5_16, V_A5, 16, 1004ULL);
    init_rand_proj(&g_ra5_9,  V_A5,  9, 1005ULL);

    if (argc>=2 && strcmp(argv[1],"--calibrate-inv8")==0) {
        double t0=now_sec();
        /* Cal 1: Transformer mod 59 eta=0.30 */
        JTF jt[14]; Task tk14[14]; int ti=0;
        ActMode std_a[3]={ACT_GELU,ACT_GELU_EVEN,ACT_QUAD}; double wds[2]={1.0,4.0};
        for (int a=0; a<3; a++) for (int w=0; w<2; w++) { jt[ti]=(JTF){TF_STD_SKIP,std_a[a],64,256,3000,0.003,wds[w],0.30,42ULL,{0}}; tk14[ti]=(Task){run_jtf,&jt[ti]}; ti++; }
        for (int ar=1; ar<=2; ar++) for (int a=0; a<2; a++) for (int w=0; w<2; w++) {
            jt[ti]=(JTF){(TFArch)ar,std_a[a],64,256,3000,0.003,wds[w],0.30,42ULL,{0}}; tk14[ti]=(Task){run_jtf,&jt[ti]}; ti++;
        }
        run_tasks(tk14, ti);
        printf("\n=== Cal 1: 1L Transformer mod 59 (D=64, M=256, eta=0.30, 3k ep, seed=42) ===\n");
        printf("arch         | act       | wd  |  tc%%  |  pf%%  |  pt%%  |  te%%  |  au   | rank | te_zg\n");
        for (int i=0; i<ti; i++)
            printf("%-12s | %-9s | %.1f | %5.1f | %5.1f | %5.1f | %5.1f | %.3f | %4.1f | %+5.2f\n",
                   ARCH_NAMES[jt[i].arch], ACT_NAMES[jt[i].act], jt[i].wd,
                   jt[i].res.tc*100, jt[i].res.pf*100, jt[i].res.pt*100, jt[i].res.te*100,
                   jt[i].res.au, jt[i].res.rank, jt[i].res.te_zg);

        /* Cal 2: Pre-RMSNorm A_5 Transformer */
        JCalRms jr[4]; Task tk4[4]; double lrs[2]={0.001,0.003}, rwds[2]={1.0,2.0}; ti=0;
        for (int li=0; li<2; li++) for (int wi=0; wi<2; wi++) { jr[ti]=(JCalRms){lrs[li],rwds[wi],0,0,0,0,0,0}; tk4[ti]=(Task){run_cal_rms,&jr[ti]}; ti++; }
        run_tasks(tk4, 4);
        printf("\n=== Cal 2: Pre-RMSNorm A_5 Transformer (D=128, M=512, 2.5k ep, seed=42) ===\n");
        for (int i=0; i<4; i++)
            printf("lr=%.3f wd=%.1f | t_mem=%4d te@1k=%5.1f%% te@2k=%5.1f%% te@2.5k=%5.1f%% raw=r%d(d=%+.1fp)\n",
                   jr[i].lr, jr[i].wd, jr[i].t_mem, jr[i].te1k*100, jr[i].te2k*100, jr[i].te25k*100, jr[i].auto_r, jr[i].dl_r*100);

        /* Cal 3: A_5 1L MLP preview */
        JMLP jm[6]; Task tk6[6]; ActMode a5a[6]={ACT_RELU,ACT_ABS,ACT_GELU,ACT_GELU_EVEN,ACT_QUAD,ACT_QUAD_LIN1};
        for (int i=0; i<6; i++) { jm[i]=(JMLP){0,192,3500,a5a[i],0.01,4.0,0.20,42ULL,{0}}; tk6[i]=(Task){run_jmlp,&jm[i]}; }
        run_tasks(tk6, 6);
        printf("\n=== Cal 3: A_5 1L MLP (H=192, eta=0.20, wd=4.0, 3.5k ep, seed=42) ===\n");
        for (int i=0; i<6; i++)
            printf("%-9s | tc=%5.1f%% pf=%5.1f%% pt=%5.1f%% te=%5.1f%% au=%.3f rnk=%4.1f te_zg=%+5.2f\n",
                   ACT_NAMES[a5a[i]], jm[i].res.tc*100, jm[i].res.pf*100, jm[i].res.pt*100, jm[i].res.te*100,
                   jm[i].res.au, jm[i].res.rank, jm[i].res.te_zg);

        /* Cal 4: Gaussian Clusters preview */
        JDMLP jd[12]; Task tk12[12]; ActMode ga[6]={ACT_LINEAR,ACT_RELU,ACT_ABS,ACT_GELU,ACT_GELU_EVEN,ACT_QUAD}; ti=0;
        double gwds[2]={0.1,1.0};
        for (int wi=0; wi<2; wi++) for (int i=0; i<6; i++) { jd[ti]=(JDMLP){ga[i],gwds[wi],0.30,42ULL,{0}}; tk12[ti]=(Task){run_jdmlp,&jd[ti]}; ti++; }
        run_tasks(tk12, 12);
        printf("\n=== Cal 4: Gaussian Clusters R^20->10 (eta=0.30, 1.5k ep, seed=42) ===\n");
        for (int i=0; i<12; i++)
            printf("wd=%.1f %-9s | tc=%5.1f%% pf=%5.1f%% pt=%5.1f%% te=%5.1f%% au=%.3f rnk=%.2f\n",
                   jd[i].wd, ACT_NAMES[jd[i].act], jd[i].res.tc*100, jd[i].res.pf*100, jd[i].res.pt*100, jd[i].res.te*100, jd[i].res.au, jd[i].res.rank);
        printf("Calibration done in %.2fs\n", now_sec()-t0);
        return 0;
    }

    if (argc>=2 && strcmp(argv[1],"--run-all")==0) {
        double tf_wd_lo = (argc>=3)?atof(argv[2]):1.0;
        double tf_wd_hi = (argc>=4)?atof(argv[3]):4.0;
        double rms_lr   = (argc>=5)?atof(argv[4]):0.003;
        double rms_wd   = (argc>=6)?atof(argv[5]):1.0;
        int rms_delay   = (argc>=7)?atoi(argv[6]):1000;
        double t_all=now_sec();
        printf("Running Investigation #8: tf_wd={%.1f,%.1f} rms_a5=(lr=%.3f,wd=%.1f,delay=%d)\n",
               tf_wd_lo, tf_wd_hi, rms_lr, rms_wd, rms_delay);

        /* Exp 8A: A_5 1L MLP (21 clean + 57 poisoned = 78 runs) */
        double t0=now_sec();
        JMLP *a5_c=calloc(21,sizeof(JMLP)), *a5_p=calloc(57,sizeof(JMLP));
        Task tk78[78]; int ci=0, pi=0, ti=0;
        for (int a=0; a<7; a++) for (int s=0; s<3; s++) {
            a5_c[ci]=(JMLP){0,192,3500,(ActMode)a,0.01,4.0,0.0,42ULL+(uint64_t)s,{0}};
            tk78[ti++]=(Task){run_jmlp,&a5_c[ci++]};
        }
        ActMode p_acts[6]={ACT_RELU,ACT_ABS,ACT_GELU,ACT_GELU_EVEN,ACT_QUAD,ACT_QUAD_LIN1};
        double a_wds[3]={1.0,2.5,4.0};
        for (int ai=0; ai<6; ai++) for (int wi=0; wi<3; wi++) for (int s=0; s<3; s++) {
            a5_p[pi]=(JMLP){0,192,3500,p_acts[ai],0.01,a_wds[wi],0.20,42ULL+(uint64_t)s,{0}};
            tk78[ti++]=(Task){run_jmlp,&a5_p[pi++]};
        }
        for (int s=0; s<3; s++) {
            a5_p[pi]=(JMLP){0,192,3500,ACT_LINEAR,0.01,4.0,0.20,42ULL+(uint64_t)s,{0}};
            tk78[ti++]=(Task){run_jmlp,&a5_p[pi++]};
        }
        run_tasks(tk78, ti);
        printf("[Exp 8A] 78 A_5 MLP runs done in %.2fs\n", now_sec()-t0);

        /* Exp 8B: 1L Transformer mod 59 under poison (90 pois + 18 clean = 108 runs) */
        t0=now_sec();
        JTF *tf_p=calloc(90,sizeof(JTF)), *tf_c=calloc(18,sizeof(JTF));
        Task tk108[108]; int tpi=0, tci=0; ti=0;
        ActMode tfa[5]={ACT_RELU,ACT_ABS,ACT_GELU,ACT_GELU_EVEN,ACT_QUAD};
        double twds[2]={tf_wd_lo,tf_wd_hi};
        for (int ar=0; ar<3; ar++) for (int ai=0; ai<5; ai++) for (int wi=0; wi<2; wi++) for (int s=0; s<3; s++) {
            tf_p[tpi]=(JTF){(TFArch)ar,tfa[ai],64,256,4000,0.003,twds[wi],0.30,42ULL+(uint64_t)s,{0}};
            tk108[ti++]=(Task){run_jtf,&tf_p[tpi++]};
        }
        ActMode tca[2]={ACT_GELU,ACT_GELU_EVEN};
        for (int ar=0; ar<3; ar++) for (int ai=0; ai<2; ai++) for (int s=0; s<3; s++) {
            tf_c[tci]=(JTF){(TFArch)ar,tca[ai],64,256,4000,0.003,tf_wd_hi,0.0,42ULL+(uint64_t)s,{0}};
            tk108[ti++]=(Task){run_jtf,&tf_c[tci++]};
        }
        run_tasks(tk108, ti);
        printf("[Exp 8B] 108 Transformer mod-59 runs done in %.2fs\n", now_sec()-t0);

        /* Exp 8C: Non-Latin-square boundaries (36 + 36 = 72 runs) */
        t0=now_sec();
        JMLP *sq=calloc(36,sizeof(JMLP)); JDMLP *gc=calloc(36,sizeof(JDMLP));
        Task tk72[72]; int si=0, gi=0; ti=0;
        ActMode ba[6]={ACT_LINEAR,ACT_RELU,ACT_ABS,ACT_GELU,ACT_GELU_EVEN,ACT_QUAD};
        double swds[2]={1.0,4.0}, gwds[2]={0.1,1.0};
        for (int ai=0; ai<6; ai++) for (int wi=0; wi<2; wi++) for (int s=0; s<3; s++) {
            sq[si]=(JMLP){2,128,5000,ba[ai],0.01,swds[wi],0.30,42ULL+(uint64_t)s,{0}};
            tk72[ti++]=(Task){run_jmlp,&sq[si++]};
        }
        for (int ai=0; ai<6; ai++) for (int wi=0; wi<2; wi++) for (int s=0; s<3; s++) {
            gc[gi]=(JDMLP){ba[ai],gwds[wi],0.30,42ULL+(uint64_t)s,{0}};
            tk72[ti++]=(Task){run_jdmlp,&gc[gi++]};
        }
        run_tasks(tk72, ti);
        printf("[Exp 8C] 72 non-Latin-square boundary runs done in %.2fs\n", now_sec()-t0);

        /* Exp 8D: Pre-RMSNorm A_5 Transformer Online Auto-Cast (3 seeds) */
        t0=now_sec();
        J8D r8[3];
        for (int s=0; s<3; s++) {
            J8D *j=&r8[s]; memset(j,0,sizeof(*j));
            j->seed=42ULL+(uint64_t)s; j->lr=rms_lr; j->wd=rms_wd; j->t_end=5000; j->cast_dur=1500;
            j->t_mem=-1; j->t_trig=2500;
            Dataset ds; init_pair_ds(&ds, &g_a5, 0, 0.50, 0.0, j->seed);
            TFMod base; init_tfmod(&base, TF_RMSNORM_SKIP, ACT_RELU, V_A5, 128, 4, 512, ds.N_test>ds.N_train?ds.N_test:ds.N_train, j->seed);
            for (int ep=1; ep<=2500; ep++) {
                double tr=0;
                tfmod_fwd(&base, base.P[0], base.P[8], ds.a_tr, ds.b_tr, ds.y_tr_obs, ds.N_train, 1, 0, &tr);
                tfmod_bwd_grads(&base, ds.a_tr, ds.b_tr, ds.N_train);
                tfmod_adamw_step(&base, ep, j->lr, j->wd);
                if (j->t_mem<0 && ep%100==0 && tr>=0.99) {
                    j->t_mem=ep; int tt=((ep+rms_delay+50)/100)*100;
                    if (tt<800) tt=800; if (tt>2500) tt=2500; j->t_trig=tt;
                }
                if (j->t_mem>=0 && ep==j->t_trig) break;
            }
            a5_diag(&base, &ds, 1, &j->auto_r, j->r1, j->en_init, j->dl, &j->base_te);
            j->n_pts=(j->t_end-j->t_trig)/250+1;
            J8DBr br[4]; Task tk4[4];
            for (int bi=0; bi<4; bi++) { br[bi]=(J8DBr){j,&base,&ds,bi,{0},{0}}; tk4[bi]=(Task){run_8d_br,&br[bi]}; }
            run_tasks(tk4, 4);
            for (int bi=0; bi<4; bi++) { memcpy(j->te[bi],br[bi].te_o,(size_t)j->n_pts*8); memcpy(j->en[bi],br[bi].en_o,(size_t)j->n_pts*8); }
            printf("  [8D RMSNorm A_5 seed=%llu] t_mem=%d t_trig=%d r*=%d(d=%+.1fp) ctrl=%.1f%% cast=%.1f%% clamp=%.1f%% rand=%.1f%%\n",
                   (unsigned long long)j->seed, j->t_mem, j->t_trig, j->auto_r, j->dl[j->auto_r-1]*100,
                   j->te[0][j->n_pts-1]*100, j->te[1][j->n_pts-1]*100, j->te[2][j->n_pts-1]*100, j->te[3][j->n_pts-1]*100);
            free_tfmod(&base); free_ds(&ds);
        }
        printf("[Exp 8D] Done in %.2fs\n", now_sec()-t0);

        FILE *f=fopen("inv8_results.json","w"); assert(f!=NULL);
        fprintf(f, "{\n\"meta\":{\"tf_wd_lo\":%.2f,\"tf_wd_hi\":%.2f,\"rms_lr\":%.5f,\"rms_wd\":%.2f,\"rms_delay\":%d,\"elapsed\":%.2f,\"a5_names\":[\"IcosA(3D)\",\"IcosB(3D)\",\"Std(4D)\",\"Sym(5D)\"]},\n",
                tf_wd_lo, tf_wd_hi, rms_lr, rms_wd, rms_delay, now_sec()-t_all);
        fprintf(f, "\"exp8a_clean\":[\n");
        for (int i=0; i<21; i++) { fprintf(f,"%s{\"act\":\"%s\",\"wd\":%.2f,\"seed\":%llu,",i?",\n":"",ACT_NAMES[a5_c[i].act],a5_c[i].wd,(unsigned long long)a5_c[i].seed); write_eval_json(f,&a5_c[i].res); fprintf(f,"}"); }
        fprintf(f, "\n],\n\"exp8a_poison\":[\n");
        for (int i=0; i<57; i++) { fprintf(f,"%s{\"act\":\"%s\",\"wd\":%.2f,\"seed\":%llu,",i?",\n":"",ACT_NAMES[a5_p[i].act],a5_p[i].wd,(unsigned long long)a5_p[i].seed); write_eval_json(f,&a5_p[i].res); fprintf(f,"}"); }
        fprintf(f, "\n],\n\"exp8b_poison\":[\n");
        for (int i=0; i<90; i++) { fprintf(f,"%s{\"arch\":\"%s\",\"act\":\"%s\",\"wd\":%.2f,\"seed\":%llu,",i?",\n":"",ARCH_NAMES[tf_p[i].arch],ACT_NAMES[tf_p[i].act],tf_p[i].wd,(unsigned long long)tf_p[i].seed); write_eval_json(f,&tf_p[i].res); fprintf(f,"}"); }
        fprintf(f, "\n],\n\"exp8b_clean\":[\n");
        for (int i=0; i<18; i++) { fprintf(f,"%s{\"arch\":\"%s\",\"act\":\"%s\",\"wd\":%.2f,\"seed\":%llu,",i?",\n":"",ARCH_NAMES[tf_c[i].arch],ACT_NAMES[tf_c[i].act],tf_c[i].wd,(unsigned long long)tf_c[i].seed); write_eval_json(f,&tf_c[i].res); fprintf(f,"}"); }
        fprintf(f, "\n],\n\"exp8c_sqmod\":[\n");
        for (int i=0; i<36; i++) { fprintf(f,"%s{\"act\":\"%s\",\"wd\":%.2f,\"seed\":%llu,",i?",\n":"",ACT_NAMES[sq[i].act],sq[i].wd,(unsigned long long)sq[i].seed); write_eval_json(f,&sq[i].res); fprintf(f,"}"); }
        fprintf(f, "\n],\n\"exp8c_gauss\":[\n");
        for (int i=0; i<36; i++) { fprintf(f,"%s{\"act\":\"%s\",\"wd\":%.2f,\"seed\":%llu,",i?",\n":"",ACT_NAMES[gc[i].act],gc[i].wd,(unsigned long long)gc[i].seed); write_eval_json(f,&gc[i].res); fprintf(f,"}"); }
        fprintf(f, "\n],\n\"exp8d_rmsnorm_a5\":[");
        const char *bn[4]={"ctrl","online_cast","online_clamp","rand_match"};
        for (int s=0; s<3; s++) {
            const J8D *j=&r8[s];
            fprintf(f,"%s{\"seed\":%llu,\"t_mem\":%d,\"t_trig\":%d,\"t_end\":%d,\"auto_r\":%d,\"base_te\":%.4f,\"r1\":",
                    s?",\n":"",(unsigned long long)j->seed,j->t_mem,j->t_trig,j->t_end,j->auto_r,j->base_te);
            write_darr(f,j->r1,4,4); fprintf(f,",\"en_init\":"); write_darr(f,j->en_init,4,4);
            fprintf(f,",\"delta\":"); write_darr(f,j->dl,4,4); fprintf(f,",\"te\":{");
            for (int b=0; b<4; b++) { fprintf(f,"%s\"%s\":",b?",":"",bn[b]); write_darr(f,j->te[b],j->n_pts,4); }
            fprintf(f,"},\"en\":{");
            for (int b=0; b<4; b++) { fprintf(f,"%s\"%s\":",b?",":"",bn[b]); write_darr(f,j->en[b],j->n_pts,4); }
            fprintf(f,"}}");
        }
        fprintf(f, "]\n}\n");
        fclose(f);
        free(a5_c); free(a5_p); free(tf_p); free(tf_c); free(sq); free(gc);
        printf("Wrote inv8_results.json in %.2fs total.\n", now_sec()-t_all);
        return 0;
    }

    printf("Usage:\n  %s --calibrate-inv8\n  %s --run-all [tf_wd_lo tf_wd_hi rms_lr rms_wd rms_delay]\n", argv[0], argv[0]);
    return 1;
}
