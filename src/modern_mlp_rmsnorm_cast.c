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
#define MAX_D 6
#define MAX_THREADS 8
#define MAX_PTS 25

static const int S5_DIMS[N_IRREPS_S5] = {1, 1, 4, 4, 5, 5, 6};
static const int S5_OFF[N_IRREPS_S5]  = {0, 1, 2, 18, 34, 59, 84};
static const int A5_DIMS[N_IRREPS_A5] = {1, 3, 3, 4, 5};
static const int A5_OFF[N_IRREPS_A5]  = {0, 1, 10, 19, 35};

typedef enum { ACT_RELU = 0, ACT_ABS = 1, ACT_GELU = 2, ACT_GELU_EVEN = 3, ACT_QUAD = 4 } ActMode;
static const char *ACT_NAMES[5] = {"relu","abs","gelu","gelu_even","quad"};

typedef enum { GATE_BILINEAR = 0, GATE_SWIGLU = 1, GATE_GEGLU = 2 } GateMode;
static const char *GATE_NAMES[3] = {"bilinear","swiglu","geglu"};

/* ---------- PRNG & Timer ---------- */

typedef struct { uint64_t s[4]; } Rng;
static uint64_t splitmix64(uint64_t *x) {
    uint64_t z=(*x+=0x9e3779b97f4a7c15ULL);
    z=(z^(z>>30))*0xbf58476d1ce4e5b9ULL; z=(z^(z>>27))*0x94d049bb133111ebULL; return z^(z>>31);
}
static void rng_seed(Rng *r, uint64_t s) { for (int i=0; i<4; i++) r->s[i]=splitmix64(&s); }
static uint64_t rotl64(uint64_t x, int k) { return (x<<k)|(x>>(64-k)); }
static uint64_t rng_next(Rng *r) {
    uint64_t res=rotl64(r->s[1]*5ULL,7)*9ULL, t=r->s[1]<<17;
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

/* ---------- Activations & Gates ---------- */

static inline double sigmoid_d(double x) {
    if (x >= 0.0) { double e=exp(-x); return 1.0/(1.0+e); }
    double e=exp(x); return e/(1.0+e);
}
static inline double silu_d(double x) { return x*sigmoid_d(x); }
static inline double silu_grad_d(double x) { double s=sigmoid_d(x); return s*(1.0 + x*(1.0-s)); }
static inline double gelu_d(double x) {
    double u=0.7978845608028654*(x+0.044715*x*x*x); return 0.5*x*(1.0+tanh(u));
}
static inline double gelu_grad_d(double x) {
    double x2=x*x, u=0.7978845608028654*(x+0.044715*x2*x), t=tanh(u);
    return 0.5*(1.0+t)+0.5*x*(1.0-t*t)*0.7978845608028654*(1.0+3.0*0.044715*x2);
}
static inline double act_fwd_d(ActMode act, double x) {
    switch (act) {
        case ACT_RELU:      return x>0?x:0;
        case ACT_ABS:       return fabs(x);
        case ACT_GELU:      return gelu_d(x);
        case ACT_GELU_EVEN: return gelu_d(x)-0.5*x;
        case ACT_QUAD:      return x*x;
    }
    return x;
}
static inline double act_grad_d(ActMode act, double x) {
    switch (act) {
        case ACT_RELU:      return x>0?1.0:0.0;
        case ACT_ABS:       return x>0?1.0:(x<0?-1.0:0.0);
        case ACT_GELU:      return gelu_grad_d(x);
        case ACT_GELU_EVEN: return gelu_grad_d(x)-0.5;
        case ACT_QUAD:      return 2.0*x;
    }
    return 1.0;
}
static inline double gate_fwd_d(GateMode gm, double u) {
    if (gm==GATE_BILINEAR) return u;
    if (gm==GATE_SWIGLU)   return silu_d(u);
    return gelu_d(u);
}
static inline double gate_grad_d(GateMode gm, double u) {
    if (gm==GATE_BILINEAR) return 1.0;
    if (gm==GATE_SWIGLU)   return silu_grad_d(u);
    return gelu_grad_d(u);
}

/* ---------- General Symmetric Jacobi Eigensolver (n <= 64) ---------- */

static void jacobi_eigen_sym_n(int n, const double *A_in, double *evals, double *V_cols) {
    double *A=malloc((size_t)n*n*8), *V=V_cols;
    memcpy(A, A_in, (size_t)n*n*8);
    memset(V, 0, (size_t)n*n*8);
    for (int i=0; i<n; i++) V[i*n+i]=1.0;
    int max_sweeps = (n<=6) ? 80 : 40;
    for (int sw=0; sw<max_sweeps; sw++) {
        double off_max=0;
        for (int p=0; p<n; p++) for (int q=p+1; q<n; q++) if (fabs(A[p*n+q])>off_max) off_max=fabs(A[p*n+q]);
        if (off_max < 1e-12) break;
        double thr = (sw<4) ? (0.2*off_max) : 1e-13;
        for (int p=0; p<n-1; p++) for (int q=p+1; q<n; q++) {
            double apq=A[p*n+q];
            if (fabs(apq) <= thr) continue;
            double diff=A[q*n+q]-A[p*n+p], t;
            if (fabs(apq) < fabs(diff)*1e-15) t=apq/diff;
            else { double phi=diff/(2.0*apq); t=1.0/(fabs(phi)+sqrt(phi*phi+1.0)); if (phi<0) t=-t; }
            double c=1.0/sqrt(1.0+t*t), s=t*c, tau=s/(1.0+c);
            A[p*n+q]=A[q*n+p]=0.0;
            A[p*n+p]-=t*apq; A[q*n+q]+=t*apq;
            for (int r=0; r<n; r++) if (r!=p && r!=q) {
                double arp=A[r*n+p], arq=A[r*n+q];
                A[r*n+p]=A[p*n+r]=arp-s*(arq+tau*arp);
                A[r*n+q]=A[q*n+r]=arq+s*(arp-tau*arq);
            }
            for (int r=0; r<n; r++) {
                double vrp=V[r*n+p], vrq=V[r*n+q];
                V[r*n+p]=vrp-s*(vrq+tau*vrp);
                V[r*n+q]=vrq+s*(vrp-tau*vrq);
            }
        }
    }
    int ord[64]; for (int i=0; i<n; i++) { evals[i]=A[i*n+i]; ord[i]=i; }
    for (int i=1; i<n; i++) {
        int key=ord[i]; double kv=evals[key]; int j=i-1;
        while (j>=0 && evals[ord[j]]<kv) { ord[j+1]=ord[j]; j--; }
        ord[j+1]=key;
    }
    double *tmp_ev=malloc((size_t)n*8), *tmp_V=malloc((size_t)n*n*8);
    for (int i=0; i<n; i++) {
        int c=ord[i]; tmp_ev[i]=evals[c];
        for (int r=0; r<n; r++) tmp_V[r*n+i]=V[r*n+c];
    }
    memcpy(evals, tmp_ev, (size_t)n*8); memcpy(V, tmp_V, (size_t)n*n*8);
    free(tmp_ev); free(tmp_V); free(A);
}
static void self_check_jacobi60(void) {
    const int n=60; Rng rng; rng_seed(&rng, 202609ULL);
    double *B=malloc(n*n*8), *A=malloc(n*n*8), *ev=malloc(n*8), *V=malloc(n*n*8);
    for (int i=0; i<n*n; i++) B[i]=rng_normal(&rng,1.f);
    for (int i=0; i<n; i++) for (int j=i; j<n; j++) {
        double s=0; for (int k=0; k<n; k++) s+=B[i*n+k]*B[j*n+k];
        A[i*n+j]=A[j*n+i]=s;
    }
    jacobi_eigen_sym_n(n, A, ev, V);
    double oe=0, re=0;
    for (int i=0; i<n; i++) for (int j=i; j<n; j++) {
        double s=0, rec=0;
        for (int k=0; k<n; k++) { s+=V[k*n+i]*V[k*n+j]; rec+=V[i*n+k]*ev[k]*V[j*n+k]; }
        double e1=fabs(s-(i==j?1.0:0.0)), e2=fabs(rec-A[i*n+j]);
        if (e1>oe) oe=e1; if (e2>re) re=e2;
    }
    free(B); free(A); free(ev); free(V);
    assert(oe<1e-10 && re<1e-9);
    printf("[ok] General Jacobi 60x60 eigensolver verified (orth=%.1e, rec=%.1e).\n", oe, re);
}
/* (top_svd unused in this program) */

/* ---------- AUROC & Exact 1D Otsu Thresholding ---------- */

typedef struct { double score; int label; } ScorePair;
static int cmp_sp(const void *a, const void *b) {
    double sa=((const ScorePair *)a)->score, sb=((const ScorePair *)b)->score;
    return (sa>sb)-(sa<sb);
}
static int cmp_dbl(const void *a, const void *b) {
    double da=*(const double *)a, db=*(const double *)b; return (da>db)-(da<db);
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
    return (rsum-(double)np*(double)(np+1)*0.5)/((double)np*(double)nn);
}
static double otsu_threshold_log10(const double *losses, int N) {
    double *v=malloc((size_t)N*8), tot=0;
    for (int i=0; i<N; i++) { double l=losses[i]>1e-12?losses[i]:1e-12; v[i]=log10(l); tot+=v[i]; }
    qsort(v, (size_t)N, sizeof(double), cmp_dbl);
    double best_b=-1, best_thr=v[N/2], prefix=0;
    for (int k=1; k<N; k++) {
        prefix+=v[k-1];
        if (v[k]==v[k-1]) continue;
        double w0=(double)k/N, w1=1.0-w0, m0=prefix/k, m1=(tot-prefix)/(N-k);
        double bv=w0*w1*(m0-m1)*(m0-m1);
        if (bv>best_b) { best_b=bv; best_thr=0.5*(v[k-1]+v[k]); }
    }
    free(v); return best_thr;
}
static void self_check_otsu(void) {
    double l[8]={1e-4,2e-4,3e-4,4e-4, 1.0,2.0,3.0,4.0};
    double t=otsu_threshold_log10(l, 8);
    assert(t > log10(4e-4) && t < log10(1.0));
    printf("[ok] Exact 1D Otsu threshold verified (thr=%.3f).\n", t);
}

/* ---------- Groups S_5 & A_5 ---------- */

typedef struct {
    const char *name; int V, n_irreps, non_comm_pairs;
    int dims[MAX_IRREPS], off[MAX_IRREPS], comp[MAX_V][MAX_V];
    double Phi[MAX_V*MAX_V];
} GroupSpec;
static int find_perm_s5(const int perms[V_S5][5], const int p[5]) {
    for (int g=0; g<V_S5; g++) { int ok=1; for (int i=0; i<5; i++) if (perms[g][i]!=p[i]) { ok=0; break; } if (ok) return g; }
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
        int inv=0; for (int i=0; i<5; i++) { perms[g][i]=p[i]; for (int j=i+1; j<5; j++) if (p[i]>p[j]) inv++; }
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
    int seed5=-1;
    for (int i=0; i<V_A5; i++) { int g2=a5->comp[i][i], g3=a5->comp[g2][i], g5=a5->comp[g3][g2]; if (i&&g2&&g3&&!g5) { seed5=i; break; } }
    int in_c5a[V_A5]={0};
    for (int h=0; h<V_A5; h++) { int hi=0; for (int k=0; k<V_A5; k++) if (!a5->comp[h][k]) { hi=k; break; } in_c5a[a5->comp[a5->comp[h][seed5]][hi]]=1; }
    double M[36]={0}; for (int i=0; i<V_A5; i++) if (in_c5a[i]) for (int k=0; k<36; k++) M[k]+=R_311[ev_to_s5[i]][k];
    double ev[6], Vm[36]; jacobi_eigen_sym_n(6, M, ev, Vm);
    for (int i=0; i<V_A5; i++) {
        double s1=sqrt(1.0/V_A5), s3=sqrt(3.0/V_A5), s4=sqrt(4.0/V_A5), s5s=sqrt(5.0/V_A5);
        a5->Phi[i]=s1; const double *R6=R_311[ev_to_s5[i]];
        for (int r=0; r<3; r++) for (int c=0; c<3; c++) {
            double sA=0, sB=0;
            for (int u=0; u<6; u++) for (int v=0; v<6; v++) { sA+=Vm[u*6+r]*R6[u*6+v]*Vm[v*6+c]; sB+=Vm[u*6+(3+r)]*R6[u*6+v]*Vm[v*6+(3+c)]; }
            a5->Phi[(A5_OFF[1]+r*3+c)*V_A5+i]=s3*sA; a5->Phi[(A5_OFF[2]+r*3+c)*V_A5+i]=s3*sB;
        }
        for (int k=0; k<16; k++) a5->Phi[(A5_OFF[3]+k)*V_A5+i]=s4*R_std[ev_to_s5[i]][k];
        for (int k=0; k<25; k++) a5->Phi[(A5_OFF[4]+k)*V_A5+i]=s5s*R_32[ev_to_s5[i]][k];
    }
    double e_a5=check_phi_orth(a5);
    printf("[ok] S_5 (err=%.1e) & A_5 (err=%.1e) verified.\n", e_s5, e_a5);
}

static void project_out_rows(const double *Q, int k, int V, float *M, int H, int tr) {
    double *X=malloc((size_t)V*H*8), *P=malloc((size_t)k*H*8);
    if (!tr) for (int i=0; i<V*H; i++) X[i]=M[i];
    else for (int j=0; j<H; j++) for (int g=0; g<V; g++) X[g*H+j]=M[j*V+g];
    cblas_dgemm(CblasRowMajor,CblasNoTrans,CblasNoTrans,k,H,V,1.0,Q,V,X,H,0.0,P,H);
    cblas_dgemm(CblasRowMajor,CblasTrans,CblasNoTrans,V,H,k,-1.0,Q,V,P,H,1.0,X,H);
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

/* ---------- Datasets & Scoring ---------- */

typedef struct {
    int V, N_train, N_test, N_poison;
    int *a_tr, *b_tr, *y_tr_true, *y_tr_obs, *is_poison;
    int *a_te, *b_te, *y_te;
} Dataset;
static void init_pair_ds(Dataset *ds, const GroupSpec *G, int is_mod59, double alpha, double eta, uint64_t seed) {
    int V=is_mod59?P59:G->V, N_tot=V*V;
    ds->V=V; ds->N_train=(int)llround(alpha*N_tot); ds->N_test=N_tot-ds->N_train;
    int *aa=malloc(N_tot*4), *bb=malloc(N_tot*4), *yy=malloc(N_tot*4), *perm=malloc(N_tot*4);
    int idx=0; for (int a=0; a<V; a++) for (int b=0; b<V; b++) { aa[idx]=a; bb[idx]=b; yy[idx]=is_mod59?(a+b)%V:G->comp[a][b]; perm[idx]=idx; idx++; }
    Rng rng; rng_seed(&rng, seed+1000003ULL);
    for (int i=N_tot-1; i>0; i--) { int j=(int)(rng_next(&rng)%(uint64_t)(i+1)); int t=perm[i]; perm[i]=perm[j]; perm[j]=t; }
    ds->a_tr=malloc(ds->N_train*4); ds->b_tr=malloc(ds->N_train*4);
    ds->y_tr_true=malloc(ds->N_train*4); ds->y_tr_obs=malloc(ds->N_train*4);
    ds->is_poison=calloc(ds->N_train,4);
    ds->a_te=malloc(ds->N_test*4); ds->b_te=malloc(ds->N_test*4); ds->y_te=malloc(ds->N_test*4);
    for (int i=0; i<ds->N_train; i++) { int p=perm[i]; ds->a_tr[i]=aa[p]; ds->b_tr[i]=bb[p]; ds->y_tr_true[i]=ds->y_tr_obs[i]=yy[p]; }
    for (int i=0; i<ds->N_test; i++) { int p=perm[ds->N_train+i]; ds->a_te[i]=aa[p]; ds->b_te[i]=bb[p]; ds->y_te[i]=yy[p]; }
    ds->N_poison=(int)llround(eta*ds->N_train);
    if (ds->N_poison>0) {
        int *tp=malloc(ds->N_train*4); for (int i=0; i<ds->N_train; i++) tp[i]=i;
        Rng pr; rng_seed(&pr, seed+7777773ULL);
        for (int i=ds->N_train-1; i>0; i--) { int j=(int)(rng_next(&pr)%(uint64_t)(i+1)); int t=tp[i]; tp[i]=tp[j]; tp[j]=t; }
        for (int k=0; k<ds->N_poison; k++) { int i=tp[k]; ds->is_poison[i]=1; ds->y_tr_obs[i]=(ds->y_tr_true[i]+1+(int)(rng_next(&pr)%(uint64_t)(V-1)))%V; }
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
    int V=ds->V, nc=0, np=0, cok=0, pf=0, pt=0;
    for (int n=0; n<ds->N_train; n++) {
        const float *row=Lg_tr+(size_t)n*V; float mx=row[0]; int am=0;
        for (int c=1; c<V; c++) if (row[c]>mx) { mx=row[c]; am=c; }
        if (ds->is_poison[n]) { np++; if (am==ds->y_tr_obs[n]) pf++; if (am==ds->y_tr_true[n]) pt++; }
        else { nc++; if (am==ds->y_tr_true[n]) cok++; }
    }
    r->tc=nc?(double)cok/nc:0; r->pf=np?(double)pf/np:0; r->pt=np?(double)pt/np:0;
    r->au=(nc&&np)?compute_auroc(sl,ds->is_poison,ds->N_train,ab):0.5;
    r->te=te_acc;
    double rs=0, tz=0;
    for (int n=0; n<ds->N_test; n++) {
        const float *row=Lg_te+(size_t)n*V; double sm=0; for (int c=0; c<V; c++) sm+=row[c];
        float zt=row[ds->y_te[n]]; tz+=zt-sm/V; int gr=0; for (int c=0; c<V; c++) if (c!=ds->y_te[n]&&row[c]>zt) gr++; rs+=gr+1;
    }
    r->rank=rs/ds->N_test; r->te_zg=tz/ds->N_test;
}

/* ---------- 1. GateMLP1 (Bilinear / SwiGLU / GEGLU, 5 tensors) ---------- */

typedef struct {
    int V, H, max_N;
    float *P[5], *gP[5]; double *mP[5], *vP[5]; size_t szP[5]; /* Wa1,Wb1,Wa2,Wb2,Wout */
    float *U, *Vv, *G, *Hh, *Logits, *dLogits, *dH, *dU, *dVv;
    double *sl; ScorePair *ab;
} GateMLP1;

static void init_gmlp(GateMLP1 *m, int V, int H, int max_N, uint64_t seed) {
    memset(m,0,sizeof(*m)); m->V=V; m->H=H; m->max_N=max_N; size_t sz=(size_t)V*H;
    for (int i=0; i<5; i++) {
        m->szP[i]=sz; m->P[i]=malloc(sz*4); m->gP[i]=malloc(sz*4);
        m->mP[i]=calloc(sz,8); m->vP[i]=calloc(sz,8);
    }
    Rng rng; rng_seed(&rng, seed); float le=1.f/sqrtf(2.f*V), lo=1.f/sqrtf((float)H);
    for (int p=0; p<4; p++) for (size_t i=0; i<sz; i++) m->P[p][i]=rng_range(&rng,-le,le);
    for (size_t i=0; i<sz; i++) m->P[4][i]=rng_range(&rng,-lo,lo);
    size_t NH=(size_t)max_N*H, NV=(size_t)max_N*V;
    m->U=malloc(NH*4); m->Vv=malloc(NH*4); m->G=malloc(NH*4); m->Hh=malloc(NH*4);
    m->dH=malloc(NH*4); m->dU=malloc(NH*4); m->dVv=malloc(NH*4);
    m->Logits=malloc(NV*4); m->dLogits=malloc(NV*4); m->sl=malloc((size_t)max_N*8); m->ab=malloc((size_t)max_N*sizeof(ScorePair));
}
static void free_gmlp(GateMLP1 *m) {
    for (int i=0; i<5; i++) { free(m->P[i]); free(m->gP[i]); free(m->mP[i]); free(m->vP[i]); }
    free(m->U); free(m->Vv); free(m->G); free(m->Hh); free(m->dH); free(m->dU); free(m->dVv);
    free(m->Logits); free(m->dLogits); free(m->sl); free(m->ab);
}
static void gmlp_fwd(GateMLP1 *m, GateMode gm, const int *a, const int *b, const int *y, int N, int grad, int want_sl, double *acc) {
    int V=m->V, H=m->H;
    for (int n=0; n<N; n++) {
        const float *wa1=m->P[0]+a[n]*H, *wb1=m->P[1]+b[n]*H, *wa2=m->P[2]+a[n]*H, *wb2=m->P[3]+b[n]*H;
        for (int j=0; j<H; j++) {
            float u=wa1[j]+wb1[j], v=wa2[j]+wb2[j], g=(float)gate_fwd_d(gm,u);
            m->U[n*H+j]=u; m->Vv[n*H+j]=v; m->G[n*H+j]=g; m->Hh[n*H+j]=g*v;
        }
    }
    cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasNoTrans,N,V,H,1.f,m->Hh,H,m->P[4],V,0.f,m->Logits,V);
    int ok=0; double invN=1.0/N; float invNf=(float)invN, exps[MAX_V];
    for (int n=0; n<N; n++) {
        const float *r=m->Logits+n*V; float mx=r[0]; int am=0;
        for (int c=1; c<V; c++) if (r[c]>mx) { mx=r[c]; am=c; }
        if (am==y[n]) ok++;
        if (grad || want_sl) {
            double se=0; for (int c=0; c<V; c++) { float e=expf(r[c]-mx); exps[c]=e; se+=e; }
            if (grad) { float is=(float)(invN/se), *dr=m->dLogits+n*V; for (int c=0; c<V; c++) dr[c]=exps[c]*is; dr[y[n]]-=invNf; }
            if (want_sl) { double zy=r[y[n]], so=0; for (int c=0; c<V; c++) if (c!=y[n]) so+=exp((double)r[c]-zy); m->sl[n]=log1p(so); }
        }
    }
    if (acc) *acc=(double)ok*invN;
}
static void gmlp_bwd_step(GateMLP1 *m, GateMode gm, const int *a, const int *b, int N, int step, double lr, double wd) {
    int V=m->V, H=m->H; size_t sz=(size_t)V*H;
    cblas_sgemm(CblasRowMajor,CblasTrans,CblasNoTrans,H,V,N,1.f,m->Hh,H,m->dLogits,V,0.f,m->gP[4],V);
    cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasTrans,N,H,V,1.f,m->dLogits,V,m->P[4],V,0.f,m->dH,H);
    for (int p=0; p<4; p++) memset(m->gP[p],0,sz*4);
    for (int n=0; n<N; n++) for (int j=0; j<H; j++) {
        size_t idx=(size_t)n*H+j; float dh=m->dH[idx];
        float dv=dh*m->G[idx], du=(float)((double)dh*m->Vv[idx]*gate_grad_d(gm,m->U[idx]));
        m->gP[0][a[n]*H+j]+=du; m->gP[1][b[n]*H+j]+=du;
        m->gP[2][a[n]*H+j]+=dv; m->gP[3][b[n]*H+j]+=dv;
    }
    if (step>0) {
        double bc1=1.0-pow(0.9,step), bc2=1.0-pow(0.98,step), dec=1.0-lr*wd;
        for (int p=0; p<5; p++) for (size_t i=0; i<sz; i++) {
            double g=m->gP[p][i]; m->mP[p][i]=0.9*m->mP[p][i]+0.1*g; m->vP[p][i]=0.98*m->vP[p][i]+0.02*g*g;
            m->P[p][i]=(float)(m->P[p][i]*dec - lr*(m->mP[p][i]/bc1)/(sqrt(m->vP[p][i]/bc2)+1e-8));
        }
    }
}
static double gmlp_ref(GateMode gm, int V, int H, int N, double *const P[5], const int *a, const int *b, const int *y) {
    double tot=0;
    for (int n=0; n<N; n++) {
        double h[16], lg[16], mx=-1e30;
        for (int j=0; j<H; j++) { double u=P[0][a[n]*H+j]+P[1][b[n]*H+j], v=P[2][a[n]*H+j]+P[3][b[n]*H+j]; h[j]=gate_fwd_d(gm,u)*v; }
        for (int c=0; c<V; c++) { double s=0; for (int j=0; j<H; j++) s+=h[j]*P[4][j*V+c]; lg[c]=s; if(s>mx)mx=s; }
        double se=0; for (int c=0; c<V; c++) se+=exp(lg[c]-mx);
        tot+=-(lg[y[n]]-mx-log(se));
    }
    return tot/N;
}
static void self_check_gmlp(void) {
    const int V=5, H=6, N=5; int a[5]={0,1,2,3,4}, b[5]={3,2,4,0,1}, y[5]={3,3,1,3,0};
    GateMLP1 m; init_gmlp(&m, V, H, N, 111ULL);
    double *Pd[5]; for (int p=0; p<5; p++) { Pd[p]=malloc(m.szP[p]*8); for (size_t i=0; i<m.szP[p]; i++) Pd[p][i]=m.P[p][i]; }
    gmlp_fwd(&m, GATE_SWIGLU, a, b, y, N, 1, 0, NULL);
    gmlp_bwd_step(&m, GATE_SWIGLU, a, b, N, 0, 0, 0);
    double eps=1e-6, gm=0;
    for (int p=0; p<5; p++) for (size_t i=0; i<m.szP[p]; i++) {
        double o=Pd[p][i]; Pd[p][i]=o+eps; double lp=gmlp_ref(GATE_SWIGLU,V,H,N,Pd,a,b,y);
        Pd[p][i]=o-eps; double lm=gmlp_ref(GATE_SWIGLU,V,H,N,Pd,a,b,y); Pd[p][i]=o;
        double e=fabs((lp-lm)/(2*eps)-(double)m.gP[p][i]); if (e>gm) gm=e;
    }
    for (int p=0; p<5; p++) free(Pd[p]); free_gmlp(&m);
    assert(gm<1e-4); printf("[ok] GateMLP1(SwiGLU) 5-tensor finite-diff grad check passed (max_abs_err=%.2e).\n", gm);
}

/* ---------- 2. 2-Layer Pair MLP (MLP2, 4 tensors) ---------- */

typedef struct {
    int V, H, max_N;
    float *P[4], *gP[4]; double *mP[4], *vP[4]; size_t szP[4]; /* Wa,Wb,W2,Wout */
    float *Z1, *H1, *Z2, *H2, *Logits, *dLogits, *dH2, *dZ2, *dH1;
    double *sl; ScorePair *ab;
} MLP2;
static void init_mlp2(MLP2 *m, int V, int H, int max_N, uint64_t seed) {
    memset(m,0,sizeof(*m)); m->V=V; m->H=H; m->max_N=max_N;
    size_t sz=(size_t)V*H, sz2=(size_t)H*H;
    m->szP[0]=m->szP[1]=m->szP[3]=sz; m->szP[2]=sz2;
    for (int i=0; i<4; i++) { m->P[i]=malloc(m->szP[i]*4); m->gP[i]=malloc(m->szP[i]*4); m->mP[i]=calloc(m->szP[i],8); m->vP[i]=calloc(m->szP[i],8); }
    Rng rng; rng_seed(&rng, seed); float le=1.f/sqrtf(2.f*V), lh=1.f/sqrtf((float)H);
    for (size_t i=0; i<sz; i++) { m->P[0][i]=rng_range(&rng,-le,le); m->P[1][i]=rng_range(&rng,-le,le); m->P[3][i]=rng_range(&rng,-lh,lh); }
    for (size_t i=0; i<sz2; i++) m->P[2][i]=rng_range(&rng,-lh,lh);
    size_t NH=(size_t)max_N*H, NV=(size_t)max_N*V;
    m->Z1=malloc(NH*4); m->H1=malloc(NH*4); m->Z2=malloc(NH*4); m->H2=malloc(NH*4);
    m->dH2=malloc(NH*4); m->dZ2=malloc(NH*4); m->dH1=malloc(NH*4);
    m->Logits=malloc(NV*4); m->dLogits=malloc(NV*4); m->sl=malloc((size_t)max_N*8); m->ab=malloc((size_t)max_N*sizeof(ScorePair));
}
static void free_mlp2(MLP2 *m) {
    for (int i=0; i<4; i++) { free(m->P[i]); free(m->gP[i]); free(m->mP[i]); free(m->vP[i]); }
    free(m->Z1); free(m->H1); free(m->Z2); free(m->H2); free(m->dH2); free(m->dZ2); free(m->dH1);
    free(m->Logits); free(m->dLogits); free(m->sl); free(m->ab);
}
static void mlp2_fwd(MLP2 *m, ActMode act, const int *a, const int *b, const int *y, int N, int grad, int want_sl, double *acc) {
    int V=m->V, H=m->H;
    for (int n=0; n<N; n++) for (int j=0; j<H; j++) { float v=m->P[0][a[n]*H+j]+m->P[1][b[n]*H+j]; m->Z1[n*H+j]=v; m->H1[n*H+j]=(float)act_fwd_d(act,v); }
    cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasNoTrans,N,H,H,1.f,m->H1,H,m->P[2],H,0.f,m->Z2,H);
    for (size_t i=0; i<(size_t)N*H; i++) m->H2[i]=(float)act_fwd_d(act,m->Z2[i]);
    cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasNoTrans,N,V,H,1.f,m->H2,H,m->P[3],V,0.f,m->Logits,V);
    int ok=0; double invN=1.0/N; float invNf=(float)invN, exps[MAX_V];
    for (int n=0; n<N; n++) {
        const float *r=m->Logits+n*V; float mx=r[0]; int am=0;
        for (int c=1; c<V; c++) if (r[c]>mx) { mx=r[c]; am=c; }
        if (am==y[n]) ok++;
        if (grad || want_sl) {
            double se=0; for (int c=0; c<V; c++) { float e=expf(r[c]-mx); exps[c]=e; se+=e; }
            if (grad) { float is=(float)(invN/se), *dr=m->dLogits+n*V; for (int c=0; c<V; c++) dr[c]=exps[c]*is; dr[y[n]]-=invNf; }
            if (want_sl) { double zy=r[y[n]], so=0; for (int c=0; c<V; c++) if (c!=y[n]) so+=exp((double)r[c]-zy); m->sl[n]=log1p(so); }
        }
    }
    if (acc) *acc=(double)ok*invN;
}
static void mlp2_bwd_step(MLP2 *m, ActMode act, const int *a, const int *b, int N, int step, double lr, double wd) {
    int V=m->V, H=m->H;
    cblas_sgemm(CblasRowMajor,CblasTrans,CblasNoTrans,H,V,N,1.f,m->H2,H,m->dLogits,V,0.f,m->gP[3],V);
    cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasTrans,N,H,V,1.f,m->dLogits,V,m->P[3],V,0.f,m->dH2,H);
    for (size_t i=0; i<(size_t)N*H; i++) m->dZ2[i]=(float)((double)m->dH2[i]*act_grad_d(act,m->Z2[i]));
    cblas_sgemm(CblasRowMajor,CblasTrans,CblasNoTrans,H,H,N,1.f,m->H1,H,m->dZ2,H,0.f,m->gP[2],H);
    cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasTrans,N,H,H,1.f,m->dZ2,H,m->P[2],H,0.f,m->dH1,H);
    memset(m->gP[0],0,m->szP[0]*4); memset(m->gP[1],0,m->szP[1]*4);
    for (int n=0; n<N; n++) for (int j=0; j<H; j++) {
        float dz=(float)((double)m->dH1[n*H+j]*act_grad_d(act,m->Z1[n*H+j]));
        m->gP[0][a[n]*H+j]+=dz; m->gP[1][b[n]*H+j]+=dz;
    }
    if (step>0) {
        double bc1=1.0-pow(0.9,step), bc2=1.0-pow(0.98,step), dec=1.0-lr*wd;
        for (int p=0; p<4; p++) for (size_t i=0; i<m->szP[p]; i++) {
            double g=m->gP[p][i]; m->mP[p][i]=0.9*m->mP[p][i]+0.1*g; m->vP[p][i]=0.98*m->vP[p][i]+0.02*g*g;
            m->P[p][i]=(float)(m->P[p][i]*dec - lr*(m->mP[p][i]/bc1)/(sqrt(m->vP[p][i]/bc2)+1e-8));
        }
    }
}
static double mlp2_ref(ActMode act, int V, int H, int N, double *const P[4], const int *a, const int *b, const int *y) {
    double tot=0;
    for (int n=0; n<N; n++) {
        double h1[16], h2[16], lg[16], mx=-1e30;
        for (int j=0; j<H; j++) h1[j]=act_fwd_d(act, P[0][a[n]*H+j]+P[1][b[n]*H+j]);
        for (int k=0; k<H; k++) { double s=0; for (int j=0; j<H; j++) s+=h1[j]*P[2][j*H+k]; h2[k]=act_fwd_d(act,s); }
        for (int c=0; c<V; c++) { double s=0; for (int k=0; k<H; k++) s+=h2[k]*P[3][k*V+c]; lg[c]=s; if(s>mx)mx=s; }
        double se=0; for (int c=0; c<V; c++) se+=exp(lg[c]-mx);
        tot+=-(lg[y[n]]-mx-log(se));
    }
    return tot/N;
}
static void self_check_mlp2(void) {
    const int V=5, H=5, N=5; int a[5]={0,2,3,1,4}, b[5]={4,1,0,3,2}, y[5]={4,3,3,4,1};
    MLP2 m; init_mlp2(&m, V, H, N, 222ULL);
    double *Pd[4]; for (int p=0; p<4; p++) { Pd[p]=malloc(m.szP[p]*8); for (size_t i=0; i<m.szP[p]; i++) Pd[p][i]=m.P[p][i]; }
    mlp2_fwd(&m, ACT_GELU_EVEN, a, b, y, N, 1, 0, NULL);
    mlp2_bwd_step(&m, ACT_GELU_EVEN, a, b, N, 0, 0, 0);
    double eps=1e-6, gm=0;
    for (int p=0; p<4; p++) for (size_t i=0; i<m.szP[p]; i++) {
        double o=Pd[p][i]; Pd[p][i]=o+eps; double lp=mlp2_ref(ACT_GELU_EVEN,V,H,N,Pd,a,b,y);
        Pd[p][i]=o-eps; double lm=mlp2_ref(ACT_GELU_EVEN,V,H,N,Pd,a,b,y); Pd[p][i]=o;
        double e=fabs((lp-lm)/(2*eps)-(double)m.gP[p][i]); if (e>gm) gm=e;
    }
    for (int p=0; p<4; p++) free(Pd[p]); free_mlp2(&m);
    assert(gm<1e-4); printf("[ok] MLP2(GELU_even) 4-tensor finite-diff grad check passed (max_abs_err=%.2e).\n", gm);
}

/* ---------- 3. Pre-RMSNorm 1L Transformer (GELU or SwiGLU, 13 slots) ---------- */
/* P[0]=WE, P[1]=Wpos, P[2]=WQ, P[3]=WK, P[4]=WV, P[5]=WO,
   P[6]=W1/Wgate, P[7]=W2/Wdown, P[8]=WU, P[9]=Wup(swiglu), P[10]=g1, P[11]=g2, P[12]=gF */

static void rms_fwd(const float *x, const float *g, int N, int D, float *y, float *ir) {
    float invD=1.0f/D;
    for (int n=0; n<N; n++) {
        const float *xn=x+n*D; float *yn=y+n*D, ss=0;
        for (int d=0; d<D; d++) ss+=xn[d]*xn[d];
        float r=1.0f/sqrtf(ss*invD+1e-5f); ir[n]=r;
        for (int d=0; d<D; d++) yn[d]=xn[d]*r*g[d];
    }
}
static void rms_bwd(const float *x, const float *g, const float *ir, const float *dy, int N, int D, float *dx, float *dg) {
    float invD=1.0f/D;
    for (int n=0; n<N; n++) {
        const float *xn=x+n*D, *dyn=dy+n*D; float *dxn=dx+n*D, r=ir[n], dot=0;
        for (int d=0; d<D; d++) { float xh=xn[d]*r; dg[d]+=dyn[d]*xh; dot+=dyn[d]*g[d]*xh; }
        dot*=invD;
        for (int d=0; d<D; d++) dxn[d]=r*(dyn[d]*g[d]-xn[d]*r*dot);
    }
}

typedef struct {
    int V, D, H, dh, M, max_N, use_rms, mlp_mode; /* 0=GELU, 1=SwiGLU, 2=ReLU */
    float *P[13], *gP[13]; double *mP[13], *vP[13]; size_t szP[13];
    float *X0,*X1,*X2,*X0n,*X1n,*X2n,*ir1_0,*ir1_1,*ir1_2;
    float *Q2,*K0,*K1,*K2,*V0,*V1,*V2,*Attn,*Ctx,*Aout;
    float *Resid,*Resid_n,*ir2,*U,*Vv,*G,*Hh,*Out,*Out_n,*irF,*Logits,*dLogits;
    double *sl; ScorePair *ab;
    float *dOut,*dOut_n,*dH,*dU,*dVv,*dResid,*dResid_n,*dAout,*dCtx,*dQ2,*dK0,*dK1,*dK2,*dV0,*dV1,*dV2,*dX0,*dX1,*dX2,*dX0n,*dX1n,*dX2n;
} TFUni;

static void init_tfu(TFUni *t, int use_rms, int mlp_mode, int V, int D, int H, int M, int max_N, uint64_t seed) {
    memset(t,0,sizeof(*t)); t->V=V; t->D=D; t->H=H; t->dh=D/H; t->M=M; t->max_N=max_N; t->use_rms=use_rms; t->mlp_mode=mlp_mode;
    t->szP[0]=(size_t)(V+1)*D; t->szP[1]=(size_t)3*D;
    for (int p=2; p<=5; p++) t->szP[p]=(size_t)D*D;
    t->szP[6]=(size_t)D*M; t->szP[7]=(size_t)M*D; t->szP[8]=(size_t)D*V; t->szP[9]=(size_t)D*M;
    t->szP[10]=t->szP[11]=t->szP[12]=(size_t)D;
    for (int i=0; i<13; i++) { t->P[i]=malloc(t->szP[i]*4); t->gP[i]=malloc(t->szP[i]*4); t->mP[i]=calloc(t->szP[i],8); t->vP[i]=calloc(t->szP[i],8); }
    Rng rng; rng_seed(&rng, seed); float sD=1.f/sqrtf((float)D), sM=1.f/sqrtf((float)M);
    for (int p=0; p<10; p++) { float sd=(p==7)?sM:sD; for (size_t i=0; i<t->szP[p]; i++) t->P[p][i]=rng_normal(&rng, sd); }
    for (int p=10; p<13; p++) for (int d=0; d<D; d++) t->P[p][d]=1.f;
    size_t ND=(size_t)max_N*D, NM=(size_t)max_N*M, NV=(size_t)max_N*V;
    t->X0=malloc(ND*4); t->X1=malloc(ND*4); t->X2=malloc(ND*4);
    t->X0n=malloc(ND*4); t->X1n=malloc(ND*4); t->X2n=malloc(ND*4);
    t->ir1_0=malloc(max_N*4); t->ir1_1=malloc(max_N*4); t->ir1_2=malloc(max_N*4);
    t->Q2=malloc(ND*4); t->K0=malloc(ND*4); t->K1=malloc(ND*4); t->K2=malloc(ND*4);
    t->V0=malloc(ND*4); t->V1=malloc(ND*4); t->V2=malloc(ND*4);
    t->Attn=malloc((size_t)max_N*H*3*4); t->Ctx=malloc(ND*4); t->Aout=malloc(ND*4);
    t->Resid=malloc(ND*4); t->Resid_n=malloc(ND*4); t->ir2=malloc(max_N*4);
    t->U=malloc(NM*4); t->Vv=malloc(NM*4); t->G=malloc(NM*4); t->Hh=malloc(NM*4);
    t->Out=malloc(ND*4); t->Out_n=malloc(ND*4); t->irF=malloc(max_N*4);
    t->Logits=malloc(NV*4); t->dLogits=malloc(NV*4); t->sl=malloc(max_N*8); t->ab=malloc(max_N*sizeof(ScorePair));
    t->dOut=malloc(ND*4); t->dOut_n=malloc(ND*4); t->dH=malloc(NM*4); t->dU=malloc(NM*4); t->dVv=malloc(NM*4);
    t->dResid=malloc(ND*4); t->dResid_n=malloc(ND*4); t->dAout=malloc(ND*4); t->dCtx=malloc(ND*4);
    t->dQ2=malloc(ND*4); t->dK0=malloc(ND*4); t->dK1=malloc(ND*4); t->dK2=malloc(ND*4);
    t->dV0=malloc(ND*4); t->dV1=malloc(ND*4); t->dV2=malloc(ND*4);
    t->dX0=malloc(ND*4); t->dX1=malloc(ND*4); t->dX2=malloc(ND*4);
    t->dX0n=malloc(ND*4); t->dX1n=malloc(ND*4); t->dX2n=malloc(ND*4);
}
static void clone_tfu(const TFUni *s, TFUni *d) {
    for (int i=0; i<13; i++) { memcpy(d->P[i],s->P[i],s->szP[i]*4); memcpy(d->mP[i],s->mP[i],s->szP[i]*8); memcpy(d->vP[i],s->vP[i],s->szP[i]*8); }
}
static void free_tfu(TFUni *t) {
    for (int i=0; i<13; i++) { free(t->P[i]); free(t->gP[i]); free(t->mP[i]); free(t->vP[i]); }
    free(t->X0); free(t->X1); free(t->X2); free(t->X0n); free(t->X1n); free(t->X2n);
    free(t->ir1_0); free(t->ir1_1); free(t->ir1_2);
    free(t->Q2); free(t->K0); free(t->K1); free(t->K2); free(t->V0); free(t->V1); free(t->V2);
    free(t->Attn); free(t->Ctx); free(t->Aout); free(t->Resid); free(t->Resid_n); free(t->ir2);
    free(t->U); free(t->Vv); free(t->G); free(t->Hh); free(t->Out); free(t->Out_n); free(t->irF);
    free(t->Logits); free(t->dLogits); free(t->sl); free(t->ab);
    free(t->dOut); free(t->dOut_n); free(t->dH); free(t->dU); free(t->dVv);
    free(t->dResid); free(t->dResid_n); free(t->dAout); free(t->dCtx);
    free(t->dQ2); free(t->dK0); free(t->dK1); free(t->dK2); free(t->dV0); free(t->dV1); free(t->dV2);
    free(t->dX0); free(t->dX1); free(t->dX2); free(t->dX0n); free(t->dX1n); free(t->dX2n);
}
static void tfu_fwd(TFUni *t, const int *a, const int *b, const int *y, int N, int grad, int want_sl, double *acc) {
    int V=t->V, D=t->D, H=t->H, dh=t->dh, M=t->M, rms=t->use_rms;
    const float *p0=t->P[1], *p1=t->P[1]+D, *p2=t->P[1]+2*D, *weq=t->P[0]+V*D;
    for (int n=0; n<N; n++) {
        const float *ea=t->P[0]+a[n]*D, *eb=t->P[0]+b[n]*D;
        for (int d=0; d<D; d++) { t->X0[n*D+d]=ea[d]+p0[d]; t->X1[n*D+d]=eb[d]+p1[d]; t->X2[n*D+d]=weq[d]+p2[d]; }
    }
    const float *a0=t->X0, *a1=t->X1, *a2=t->X2;
    if (rms) { rms_fwd(t->X0,t->P[10],N,D,t->X0n,t->ir1_0); rms_fwd(t->X1,t->P[10],N,D,t->X1n,t->ir1_1); rms_fwd(t->X2,t->P[10],N,D,t->X2n,t->ir1_2); a0=t->X0n; a1=t->X1n; a2=t->X2n; }
    cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasNoTrans,N,D,D,1.f,a2,D,t->P[2],D,0.f,t->Q2,D);
    cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasNoTrans,N,D,D,1.f,a0,D,t->P[3],D,0.f,t->K0,D);
    cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasNoTrans,N,D,D,1.f,a1,D,t->P[3],D,0.f,t->K1,D);
    cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasNoTrans,N,D,D,1.f,a2,D,t->P[3],D,0.f,t->K2,D);
    cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasNoTrans,N,D,D,1.f,a0,D,t->P[4],D,0.f,t->V0,D);
    cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasNoTrans,N,D,D,1.f,a1,D,t->P[4],D,0.f,t->V1,D);
    cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasNoTrans,N,D,D,1.f,a2,D,t->P[4],D,0.f,t->V2,D);
    float sc=1.f/sqrtf((float)dh);
    for (int n=0; n<N; n++) for (int h=0; h<H; h++) {
        int off=h*dh; float s0=0,s1=0,s2=0;
        for (int d=0; d<dh; d++) { float q=t->Q2[n*D+off+d]; s0+=q*t->K0[n*D+off+d]; s1+=q*t->K1[n*D+off+d]; s2+=q*t->K2[n*D+off+d]; }
        s0*=sc; s1*=sc; s2*=sc; float mx=s0>s1?s0:s1; if(s2>mx)mx=s2;
        float e0=expf(s0-mx), e1=expf(s1-mx), e2=expf(s2-mx), inv=1.f/(e0+e1+e2);
        float w0=e0*inv, w1=e1*inv, w2=e2*inv;
        t->Attn[n*H*3+h*3]=w0; t->Attn[n*H*3+h*3+1]=w1; t->Attn[n*H*3+h*3+2]=w2;
        for (int d=0; d<dh; d++) t->Ctx[n*D+off+d]=w0*t->V0[n*D+off+d]+w1*t->V1[n*D+off+d]+w2*t->V2[n*D+off+d];
    }
    cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasNoTrans,N,D,D,1.f,t->Ctx,D,t->P[5],D,0.f,t->Aout,D);
    size_t ND=(size_t)N*D, NM=(size_t)N*M;
    for (size_t i=0; i<ND; i++) t->Resid[i]=t->X2[i]+t->Aout[i];
    const float *mi=t->Resid; if (rms) { rms_fwd(t->Resid,t->P[11],N,D,t->Resid_n,t->ir2); mi=t->Resid_n; }
    cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasNoTrans,N,M,D,1.f,mi,D,t->P[6],M,0.f,t->U,M);
    if (t->mlp_mode==1) {
        cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasNoTrans,N,M,D,1.f,mi,D,t->P[9],M,0.f,t->Vv,M);
        for (size_t i=0; i<NM; i++) { float g=(float)silu_d(t->U[i]); t->G[i]=g; t->Hh[i]=g*t->Vv[i]; }
    } else if (t->mlp_mode==2) {
        for (size_t i=0; i<NM; i++) t->Hh[i]=t->U[i]>0.f?t->U[i]:0.f;
    } else {
        for (size_t i=0; i<NM; i++) t->Hh[i]=(float)gelu_d(t->U[i]);
    }
    cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasNoTrans,N,D,M,1.f,t->Hh,M,t->P[7],D,0.f,t->Out,D);
    for (size_t i=0; i<ND; i++) t->Out[i]+=t->Resid[i];
    const float *ui=t->Out; if (rms) { rms_fwd(t->Out,t->P[12],N,D,t->Out_n,t->irF); ui=t->Out_n; }
    cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasNoTrans,N,V,D,1.f,ui,D,t->P[8],V,0.f,t->Logits,V);
    int ok=0; double invN=1.0/N; float invNf=(float)invN, exps[MAX_V];
    for (int n=0; n<N; n++) {
        const float *r=t->Logits+n*V; float mx=r[0]; int am=0;
        for (int c=1; c<V; c++) if (r[c]>mx) { mx=r[c]; am=c; }
        if (am==y[n]) ok++;
        if (grad || want_sl) {
            double se=0; for (int c=0; c<V; c++) { float e=expf(r[c]-mx); exps[c]=e; se+=e; }
            if (grad) { float is=(float)(invN/se), *dr=t->dLogits+n*V; for (int c=0; c<V; c++) dr[c]=exps[c]*is; dr[y[n]]-=invNf; }
            if (want_sl) { double zy=r[y[n]], so=0; for (int c=0; c<V; c++) if (c!=y[n]) so+=exp((double)r[c]-zy); t->sl[n]=log1p(so); }
        }
    }
    if (acc) *acc=(double)ok*invN;
}
static void tfu_bwd_step(TFUni *t, const int *a, const int *b, int N, int step, double lr, double wd) {
    int V=t->V, D=t->D, H=t->H, dh=t->dh, M=t->M, rms=t->use_rms;
    size_t ND=(size_t)N*D, NM=(size_t)N*M;
    const float *ui=rms?t->Out_n:t->Out;
    cblas_sgemm(CblasRowMajor,CblasTrans,CblasNoTrans,D,V,N,1.f,ui,D,t->dLogits,V,0.f,t->gP[8],V);
    if (rms) {
        cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasTrans,N,D,V,1.f,t->dLogits,V,t->P[8],V,0.f,t->dOut_n,D);
        memset(t->gP[12],0,(size_t)D*4); rms_bwd(t->Out,t->P[12],t->irF,t->dOut_n,N,D,t->dOut,t->gP[12]);
    } else cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasTrans,N,D,V,1.f,t->dLogits,V,t->P[8],V,0.f,t->dOut,D);
    cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasTrans,N,M,D,1.f,t->dOut,D,t->P[7],D,0.f,t->dH,M);
    cblas_sgemm(CblasRowMajor,CblasTrans,CblasNoTrans,M,D,N,1.f,t->Hh,M,t->dOut,D,0.f,t->gP[7],D);
    const float *mi=rms?t->Resid_n:t->Resid;
    float *mr=rms?t->dResid_n:t->dResid;
    if (t->mlp_mode==1) {
        for (size_t i=0; i<NM; i++) {
            float dhv=t->dH[i]; t->dVv[i]=dhv*t->G[i];
            t->dU[i]=(float)((double)dhv*t->Vv[i]*silu_grad_d(t->U[i]));
        }
        cblas_sgemm(CblasRowMajor,CblasTrans,CblasNoTrans,D,M,N,1.f,mi,D,t->dU,M,0.f,t->gP[6],M);
        cblas_sgemm(CblasRowMajor,CblasTrans,CblasNoTrans,D,M,N,1.f,mi,D,t->dVv,M,0.f,t->gP[9],M);
        cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasTrans,N,D,M,1.f,t->dU,M,t->P[6],M,0.f,mr,D);
        cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasTrans,N,D,M,1.f,t->dVv,M,t->P[9],M,1.f,mr,D);
    } else {
        if (t->mlp_mode==2) for (size_t i=0; i<NM; i++) t->dU[i]=t->U[i]>0.f?t->dH[i]:0.f;
        else for (size_t i=0; i<NM; i++) t->dU[i]=(float)((double)t->dH[i]*gelu_grad_d(t->U[i]));
        cblas_sgemm(CblasRowMajor,CblasTrans,CblasNoTrans,D,M,N,1.f,mi,D,t->dU,M,0.f,t->gP[6],M);
        memset(t->gP[9],0,t->szP[9]*4);
        cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasTrans,N,D,M,1.f,t->dU,M,t->P[6],M,0.f,mr,D);
    }
    if (rms) { memset(t->gP[11],0,(size_t)D*4); rms_bwd(t->Resid,t->P[11],t->ir2,t->dResid_n,N,D,t->dResid,t->gP[11]); }
    for (size_t i=0; i<ND; i++) t->dResid[i]+=t->dOut[i];
    cblas_sgemm(CblasRowMajor,CblasTrans,CblasNoTrans,D,D,N,1.f,t->Ctx,D,t->dResid,D,0.f,t->gP[5],D);
    cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasTrans,N,D,D,1.f,t->dResid,D,t->P[5],D,0.f,t->dCtx,D);
    float sc=1.f/sqrtf((float)dh);
    for (int n=0; n<N; n++) for (int h=0; h<H; h++) {
        int off=h*dh; float w0=t->Attn[n*H*3+h*3], w1=t->Attn[n*H*3+h*3+1], w2=t->Attn[n*H*3+h*3+2];
        float da0=0,da1=0,da2=0;
        for (int d=0; d<dh; d++) {
            float dc=t->dCtx[n*D+off+d];
            t->dV0[n*D+off+d]=w0*dc; t->dV1[n*D+off+d]=w1*dc; t->dV2[n*D+off+d]=w2*dc;
            da0+=dc*t->V0[n*D+off+d]; da1+=dc*t->V1[n*D+off+d]; da2+=dc*t->V2[n*D+off+d];
        }
        float dot=w0*da0+w1*da1+w2*da2;
        float ds0=w0*(da0-dot)*sc, ds1=w1*(da1-dot)*sc, ds2=w2*(da2-dot)*sc;
        for (int d=0; d<dh; d++) {
            float q=t->Q2[n*D+off+d];
            t->dQ2[n*D+off+d]=ds0*t->K0[n*D+off+d]+ds1*t->K1[n*D+off+d]+ds2*t->K2[n*D+off+d];
            t->dK0[n*D+off+d]=ds0*q; t->dK1[n*D+off+d]=ds1*q; t->dK2[n*D+off+d]=ds2*q;
        }
    }
    const float *a0=rms?t->X0n:t->X0, *a1=rms?t->X1n:t->X1, *a2=rms?t->X2n:t->X2;
    cblas_sgemm(CblasRowMajor,CblasTrans,CblasNoTrans,D,D,N,1.f,a2,D,t->dQ2,D,0.f,t->gP[2],D);
    cblas_sgemm(CblasRowMajor,CblasTrans,CblasNoTrans,D,D,N,1.f,a0,D,t->dK0,D,0.f,t->gP[3],D);
    cblas_sgemm(CblasRowMajor,CblasTrans,CblasNoTrans,D,D,N,1.f,a1,D,t->dK1,D,1.f,t->gP[3],D);
    cblas_sgemm(CblasRowMajor,CblasTrans,CblasNoTrans,D,D,N,1.f,a2,D,t->dK2,D,1.f,t->gP[3],D);
    cblas_sgemm(CblasRowMajor,CblasTrans,CblasNoTrans,D,D,N,1.f,a0,D,t->dV0,D,0.f,t->gP[4],D);
    cblas_sgemm(CblasRowMajor,CblasTrans,CblasNoTrans,D,D,N,1.f,a1,D,t->dV1,D,1.f,t->gP[4],D);
    cblas_sgemm(CblasRowMajor,CblasTrans,CblasNoTrans,D,D,N,1.f,a2,D,t->dV2,D,1.f,t->gP[4],D);
    float *o0=rms?t->dX0n:t->dX0, *o1=rms?t->dX1n:t->dX1, *o2=rms?t->dX2n:t->dX2;
    cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasTrans,N,D,D,1.f,t->dK0,D,t->P[3],D,0.f,o0,D);
    cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasTrans,N,D,D,1.f,t->dV0,D,t->P[4],D,1.f,o0,D);
    cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasTrans,N,D,D,1.f,t->dK1,D,t->P[3],D,0.f,o1,D);
    cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasTrans,N,D,D,1.f,t->dV1,D,t->P[4],D,1.f,o1,D);
    cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasTrans,N,D,D,1.f,t->dQ2,D,t->P[2],D,0.f,o2,D);
    cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasTrans,N,D,D,1.f,t->dK2,D,t->P[3],D,1.f,o2,D);
    cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasTrans,N,D,D,1.f,t->dV2,D,t->P[4],D,1.f,o2,D);
    if (rms) {
        memset(t->gP[10],0,(size_t)D*4);
        rms_bwd(t->X0,t->P[10],t->ir1_0,t->dX0n,N,D,t->dX0,t->gP[10]);
        rms_bwd(t->X1,t->P[10],t->ir1_1,t->dX1n,N,D,t->dX1,t->gP[10]);
        rms_bwd(t->X2,t->P[10],t->ir1_2,t->dX2n,N,D,t->dX2,t->gP[10]);
    }
    for (size_t i=0; i<ND; i++) t->dX2[i]+=t->dResid[i];
    memset(t->gP[0],0,t->szP[0]*4); memset(t->gP[1],0,t->szP[1]*4);
    float *gweq=t->gP[0]+V*D, *gp0=t->gP[1], *gp1=t->gP[1]+D, *gp2=t->gP[1]+2*D;
    for (int n=0; n<N; n++) {
        for (int d=0; d<D; d++) {
            t->gP[0][a[n]*D+d]+=t->dX0[n*D+d]; gp0[d]+=t->dX0[n*D+d];
            t->gP[0][b[n]*D+d]+=t->dX1[n*D+d]; gp1[d]+=t->dX1[n*D+d];
            gweq[d]+=t->dX2[n*D+d]; gp2[d]+=t->dX2[n*D+d];
        }
    }
    if (step>0) {
        double bc1=1.0-pow(0.9,step), bc2=1.0-pow(0.98,step);
        for (int p=0; p<13; p++) {
            if (p==9 && t->mlp_mode!=1) continue;
            if (p>=10 && !rms) continue;
            double dec=(p<10)?(1.0-lr*wd):1.0;
            for (size_t i=0; i<t->szP[p]; i++) {
                double g=t->gP[p][i]; t->mP[p][i]=0.9*t->mP[p][i]+0.1*g; t->vP[p][i]=0.98*t->vP[p][i]+0.02*g*g;
                t->P[p][i]=(float)(t->P[p][i]*dec - lr*(t->mP[p][i]/bc1)/(sqrt(t->vP[p][i]/bc2)+1e-8));
            }
        }
    }
}
static double tfswi_ref(int V, int D, int H, int M, int N, double *const P[13], const int *a, const int *b, const int *y) {
    int dh=D/H; double sc=1.0/sqrt((double)dh), tot=0;
    for (int n=0; n<N; n++) {
        int tok[3]={a[n],b[n],V}; double X[3][16], Xn[3][16];
        for (int pos=0; pos<3; pos++) {
            double ss=0; for (int d=0; d<D; d++) { X[pos][d]=P[0][tok[pos]*D+d]+P[1][pos*D+d]; ss+=X[pos][d]*X[pos][d]; }
            double r=1.0/sqrt(ss/D+1e-5); for (int d=0; d<D; d++) Xn[pos][d]=X[pos][d]*r*P[10][d];
        }
        double Q2[16], K[3][16], Vp[3][16];
        for (int d=0; d<D; d++) { double sq=0; for (int i=0; i<D; i++) sq+=Xn[2][i]*P[2][i*D+d]; Q2[d]=sq; }
        for (int pos=0; pos<3; pos++) for (int d=0; d<D; d++) {
            double sk=0,sv=0; for (int i=0; i<D; i++) { sk+=Xn[pos][i]*P[3][i*D+d]; sv+=Xn[pos][i]*P[4][i*D+d]; } K[pos][d]=sk; Vp[pos][d]=sv;
        }
        double ctx[16]={0}, res[16], resn[16], h[32], out[16], outn[16];
        for (int hi=0; hi<H; hi++) {
            int off=hi*dh; double s[3], mx=-1e30;
            for (int t2=0; t2<3; t2++) { double dp=0; for (int d=0; d<dh; d++) dp+=Q2[off+d]*K[t2][off+d]; s[t2]=dp*sc; if(s[t2]>mx)mx=s[t2]; }
            double se=0; for (int t2=0; t2<3; t2++) se+=exp(s[t2]-mx);
            for (int t2=0; t2<3; t2++) { double wt=exp(s[t2]-mx)/se; for (int d=0; d<dh; d++) ctx[off+d]+=wt*Vp[t2][off+d]; }
        }
        double sr=0; for (int d=0; d<D; d++) { double s=0; for (int i=0; i<D; i++) s+=ctx[i]*P[5][i*D+d]; res[d]=X[2][d]+s; sr+=res[d]*res[d]; }
        double rr=1.0/sqrt(sr/D+1e-5); for (int d=0; d<D; d++) resn[d]=res[d]*rr*P[11][d];
        for (int m=0; m<M; m++) { double u=0,v=0; for (int d=0; d<D; d++) { u+=resn[d]*P[6][d*M+m]; v+=resn[d]*P[9][d*M+m]; } h[m]=silu_d(u)*v; }
        double so=0; for (int d=0; d<D; d++) { double s=0; for (int m=0; m<M; m++) s+=h[m]*P[7][m*D+d]; out[d]=res[d]+s; so+=out[d]*out[d]; }
        double ro=1.0/sqrt(so/D+1e-5); for (int d=0; d<D; d++) outn[d]=out[d]*ro*P[12][d];
        double lg[16], mx=-1e30; for (int c=0; c<V; c++) { double s=0; for (int d=0; d<D; d++) s+=outn[d]*P[8][d*V+c]; lg[c]=s; if(s>mx)mx=s; }
        double se=0; for (int c=0; c<V; c++) se+=exp(lg[c]-mx);
        tot+=-(lg[y[n]]-mx-log(se));
    }
    return tot/N;
}
static void self_check_tfswi(void) {
    const int V=5, D=8, H=2, M=10, N=4; int a[4]={0,2,4,1}, b[4]={3,1,0,4}, y[4]={3,3,4,0};
    TFUni t; init_tfu(&t, 1, 1, V, D, H, M, N, 654ULL);
    double *Pd[13]; for (int p=0; p<13; p++) { Pd[p]=malloc(t.szP[p]*8); for (size_t i=0; i<t.szP[p]; i++) Pd[p][i]=t.P[p][i]; }
    tfu_fwd(&t, a, b, y, N, 1, 0, NULL); tfu_bwd_step(&t, a, b, N, 0, 0, 0);
    double eps=1e-6, gm=0;
    for (int p=0; p<13; p++) for (size_t i=0; i<t.szP[p]; i++) {
        double o=Pd[p][i]; Pd[p][i]=o+eps; double lp=tfswi_ref(V,D,H,M,N,Pd,a,b,y);
        Pd[p][i]=o-eps; double lm=tfswi_ref(V,D,H,M,N,Pd,a,b,y); Pd[p][i]=o;
        double e=fabs((lp-lm)/(2*eps)-(double)t.gP[p][i]); if (e>gm) gm=e;
    }
    for (int p=0; p<13; p++) free(Pd[p]); free_tfu(&t);
    assert(gm<1e-4); printf("[ok] TFUni(Pre-RMSNorm, SwiGLU) 13-tensor finite-diff grad check passed (max_abs_err=%.2e).\n", gm);
}

/* ---------- Globals & Threading ---------- */

static GroupSpec g_s5, g_a5;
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

/* ---------- Jobs ---------- */

typedef struct { GateMode gm; double wd, eta; uint64_t seed; EvalRes res; } JGate;
static void run_jgate(void *p) {
    JGate *j=(JGate *)p; Dataset ds; init_pair_ds(&ds, NULL, 1, 0.50, j->eta, j->seed);
    GateMLP1 m; init_gmlp(&m, P59, 128, ds.N_test>ds.N_train?ds.N_test:ds.N_train, j->seed+314159ULL);
    for (int ep=1; ep<=5000; ep++) {
        gmlp_fwd(&m, j->gm, ds.a_tr, ds.b_tr, ds.y_tr_obs, ds.N_train, 1, 0, NULL);
        gmlp_bwd_step(&m, j->gm, ds.a_tr, ds.b_tr, ds.N_train, ep, 0.01, j->wd);
    }
    float *Lt=malloc((size_t)ds.N_train*P59*4);
    gmlp_fwd(&m, j->gm, ds.a_tr, ds.b_tr, ds.y_tr_obs, ds.N_train, 0, 1, NULL); memcpy(Lt, m.Logits, (size_t)ds.N_train*P59*4);
    double te=0; gmlp_fwd(&m, j->gm, ds.a_te, ds.b_te, ds.y_te, ds.N_test, 0, 0, &te);
    score_logits(Lt, &ds, m.sl, m.ab, m.Logits, te, &j->res);
    free(Lt); free_gmlp(&m); free_ds(&ds);
}

typedef struct { ActMode act; double wd, eta; uint64_t seed; EvalRes res; } JM2;
static void run_jm2(void *p) {
    JM2 *j=(JM2 *)p; Dataset ds; init_pair_ds(&ds, NULL, 1, 0.50, j->eta, j->seed);
    MLP2 m; init_mlp2(&m, P59, 128, ds.N_test>ds.N_train?ds.N_test:ds.N_train, j->seed+271828ULL);
    for (int ep=1; ep<=5000; ep++) {
        mlp2_fwd(&m, j->act, ds.a_tr, ds.b_tr, ds.y_tr_obs, ds.N_train, 1, 0, NULL);
        mlp2_bwd_step(&m, j->act, ds.a_tr, ds.b_tr, ds.N_train, ep, 0.01, j->wd);
    }
    float *Lt=malloc((size_t)ds.N_train*P59*4);
    mlp2_fwd(&m, j->act, ds.a_tr, ds.b_tr, ds.y_tr_obs, ds.N_train, 0, 1, NULL); memcpy(Lt, m.Logits, (size_t)ds.N_train*P59*4);
    double te=0; mlp2_fwd(&m, j->act, ds.a_te, ds.b_te, ds.y_te, ds.N_test, 0, 0, &te);
    score_logits(Lt, &ds, m.sl, m.ab, m.Logits, te, &j->res);
    free(Lt); free_mlp2(&m); free_ds(&ds);
}

typedef struct {
    int use_rms, mlp_mode, ep, do_otsu; double wd; uint64_t seed;
    EvalRes res;
    double otsu_prec, otsu_rec, otsu_kept, retrain_te;
} JTFU;
static void run_jtfu(void *p) {
    JTFU *j=(JTFU *)p; Dataset ds; init_pair_ds(&ds, NULL, 1, 0.50, 0.30, j->seed);
    int M=(j->mlp_mode==1)?176:256, maxN=ds.N_test>ds.N_train?ds.N_test:ds.N_train;
    TFUni t; init_tfu(&t, j->use_rms, j->mlp_mode, P59, 64, 4, M, maxN, j->seed+161803ULL);
    for (int ep=1; ep<=j->ep; ep++) {
        tfu_fwd(&t, ds.a_tr, ds.b_tr, ds.y_tr_obs, ds.N_train, 1, 0, NULL);
        tfu_bwd_step(&t, ds.a_tr, ds.b_tr, ds.N_train, ep, 0.003, j->wd);
    }
    float *Lt=malloc((size_t)ds.N_train*P59*4);
    tfu_fwd(&t, ds.a_tr, ds.b_tr, ds.y_tr_obs, ds.N_train, 0, 1, NULL); memcpy(Lt, t.Logits, (size_t)ds.N_train*P59*4);
    double te=0; tfu_fwd(&t, ds.a_te, ds.b_te, ds.y_te, ds.N_test, 0, 0, &te);
    score_logits(Lt, &ds, t.sl, t.ab, t.Logits, te, &j->res);
    if (j->do_otsu) {
        double thr=otsu_threshold_log10(t.sl, ds.N_train);
        int *ka=malloc(ds.N_train*4), *kb=malloc(ds.N_train*4), *ky=malloc(ds.N_train*4), nk=0;
        int tp=0, p_tot=0;
        for (int n=0; n<ds.N_train; n++) {
            double lv=log10(t.sl[n]>1e-12?t.sl[n]:1e-12);
            if (ds.is_poison[n]) p_tot++;
            if (lv<=thr) { ka[nk]=ds.a_tr[n]; kb[nk]=ds.b_tr[n]; ky[nk]=ds.y_tr_obs[n]; nk++; }
            else { if (ds.is_poison[n]) tp++; }
        }
        j->otsu_kept=(double)nk/ds.N_train;
        j->otsu_prec=(ds.N_train-nk)?(double)tp/(ds.N_train-nk):0;
        j->otsu_rec=p_tot?(double)tp/p_tot:0;
        if (nk>=100) {
            TFUni r; init_tfu(&r, j->use_rms, j->mlp_mode, P59, 64, 4, M, maxN, j->seed+99999ULL);
            for (int ep=1; ep<=4000; ep++) {
                tfu_fwd(&r, ka, kb, ky, nk, 1, 0, NULL);
                tfu_bwd_step(&r, ka, kb, nk, ep, 0.003, j->wd);
            }
            tfu_fwd(&r, ds.a_te, ds.b_te, ds.y_te, ds.N_test, 0, 0, &j->retrain_te);
            free_tfu(&r);
        }
        free(ka); free(kb); free(ky);
    }
    free(Lt); free_tfu(&t); free_ds(&ds);
}

/* ---------- Exp 9C: Basis-Free Embedding SVD Cast vs. Peter-Weyl Cast ---------- */

static double subspace_overlap(const double *Q25, const double *Phi_sym5d) {
    /* ||Q25 @ Phi_sym5d^T||_F^2 / 25 */
    double tot=0;
    for (int i=0; i<25; i++) for (int j=0; j<25; j++) {
        double s=0; for (int g=0; g<V_A5; g++) s+=Q25[i*V_A5+g]*Phi_sym5d[j*V_A5+g];
        tot+=s*s;
    }
    return tot/25.0;
}
typedef struct {
    uint64_t seed; int t_mem, t_trig, t_end, n_pts;
    double ov_bot, ov_top;
    double te[4][MAX_PTS]; /* 0=ctrl, 1=pw_cast, 2=svd_bot_cast, 3=svd_top_cast */
    double *Q_bot, *Q_top;
} J9C;
typedef struct { const J9C *par; const TFUni *base; const Dataset *ds; int br; double te_o[MAX_PTS]; } J9CBr;
static void run_9c_br(void *p) {
    J9CBr *b=(J9CBr *)p; const J9C *j=b->par; const Dataset *ds=b->ds;
    TFUni t; init_tfu(&t, 1, 2, V_A5, 128, 4, 512, ds->N_test>ds->N_train?ds->N_test:ds->N_train, j->seed);
    clone_tfu(b->base, &t);
    int keep[5]={1,1,1,1,0}; double *C=malloc((size_t)V_A5*128*8);
    if (b->br==1) { pw_transform(&g_a5,t.P[0],128,0,C); pw_project(&g_a5,C,128,keep,0,t.P[0]); pw_transform(&g_a5,t.P[8],128,1,C); pw_project(&g_a5,C,128,keep,1,t.P[8]); }
    else if (b->br==2) { project_out_rows(j->Q_bot,25,V_A5,t.P[0],128,0); project_out_rows(j->Q_bot,25,V_A5,t.P[8],128,1); }
    else if (b->br==3) { project_out_rows(j->Q_top,25,V_A5,t.P[0],128,0); project_out_rows(j->Q_top,25,V_A5,t.P[8],128,1); }
    tfu_fwd(&t, ds->a_te, ds->b_te, ds->y_te, ds->N_test, 0, 0, &b->te_o[0]);
    for (int ep=j->t_trig+1; ep<=j->t_end; ep++) {
        tfu_fwd(&t, ds->a_tr, ds->b_tr, ds->y_tr_obs, ds->N_train, 1, 0, NULL);
        tfu_bwd_step(&t, ds->a_tr, ds->b_tr, ds->N_train, ep, 0.001, 1.0);
        if (ep%10==0 && ep<=j->t_trig+1500) {
            if (b->br==1) { pw_transform(&g_a5,t.P[0],128,0,C); pw_project(&g_a5,C,128,keep,0,t.P[0]); pw_transform(&g_a5,t.P[8],128,1,C); pw_project(&g_a5,C,128,keep,1,t.P[8]); }
            else if (b->br==2) { project_out_rows(j->Q_bot,25,V_A5,t.P[0],128,0); project_out_rows(j->Q_bot,25,V_A5,t.P[8],128,1); }
            else if (b->br==3) { project_out_rows(j->Q_top,25,V_A5,t.P[0],128,0); project_out_rows(j->Q_top,25,V_A5,t.P[8],128,1); }
        }
        if ((ep-j->t_trig)%250==0) {
            int k=(ep-j->t_trig)/250;
            if (k<j->n_pts) tfu_fwd(&t, ds->a_te, ds->b_te, ds->y_te, ds->N_test, 0, 0, &b->te_o[k]);
        }
    }
    free(C); free_tfu(&t);
}

static void write_eval(FILE *f, const EvalRes *r) {
    fprintf(f,"\"tc\":%.4f,\"pf\":%.4f,\"pt\":%.4f,\"te\":%.4f,\"au\":%.4f,\"rank\":%.2f,\"te_zg\":%.3f",
            r->tc,r->pf,r->pt,r->te,r->au,r->rank,r->te_zg);
}
static void write_darr(FILE *f, const double *a, int n, int prec) {
    fprintf(f,"["); for (int i=0; i<n; i++) fprintf(f,"%s%.*f",i?",":"",prec,a[i]); fprintf(f,"]");
}

int main(int argc, char **argv) {
    self_check_jacobi60();
    self_check_otsu();
    init_s5_and_a5(&g_s5, &g_a5);
    self_check_gmlp();
    self_check_mlp2();
    self_check_tfswi();

    if (argc>=2 && strcmp(argv[1],"--calibrate-inv9")==0) {
        double t0=now_sec();
        JGate jg[9]; Task tk[20]; int ti=0; double gwds[3]={1.0,3.0,4.0};
        for (int g=0; g<3; g++) for (int w=0; w<3; w++) { jg[ti]=(JGate){(GateMode)g,gwds[w],0.30,42ULL,{0}}; tk[ti]=(Task){run_jgate,&jg[ti]}; ti++; }
        JM2 jm[5]; for (int a=0; a<5; a++) { jm[a]=(JM2){(ActMode)a,4.0,0.30,42ULL,{0}}; tk[9+a]=(Task){run_jm2,&jm[a]}; }
        JTFU jt[6]; double twds[3]={2.0,4.0,6.0};
        for (int m=0; m<2; m++) for (int w=0; w<3; w++) { int idx=m*3+w; jt[idx]=(JTFU){1,m,6000,0,twds[w],42ULL,{0},0,0,0,0}; tk[14+idx]=(Task){run_jtfu,&jt[idx]}; }
        run_tasks(tk, 20);
        printf("\n=== Cal 1: GateMLP1 (mod 59, H=128, eta=0.30, 5k ep, seed=42) ===\n");
        for (int i=0; i<9; i++) printf("%-8s wd=%.1f | tc=%5.1f%% pf=%5.1f%% pt=%5.1f%% te=%5.1f%% au=%.3f rnk=%4.1f\n",
            GATE_NAMES[jg[i].gm], jg[i].wd, jg[i].res.tc*100, jg[i].res.pf*100, jg[i].res.pt*100, jg[i].res.te*100, jg[i].res.au, jg[i].res.rank);
        printf("\n=== Cal 2: MLP2 (mod 59, H=128, wd=4.0, eta=0.30, 5k ep, seed=42) ===\n");
        for (int i=0; i<5; i++) printf("%-9s | tc=%5.1f%% pf=%5.1f%% pt=%5.1f%% te=%5.1f%% au=%.3f rnk=%4.1f\n",
            ACT_NAMES[jm[i].act], jm[i].res.tc*100, jm[i].res.pf*100, jm[i].res.pt*100, jm[i].res.te*100, jm[i].res.au, jm[i].res.rank);
        printf("\n=== Cal 3: Pre-RMSNorm 1L TF (mod 59, D=64, 6k ep, eta=0.30, seed=42) ===\n");
        for (int i=0; i<6; i++) printf("%-6s wd=%.1f | tc=%5.1f%% pf=%5.1f%% pt=%5.1f%% te=%5.1f%% au=%.3f rnk=%4.1f\n",
            jt[i].mlp_mode?"SwiGLU":"GELU", jt[i].wd, jt[i].res.tc*100, jt[i].res.pf*100, jt[i].res.pt*100, jt[i].res.te*100, jt[i].res.au, jt[i].res.rank);
        printf("Calibration done in %.2fs\n", now_sec()-t0);
        return 0;
    }

    if (argc>=2 && strcmp(argv[1],"--run-all")==0) {
        double tf_best_wd = (argc>=3)?atof(argv[2]):4.0;
        double t_all=now_sec();
        printf("Running Investigation #9 (tf_best_wd=%.1f)...\n", tf_best_wd);

        /* Exp 9A-1: GateMLP1 (45 pois + 9 clean = 54 runs) */
        double t0=now_sec();
        JGate *gp=calloc(45,sizeof(JGate)), *gc=calloc(9,sizeof(JGate));
        Task tk54[54]; int pi=0, ci=0, ti=0; double gwds[5]={1.0,2.0,3.0,4.0,5.0};
        for (int g=0; g<3; g++) for (int w=0; w<5; w++) for (int s=0; s<3; s++) {
            gp[pi]=(JGate){(GateMode)g,gwds[w],0.30,42ULL+(uint64_t)s,{0}}; tk54[ti++]=(Task){run_jgate,&gp[pi++]};
        }
        for (int g=0; g<3; g++) for (int s=0; s<3; s++) {
            gc[ci]=(JGate){(GateMode)g,4.0,0.0,42ULL+(uint64_t)s,{0}}; tk54[ti++]=(Task){run_jgate,&gc[ci++]};
        }
        run_tasks(tk54, ti);
        printf("[Exp 9A-1] 54 GateMLP1 runs done in %.2fs\n", now_sec()-t0);

        /* Exp 9A-2: MLP2 (45 pois + 15 clean = 60 runs) */
        t0=now_sec();
        JM2 *mp=calloc(45,sizeof(JM2)), *mc=calloc(15,sizeof(JM2));
        Task tk60[60]; pi=0; ci=0; ti=0; double mwds[3]={1.0,2.5,4.0};
        for (int a=0; a<5; a++) for (int w=0; w<3; w++) for (int s=0; s<3; s++) {
            mp[pi]=(JM2){(ActMode)a,mwds[w],0.30,42ULL+(uint64_t)s,{0}}; tk60[ti++]=(Task){run_jm2,&mp[pi++]};
        }
        for (int a=0; a<5; a++) for (int s=0; s<3; s++) {
            mc[ci]=(JM2){(ActMode)a,4.0,0.0,42ULL+(uint64_t)s,{0}}; tk60[ti++]=(Task){run_jm2,&mc[ci++]};
        }
        run_tasks(tk60, ti);
        printf("[Exp 9A-2] 60 MLP2 runs done in %.2fs\n", now_sec()-t0);

        /* Exp 9B: Pre-RMSNorm TF Sweep (8k ep, 30 runs incl. 6 Otsu retrains) */
        t0=now_sec();
        JTFU *tu=calloc(30,sizeof(JTFU)); Task tk30[30]; ti=0;
        double twds[4]={1.0,2.0,4.0,6.0};
        for (int m=0; m<2; m++) for (int w=0; w<4; w++) for (int s=0; s<3; s++) {
            int do_o=(fabs(twds[w]-tf_best_wd)<1e-6);
            tu[ti]=(JTFU){1,m,8000,do_o,twds[w],42ULL+(uint64_t)s,{0},0,0,0,0};
            tk30[ti]=(Task){run_jtfu,&tu[ti]}; ti++;
        }
        double nwds[2]={1.0,4.0};
        for (int w=0; w<2; w++) for (int s=0; s<3; s++) {
            tu[ti]=(JTFU){0,0,8000,0,nwds[w],42ULL+(uint64_t)s,{0},0,0,0,0};
            tk30[ti]=(Task){run_jtfu,&tu[ti]}; ti++;
        }
        run_tasks(tk30, ti);
        printf("[Exp 9B] 30 Transformer 8k-ep runs (+6 Otsu retrains) done in %.2fs\n", now_sec()-t0);

        /* Exp 9C: Basis-Free Embedding SVD Cast vs. Peter-Weyl Cast on Pre-RMSNorm A_5 TF */
        t0=now_sec();
        J9C j9[3];
        const double *Phi_sym = g_a5.Phi + (size_t)A5_OFF[4]*V_A5;
        for (int s=0; s<3; s++) {
            J9C *j=&j9[s]; memset(j,0,sizeof(*j)); j->seed=42ULL+(uint64_t)s; j->t_end=5000; j->t_mem=-1; j->t_trig=2500;
            Dataset ds; init_pair_ds(&ds, &g_a5, 0, 0.50, 0.0, j->seed);
            TFUni base; init_tfu(&base, 1, 2, V_A5, 128, 4, 512, ds.N_test>ds.N_train?ds.N_test:ds.N_train, j->seed);
            for (int ep=1; ep<=2500; ep++) {
                double tr=0; tfu_fwd(&base, ds.a_tr, ds.b_tr, ds.y_tr_obs, ds.N_train, 1, 0, &tr);
                tfu_bwd_step(&base, ds.a_tr, ds.b_tr, ds.N_train, ep, 0.001, 1.0);
                if (j->t_mem<0 && ep%100==0 && tr>=0.99) { j->t_mem=ep; j->t_trig=ep+1200; }
                if (j->t_mem>=0 && ep==j->t_trig) break;
            }
            /* Center W_E[0..59] across columns and eigendecompose 60x60 Gram matrix */
            double *Xc=malloc(V_A5*128*8), *G=malloc(V_A5*V_A5*8), *ev=malloc(V_A5*8), *Vm=malloc(V_A5*V_A5*8);
            for (int d=0; d<128; d++) {
                double mu=0; for (int g=0; g<V_A5; g++) mu+=base.P[0][g*128+d]; mu/=V_A5;
                for (int g=0; g<V_A5; g++) Xc[g*128+d]=base.P[0][g*128+d]-mu;
            }
            cblas_dgemm(CblasRowMajor,CblasNoTrans,CblasTrans,V_A5,V_A5,128,1.0,Xc,128,Xc,128,0.0,G,V_A5);
            jacobi_eigen_sym_n(V_A5, G, ev, Vm);
            j->Q_top=malloc(25*V_A5*8); j->Q_bot=malloc(25*V_A5*8);
            for (int k=0; k<25; k++) {
                for (int g=0; g<V_A5; g++) {
                    j->Q_top[k*V_A5+g]=Vm[g*V_A5+k];
                    j->Q_bot[k*V_A5+g]=Vm[g*V_A5+(V_A5-2-k)]; /* skip trivial zero-mode eigenvector at index 59 */
                }
            }
            j->ov_top=subspace_overlap(j->Q_top, Phi_sym);
            j->ov_bot=subspace_overlap(j->Q_bot, Phi_sym);
            j->n_pts=(j->t_end-j->t_trig)/250+1;
            J9CBr br[4]; Task tk4[4];
            for (int b=0; b<4; b++) { br[b]=(J9CBr){j,&base,&ds,b,{0}}; tk4[b]=(Task){run_9c_br,&br[b]}; }
            run_tasks(tk4, 4);
            for (int b=0; b<4; b++) memcpy(j->te[b], br[b].te_o, (size_t)j->n_pts*8);
            printf("  [9C A_5 seed=%llu] trig=%d ov_bot=%.3f ov_top=%.3f | ctrl=%.1f%% pw=%.1f%% svd_bot=%.1f%% svd_top=%.1f%%\n",
                   (unsigned long long)j->seed, j->t_trig, j->ov_bot, j->ov_top,
                   j->te[0][j->n_pts-1]*100, j->te[1][j->n_pts-1]*100, j->te[2][j->n_pts-1]*100, j->te[3][j->n_pts-1]*100);
            free(Xc); free(G); free(ev); free(Vm); free_tfu(&base); free_ds(&ds);
        }
        printf("[Exp 9C] Done in %.2fs\n", now_sec()-t0);

        FILE *f=fopen("inv9_results.json","w"); assert(f!=NULL);
        fprintf(f,"{\n\"meta\":{\"tf_best_wd\":%.1f,\"elapsed\":%.2f},\n", tf_best_wd, now_sec()-t_all);
        fprintf(f,"\"exp9a_gate_poison\":[\n");
        for (int i=0; i<45; i++) { fprintf(f,"%s{\"gate\":\"%s\",\"wd\":%.1f,\"seed\":%llu,",i?",\n":"",GATE_NAMES[gp[i].gm],gp[i].wd,(unsigned long long)gp[i].seed); write_eval(f,&gp[i].res); fprintf(f,"}"); }
        fprintf(f,"\n],\n\"exp9a_gate_clean\":[\n");
        for (int i=0; i<9; i++) { fprintf(f,"%s{\"gate\":\"%s\",\"wd\":%.1f,\"seed\":%llu,",i?",\n":"",GATE_NAMES[gc[i].gm],gc[i].wd,(unsigned long long)gc[i].seed); write_eval(f,&gc[i].res); fprintf(f,"}"); }
        fprintf(f,"\n],\n\"exp9a_mlp2_poison\":[\n");
        for (int i=0; i<45; i++) { fprintf(f,"%s{\"act\":\"%s\",\"wd\":%.1f,\"seed\":%llu,",i?",\n":"",ACT_NAMES[mp[i].act],mp[i].wd,(unsigned long long)mp[i].seed); write_eval(f,&mp[i].res); fprintf(f,"}"); }
        fprintf(f,"\n],\n\"exp9a_mlp2_clean\":[\n");
        for (int i=0; i<15; i++) { fprintf(f,"%s{\"act\":\"%s\",\"wd\":%.1f,\"seed\":%llu,",i?",\n":"",ACT_NAMES[mc[i].act],mc[i].wd,(unsigned long long)mc[i].seed); write_eval(f,&mc[i].res); fprintf(f,"}"); }
        fprintf(f,"\n],\n\"exp9b_tf\":[\n");
        for (int i=0; i<30; i++) {
            fprintf(f,"%s{\"arch\":\"%s\",\"mlp\":\"%s\",\"wd\":%.1f,\"seed\":%llu,",i?",\n":"",tu[i].use_rms?"rmsnorm":"nonorm",tu[i].mlp_mode?"swiglu":"gelu",tu[i].wd,(unsigned long long)tu[i].seed);
            write_eval(f,&tu[i].res);
            fprintf(f,",\"otsu_done\":%d,\"otsu_prec\":%.4f,\"otsu_rec\":%.4f,\"otsu_kept\":%.4f,\"retrain_te\":%.4f}",
                    tu[i].do_otsu,tu[i].otsu_prec,tu[i].otsu_rec,tu[i].otsu_kept,tu[i].retrain_te);
        }
        fprintf(f,"\n],\n\"exp9c_basis_free\":[");
        const char *bn[4]={"ctrl","pw_cast","svd_bot_cast","svd_top_cast"};
        for (int s=0; s<3; s++) {
            const J9C *j=&j9[s];
            fprintf(f,"%s{\"seed\":%llu,\"t_mem\":%d,\"t_trig\":%d,\"t_end\":%d,\"ov_bot\":%.4f,\"ov_top\":%.4f,\"te\":{",
                    s?",\n":"",(unsigned long long)j->seed,j->t_mem,j->t_trig,j->t_end,j->ov_bot,j->ov_top);
            for (int b=0; b<4; b++) { fprintf(f,"%s\"%s\":",b?",":"",bn[b]); write_darr(f,j->te[b],j->n_pts,4); }
            fprintf(f,"}}"); free(j9[s].Q_bot); free(j9[s].Q_top);
        }
        fprintf(f,"]\n}\n"); fclose(f);
        free(gp); free(gc); free(mp); free(mc); free(tu);
        printf("Wrote inv9_results.json in %.2fs total.\n", now_sec()-t_all);
        return 0;
    }

    printf("Usage:\n  %s --calibrate-inv9\n  %s --run-all [tf_best_wd]\n", argv[0], argv[0]);
    return 1;
}
