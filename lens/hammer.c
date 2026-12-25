/* hammer.c: keep improving a lens that already works. Knock it (nudge every number, or swap a glass), re-optimise, keep it if the
   mean contrast rose and the rules still hold, repeat. Layout and element count never change.

   Merit = sum over 9 fields x (T, S) x 10/20/30/40 lp/mm of (diffraction limit - contrast in the light that gets through) + penalties
   for the rules (limits come from lens/hammer.py, or gui/hammer_job.py in the app). 0.72 of merit = 1 point of mean contrast.

   Two front ends, one engine:
   - the app: hammer.wasm, run by the page in background workers (static/hammer_worker.js). Build it with build.sh; nothing to
     install or compile on the computer that runs the app. init / io / run / emit below are the whole interface.
   - the command line (tests, large batches):
       gcc -O3 -march=native -fno-math-errno -fno-trapping-math -fno-signed-zeros -fassociative-math -o hammer hammer.c -lm
       hammer SPEC GLASSES IN OUT SECONDS SEED ARM [NUDGE] [TEMP]      ARM: P polish only, N nudges, G nudges + glass swaps
       OUT.best = lens, OUT.safe = the same with firm rules, OUT.trace = every accepted lens with time and score, OUT.hops = every knock and what came of it */
#ifdef __wasm__
typedef __SIZE_TYPE__ size_t;
#define ENV(x) __attribute__((import_module("env"), import_name(x)))
ENV("sin") double sin(double); ENV("cos") double cos(double); ENV("tan") double tan(double); ENV("exp") double exp(double); ENV("log") double log(double);
ENV("pow") double pow(double, double); ENV("acos") double acos(double); ENV("atan2") double atan2(double, double); ENV("now") double now(void);
ENV("emit") void emit(int kind, double t, double score, double pen, double merit, double hops, double wins);
void *memcpy(void *d, const void *s, size_t n) { __asm__ volatile("local.get %0\nlocal.get %1\nlocal.get %2\nmemory.copy 0, 0" :: "r"(d), "r"(s), "r"(n)); return d; }
void *memset(void *d, int c, size_t n) { __asm__ volatile("local.get %0\nlocal.get %1\nlocal.get %2\nmemory.fill 0" :: "r"(d), "r"(c), "r"(n)); return d; }
static int memcmp_(const void *a, const void *b, size_t n) { const unsigned char *x = a, *y = b; for (size_t i = 0; i < n; i++) if (x[i] != y[i]) return x[i] - y[i]; return 0; }
#define memcmp memcmp_
#define fabs __builtin_fabs
#define sqrt __builtin_sqrt
#define rint __builtin_rint
#define isnan(x) __builtin_isnan(x)
#define isinf(x) __builtin_isinf(x)
static inline double fmin(double a, double b) { return a < b || b != b ? a : b; }
static inline double fmax(double a, double b) { return a > b || b != b ? a : b; }
#else
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
static double now(void) { struct timespec t; clock_gettime(CLOCK_PROCESS_CPUTIME_ID, &t); return t.tv_sec + 1e-9 * t.tv_nsec; }
#endif
#define NE 20
#define NS 44
#define NF 9
#define MAXR 400
#define NRIM 17
#define PI 3.14159265358979323846
typedef struct { int n, g[NE], cem[NE], stop; double c1[NE], c2[NE], t[NE], air[NE], s1, s2; } Sys;   /* stop = elements in front of it; s1, s2 = air before and after it */
typedef struct { int ns, st, ef[NE], eb[NE]; double c[NS], d[NS], n[3][NS]; } Surf;
typedef struct { int ok, nsp; double v[NF], dv[NF], vc[2][2], dvc[2][2], ru[3][NRIM], rv[3][NRIM], J[3][NRIM][4], rho[NF][32], sl[NF][32]; } Aim;
typedef struct { double M[72], score, efl, bfd, dist, lat07, lat1, ax, price, weight, track, back, pen, a[NS]; } Info;

/* spec */
static double F0, FN, HF, R0, SH7[2], SH1[2], FLT[NF], FLS[NF], FINE30, FINE40, L20, DISTM, LATM, AXM, BFM, TMIN, TMAX, BEND, ROOM, LENM, PRICEM, WEIGHTM, BFX = 0, EFT = .002, RELAX = 0;      /* BFX: longest back focus, 0 = none; EFT: how far the focal length may drift; RELAX 1: where the start misses the limits on distortion, colour or length, its own value is the limit */
static int NG, NSW;                                                                                           /* glasses 0..NSW-1 may be swapped in, the rest are only in this lens */
static double gn[200][3], gv[200], gp[200], gd[200];
static const double FX[NF] = {0, .15, .3, .45, .6, .7, .8, .9, 1.}, WW[3] = {.5, .25, .25};              /* colours d, F, C */
static double IDL[4], glx[2][16], glw[2][16], PW = 100; static int RI = 5, SP = 10, HI = 0; static long nev = 0;

static unsigned long long rs = 88172645463325252ULL;
static double U() { rs ^= rs << 13; rs ^= rs >> 7; rs ^= rs << 17; return (rs >> 11) * (1.0 / 9007199254740992.0); }
static double G1() { return sqrt(-2 * log(U() + 1e-300)) * cos(2 * PI * U()); }
static void gauleg(int n, double *x, double *w) {
  for (int i = 0; i < n; i++) { double z = cos(PI * (i + .75) / (n + .5)), pp;
    for (int k = 0; k < 100; k++) { double p1 = 1, p2 = 0; for (int j = 0; j < n; j++) { double p3 = p2; p2 = p1; p1 = ((2 * j + 1) * z * p2 - j * p3) / (j + 1); }
      pp = n * (z * p1 - p2) / (z * z - 1); double z1 = z; z = z1 - p1 / pp; if (fabs(z - z1) < 1e-14) break; }
    x[i] = (1 - z) / 2; w[i] = 1 / ((1 - z * z) * pp * pp); } }

static void build(const Sys *s, Surf *S) {
  int k = 0; S->st = -1;
  for (int i = 0; i < s->n; i++) {
    if (i == s->stop) { if (k) S->d[k - 1] = s->s1; S->st = k; S->c[k] = 0; for (int w = 0; w < 3; w++) S->n[w][k] = 1; S->d[k++] = s->s2; }
    if (i == 0 || !s->cem[i - 1]) { S->ef[i] = k; S->c[k++] = s->c1[i]; } else S->ef[i] = k - 1;
    S->d[k - 1] = s->t[i]; for (int w = 0; w < 3; w++) S->n[w][k - 1] = gn[s->g[i]][w];
    S->eb[i] = k; S->c[k] = s->c2[i]; for (int w = 0; w < 3; w++) S->n[w][k] = 1; S->d[k++] = i < s->n - 1 ? s->air[i] : 0; }
  if (s->stop == s->n) { S->d[k - 1] = s->s1; S->st = k; S->c[k] = 0; for (int w = 0; w < 3; w++) S->n[w][k] = 1; S->d[k++] = 0; }      /* stop behind the last glass */
  S->ns = k; }

/* n rays through surfaces 0..j1-1. z counts from the vertex of surface 0 on entry, from the last surface on exit */
static void tr(const Surf *S, int w, int j1, int n, double *restrict x, double *restrict y, double *restrict z, double *restrict L, double *restrict M, double *restrict N, double (*restrict R2)[MAXR]) {
  double n1 = 1;
  for (int j = 0; j < j1; j++) { double c = S->c[j], n2 = S->n[w][j], dz = j ? S->d[j - 1] : 0;
    if (j == S->st) for (int i = 0; i < n; i++) { double zz = z[i] - dz, t = -zz / N[i]; x[i] += t * L[i]; y[i] += t * M[i]; z[i] = 0; }
    else { double mu = n1 / n2, in2 = 1 / n2;
      for (int i = 0; i < n; i++) { double zz = z[i] - dz, b = N[i] - c * (x[i] * L[i] + y[i] * M[i] + zz * N[i]), g = c * (x[i] * x[i] + y[i] * y[i] + zz * zz) - 2 * zz, ci = sqrt(b * b - c * g), t = g / (b + ci);
        double X = x[i] + t * L[i], Y = y[i] + t * M[i], Z = zz + t * N[i], ct = sqrt(n2 * n2 - n1 * n1 * (1 - ci * ci)), q = (ct - n1 * ci) * in2;
        L[i] = mu * L[i] - q * c * X; M[i] = mu * M[i] - q * c * Y; N[i] = mu * N[i] + q * (1 - c * Z); x[i] = X; y[i] = Y; z[i] = Z; }
      n1 = n2; }
    if (R2) for (int i = 0; i < n; i++) R2[j][i] = x[i] * x[i] + y[i] * y[i]; } }
static void start(double th, int n, const double *u, const double *v, double *x, double *y, double *z, double *L, double *M, double *N) {
  double st = sin(th), ct = cos(th); for (int i = 0; i < n; i++) { x[i] = u[i]; y[i] = v[i] * ct; z[i] = -v[i] * st; L[i] = 0; M[i] = st; N[i] = ct; } }
static double bx[MAXR * 3], by[MAXR * 3], bz[MAXR * 3], bL[MAXR * 3], bM[MAXR * 3], bN[MAXR * 3], R2b[NS][MAXR];
static void stopxy(const Surf *S, int w, double th, int n, const double *u, const double *v, double *sx, double *sy) {
  start(th, n, u, v, bx, by, bz, bL, bM, bN); tr(S, w, S->st + 1, n, bx, by, bz, bL, bM, bN, 0); memcpy(sx, bx, n * 8); memcpy(sy, by, n * 8); }

/* ray through the middle of the stop */
static int chief1(const Surf *S, int w, double th, double *v, double *dv, int warm) {
  double u = 0, sx, sy, cap = .25 * F0;
  if (warm) { for (int k = 0; k < 8; k++) { stopxy(S, w, th, 1, &u, v, &sx, &sy); if (!(fabs(sy) < 1e3)) break; if (fabs(sy) < 1e-10 * R0) return 1; *v -= sy / *dv; } if (isnan(*v)) return 0; }
  for (int k = 0; k < 25; k++) { double uu[2] = {0, 0}, h = 1e-5 * F0, vv[2] = {*v, *v + h}, X[2], Y[2]; stopxy(S, w, th, 2, uu, vv, X, Y); if (isnan(Y[0]) || isnan(Y[1])) return 0;
    *dv = (Y[1] - Y[0]) / h; if (fabs(Y[0]) < 1e-9 * R0) return 1; double st = Y[0] / *dv; st = st > cap ? cap : st < -cap ? -cap : st; *v -= st; }
  return 0; }
/* rays round the edge of the judged beam: share tt x ss of the stop */
static int rim(const Surf *S, double th, double tt, double ss, double Rs, double vc, double *ru, double *rv, double (*J)[4], int warm) {
  double tx[NRIM], ty[NRIM], X[3 * NRIM], Y[3 * NRIM], uu[3 * NRIM], vv[3 * NRIM], tol = 2e-10 * R0; int n = NRIM;
  for (int i = 0; i < n; i++) { double p = -PI / 2 + PI * i / (n - 1); tx[i] = ss * Rs * cos(p); ty[i] = tt * Rs * sin(p); }
  if (warm) for (int k = 0; k < 7; k++) { stopxy(S, 0, th, n, ru, rv, X, Y); double e = 0;
    for (int i = 0; i < n; i++) { double ex = X[i] - tx[i], ey = Y[i] - ty[i], q = fabs(ex) + fabs(ey); if (!(q < 1e3)) { e = 1e9; break; } if (q > e) e = q; ru[i] -= J[i][0] * ex + J[i][1] * ey; rv[i] -= J[i][2] * ex + J[i][3] * ey; }
    if (e < tol) return 1; if (e > 1e8) break; }
  for (int i = 0; i < n; i++) { ru[i] = 0; rv[i] = vc; }
  double h = 1e-5 * F0;
  for (int m = 1; m <= 5; m++) { double f = m / 5.; int done = 0;
    for (int k = 0; k < (m == 5 ? 15 : 4); k++) {
      for (int i = 0; i < n; i++) { uu[i] = ru[i]; vv[i] = rv[i]; uu[n + i] = ru[i] + h; vv[n + i] = rv[i]; uu[2 * n + i] = ru[i]; vv[2 * n + i] = rv[i] + h; }
      stopxy(S, 0, th, 3 * n, uu, vv, X, Y); double e = 0;
      for (int i = 0; i < n; i++) { double ex = X[i] - f * tx[i], ey = Y[i] - f * ty[i], a = (X[n + i] - X[i]) / h, b = (X[2 * n + i] - X[i]) / h, c = (Y[n + i] - Y[i]) / h, d = (Y[2 * n + i] - Y[i]) / h, D = a * d - b * c;
        if (!(fabs(D) > 1e-9) || isnan(ex + ey)) return 0;
        J[i][0] = d / D; J[i][1] = -b / D; J[i][2] = -c / D; J[i][3] = a / D; double q = fabs(ex) + fabs(ey); if (q > e) e = q; ru[i] -= J[i][0] * ex + J[i][1] * ey; rv[i] -= J[i][2] * ex + J[i][3] * ey; }
      if (e < 5 * tol) { done = 1; break; } }
    if (m == 5 && !done) return 0; }
  return 1; }
/* how far the light that gets through reaches along each spoke: G = 1 where the first surface or the stop cuts it */
static void Gspoke(const Surf *S, double th, double vc, int n, const double *rho, const double *cp, const double *sp, const double *ia2, double *G) {
  double u[32], v[32]; for (int i = 0; i < n; i++) { u[i] = rho[i] * cp[i]; v[i] = vc + rho[i] * sp[i]; }
  start(th, n, u, v, bx, by, bz, bL, bM, bN); tr(S, 0, S->ns, n, bx, by, bz, bL, bM, bN, R2b); for (int i = 0; i < n; i++) G[i] = 0;
  for (int j = 0; j < S->ns; j++) for (int i = 0; i < n; i++) { double q = R2b[j][i] * ia2[j]; if (q > G[i]) G[i] = q; }
  for (int i = 0; i < n; i++) G[i] = isnan(bx[i] + bM[i]) ? 3 : sqrt(G[i]); }
static int bound(const Surf *S, double th, double vc, int n, double *rho, double *sl, const double *cp, const double *sp, const double *ia2, int warm) {
  double G[32], pr[32], pG[32], s0 = 1 / R0;
  if (warm) for (int k = 0; k < 7; k++) { Gspoke(S, th, vc, n, rho, cp, sp, ia2, G); double e = 0; for (int i = 0; i < n; i++) { double q = fabs(G[i] - 1); if (q > e) e = q; } if (e < 1e-8) return 1; if (e > .5) break;
    for (int i = 0; i < n; i++) { if (k && fabs(rho[i] - pr[i]) > 2e-6 * R0) { double s = (G[i] - pG[i]) / (rho[i] - pr[i]); if (s > .2 * sl[i] && s < 5 * sl[i]) sl[i] = s; } pr[i] = rho[i]; pG[i] = G[i]; rho[i] -= (G[i] - 1) / sl[i]; } }
  double lo[32], hi[32]; for (int i = 0; i < n; i++) { lo[i] = 0; hi[i] = 1.9 * R0; }
  for (int k = 0; k < 34; k++) { for (int i = 0; i < n; i++) rho[i] = .5 * (lo[i] + hi[i]); Gspoke(S, th, vc, n, rho, cp, sp, ia2, G); for (int i = 0; i < n; i++) if (G[i] > 1) hi[i] = rho[i]; else lo[i] = rho[i]; }
  for (int i = 0; i < n; i++) pr[i] = rho[i] * (1 - 1e-4);
  Gspoke(S, th, vc, n, pr, cp, sp, ia2, pG); Gspoke(S, th, vc, n, rho, cp, sp, ia2, G);
  for (int i = 0; i < n; i++) { sl[i] = (G[i] - pG[i]) / (rho[i] - pr[i]); if (!(sl[i] > .005 * s0)) sl[i] = .8 * s0; if (rho[i] < .012 * R0) return 0; }
  return 1; }
static inline double sag(double c, double r) { double q = 1 - c * c * r * r; return c * r * r / (1 + sqrt(q > 1e-6 ? q : 1e-6)); }
static double interp(const double *X, const double *Y, int n, double x) { if (x <= X[0]) return Y[0]; for (int i = 1; i < n; i++) if (x <= X[i]) return Y[i - 1] + (Y[i] - Y[i - 1]) * (x - X[i - 1]) / (X[i] - X[i - 1]); return Y[n - 1]; }
static const double CD[6] = {0, 20, 32, 50, 75, 120}, CK[6] = {.42, .42, .34, .30, .21, .19};
static double power(const Sys *s, int i) { double n = gn[s->g[i]][0], c1 = i && s->cem[i - 1] ? s->c2[i - 1] : s->c1[i], c2 = s->c2[i]; return ((n - 1) * (c1 - c2) + (n - 1) * (n - 1) * s->t[i] * c1 * c2 / n) * F0; }

/* residuals r: 72 contrast terms (squared they sum to limit - contrast), then one-sided penalties HG(how far past the limit, weight) */
static double FS = 1; static int KEEP = 0; static double KX[NF * 3 * MAXR], KY[NF * 3 * MAXR], KW[NF * 3 * MAXR], KP[NF][4];   /* frequency scale; where every ray lands, its weight, phase per field */
static double STIFF = 0;                                                                                       /* 1: firm weights on what the soft ones miss by a hair. For the last fit only: from scratch they cost 3 points of contrast */
static double BLADE = .8;                                                                                     /* mm each side of the open iris */
#ifdef __wasm__
#define SAYMISS(v, t) (void)0
#else
#define SAYMISS(v, t) printf("  misses by %.5f: %s\n", v, t)
#endif
static int WHY = 0;                                                                                          /* 1: name every limit that is missed */
#define HG(v, w) do { double _v = (v); r[k++] = _v > 0 ? _v * (w) * PW : 0; if (WHY && _v > 0) SAYMISS(_v, #v); } while (0)
static int eval(const Sys *s, Aim *A, double *r, int *nr, Info *I) {
  nev++; Surf S; build(s, &S); int ns = S.ns, k = 0; double a[NS], ia2[NS], efl[3], bfd[3];
  for (int w = 0; w < 3; w++) { double y = 1, u = 0, n = 1; for (int j = 0; j < ns; j++) { double n2 = S.n[w][j]; if (j) y += u * S.d[j - 1]; if (j != S.st) { u = (n * u - y * S.c[j] * (n2 - n)) / n2; n = n2; } } efl[w] = -1 / u; bfd[w] = -y / u; }
  if (!(efl[0] > .4 * F0 && efl[0] < 2.5 * F0 && bfd[0] > 2)) return 0;
  { double u = 0, v = R0, x, y, z, L, M, N; start(0, 1, &u, &v, &x, &y, &z, &L, &M, &N); tr(&S, 0, ns, 1, &x, &y, &z, &L, &M, &N, R2b); if (isnan(x + y + M)) return 0; for (int j = 0; j < ns; j++) a[j] = R2b[j][0]; }
  double Rs = sqrt(a[S.st]); int warm = A->ok;
  if (!warm) { double v = 0, dv = 1, th0 = 0; A->nsp = SP; int m = 1;                                      /* chief rays, opened from the axis outwards */
    for (int q = 1; q <= 20; q++) { double th = HF * q / 20., g = q > 1 ? v * sin(th) / sin(th0) : 0;
      if (q == 1) { double u = 0, sx, sy, vv = 1e-3; stopxy(&S, 0, 0., 1, &u, &vv, &sx, &sy); double mag = sy / 1e-3; vv = 0; stopxy(&S, 0, 1e-3, 1, &u, &vv, &sx, &sy); g = -sy / mag * sin(th) / 1e-3; }
      v = g; if (!chief1(&S, 0, th, &v, &dv, 0)) return 0; th0 = th;
      while (m < NF && FX[m] * HF <= th + 1e-9) { A->v[m] = v * sin(FX[m] * HF) / sin(th); A->dv[m] = dv; m++; } }
    A->v[0] = 0; for (int i = 0; i < 2; i++) for (int w = 0; w < 2; w++) { A->vc[i][w] = A->v[i ? 8 : 5]; A->dvc[i][w] = A->dv[i ? 8 : 5]; } }
  for (int m = 1; m < NF; m++) if (!chief1(&S, 0, FX[m] * HF, &A->v[m], &A->dv[m], 1)) return 0;
  for (int i = 0; i < 2; i++) for (int w = 0; w < 2; w++) if (!chief1(&S, w + 1, FX[i ? 8 : 5] * HF, &A->vc[i][w], &A->dvc[i][w], 1)) return 0;
  static const int rf[3] = {5, 7, 8};
  for (int q = 0; q < 3; q++) { double th = FX[rf[q]] * HF, x = (FX[rf[q]] - .7) / .3;                       /* clear apertures: judged beams at 0.7, 0.9 and 1 field */
    if (!rim(&S, th, SH7[0] + x * (SH1[0] - SH7[0]), SH7[1] + x * (SH1[1] - SH7[1]), Rs, A->v[rf[q]], A->ru[q], A->rv[q], A->J[q], warm)) return 0;
    start(th, NRIM, A->ru[q], A->rv[q], bx, by, bz, bL, bM, bN); tr(&S, 0, ns, NRIM, bx, by, bz, bL, bM, bN, R2b); for (int i = 0; i < NRIM; i++) if (isnan(bx[i] + bM[i])) return 0;
    for (int j = 0; j < ns; j++) for (int i = 0; i < NRIM; i++) if (R2b[j][i] > a[j]) a[j] = R2b[j][i]; }
  a[S.st] = Rs * Rs; for (int j = 0; j < ns; j++) { ia2[j] = 1 / a[j]; a[j] = sqrt(a[j]); }
  double yy[2][3];                                                                                           /* distortion, lateral colour at the paraxial focus */
  for (int i = 0; i < 2; i++) for (int w = 0; w < 3; w++) { double u = 0, v = w ? A->vc[i][w - 1] : A->v[i ? 8 : 5], x, y, z, L, M, N; start(FX[i ? 8 : 5] * HF, 1, &u, &v, &x, &y, &z, &L, &M, &N); tr(&S, w, ns, 1, &x, &y, &z, &L, &M, &N, 0); yy[i][w] = y + (bfd[0] - z) / N * M; if (isnan(yy[i][w])) return 0; }
  double dist = yy[1][0] / (efl[0] * tan(HF)) - 1, l07 = yy[0][1] - yy[0][2], l1 = yy[1][1] - yy[1][2];
  int nsp = SP, nri = RI; const double *gx = glx[HI], *gw = glw[HI]; double cp[32], sp[32]; for (int i = 0; i < nsp; i++) { double p = -PI / 2 + PI * (i + .5) / nsp; cp[i] = cos(p); sp[i] = sin(p); }
  if (A->nsp != nsp) { warm = 0; A->nsp = nsp; }
  double back = bfd[0], sum = 0; static double u[MAXR], v[MAXR], wt[MAXR];
  for (int m = 0; m < NF; m++) { double th = FX[m] * HF, *rho = A->rho[m];
    if (m == 0) for (int i = 0; i < nsp; i++) rho[i] = R0; else if (!bound(&S, th, A->v[m], nsp, rho, A->sl[m], cp, sp, ia2, warm)) return 0;
    int n = nsp * nri, q = 0; double tot = 0;
    for (int g = 0; g < nri; g++) { double sq = sqrt(gx[g]); for (int i = 0; i < nsp; i++, q++) { u[q] = rho[i] * sq * cp[i]; v[q] = A->v[m] + rho[i] * sq * sp[i]; wt[q] = gw[g] * rho[i] * rho[i]; tot += wt[q]; } }
    for (int i = 0; i < n; i++) wt[i] /= tot;
    double Tr[4] = {0}, Ti[4] = {0}, Sr[4] = {0}; static double sx[3][MAXR], sy[3][MAXR], px[3][MAXR], py[3][MAXR];
    for (int w = 0; w < 3; w++) { start(th, n, u, v, bx, by, bz, bL, bM, bN); tr(&S, w, ns, n, bx, by, bz, bL, bM, bN, 0); double chk = 0;
      for (int i = 0; i < n; i++) { sx[w][i] = bL[i] / bN[i]; sy[w][i] = bM[i] / bN[i]; px[w][i] = bx[i] - bz[i] * sx[w][i]; py[w][i] = by[i] - bz[i] * sy[w][i]; chk += px[w][i] + py[w][i]; } if (isnan(chk)) return 0; }
    if (m == 0) { double aa = 0, bb = 0; for (int w = 0; w < 3; w++) for (int i = 0; i < n; i++) { aa += WW[w] * wt[i] * (px[w][i] * sx[w][i] + py[w][i] * sy[w][i]); bb += WW[w] * wt[i] * (sx[w][i] * sx[w][i] + sy[w][i] * sy[w][i]); } back = -aa / bb; }   /* sharpest plane on the axis */
    double ref = 0; for (int i = 0; i < n; i++) ref += wt[i] * (py[0][i] + back * sy[0][i]);
    for (int w = 0; w < 3; w++) { double t1 = 0, t2 = 0, t3 = 0, t4 = 0, i1 = 0, i2 = 0, i3 = 0, i4 = 0, s1 = 0, s2 = 0, s3 = 0, s4 = 0, W = WW[w];
      for (int i = 0; i < n; i++) { double f = 10 * FS * (py[w][i] + back * sy[w][i] - ref), e = 10 * FS * (px[w][i] + back * sx[w][i]);
        f -= rint(f); e -= rint(e); double t = f * (PI / 2), x = t * t, sn = t * (1 + x * (-1. / 6 + x * (1. / 120 + x * (-1. / 5040 + x * (1. / 362880 - x / 39916800.))))), cs = 1 + x * (-.5 + x * (1. / 24 + x * (-1. / 720 + x * (1. / 40320 + x * (-1. / 3628800 + x / 479001600.)))));
        double c2 = cs * cs - sn * sn, s2_ = 2 * cs * sn, C = c2 * c2 - s2_ * s2_, Sn = 2 * c2 * s2_, C2 = C * C - Sn * Sn, S2 = 2 * C * Sn, C3 = C2 * C - S2 * Sn, S3 = C2 * Sn + S2 * C, C4 = C2 * C2 - S2 * S2, S4 = 2 * C2 * S2, ww = wt[i];
        t1 += ww * C; i1 += ww * Sn; t2 += ww * C2; i2 += ww * S2; t3 += ww * C3; i3 += ww * S3; t4 += ww * C4; i4 += ww * S4;
        t = e * (PI / 2); x = t * t; cs = 1 + x * (-.5 + x * (1. / 24 + x * (-1. / 720 + x * (1. / 40320 + x * (-1. / 3628800 + x / 479001600.))))); c2 = 2 * cs * cs - 1; C = 2 * c2 * c2 - 1; C2 = 2 * C * C - 1; C3 = 2 * C2 * C - C; C4 = 2 * C2 * C2 - 1;
        s1 += ww * C; s2 += ww * C2; s3 += ww * C3; s4 += ww * C4; }
      Tr[0] += W * t1; Tr[1] += W * t2; Tr[2] += W * t3; Tr[3] += W * t4; Ti[0] += W * i1; Ti[1] += W * i2; Ti[2] += W * i3; Ti[3] += W * i4; Sr[0] += W * s1; Sr[1] += W * s2; Sr[2] += W * s3; Sr[3] += W * s4; }
    if (KEEP) for (int w = 0; w < 3; w++) for (int i = 0; i < n; i++) { int j = (m * 3 + w) * n + i; KX[j] = px[w][i] + back * sx[w][i]; KY[j] = py[w][i] + back * sy[w][i] - ref; KW[j] = WW[w] * wt[i]; }
    if (KEEP) for (int q2 = 0; q2 < 4; q2++) KP[m][q2] = atan2(Ti[q2], Tr[q2]);
    double T[4], Q[4];
    for (int q2 = 0; q2 < 4; q2++) { T[q2] = sqrt(Tr[q2] * Tr[q2] + Ti[q2] * Ti[q2]); Q[q2] = fabs(Sr[q2]); r[k++] = sqrt(IDL[q2] * fmax(1 - T[q2], 0) + 1e-9); r[k++] = sqrt(IDL[q2] * fmax(1 - Q[q2], 0) + 1e-9); T[q2] *= IDL[q2]; Q[q2] *= IDL[q2]; sum += T[q2] + Q[q2]; if (I) { I->M[m * 8 + q2] = T[q2]; I->M[m * 8 + 4 + q2] = Q[q2]; } }
    HG(FLT[m] * 1.03 - (.3 * T[0] + .5 * T[1] + .2 * T[3]), 1); HG(FLS[m] * 1.03 - (.3 * Q[0] + .5 * Q[1] + .2 * Q[3]), 1); HG(FLT[m] * FINE40 + .007 + .011 * STIFF - T[3], 1 + 5 * STIFF); HG(FLS[m] * FINE40 + .007 + .011 * STIFF - Q[3], 1 + 5 * STIFF); HG(FLT[m] * FINE30 + .007 + .011 * STIFF - T[2], 1 + 5 * STIFF); HG(FLS[m] * FINE30 + .007 + .011 * STIFF - Q[2], 1 + 5 * STIFF);
    HG(m >= 7 ? L20 + .007 - T[1] : 0, 1); HG(m >= 7 ? L20 + .007 - Q[1] : 0, 1); }
  double hb[2]; for (int i = 0; i < 2; i++) { int m = i ? 8 : 1; double u0 = 0, v0 = A->v[m], x, y, z0, L, M, N; start(FX[m] * HF, 1, &u0, &v0, &x, &y, &z0, &L, &M, &N); tr(&S, 0, ns, 1, &x, &y, &z0, &L, &M, &N, 0); hb[i] = (y + (back - z0) / N * M) / tan(FX[m] * HF); }
  double dab = hb[1] / hb[0]; dab = dab * (1 + FX[1] * FX[1] * (dab - 1)) - 1;                                /* distortion as built: at the judged plane, against the image scale near the axis */
  HG(fabs(dab) - DISTM * .01 + 2e-4, 20); HG(efl[0] / F0 - 1 - EFT, 3 + 12 * STIFF); HG(1 - EFT - efl[0] / F0, 3 + 12 * STIFF); HG(1.0005 - (fmin(bfd[0], back) + (s->stop == s->n ? s->s1 : 0)) / BFM, 3); HG(BFX > 0 ? (bfd[0] + (s->stop == s->n ? s->s1 : 0)) / BFX - .9995 : 0, 3); HG(fabs(dist) - DISTM * .01 + 2e-4, 20); HG(fabs(l07) / (LATM * 1e-3) - .985, .5); HG(fabs(l1) / (LATM * 1e-3) - .985, .5);
  double fmx = fmax(bfd[0], fmax(bfd[1], bfd[2])), fmn = fmin(bfd[0], fmin(bfd[1], bfd[2])); HG((fmx - fmn) / FN - AXM * .985e-3, 3);
  double P = 0, W = 0, dep = 0, Dm = 0, trk = back; for (int j = 0; j < ns - 1; j++) trk += S.d[j];
  double z = 0, zf[NE], zb[NE], h_[NE];
  for (int j = 0, i = 0; j < ns; j++) { for (i = 0; i < s->n; i++) { if (S.ef[i] == j) zf[i] = z; if (S.eb[i] == j) zb[i] = z; } z += S.d[j]; }
  double u1 = F0 / 24; if (u1 > 4) u1 = 4; if (u1 < 1) u1 = 1; u1 = 1 / u1;                                    /* millimetre penalties count less on long lenses */
  for (int i = 0; i < s->n; i++) { int f = S.ef[i], b = S.eb[i], g = s->g[i]; double t = s->t[i], a1 = a[f], a2 = a[b], h = fmax(a1, a2), D = 2 * h, c1 = S.c[f], c2 = S.c[b]; h_[i] = h;
    dep += t; if (D > Dm) Dm = D; HG(t / D - interp(CD, CK, 6, D) * .985, 1); HG(fmax(fmin(fmax(TMIN, .05 * D), 1.2), D / 35) * 1.012 - t, .5); HG(t / TMAX - .999, 1);
    HG(fmax(.8, .025 * D) * 1.018 + .004 - (t + sag(c2, a2) - sag(c1, a1)), .5);
    double sl = (i ? .85 : .95) * .998; HG(fabs(c1) * a1 - sl, 1); HG(fabs(c2) * a2 - sl, 1);
    HG((fabs(c1 + c2) - (BEND - .02) * fabs(c1 - c2)) * F0 * .2, 1); HG(.152 - fabs(power(s, i)), 1);
    P += PI * (h + 1) * (h + 1) * t / 1000 * gp[g]; double vol = 0; for (int q = 0; q < 16; q++) { double rr = h * sqrt((q + .5) / 16); vol += t - sag(c1, fmin(rr, a1)) + sag(c2, fmin(rr, a2)); } W += vol / 16 * PI * h * h / 1000 * gd[g];
    if (s->cem[i] || i == s->n - 1) { if (i && s->cem[i - 1] && !s->cem[i]) { double pm = -1e9, pn = 1e9; for (int j = i;; j--) { double p = power(s, j); if (p > pm) pm = p; if (p < pn) pn = p; if (!j || !s->cem[j - 1]) break; } HG(pn + .1, 1); HG(.1 - pm, 1); } else { HG(0, 1); HG(0, 1); } }
    else if (i && s->cem[i - 1]) { double pm = -1e9, pn = 1e9; for (int j = i;; j--) { double p = power(s, j); if (p > pm) pm = p; if (p < pn) pn = p; if (!j || !s->cem[j - 1]) break; } HG(pn + .1, 1); HG(.1 - pm, 1); }
    else { HG(0, 1); HG(0, 1); } }
  for (int i = 0; i < s->n; i++) for (int j = i + 1; j < s->n && j <= i + 3; j++) {                          /* glass out to the ground rim must stay apart, also past a smaller neighbour */
    int joined = 1; for (int m = i; m < j; m++) joined &= s->cem[m]; double b1 = a[S.eb[i]], b2 = a[S.ef[j]], r1 = 1.02 * b1, r2 = 1.02 * b2, RR = fmin(1.02 * h_[i] + 1, 1.02 * h_[j] + 1), in = 0, w = 1e9;
    for (int m = i + 1; m < j; m++) in = fmax(in, 1.02 * h_[m] + 1);
    if (!joined && in < RR) { double g0 = zf[j] - zb[i]; for (int q = 0; q < 7; q++) { double rr = q == 0 ? RR : q == 1 ? fmin(r1, RR) : q == 2 ? fmin(r2, RR) : RR * (q - 2) / 5.; if (rr < in) rr = in; double gg = g0 + sag(S.c[S.ef[j]], fmin(rr, r2)) - sag(S.c[S.eb[i]], fmin(rr, r1)); if (gg < w) w = gg; } }
    HG(.036 - w, .5 * u1); if (j == i + 1) HG(s->cem[i] ? 0 : .066 - (zf[j] - zb[i]), .5 * u1); }
  int in_ = s->stop && s->stop < s->n; double room = (s->stop < s->n ? s->s2 : 0) + (s->stop ? s->s1 : 0); HG(ROOM * (in_ ? 1 : .5) * 1.004 + .005 - room, .5 * u1);
  for (int q = 0; q < 5; q++) { double rr = Rs * (FN / 16 + (1 - FN / 16) * q / 4.); if (s->stop) HG(sag(S.c[S.eb[s->stop - 1]], fmin(rr, a[S.eb[s->stop - 1]])) + .016 - s->s1, .5 * u1); else HG(0, 1); if (s->stop < s->n) HG(-sag(S.c[S.ef[s->stop]], fmin(rr, a[S.ef[s->stop]])) + .016 - s->s2, .5 * u1); else HG(0, 1); }
  for (int sd = 0; sd < 2; sd++) { int e = s->stop - 1 + sd; if (e < 0 || e >= s->n) continue; int j = sd ? S.ef[e] : S.eb[e]; double rim = 1.02 * h_[e] + 1, w = 1e9;      /* room for the open iris blades, out to the rim of the glass */
    for (int q = 0; q < 7; q++) { double rr = Rs + fmax(rim - Rs, 0) * q / 6, g = sd ? s->s2 + sag(S.c[j], fmin(rr, 1.02 * a[j])) : s->s1 - sag(S.c[j], fmin(rr, 1.02 * a[j])); if (g < w) w = g; }
    HG(BLADE - w, .5 * u1); }
  HG(s->stop ? -.1 * R0 - s->s1 : 0, .5); HG(-.1 * R0 - s->s2, .5);
  { double wl = log(F0 / 100) / log(2); wl = wl < 0 ? 0 : wl > 1 ? 1 : wl; double Df = Dm + wl * (fmin(Dm, F0 / FN) - Dm); HG(dep / Df / (.5371 * exp(.1081 * s->n)) - .999, 1); }      /* long lenses: the depth rule counts the axis beam, not the wider corner beams */ HG(trk / LENM - .995, 3); HG(P / PRICEM - .998, 3); HG(W / WEIGHTM - .998, 3);
  *nr = k; for (int i = 0; i < k; i++) if (isnan(r[i]) || isinf(r[i])) return 0;
  A->ok = 1;
  if (I) { I->score = 100 * sum / 72; I->efl = efl[0]; I->bfd = bfd[0]; I->dist = fabs(dab) > fabs(dist) ? dab : dist; I->lat07 = l07; I->lat1 = l1; I->ax = (fmx - fmn) / FN; I->price = P; I->weight = W; I->track = trk; I->back = back; double p = 0; for (int i = 0; i < k; i++) if (i >= NF * 16 || i % 16 >= 8) p += r[i] * r[i]; I->pen = p; memcpy(I->a, a, sizeof a); }
  return 1; }
static double evF(const Sys *s, Aim *A, double *r, int *nr, Info *I) { if (!eval(s, A, r, nr, I)) return 1e9; double f = 0; for (int i = 0; i < *nr; i++) f += r[i] * r[i]; return f; }

#define MV 100
#define MR 900
static double JJ[MV][MR], HC, HT, SC, ST, CC, CT;                                                             /* steps, scales and caps of curvatures and distances */
static int vars(Sys *s, double **p, double *h, int *isc) { int k = 0;
#define VC(x) (p[k] = &(x), h[k] = HC, isc[k++] = 1)
#define VT(x) (p[k] = &(x), h[k] = HT, isc[k++] = 0)
  for (int i = 0; i < s->n; i++) { if (i == 0 || !s->cem[i - 1]) VC(s->c1[i]); VC(s->c2[i]); VT(s->t[i]); if (i < s->n - 1 && !s->cem[i] && s->stop != i + 1) VT(s->air[i]); }
  if (s->stop) VT(s->s1); if (s->stop < s->n) VT(s->s2); return k; }
static void sync(Sys *s) { for (int i = 1; i < s->n; i++) if (s->cem[i - 1]) s->c1[i] = s->c2[i - 1]; }
static void jac(Sys *s, const Aim *A, const double *r, int nr, double **p, const double *h, int nv) { double r1[MR];
  for (int j = 0; j < nv; j++) { Aim B = *A; double o = *p[j]; *p[j] = o + h[j]; sync(s); int n2; int ok = eval(s, &B, r1, &n2, 0); *p[j] = o; for (int i = 0; i < nr; i++) JJ[j][i] = ok ? (r1[i] - r[i]) / h[j] : 0; } sync(s); }
/* damped least squares with Broyden updates between full Jacobians */
static double lm(Sys *s, Aim *A, int it, double tol, double tmax) {
  double r[MR], r1[MR]; int nr; double F = evF(s, A, r, &nr, 0); if (F >= 1e9) { A->ok = 0; F = evF(s, A, r, &nr, 0); if (F >= 1e9) return F; }
  double lam = 1e-2, *p[MV], h[MV], hist[8], g[MV], dx[MV], D[MV], dl[MV]; int isc[MV]; for (int i = 0; i < 8; i++) hist[i] = 1e300;
  static double H[MV][MV], C[MV][MV], r0[MR]; int age = 0, fresh = 1, nv = vars(s, p, h, isc);
  for (int q = 0; q < it && now() < tmax; q++) {
    if (!fresh && age < 4) { double nn = 0; for (int j = 0; j < nv; j++) { double sc = isc[j] ? SC : ST; nn += dl[j] * dl[j] / (sc * sc); }
      if (nn > 0) { for (int i = 0; i < nr; i++) r0[i] = r[i] - r0[i]; for (int j = 0; j < nv; j++) if (dl[j] != 0) for (int i = 0; i < nr; i++) r0[i] -= JJ[j][i] * dl[j]; for (int j = 0; j < nv; j++) { double sc = isc[j] ? SC : ST, w = dl[j] / (sc * sc) / nn; for (int i = 0; i < nr; i++) JJ[j][i] += r0[i] * w; } } age++; }
    else { age = 0; fresh = 1; jac(s, A, r, nr, p, h, nv); }
    memcpy(r0, r, sizeof r0);
    for (int a = 0; a < nv; a++) { double t = 0; for (int i = 0; i < nr; i++) t += JJ[a][i] * r[i]; g[a] = t; for (int b = 0; b <= a; b++) { double z = 0; for (int i = 0; i < nr; i++) z += JJ[a][i] * JJ[b][i]; H[a][b] = z; } }
    for (int a = 0; a < nv; a++) { double sc = isc[a] ? SC : ST; D[a] = H[a][a] + .02 / (sc * sc); }
    int good = 0; Sys o = *s;
    for (int t_ = 0; t_ < 7; t_++) { int bad = 0;
      for (int a = 0; a < nv && !bad; a++) for (int b = 0; b <= a; b++) { double z = H[a][b] + (a == b ? lam * D[a] : 0); for (int c = 0; c < b; c++) z -= C[a][c] * C[b][c]; if (a == b) { if (z <= 0) { bad = 1; break; } C[a][a] = sqrt(z); } else C[a][b] = z / C[b][b]; }
      if (!bad) { for (int a = 0; a < nv; a++) { double z = -g[a]; for (int c = 0; c < a; c++) z -= C[a][c] * dx[c]; dx[a] = z / C[a][a]; } for (int a = nv - 1; a >= 0; a--) { double z = dx[a]; for (int c = a + 1; c < nv; c++) z -= C[c][a] * dx[c]; dx[a] = z / C[a][a]; }
        double m = 0; for (int a = 0; a < nv; a++) { double q2 = fabs(dx[a]) / (isc[a] ? CC : CT); if (q2 > m) m = q2; } double f = m > 1 ? 1 / m : 1; for (int a = 0; a < nv; a++) *p[a] += f * dx[a]; sync(s); Aim B = *A; int n2; double F1 = evF(s, &B, r1, &n2, 0);
        if (F1 < F) { for (int a = 0; a < nv; a++) dl[a] = f * dx[a]; fresh = t_ > 1 || F - F1 < .002 * F; F = F1; memcpy(r, r1, sizeof r); *A = B; good = 1; lam *= t_ == 0 ? .25 : 1; if (lam < 1e-7) lam = 1e-7; break; } }
      *s = o; lam *= t_ > 2 ? 12 : 5; if (lam > 1e6 || (age && t_ >= 2)) break; }
    if (!good) { if (age == 0) break; fresh = 1; age = 0; lam = fmin(lam, 1e-1); continue; }
    int hh = q % 8; if (q >= 8 && hist[hh] - F < tol) break; hist[hh] = F; }
  return F; }

/* second optimiser: Newton-like steps on where the rays land. The contrast is a sum of cosines of the ray heights, so its curvature is known ray by
   ray (weights below, kept positive); the slope is taken from the merit itself. Far better steps than differences of the 72 contrasts */
static double lm2(Sys *s, Aim *A, int it, double tol, double tmax) {
  static double r[MR], r1[MR], X0[NF * 3 * MAXR], Y0[NF * 3 * MAXR], W0[NF * 3 * MAXR], H[MV][MV], C[MV][MV], JC[MV][MR]; static float JX[MV][NF * 3 * MAXR] __attribute__((aligned(64))), JY[MV][NF * 3 * MAXR] __attribute__((aligned(64))), VX[NF * 3 * MAXR] __attribute__((aligned(64))), VY[NF * 3 * MAXR] __attribute__((aligned(64))), TA[NF * 3 * MAXR] __attribute__((aligned(64))), TB[NF * 3 * MAXR] __attribute__((aligned(64)));
  int nr, n2, n = RI * SP, N = NF * 3 * n; KEEP = 1; double F = evF(s, A, r, &nr, 0); if (F >= 1e9) { A->ok = 0; F = evF(s, A, r, &nr, 0); if (F >= 1e9) { KEEP = 0; return F; } }
  double lam = 1e-2, *p[MV], h[MV], g[MV], dx[MV], D[MV], hist[8]; int isc[MV], nv = vars(s, p, h, isc), pen[MR], np = 0; for (int i = 0; i < 8; i++) hist[i] = 1e300; for (int i = 0; i < nr; i++) if (i >= NF * 16 || i % 16 >= 8) pen[np++] = i;
  for (int q = 0; q < it && now() < tmax; q++) {
    memcpy(X0, KX, N * 8); memcpy(Y0, KY, N * 8); memcpy(W0, KW, N * 8);
    for (int m = 0; m < NF; m++) for (int j = m * 3 * n; j < (m + 1) * 3 * n; j++) { double hx = 0, hy = 0; for (int f = 0; f < 4; f++) { double k = 2 * PI * 10 * (f + 1) * FS, a = cos(k * X0[j] / 2), b = cos((k * Y0[j] - KP[m][f]) / 2); hx += IDL[f] * k * k * (.08 + .92 * a * a); hy += IDL[f] * k * k * (.08 + .92 * b * b); } VX[j] = .5 * W0[j] * hx; VY[j] = .5 * W0[j] * hy; }
    for (int a = 0; a < nv; a++) { Aim B = *A; double o = *p[a]; *p[a] = o + h[a]; sync(s); double F1 = evF(s, &B, r1, &n2, 0); *p[a] = o; double ih = 1 / h[a];
      if (F1 >= 1e9) { g[a] = 0; memset(JX[a], 0, N * 4); memset(JY[a], 0, N * 4); memset(JC[a], 0, np * 8); continue; }
      g[a] = (F1 - F) * ih / 2; for (int i = 0; i < np; i++) JC[a][i] = (r1[pen[i]] - r[pen[i]]) * ih;
      for (int j = 0; j < N; j++) { JX[a][j] = (KX[j] - X0[j]) * ih; JY[a][j] = (KY[j] - Y0[j]) * ih; }
      for (int m = 0; m < NF; m++) { double z = 0; for (int j = m * 3 * n; j < (m + 1) * 3 * n; j++) z += W0[j] * JY[a][j]; float zf = z; for (int j = m * 3 * n; j < (m + 1) * 3 * n; j++) JY[a][j] -= zf; } }
    sync(s);
    for (int a = 0; a < nv; a++) { for (int j = 0; j < N; j++) { TA[j] = JX[a][j] * VX[j]; TB[j] = JY[a][j] * VY[j]; } for (int b = 0; b <= a; b++) { float z = 0; const float *P = JX[b], *Q = JY[b]; for (int j = 0; j < N; j++) z += TA[j] * P[j] + TB[j] * Q[j]; double d = z; for (int i = 0; i < np; i++) d += JC[a][i] * JC[b][i]; H[a][b] = d; } }
    for (int a = 0; a < nv; a++) { double sc = isc[a] ? SC : ST; D[a] = H[a][a] + .02 / (sc * sc); }
    int good = 0; Sys o = *s;
    for (int t_ = 0; t_ < 8; t_++) { int bad = 0;
      for (int a = 0; a < nv && !bad; a++) for (int b = 0; b <= a; b++) { double z = H[a][b] + (a == b ? lam * D[a] : 0); for (int c = 0; c < b; c++) z -= C[a][c] * C[b][c]; if (a == b) { if (z <= 0) { bad = 1; break; } C[a][a] = sqrt(z); } else C[a][b] = z / C[b][b]; }
      if (!bad) { for (int a = 0; a < nv; a++) { double z = -g[a]; for (int c = 0; c < a; c++) z -= C[a][c] * dx[c]; dx[a] = z / C[a][a]; } for (int a = nv - 1; a >= 0; a--) { double z = dx[a]; for (int c = a + 1; c < nv; c++) z -= C[c][a] * dx[c]; dx[a] = z / C[a][a]; }
        double m = 0; for (int a = 0; a < nv; a++) { double q2 = fabs(dx[a]) / (isc[a] ? CC : CT); if (q2 > m) m = q2; } double f = m > 1 ? 1 / m : 1; for (int a = 0; a < nv; a++) *p[a] += f * dx[a]; sync(s); Aim B = *A; double F1 = evF(s, &B, r1, &n2, 0);
        if (F1 < F) { F = F1; memcpy(r, r1, sizeof r); *A = B; good = 1; lam *= t_ == 0 ? .2 : 1; if (lam < 1e-9) lam = 1e-9; break; } }
      *s = o; lam *= 6; if (lam > 1e7) break; }
    if (!good) break; int hh = q % 8; if (q >= 8 && hist[hh] - F < tol) break; hist[hh] = F; }
  KEEP = 0; return F; }
static int OPT = 2; static double fit(Sys *s, Aim *A, int it, double tol, double tmax) { return OPT == 2 ? lm2(s, A, it, tol, tmax) : lm(s, A, it, tol, tmax); }
/* first at fs x the frequencies (a wider bowl), then at the real ones */
static double coarse(Sys *s, Aim *A, double fs, int i1, int i2, double tol, double tmax) { FS = fs; fit(s, A, i1, 1e-2, tmax); FS = 1; return fit(s, A, i2, tol, tmax); }

static void res(int hi) { HI = hi; if (hi) { RI = 9; SP = 20; } else { RI = 5; SP = 10; } }

static int rglass(int g) { for (int q = 0; q < 300; q++) { int j = (int)(U() * NSW); if (j == g) continue; double d = pow((gn[j][0] - gn[g][0]) / .05, 2) + pow((gv[j] - gv[g]) / 7, 2); if (U() < exp(-d / 2)) return j; } return (int)(U() * NSW); }
/* new glass, element power held where a free face allows it */
static void setglass(Sys *s, int i, int g) { double f = (gn[s->g[i]][0] - 1) / (gn[g][0] - 1); int L = i && s->cem[i - 1], R = s->cem[i]; s->g[i] = g; double c1 = L ? s->c2[i - 1] : s->c1[i], d = (c1 - s->c2[i]) * f; if (!L && !R) { s->c1[i] *= f; s->c2[i] *= f; } else if (L && !R) s->c2[i] = c1 - d; else if (!L) s->c1[i] = s->c2[i] + d; }
/* every single glass swap ranked by the merit it should reach after re-optimising, from one linear model of the lens */
typedef struct { double f; int e, g; } Cand; static Cand cand[NE * 200]; static int nc = 0; static Sys ranked;
static void sortc(void) { for (int h = nc / 2; h > 0; h /= 2) for (int i = h; i < nc; i++) { Cand t = cand[i]; int j = i; for (; j >= h && cand[j - h].f > t.f; j -= h) cand[j] = cand[j - h]; cand[j] = t; } }
static void rankg(const Sys *s0, Aim *A) {
  Sys s = *s0; ranked = s; nc = 0; double r[MR], r1[MR]; int nr; if (!eval(&s, A, r, &nr, 0)) return; double *p[MV], h[MV]; int isc[MV], nv = vars(&s, p, h, isc); static double H[MV][MV], Q[4][MR]; jac(&s, A, r, nr, p, h, nv);
  for (int a = 0; a < nv; a++) for (int b = 0; b <= a; b++) { double z = 0; for (int i = 0; i < nr; i++) z += JJ[a][i] * JJ[b][i]; if (a == b) { double sc = isc[a] ? 2.5 * SC : 3.3 * ST; z = z * 1.001 + .05 / (sc * sc); } for (int c = 0; c < b; c++) z -= H[a][c] * H[b][c]; H[a][b] = a == b ? sqrt(fmax(z, 1e-12)) : z / H[b][b]; }
  for (int e = 0; e < s.n; e++) { int g0 = s.g[e], bad = 0; memcpy(gn[NG], gn[g0], 24); gv[NG] = gv[g0]; gp[NG] = gp[g0]; gd[NG] = gd[g0]; s.g[e] = NG; memcpy(Q[0], r, sizeof r);
    for (int w = 0; w < 3; w++) { Aim B = *A; int n2; gn[NG][w] += 2e-5; if (!eval(&s, &B, r1, &n2, 0)) bad = 1; gn[NG][w] -= 2e-5; for (int i = 0; i < nr; i++) Q[w + 1][i] = (r1[i] - r[i]) / 2e-5; }
    double dP[MR], dW[MR]; { Aim B = *A; int n2; gp[NG] += .01; eval(&s, &B, dP, &n2, 0); gp[NG] -= .01; gd[NG] += .01; eval(&s, &B, dW, &n2, 0); gd[NG] -= .01; for (int i = 0; i < nr; i++) { dP[i] = (dP[i] - r[i]) / .01; dW[i] = (dW[i] - r[i]) / .01; } }
    s.g[e] = g0; if (bad) continue; double G[6][6], Y[6][MV], *V[6] = {Q[0], Q[1], Q[2], Q[3], dP, dW};
    for (int a = 0; a < 6; a++) for (int c = 0; c < nv; c++) { double z = 0; for (int i = 0; i < nr; i++) z += JJ[c][i] * V[a][i]; for (int b = 0; b < c; b++) z -= H[c][b] * Y[a][b]; Y[a][c] = z / H[c][c]; }
    for (int a = 0; a < 6; a++) for (int b = 0; b < 6; b++) { double z = 0; for (int i = 0; i < nr; i++) z += V[a][i] * V[b][i]; for (int c = 0; c < nv; c++) z -= Y[a][c] * Y[b][c]; G[a][b] = z; }
    for (int g = 0; g < NSW; g++) if (g != g0) { double v[6] = {1, gn[g][0] - gn[g0][0], gn[g][1] - gn[g0][1], gn[g][2] - gn[g0][2], gp[g] - gp[g0], gd[g] - gd[g0]}, z = 0; for (int a = 0; a < 6; a++) for (int b = 0; b < 6; b++) z += v[a] * v[b] * G[a][b]; cand[nc++] = (Cand){z + 80 * v[1] * v[1], e, g}; } }
  sortc(); }

/* the same lens at the fine sampling: the coarse rays can be fooled by a strongly aberrated beam */
static double fine(Sys *s, int it, Info *I) { static double r[MR]; int nr; Aim A; A.ok = 0; res(1); double q = evF(s, &A, r, &nr, I); if (it && q < 1e9) { q = fit(s, &A, it, 1e-3, now() + 15); evF(s, &A, r, &nr, I); } res(0); return q; }

static double lastk;
static void nudge(Sys *s, double k) { lastk = k; for (int i = 0; i < s->n; i++) { s->c1[i] *= 1 + k * G1(); s->c2[i] *= 1 + k * G1(); s->t[i] *= 1 + k * G1(); s->air[i] *= 1 + k * G1(); } s->s1 *= 1 + k * G1(); s->s2 *= 1 + k * G1(); sync(s); }
/* one knock; what it was goes to OP: kind 0 nudge (k), 1 ranked swap, 2 near swap (e1: g0 > g1, and e2 > g2 if e2 >= 0) */
static struct { int kind, e1, g0, g1, e2, g2; double k; } OP;
static void knock(Sys *s, int arm, double fix) { lastk = 0; OP.e2 = -1; OP.k = 0; double x = arm == 'G' ? U() : 1;
  if (x < .4 && nc) { int q = (int)(-log(U() + 1e-9) * 18); if (q >= nc) q = nc - 1; Cand k = cand[q]; OP.kind = 1; OP.e1 = k.e; OP.g0 = s->g[k.e]; OP.g1 = k.g; setglass(s, k.e, k.g); for (int i = q; i < nc - 1; i++) cand[i] = cand[i + 1]; nc--; }
  else if (x < .6) { int i = (int)(U() * s->n), g = rglass(s->g[i]); OP.kind = 2; OP.e1 = i; OP.g0 = s->g[i]; OP.g1 = g; setglass(s, i, g); if (U() < .35) { i = (int)(U() * s->n); g = rglass(s->g[i]); setglass(s, i, g); OP.e2 = i; OP.g2 = g; } }
  else { OP.kind = 0; OP.k = fix > 0 ? fix : .0008 * pow(40, U()); nudge(s, OP.k); }
  sync(s); }

/* what the front ends get to see */
enum { START, LOW, POLISHED, BETTER, FINAL, HOP, FOOLED, SAFE };                                                /* SAFE: the final lens once more with firm rules, for when a check says that it misses one */
typedef struct { double t, F, q, co, Fb, dt; int stage, better, take; } Hop;
static void show(int kind, const Sys *s, const Info *I, double t, double F, long hop, long win, const Hop *h);

static void ready(void) { static int done = 0; HF *= PI / 180; R0 = F0 / FN / 2; HC = 5e-5 / F0; HT = 2e-5 * F0; SC = .1 / F0; ST = .025 * F0; CC = .5 / F0; CT = .17 * F0;
  for (int i = 0; i < 4; i++) { double q = (i + 1) * 10 * .5875618e-3 * FN; IDL[i] = q < 1 ? 2 / PI * (acos(q) - q * sqrt(1 - q * q)) : 0; }
  if (!done) { gauleg(5, glx[0], glw[0]); gauleg(9, glx[1], glw[1]); done = 1; } }

/* secs of work on one core, from cur. starts: which of the three polishes to try (1 real frequencies, 2 from half of them, 4 from .3), 0 = lens is
   polished already. PRICEM, WEIGHTM < 0: that many times the start's own. Returns 0, or 5 when the start does not trace; the best lens is left in *cur */
static int go(Sys *cur_, double secs, int seed, int arm, int starts, double fix, double T0) {
  Sys cur = *cur_, best; static Aim A; static Info I; double r[MR]; int nr; sync(&cur); PW = 100; WHY = 0; STIFF = 0; KEEP = 0; FS = 1; nc = 0; memset(&ranked, 0, sizeof ranked);
  rs = 88172645463325252ULL ^ (unsigned long long)seed * 2654435761ULL * 7919; for (int i = 0; i < 20; i++) U();
  double t0 = now(), tend = t0 + secs; memset(&A, 0, sizeof A); res(1);
  if (PRICEM < 0 || WEIGHTM < 0 || RELAX > 0) { double p = PRICEM, w = WEIGHTM; PRICEM = WEIGHTM = 1e9; if (evF(&cur, &A, r, &nr, &I) >= 1e9) return 5; PRICEM = p < 0 ? -p * I.price : p; WEIGHTM = w < 0 ? -w * I.weight : w;
    if (RELAX > 0) { double di = fabs(I.dist) * 100, la = fmax(fabs(I.lat07), fabs(I.lat1)) * 1e3, ax = I.ax * 1e3; if (di > DISTM) DISTM = di + .02; if (la > LATM) LATM = la / .985; if (ax > AXM) AXM = ax / .985; if (I.track > LENM) LENM = I.track / .995; } }
  double F = evF(&cur, &A, r, &nr, &I); if (F >= 1e9) return 5; show(START, &cur, &I, 0, F, 0, 0, 0);
  res(0); A.ok = 0; F = evF(&cur, &A, r, &nr, &I); show(LOW, &cur, &I, now() - t0, F, 0, 0, 0);
  Sys c0 = cur; static Aim A0, B; A0 = A; double Fh = 1e300;
  for (int o = 0; o < 3; o++) if (starts & (1 << o)) { Sys b = c0; B = A0; Info I2; if (o == 0) fit(&b, &B, 300, 1e-3, tend); else coarse(&b, &B, o == 1 ? .5 : .3, 40, 300, 1e-3, tend); double q = fine(&b, 25, &I2); if (q < Fh) { cur = b; Fh = q; I = I2; } }
  if (!starts) Fh = fine(&cur, 0, &I);
  A.ok = 0; F = evF(&cur, &A, r, &nr, 0); show(POLISHED, &cur, &I, now() - t0, Fh, 0, 0, 0);
  best = cur; double Fb = F, tb = now(); long hop = 0, win = 0;
  if (arm != 'P') while (now() < tend) { double fr = (now() - t0) / secs, T = T0 * (1 - fr);
    if (arm == 'G' && memcmp(&cur, &ranked, sizeof cur)) rankg(&cur, &A);
    Sys s = cur; knock(&s, arm, fix); hop++; B = A; B.ok = 0; Hop h; h.t = now(); h.co = U() < .35 ? .35 + .4 * U() : 1; double q = h.co < 1 ? coarse(&s, &B, h.co, 12, 12, 1e-2, tend) : fit(&s, &B, 12, 1e-2, tend); h.stage = 1;
    if (q < F + 3) { q = fit(&s, &B, 25, 2e-2, tend); h.stage = 2; if (q < F + 1.2 + T) { q = fit(&s, &B, 80, 5e-3, tend); h.stage = 3; } }
    h.better = q < Fb - 1e-3; h.take = h.stage == 3 && (q < F - 1e-4 || (T > 0 && U() < exp((F - q) / T))); h.F = F; h.q = q; h.Fb = Fb; h.dt = now() - h.t; show(HOP, &s, 0, now() - t0, q, hop, win, &h);
    if (h.better) { q = fit(&s, &B, 150, 1e-3, tend); double qh = fine(&s, 0, &I); if (qh > Fh - 1e-3 && qh < 1e9) { qh = fine(&s, 10, &I); B.ok = 0; q = evF(&s, &B, r, &nr, 0); } if (qh > Fh - 1e-3) { show(FOOLED, &s, 0, now() - t0, qh, hop, win, 0); continue; } Fh = qh; h.take = 1; }
    if (!h.take) continue; cur = s; A = B; F = q;
    if (h.better) { win++; best = s; Fb = q; tb = now(); show(BETTER, &best, &I, now() - t0, Fh, hop, win, 0); }
    if (F > Fb + 2 * T0 + .2 || now() - tb > .12 * secs) { cur = best; A.ok = 0; F = evF(&cur, &A, r, &nr, 0); tb = now(); } }
  res(1); PW = 250; A.ok = 0; cur = best; F = fit(&cur, &A, 60, 1e-4, now() + 15); evF(&cur, &A, r, &nr, &I); show(FINAL, &cur, &I, now() - t0, F, hop, win, 0);
  *cur_ = cur; STIFF = 1; A.ok = 0; fit(&cur, &A, 60, 1e-4, now() + 15); F = evF(&cur, &A, r, &nr, &I); STIFF = 0; if (F < 1e9) show(SAFE, &cur, &I, now() - t0, F, hop, win, 0); return 0; }

#ifdef __wasm__
/* the page writes numbers into io(), calls spec() and lens(), then run(); every lens worth showing comes back through emit() with its numbers in io() */
static double IO[4096]; static Sys S0;
static double *spv[] = {&F0, &FN, &HF, &SH7[0], &SH7[1], &SH1[0], &SH1[1], &FINE30, &FINE40, &L20, &DISTM, &LATM, &AXM, &BFM, &TMIN, &TMAX, &BEND, &ROOM, &LENM, &PRICEM, &WEIGHTM, &BFX, &EFT, &RELAX};
__attribute__((export_name("io"))) double *io(void) { return IO; }
/* 24 limits, 9 + 9 floors, number of glasses, of these open to swaps, then nd nF nC vd price density of each */
__attribute__((export_name("spec"))) int spec(void) { int k = 0; for (int i = 0; i < 24; i++) *spv[i] = IO[k++]; for (int i = 0; i < NF; i++) FLT[i] = IO[k++]; for (int i = 0; i < NF; i++) FLS[i] = IO[k++];
  NG = (int)IO[k++]; NSW = (int)IO[k++]; if (NG > 198 || NSW > NG) return 3; for (int g = 0; g < NG; g++) { for (int w = 0; w < 3; w++) gn[g][w] = IO[k++]; gv[g] = IO[k++]; gp[g] = IO[k++]; gd[g] = IO[k++]; } ready(); return 0; }
/* n, stop, air before and after the stop, then glass c1 c2 t air cemented of each element */
__attribute__((export_name("lens"))) int lens(void) { int k = 4; memset(&S0, 0, sizeof S0); S0.n = (int)IO[0]; S0.stop = (int)IO[1]; S0.s1 = IO[2]; S0.s2 = IO[3]; if (S0.n < 1 || S0.n > NE - 2 || S0.stop < 0 || S0.stop > S0.n) return 4;
  for (int i = 0; i < S0.n; i++) { S0.g[i] = (int)IO[k++]; S0.c1[i] = IO[k++]; S0.c2[i] = IO[k++]; S0.t[i] = IO[k++]; S0.air[i] = IO[k++]; S0.cem[i] = (int)IO[k++]; if (S0.g[i] < 0 || S0.g[i] >= NG) return 4; } return 0; }
static void show(int kind, const Sys *s, const Info *I, double t, double F, long hop, long win, const Hop *h) { (void)h; if (kind == LOW || kind == FOOLED) return; if (I) { int k = 4; IO[0] = s->n; IO[1] = s->stop; IO[2] = s->s1; IO[3] = s->s2;
    for (int i = 0; i < s->n; i++) { IO[k++] = s->g[i]; IO[k++] = s->c1[i]; IO[k++] = s->c2[i]; IO[k++] = s->t[i]; IO[k++] = s->air[i]; IO[k++] = s->cem[i]; } IO[k++] = I->back; IO[k++] = I->price; IO[k++] = I->weight; }
  emit(kind, t, I ? I->score : 0, I ? I->pen : 0, F, hop, win); }
__attribute__((export_name("run"))) int run(double secs, int seed, int arm, int starts) { double k[24]; for (int i = 0; i < 24; i++) k[i] = *spv[i]; int e = go(&S0, secs, seed, arm, starts, 0, .15); for (int i = 0; i < 24; i++) *spv[i] = k[i]; return e; }
#else
static char gname[200][32]; static FILE *tf, *hf; static char fbest[300], fsafe[300];
static int load(const char *f, Sys *s) { FILE *fp = fopen(f, "r"); if (!fp) return 0; memset(s, 0, sizeof *s); if (fscanf(fp, "%d %d %lf %lf", &s->n, &s->stop, &s->s1, &s->s2) != 4) return 0;
  for (int i = 0; i < s->n; i++) { char nm[64]; if (fscanf(fp, "%63s %lf %lf %lf %lf %d", nm, &s->c1[i], &s->c2[i], &s->t[i], &s->air[i], &s->cem[i]) != 6) return 0; s->g[i] = -1; for (int g = 0; g < NG; g++) if (!strcmp(nm, gname[g])) s->g[i] = g; if (s->g[i] < 0) return 0; } fclose(fp); return 1; }
static void put(FILE *fp, const Sys *s, double back) { fprintf(fp, "%d %d %.9f %.9f\n", s->n, s->stop, s->s1, s->s2); for (int i = 0; i < s->n; i++) fprintf(fp, "%s %.12f %.12f %.7f %.7f %d\n", gname[s->g[i]], s->c1[i], s->c2[i], s->t[i], s->air[i], s->cem[i]); fprintf(fp, "%.7f\n", back); }
static void save(const char *f, const Sys *s, double back) { char t[310]; snprintf(t, 310, "%s.tmp", f); FILE *fp = fopen(t, "w"); put(fp, s, back); fclose(fp); rename(t, f); }
static const char *opname(void) { static char op[128]; if (OP.kind == 0) snprintf(op, 128, "nudge %.4f", OP.k); else { snprintf(op, 128, "%s-swap el%d %s>%s", OP.kind == 1 ? "ranked" : "near", OP.e1 + 1, gname[OP.g0], gname[OP.g1]); if (OP.e2 >= 0) snprintf(op + strlen(op), 128 - strlen(op), "+el%d>%s", OP.e2 + 1, gname[OP.g2]); } return op; }
static void show(int kind, const Sys *s, const Info *I, double t, double F, long hop, long win, const Hop *h) { static const char *tag[] = {"start", "start-lo", "polished", "better", "final", "", "", "safe"};
  if (kind == HOP) { fprintf(hf, "%.2f %s | co %.2f stage %d from %.4f to %.4f best %.4f %s dt %.3f\n", t, opname(), h->co, h->stage, h->F, h->q > 1e8 ? 9999. : h->q, h->Fb, h->better ? "BEST" : h->take ? "take" : "-", h->dt); return; }
  if (kind == FOOLED) { fprintf(hf, "%.2f fooled: fine sampling %.4f\n", t, F); return; }
  printf("%-8s t %.1f F %.4f score %.3f pen %.4f efl %.3f bfd %.3f dist %.4f lat %.4f %.4f ax %.4f P %.1f W %.1f trk %.2f hops %ld better %ld%s%s\n", tag[kind], t, F, I->score, I->pen, I->efl, I->bfd, I->dist, I->lat07, I->lat1, I->ax, I->price, I->weight, I->track, hop, win, kind == BETTER ? " " : "", kind == BETTER ? opname() : ""); fflush(stdout);
  if (kind == START || kind == FINAL) { double r[MR]; int nr; Aim A; A.ok = 0; WHY = 1; evF(s, &A, r, &nr, 0); WHY = 0; }
  if (kind != LOW) { fprintf(tf, "# %.2f %.4f %.4f %s\n", t, I->score, I->pen, kind == BETTER ? opname() : tag[kind]); put(tf, s, I->back); fflush(tf); if (kind == SAFE) save(fsafe, s, I->back); else if (kind != START) save(fbest, s, I->back); } }

int main(int c, char **v) {
  if (c < 8) { fprintf(stderr, "hammer SPEC GLASSES IN OUT SECONDS SEED ARM [NUDGE] [TEMP]\n"); return 2; }
  FILE *f = fopen(v[1], "r"); if (!f) return 3; double *sp[] = {&F0, &FN, &HF, &SH7[0], &SH7[1], &SH1[0], &SH1[1], &FINE30, &FINE40, &L20, &DISTM, &LATM, &AXM, &BFM, &TMIN, &TMAX, &BEND, &ROOM, &LENM, &PRICEM, &WEIGHTM};
  for (int i = 0; i < 21; i++) if (fscanf(f, "%*s %lf", sp[i]) != 1) return 3; if (fscanf(f, "%*s") != 0) return 3; for (int i = 0; i < NF; i++) if (fscanf(f, "%lf", &FLT[i]) != 1) return 3; if (fscanf(f, "%*s") != 0) return 3; for (int i = 0; i < NF; i++) if (fscanf(f, "%lf", &FLS[i]) != 1) return 3; fclose(f);
  f = fopen(v[2], "r"); char l[400]; if (!f || !fgets(l, 400, f)) return 3; while (fgets(l, 400, f)) if (sscanf(l, "SCHOTT %31[^,],%lf,%lf,%lf,%lf,%lf,%lf", gname[NG], &gn[NG][0], &gn[NG][1], &gn[NG][2], &gv[NG], &gp[NG], &gd[NG]) == 7) NG++; fclose(f); NSW = NG; ready();
  Sys s; if (!load(v[3], &s)) { fprintf(stderr, "cannot read %s\n", v[3]); return 4; }
  char fn[300]; snprintf(fn, 300, "%s.trace", v[4]); tf = fopen(fn, "w"); snprintf(fn, 300, "%s.hops", v[4]); hf = fopen(fn, "w"); snprintf(fbest, 300, "%s.best", v[4]); snprintf(fsafe, 300, "%s.safe", v[4]);
  int e = go(&s, atof(v[5]), atoi(v[6]), v[7][0], 7, c > 8 ? atof(v[8]) : 0, c > 9 ? atof(v[9]) : .15); if (e) printf("start does not trace\n"); fclose(tf); fclose(hf); return e; }
#endif
