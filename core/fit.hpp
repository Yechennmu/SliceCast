#pragma once
#include "stream.hpp"

// One system for every causal fit class. The first BaseDim columns predict the
// target without any innovation features. No coefficient is sent.
constexpr int BaseDim = 56, MaxDim = 128, Block = 8;
struct alignas(64) Regression {
  alignas(64) double A[MaxDim][MaxDim]{}, h[MaxDim]{};
  alignas(64) double fbuf[Block][MaxDim]{}, aux[Block][MaxDim]{};
  alignas(64) double w0[MaxDim]{}, ws[MaxDim]{}, wj[MaxDim]{};
  double mass = 0.;
  unsigned calls = 0;
  double fitted0 = 0., fittedS = 0., fittedT = 0.;
  double sum = 0., yy = 0., baseLoss = 0., spatialGain = 0., temporalGain = 0.;
  unsigned n = 0;
  static inline double dot(const double *x, const double *y, int start, int end) {
    double a = 0.;
    for (int i = start; i < end; i++)
      a += x[i] * y[i];
    return a;
  }
  static double rowDot(const double *x, const double *y, int end) {
    __m256d r = _mm256_setzero_pd();
    int k = 0;
    for (; k + 4 <= end; k += 4)
      r = _mm256_fmadd_pd(_mm256_load_pd(x + k), _mm256_load_pd(y + k), r);
    alignas(32) double q[4];
    _mm256_store_pd(q, r);
    double a = (q[0] + q[1]) + (q[2] + q[3]);
    for (; k < end; k++)
      a += x[k] * y[k];
    return a;
  }
  void batch(int d) {
    // Every solve and discount boundary is divisible by eight. Accumulate
    // the lower triangle in observation order, including the explicit FMA.
    for (int i = 0; i < d; i++) {
      __m256d z[Block];
      for (int k = 0; k < Block; k++)
        z[k] = _mm256_set1_pd(aux[k][i]);
      for (int j = 0; j <= i; j += 4) {
        auto a = _mm256_load_pd(A[i] + j);
        for (int k = 0; k < Block; k++)
          a = _mm256_fmadd_pd(z[k], _mm256_load_pd(fbuf[k] + j), a);
        _mm256_store_pd(A[i] + j, a);
      }
    }
  }
  void solve(int cut, int d) {
    alignas(64) double L[MaxDim][MaxDim], g[MaxDim], inv[MaxDim];
    double ridge = 2. + sum * .00010;
    baseLoss = yy;
    spatialGain = temporalGain = 0.;
    for (int i = 0; i < d; i++) {
      double *r = L[i], b = h[i];
      for (int j = 0; j < i; j++) {
        r[j] = (A[i][j] - rowDot(r, L[j], j)) * inv[j];
        b -= r[j] * g[j];
      }
      double a = A[i][i] + ridge;
      for (int k = 0; k < i; k++)
        a -= r[k] * r[k];
      require(a > 0 && isfinite(a), "nonpositive ridge diagonal");
      inv[i] = 1. / sqrt(a);
      g[i] = b * inv[i];
      double u = g[i] * g[i];
      if (i < BaseDim)
        baseLoss -= u;
      else if (i < cut)
        spatialGain += u;
      else
        temporalGain += u;
    }
    auto back = [&](double *w, const double *y, int start, int stop) {
      for (int i = stop - 1; i >= start; i--) {
        double t = y[i];
        for (int k = i + 1; k < stop; k++)
          t -= L[k][i] * w[k];
        w[i] = t * inv[i];
      }
    };
    back(w0, g, 0, BaseDim);
    if (cut > BaseDim)
      back(ws, g, 0, cut);
    if (d > cut)
      back(wj, g, 0, d);
    ++calls;
    fitted0 += baseLoss;
    fittedS += spatialGain;
    fittedT += temporalGain;
  }
  void update(const double *f, double y, double rho, int cut, int d, double decay) {
    ++mass;
    const int j = n % Block;
    sum += rho;
    yy += rho * y * y;
    for (int i = 0; i < d; i++) {
      fbuf[j][i] = f[i];
      double a = f[i] * rho;
      aux[j][i] = a;
      h[i] += a * y;
    }
    if (++n % Block)
      return;
    batch(d);
    unsigned freq = n < 128 ? 16 : n < 1024 ? 96 : n < 4096 ? 224 : 512;
    if (n % freq == 0)
      solve(cut, d);
    if ((n & 2047u) == 0) {
      mass *= decay;
      sum *= decay;
      yy *= decay;
      for (int i = 0; i < d; i++) {
        h[i] *= decay;
        for (int k = 0; k <= i; k++)
          A[i][k] *= decay;
      }
    }
  }
};
