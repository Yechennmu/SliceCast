#pragma once
#include "stream.hpp"

// An engine instance owns one group of slices. The only data read by update()
// come from reconstructed slices within that group.
struct Online {
  int T, M, updates = 0;
  char family;
  vector<int> order, perm;
  vector<double> Qr, scale, C, weights;
  double mass = 0., lambda = 0.;
  bool enabled() const {
    return family == 'G' || family == 'H' || family == 'Q' || family == 'R' || family == 'I' ||
           family == 'W';
  }
  Online(int length, char mode) : T(length), M(max(0, T - 2)), family(mode) {}
  void init(const vector<Path> &paths) {
    if ((!enabled() && family != 'V') || !order.empty())
      return;
    require(int(paths.size()) == T, "schedule size");
    for (auto p : paths)
      order.push_back(p.t);
    perm = order;
    if (family == 'W') {
      u32 seed = 94817u;
      for (int i = T - 1; i > 0; i--) {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        swap(perm[i], perm[seed % unsigned(i + 1)]);
      }
    }
    if (family == 'V')
      return;
    C.assign(M * M, 0.);
    Qr.assign(M * T, 0.);
    scale.assign(M, 0.);
    weights.assign(M * T, 0.);
    for (int j = 0; j < M; j++) {
      int m = j + 2;
      double mean = 0, var = 0;
      for (int i = 0; i < m; i++)
        mean += order[i];
      mean /= m;
      for (int i = 0; i < m; i++)
        var += (order[i] - mean) * (order[i] - mean);
      double s = 1.;
      for (int i = 0; i < m; i++) {
        double a = 1. / m + (order[m] - mean) * (order[i] - mean) / var;
        s += a * a;
        Qr[j * T + i] = -a;
      }
      scale[j] = sqrt(s);
      Qr[j * T + m] = 1.;
      for (int i = 0; i <= m; i++)
        Qr[j * T + i] /= scale[j];
    }
  }
  void update(const vector<u16> &x, int z, int nz, int n) {
    if (!enabled() || z < 0 || !M)
      return;
    require(int(order.size()) == T && z < nz && n > 0, "previous slice");
    const int count = (family == 'G' || family == 'H') ? n : min(512, n);
    const double keep = (family == 'I' || family == 'G' || family == 'Q') ? 0. : .75;
    mass = keep * mass + count;
    updates++;
    for (auto &v : C)
      v *= keep;
    vector<double> traceSamples(T), e(M);
    for (int r = 0; r < count; r++) {
      const int i = int((u64(2 * r + 1) * n) / (2 * count));
      // Q keeps the same 512 raster positions as I and redistributes them after warmup.
      // updates is the number of fully decoded slices in this group, including z.
      const int lag = (family == 'Q' && updates >= 4 && count == 512) ? ((r + (r / 8)) % 4) : 0;
      const int src = z - lag;
      require(src >= z - updates + 1 && src <= z, "slice outside group");
      double mean = 0., slope = 0.;
      for (int j = 0; j < T; j++) {
        double v = x[(size_t(perm[j]) * nz + src) * n + i];
        traceSamples[j] = v;
        if (family == 'W') {
          mean += v;
          slope += (perm[j] - .5 * (T - 1)) * v;
        }
      }
      if (family == 'W') {
        mean /= T;
        slope *= 12. / (double(T) * (T * T - 1));
        for (int j = 0; j < T; j++)
          traceSamples[j] -= mean + slope * (perm[j] - .5 * (T - 1));
      }
      for (int j = 0; j < M; j++) {
        double b = 0.;
        for (int k = 0; k <= j + 2; k++)
          b += Qr[j * T + k] * traceSamples[k];
        e[j] = b;
        for (int k = 0; k <= j; k++)
          C[j * M + k] += b * e[k];
      }
    }
    double tr = 0.;
    for (int j = 0; j < M; j++)
      tr += C[j * M + j];
    lambda = max(mass * 1.e-6, .25 * tr / M);
    // L*L' = C + lambda I. P = L^{-1}; rows of -P_off/P_diag
    // are simultaneous causal ridge predictors for all observation prefixes.
    vector<double> L(M * M), P(M * M);
    for (int j = 0; j < M; j++) {
      for (int k = 0; k <= j; k++) {
        double a = C[j * M + k] + (k == j ? lambda : 0.);
        for (int r = 0; r < k; r++)
          a -= L[j * M + r] * L[k * M + r];
        if (j == k) {
          require(a > 0. && isfinite(a), "covariance");
          L[j * M + j] = sqrt(a);
        } else
          L[j * M + k] = a / L[k * M + k];
      }
      P[j * M + j] = 1. / L[j * M + j];
      for (int k = 0; k < j; k++) {
        double a = 0.;
        for (int r = k; r < j; r++)
          a += L[j * M + r] * P[r * M + k];
        P[j * M + k] = -a / L[j * M + j];
      }
      double *u = weights.data() + j * T;
      fill(u, u + T, 0.);
      for (int k = 0; k < j; k++) {
        const double c = -scale[j] * P[j * M + k] / P[j * M + j];
        for (int r = 0; r <= k + 2; r++)
          u[r] += c * Qr[k * T + r];
      }
      double dc = 0., trend = 0.;
      for (int r = 0; r < j + 2; r++) {
        dc += u[r];
        trend += u[r] * order[r];
      }
      require(abs(dc) < 1.e-7 && abs(trend) < 1.e-5, "affine leakage");
    }
  }
  void predict(const vector<int> &done, int t, const vector<u16> &planes, int n,
               vector<double> &affine, vector<double> &extra) const {
    const int m = int(done.size()) - 1;
    require(m >= 0 && m < T && done[m] == t && order[m] == t, "time index");
    fill(affine.begin(), affine.end(), 0.);
    fill(extra.begin(), extra.end(), 0.);
    if (m < 2)
      return;
    double mean = 0., var = 0.;
    for (int r = 0; r < m; r++)
      mean += done[r];
    mean /= m;
    for (int r = 0; r < m; r++)
      var += (done[r] - mean) * (done[r] - mean);
    for (int r = 0; r < m; r++) {
      require(done[r] == order[r] && done[r] != t, "prefix");
      const double a = 1. / m + (t - mean) * (done[r] - mean) / var;
      const double b = family == 'V' ? 0. : weights[(m - 2) * T + r];
      const u16 *p = &planes[size_t(done[r]) * n];
      for (int i = 0; i < n; i++)
        affine[i] += a * p[i];
      for (int i = 0; i < n; i++)
        extra[i] += b * p[i];
    }
  }
};
