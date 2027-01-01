#pragma once
#include "stream.hpp"
// Variance is estimated from decoded information only, so no scale maps are sent.
struct Amplitude {
  static constexpr int F = 15;
  struct Bias {
    float m = 0;
    uint32_t n = 0;
  };
  Bias table[F][512]{};
  Bias *active[F];
  double value;
  inline int bin(double x) { return trim(ir(log2(.5 + abs(x)) * 2 + 2), 0, 31); }
  double predict(double local, double history, double grad, double flux, double lum, double spat,
                 int kind, int seen, double context, double motion, double expected,
                 double strength, double actual, double nearby, int cl) {
    int l = bin(local), p = bin(history), g = bin(grad), f = bin(flux), u = bin(lum), a = bin(spat),
        c = bin(context), e = bin(expected), d = bin(motion), q = bin(strength), v = bin(actual),
        j = bin(nearby);
    auto pair = [](int x, int y) { return (x >> 2) * 8 + (y >> 2); };
    const int ks = kind * 32, kl = kind * 64;
    int keys[F] = {l + ks,          p + ks,          g + ks,
                   f + ks,          u + ks,          a + ks,
                   c + ks,          d + ks,          e + ks,
                   q + ks,          v + ks,          j + ks,
                   pair(c, p) + kl, pair(u, g) + kl, (min(7, ibit(seen)) + min(7, cl) * 8) + kl};
    double init = .45 + .21 * local + .21 * context + .2 * nearby + .14 * history + .13 * spat +
                  .08 * flux + .03 * grad;
    double h = 0;
    for (int i = 0; i < F; i++) {
      active[i] = &table[i][keys[i]];
      h += active[i]->m;
    }
    value = trim(init * exp(trim(h, -7., 7.)), .08, 2048.);
    return value;
  }
  void add(double error) {
    double k = trim((error + .12) / (value + .12) - 1., -.99, 4.);
    for (auto b : active) {
      double rate = .17 / (22 + min(2600u, b->n++)) + .00018;
      b->m += float(k * rate);
    }
  }
};
// Sigmoid calibration of contextual probabilities on each successive decision.
struct Lut {
  static constexpr int B = 3072;
  float logit[Q + 1];
  unsigned short lut[B * 2 + 1];
  Lut() {
    for (int i = 1; i < Q; i++)
      logit[i] = float(log(double(i) / (Q - i)));
    logit[0] = logit[1];
    logit[Q] = logit[Q - 1];
    for (int i = -B; i <= B; i++)
      lut[B + i] = u16(trim(ir(Q / (1. + exp(-i / 256.))), 1, Q - 1));
  }
  inline int predict(double odds) const { return lut[B + trim(ir(odds * 256.), -B, B)]; }
};
inline const Lut maps;
struct Stats {
  u16 n = 0, s = 0;
  inline void add(int b) {
    if (n == 16384) {
      s = (s + 1) >> 1;
      n = 8192;
    }
    ++n;
    s += b;
  }
  inline int post(int p, int h) const { return (Q * s + h * p + ((n + h) >> 1)) / (n + h); }
};
template <int C> struct Blend {
  int n = 0;
  float w[C]{};
  template <bool D>
  inline int accept(Range<D> &rc, int prior, float (&x)[C], int truth, double adjust) {
    float out = maps.logit[prior];
    for (int j = 0; j < C; j++)
      out += w[j] * x[j];
    int p = maps.predict(out);
    int b = rc.bit(p, truth);
    const double k = adjust * (b - p * (1. / Q)) * (.00035 + 18. / (500 + min(n++, 90000)));
    for (int j = 0; j < C; j++)
      w[j] = float(trim(w[j] + k * x[j], -2.0, 2.0));
    return b;
  }
};
struct Tail {
  static constexpr int N = 128, ctx = 512;
  vector<Stats> pool;
  vector<Stats> extended;
  Stats *extras[5]{};
  int profiles[5]{};

  void enable() {
    if (extended.empty())
      extended.resize(5 * 768 * N);
  }
  void spatialContext(int a, int b, int c, int d, int e) {
    profiles[0] = a;
    profiles[1] = b;
    profiles[2] = c;
    profiles[3] = d;
    profiles[4] = e;
  }

  static constexpr int K6 = 6, M6 = 384;
  vector<Stats> tables6;
  Stats *active6[K6]{};
  int keys6[K6]{};
  Blend<19> mix6[4][7];
  void enable6() {
    if (tables6.empty())
      tables6.resize(K6 * M6 * N);
  }
  void contextKeys(int a, int b, int c, int d, int e, int f) {
    keys6[0] = a;
    keys6[1] = b;
    keys6[2] = c;
    keys6[3] = d;
    keys6[4] = e;
    keys6[5] = f;
  }
  vector<Stats> zeros;
  Blend<10> zero_mix[8];
  Stats *slot[9];
  Tail() : pool(N * (1 + 16 + 64 + ctx * 6)), zeros(10 * 4096) {
    enable();
    enable6();
  }
  template <bool D>
  inline int spike(Range<D> &rc, int truth, int sc, double pred, double s, int pattern, int kind,
                   int ident, double center, int nearest, int across) {
    int v = trim(ir(12. * pred / (s + .5)), 0, 63);
    int x = trim(ir(pred * 2.), 0, 63);
    int q = trim(ir(center * 4. / (s + .5)), 0, 31);
    int fine = trim(ir(nearest * 4. / (s + .5)), 0, 31);
    int k[10] = {sc,
                 sc * 64 + v,
                 sc * 64 + x,
                 pattern * 64 + v,
                 ident * 64 + v,
                 kind * 64 + v,
                 sc * 32 + q,
                 (sc >> 2) * 256 + pattern * 4 + min(v / 8, 3),
                 v * 32 + fine,
                 v * 32 + across};
    Stats *t[10];
    for (int j = 0; j < 10; j++)
      t[j] = &zeros[j * 4096 + k[j]];
    int p = t[0]->post(Q / 2, 1);
    p = t[1]->post(p, 8);
    float logp = maps.logit[p], feat[10] = {1.f, logp * .25f};
    for (int i = 2; i < 10; i++)
      feat[i] = trim(maps.logit[t[i]->post(p, 12)] - logp, -4.f, 4.f);
    int b = zero_mix[(v > 24 ? 2 : v > 5 ? 1 : 0) + (kind ? 4 : 0)].accept(rc, p, feat, truth, 1.);
    for (auto g : t)
      g->add(b);
    return b;
  }
  void set(int sc, int lum, int dist, int context, int kind, int frac, int shape) {
    const int idx[] = {0,
                       1 + (sc >> 2),
                       17 + sc,
                       81 + sc * 8 + lum,
                       593 + sc * 8 + dist,
                       1105 + sc * 8 + context,
                       1617 + sc * 8 + kind,
                       2129 + sc * 8 + frac,
                       2641 + sc * 8 + shape};
    for (int j = 0; j < 9; j++)
      slot[j] = &pool[idx[j] * N];
    {
      const int x[5] = {(sc >> 2) * 48 + profiles[0], (sc >> 2) * 48 + profiles[1],
                        (sc >> 2) * 48 + profiles[2], (sc >> 3) * 96 + profiles[3],
                        (sc >> 3) * 96 + profiles[4]};
      for (int j = 0; j < 5; j++)
        extras[j] = &extended[(j * 768 + x[j]) * N];
    }
    for (int j = 0; j < K6; j++) {
      const int key = (sc >> 3) * 48 + keys6[j];
      active6[j] = &tables6[(j * M6 + key) * N];
    }
  }
  template <bool D> inline int decision(Range<D> &rc, int i, int truth, int category, int zone) {
    int p = slot[0][i].post(Q / 2, 2);
    p = slot[1][i].post(p, 10);
    p = slot[2][i].post(p, 24);
    float z = maps.logit[p], feat[8] = {1.f, z * .25f};
    for (int j = 3; j < 9; j++)
      feat[j - 1] = trim(maps.logit[slot[j][i].post(p, 60)] - z, -3.f, 3.f);
    int b;
    {
      float wide[19]{};
      copy_n(feat, 8, wide);
      for (int j = 0; j < 5; j++)
        wide[8 + j] = trim(maps.logit[extras[j][i].post(p, 50)] - z, -3.f, 3.f);
      for (int j = 0; j < K6; j++)
        wide[13 + j] = trim(maps.logit[active6[j][i].post(p, 36)] - z, -3.f, 3.f);
      b = mix6[zone][category].accept(rc, p, wide, truth, .69);
      for (auto g : extras)
        g[i].add(b);
      for (auto g : active6)
        g[i].add(b);
    }
    for (auto g : slot)
      g[i].add(b);
    return b;
  }
  template <bool D>
  int code(Range<D> &rc, int val, double center, double scale, int lum, int context, int kind,
           int pattern, int id, double spatial, int nearest, int across, int shape, int low,
           int high) {
    if (high == low)
      return low;
    int limit = high - low;
    bool inv = (center - low > high - center);
    int v = inv ? high - val : val - low;
    double pred = inv ? high - center : center - low;
    auto finish = [&](int a) { return inv ? high - a : low + a; };
    double s = trim(scale, .125, 4096.);
    int sc = trim(ir(12 + 4 * log2(s)), 0, 63),
        dist = trim(int((pred + .25) * 2 / (s + .25)), 0, 7);
    if (spike(rc, v == 0, sc, pred, s, pattern, kind, id, spatial, nearest, across))
      return finish(0);
    if (limit == 1)
      return finish(1);
    double p = trim(pred, 1., double(limit));
    int m = ir(p);
    int frac = trim(int(abs(m - p) * 16), 0, 7);
    set(sc, lum, dist, context, kind, frac, shape);
    int y = abs(v - m) + 1, ex = ibit(y) - 1, k = 0;
    int bound = 1 + max(m - 1, limit - m);
    int zone = min(3, max(0, (sc - 9) / 8));
    while ((2 << k) <= bound &&
           decision(rc, k < 11 ? 1 + k : 116 + (k - 11), k < ex, min(k, 3), zone))
      k++;
    if (!k)
      return finish(m);
    int sx = min(5, k) - 1, mag = 1;
    for (int i = k - 1; i >= 0; i--) {
      int b = (y >> i) & 1;
      if (((mag * 2 + 1) << i) > bound)
        b = 0;
      else if (mag < 16)
        b = decision(rc, 12 + 15 * sx + mag - 1, b, 4, zone);
      else
        b = rc.bit(Q / 2, b);
      mag = mag * 2 + b;
    }
    --mag;
    if (mag >= m)
      return finish(m + mag);
    if (mag > limit - m)
      return finish(m - mag);
    int ref = p < m;
    int bin = trim(int(abs(m - p) * 6), 0, 2);
    int sign =
        decision(rc, 87 + 3 * min(9, k - 1) + bin, (v < m) ^ ref, 5 + (dist < 7), zone) ^ ref;
    return finish(sign ? m - mag : m + mag);
  }
};
