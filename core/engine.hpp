#pragma once
#include "settings.hpp"
#include "neighbors.hpp"
#include "sparse.hpp"
#include "density.hpp"
#include "online.hpp"

struct History {
  float mean = 0, energy = 0, noise = 0, mu = 0;
  void add(double v, double resid, int n) {
    const double diff = abs(v - mean);
    double a = 1. / min(n + 1, 60), b = 1. / min(n + 1, 6), c = 1. / max(1, min(n, 45));
    if (n) {
      noise += float(c * (abs(resid) - noise));
      energy += float(c * (diff - energy));
    }
    mean += float(a * (v - mean));
    mu += float(b * (v - mu));
  }
};

// Each probability model consumes only its own errors. Predictor training
// does not read any of these states.
struct Distribution {
  Tail entropy;
  Amplitude scale;
  vector<double> error, absolute;
  explicit Distribution(int n) : error(n), absolute(n) {}
};
constexpr char modes[] = "JVRIWGHQ";
inline bool allowed(char c) { return string(modes).find(c) != string::npos; }
struct Fitting {
  unique_ptr<Regression> fit[48]{};
  Regression &operator[](int i) {
    require(i >= 0 && i < 48, "class");
    if (!fit[i])
      fit[i] = make_unique<Regression>();
    return *fit[i];
  }
};
struct Totals {
  u64 dense = 0, skip = 0, sparse = 0;
  double mse0 = 0., mseS = 0., mseJ = 0., loss = 0., sg = 0., tg = 0.;
  u64 solves = 0;
  void add(const Totals &o) {
    dense += o.dense;
    skip += o.skip;
    sparse += o.sparse;
    mse0 += o.mse0;
    mseS += o.mseS;
    mseJ += o.mseJ;
    loss += o.loss;
    sg += o.sg;
    tg += o.tg;
    solves += o.solves;
  }
};
template <bool D> struct Engine {
  int T, Z, H, W, N, bits;
  Settings cfg;
  string names;
  int dim, cut, originalDim;
  char family;
  Online online;
  vector<u16> &x;
  vector<History> history;
  vector<double> ref, buf, delta, mem, primary, innov;
  Neighborhood nb;
  int last = -1, older = -1;
  Fitting fits;
  Sparse sparse;
  vector<unique_ptr<Distribution>> models;
  vector<unique_ptr<Range<D>>> ports;
  Side<D> rc;
  Totals total;
  Engine(int t, int z, int h, int w, int bits0, const string &ar, vector<u16> &arr,
         vector<vector<u8>> &pack)
      : T(t), Z(z), H(h), W(w), N(h * w), bits(bits0), cfg(Settings{}), names(ar), family(ar.at(0)),
        online(t, family), x(arr), history(N), ref(N), buf(N), delta(N), mem(N), primary(N),
        innov(N), nb(H, W) {
    require(ar.size() == 1 && ar.size() == pack.size(), "single model");
    for (size_t j = 0; j < ar.size(); j++) {
      require(allowed(ar[j]), "family");
      ports.push_back(make_unique<Range<D>>(pack[j]));
      models.push_back(make_unique<Distribution>(N));
      rc.add(ports.back().get());
    }
    cut = BaseDim + cfg.spatial;
    dim = cut + cfg.sides * cfg.radiusCount;
    originalDim = dim;
    if (family != 'J')
      dim += family == 'V' ? 1 : 2;
    require(dim >= cut && cut >= BaseDim && dim <= MaxDim, "feature count");
  }
  void finish() {
    for (auto &v : ports)
      v->finish();
    for (const auto &ptr : fits.fit)
      if (ptr) {
        total.solves += ptr->calls;
        total.loss += ptr->fitted0;
        total.sg += ptr->fittedS;
        total.tg += ptr->fittedT;
      }
  }
  void layer(int z) {
    bool linked = last >= 0;
    auto list = schedule(T, 0, false);
    vector<double> affine(N), extra(N);
    if (family != 'J')
      online.init(list);
    if (online.enabled())
      online.update(x, last, Z, N);
    fill(history.begin(), history.end(), History{});
    int h = H, w = W;
    vector<u16> imag(size_t(T) * N);
    vector<float> guide(dim > cut ? size_t(T) * N : 0);
    auto plane = [&](int t) { return &imag[size_t(t) * N]; };
    auto at = [&](int t, int z0) { return &x[(size_t(t) * Z + z0) * N]; };
    auto pre = [&](int t) { return at(t, last); };
    auto feature = [&](int t) -> const float * {
      return t < 0 || guide.empty() ? nullptr : &guide[size_t(t) * N];
    };
    vector<double> cross(N), depth(N), past(N), dref(N);
    auto field = [&](int n, int value) {
      int u = 0;
      for (int j = n - 1; j >= 0; j--)
        u = (u << 1) | rc.bit(Q / 2, (value >> j) & 1);
      return u;
    };
    int low = (1 << bits) - 1, high = 0;
    if constexpr (!D)
      for (int t = 0; t < T; t++) {
        auto p = &x[(size_t(t) * Z + z) * N];
        for (int i = 0; i < N; i++) {
          low = min(low, int(p[i]));
          high = max(high, int(p[i]));
        }
      }
    low = field(bits, low);
    high = field(bits, high);
    require(low <= high, "support range");
    vector<int> done;
    int seen = 0;
    for (auto path : list) {
      const int t = path.t;
      auto a = path.prev < 0 ? nullptr : plane(path.prev);
      auto b = path.next < 0 ? nullptr : plane(path.next);
      auto aa = path.prev2 < 0 ? nullptr : plane(path.prev2);
      auto bb = path.next2 < 0 ? nullptr : plane(path.next2);
      auto v = plane(t);
      if constexpr (!D)
        copy_n(at(t, z), N, v);
      if (!done.empty()) {
        int match = -1;
        int best = N;
        if constexpr (!D)
          for (int j = int(done.size()) - 1; j >= 0; j--) {
            const u16 *prev = plane(done[j]);
            int k = 0;
            for (int i = 0; i < N; i += 67)
              k += v[i] != prev[i];
            if (k * 67 > N / 5)
              continue;
            int dist = 0;
            for (int i = 0; i < N; i++)
              dist += v[i] != prev[i];
            if (dist < best && dist <= N / 5) {
              match = j;
              best = dist;
            }
            if (dist == 0)
              break;
          }
        if (rc.bit(240, match >= 0)) {
          int index = field(ibit(done.size() - 1), max(0, match));
          require(index < (int)done.size(), "time copy index");
          bool changes = rc.bit(12000, best > 0);
          if (changes) {
            sparse.encode(rc, v, plane(done[index]), N, w);
            total.sparse += N;
          } else {
            if constexpr (D)
              copy_n(plane(done[index]), N, v);
            total.skip += N;
          }
          if constexpr (D)
            copy_n(v, N, at(t, z));
          // No implicit learning from sparse or copied planes. Their guide is zero.
          done.push_back(t);
          continue;
        }
      }
      done.push_back(t);
      const int kind = !a ? 0 : !b ? 1 : path.step == 1 ? 3 : 2;
      for (int i = 0; i < N; i++) {
        double r = !a ? 0. : b ? .5 * (a[i] + b[i]) : a[i];
        if (seen)
          r = .68 * history[i].mean + .32 * history[i].mu;
        if (linked) {
          double p = pre(t)[i];
          double r0 = !a ? p : b ? .5 * (pre(path.prev)[i] + pre(path.next)[i]) : pre(path.prev)[i];
          if (!a)
            r = p;
          cross[i] = p - r0;
          depth[i] = r0 - r;
          past[i] = older < 0 ? 0. : p - at(t, older)[i];
        }
        ref[i] = r;
        mem[i] = history[i].mean - r;
        delta[i] = b ? b[i] - a[i] : aa ? a[i] - aa[i] : 0.;
      }
      // The long-series profile has no transmitted plane fit. dref remains zero.
      if (family != 'J')
        online.predict(done, t, imag, N, affine, extra);
      const float *tp = feature(path.prev), *tn = feature(path.next);
      for (int y = 0; y < h; y++)
        for (int x0 = 0; x0 < w; x0++) {
          int i = y * w + x0;
          int l = x0 ? i - 1 : y ? i - w : i;
          int u = y ? i - w : l;
          int diag = y && x0 ? i - w - 1 : u, ur = y && x0 + 1 < w ? i - w + 1 : u;
          int l2 = x0 >= 2 ? i - 2 : l, u2 = y >= 2 ? i - 2 * w : u;
          int l3 = x0 >= 3 ? i - 3 : l2, u3 = y >= 3 ? i - 3 * w : u2;
          int dl = y && x0 >= 2 ? i - w - 2 : diag, du = y >= 2 && x0 ? i - 2 * w - 1 : diag;
          int eu = y >= 2 && x0 + 1 < w ? i - 2 * w + 1 : u2;
          int ru = y > 0 && x0 + 2 < w ? i - w + 2 : ur;
          int r1 = x0 + 1 < w ? i + 1 : i, down = y + 1 < h ? i + w : i;
          const double r = ref[i];
          const double A = i ? v[l] : r, B = i ? v[u] : r, C = i ? v[diag] : r, M = i ? v[ur] : r;
          const double e = i ? buf[l] : 0, f = i ? buf[u] : 0, g = i ? buf[diag] : 0,
                       q = i ? buf[ur] : 0;
          const double e2 = i ? buf[l2] : 0, f2 = i ? buf[u2] : 0;
          const double grad = .25 * (abs(A - B) + abs(A - C) + abs(B - C) + abs(M - B));
          const double spat = i ? .25 * (abs(e - f) + abs(e - g) + abs(f - g) + abs(f - q)) : 0.;
          const double diff = delta[i], flux = abs(diff);
          double basepred = r + (kind ? 0. : .5 * (e + f));
          double medial = trim(e + f - g, min(e, f), max(e, f));
          double lum = abs(kind ? r : basepred);
          int type = kind * 12;
          double variation = (seen < 2 ? 0. : history[i].noise);
          int cls = kind == 0 ? (grad > 8 ? 1 : 0) + (lum > 70 ? 2 : 0)
                              : (r < 7     ? 0
                                 : r < 40  ? 1
                                 : r < 180 ? 2
                                           : 3) +
                                    (spat > 2. + 2 * variation ? 4 : 0);
          if (kind)
            cls = (r < 35 ? 0 : r < 128 ? 1 : r < 480 ? 2 : 3) + (seen < 7 ? 4 : 0);
          if (kind == 0 && linked)
            cls += 4;
          int fitIndex = type + cls;
          auto &fit = fits[fitIndex];
          const double mid = b ? .5 * (a[i] + b[i]) : a ? a[i] : 0.;
          const double adj = aa ? a[i] - aa[i] : 0., far = bb ? b[i] - bb[i] : 0.;
          alignas(64) double ft[MaxDim] = {e,
                                           f,
                                           g,
                                           q,
                                           e2,
                                           f2,
                                           i ? buf[dl] : 0.,
                                           i ? buf[du] : 0.,
                                           i ? buf[eu] : 0.,
                                           i ? buf[l3] : 0.,
                                           i ? buf[u3] : 0.,
                                           medial - .5 * (e + f),
                                           ref[l] - r,
                                           ref[u] - r,
                                           ref[diag] - r,
                                           ref[ur] - r,
                                           ref[l2] - r,
                                           ref[u2] - r,
                                           diff,
                                           mem[i],
                                           history[i].mu - r,
                                           adj,
                                           far,
                                           1.,
                                           ref[r1] - r,
                                           ref[down] - r,
                                           delta[l],
                                           delta[u],
                                           delta[r1],
                                           delta[down],
                                           mem[l],
                                           mem[u],
                                           mem[r1],
                                           mem[down],
                                           mid - r,
                                           i ? buf[ru] : 0.,
                                           i ? buf[x0 >= 4 ? i - 4 : l3] : 0.,
                                           i ? buf[y >= 4 ? i - 4 * w : u3] : 0.,
                                           i ? buf[y >= 2 && x0 >= 2 ? i - 2 * w - 2 : du] : 0.,
                                           i ? buf[y >= 2 && x0 + 2 < w ? i - 2 * w + 2 : eu] : 0.,
                                           cross[i],
                                           cross[l],
                                           cross[u],
                                           cross[r1],
                                           cross[down],
                                           cross[diag],
                                           cross[ur],
                                           depth[i],
                                           depth[l],
                                           depth[u],
                                           depth[r1],
                                           depth[down],
                                           past[i],
                                           dref[i],
                                           dref[l],
                                           dref[u]};
          double plocal =
              i ? .2 * (abs(primary[l]) * 1.3 + abs(primary[u]) * 1.3 + abs(primary[diag]) +
                        abs(primary[ur]) + .2 * (abs(primary[l2]) + abs(primary[u2])))
                : 0.;
          double norm = .5 + plocal + .5 * spat + .14 * flux + .02 * grad + .35 * variation;
          nb.gather(ft, cut, originalDim, cfg.sides, family, y, x0, i, innov, buf, tp, tn);
          if (family != 'J' && done.size() >= 3) {
            ft[originalDim] = affine[i] - r;
            if (family != 'V')
              ft[originalDim + 1] = extra[i];
          }
          double headroom = 3. + 6. * norm;
          auto project = [&](double deltaHat) {
            return trim(basepred + trim(deltaHat, -headroom, headroom), double(low), double(high));
          };
          double first = fit.dot(ft, fit.w0, 0, BaseDim);
          double pilot = project(first);
          double spatialHead = cut > BaseDim ? project(fit.dot(ft, fit.ws, 0, cut)) : pilot;
          double joint = dim > cut ? project(fit.dot(ft, fit.wj, 0, dim)) : spatialHead;
          int value = D ? 0 : v[i];
          for (size_t active = 0; active < names.size(); active++) {
            auto &model = *models[active];
            auto &signed_error = model.error, &err = model.absolute;
            auto &out = *ports[active];
            double pred = joint;
            const double local = i ? .2 * (err[l] * 1.3 + err[u] * 1.3 + err[diag] + err[ur] +
                                           .2 * (err[l2] + err[u2]))
                                   : 0.;
            double context = i ? .125 * (err[l2] + err[u2] + err[du] + err[dl] + err[eu] + err[ur] +
                                         err[l3] + err[u3])
                               : 0.;
            double nearby = .25 * (history[r1].noise + history[down].noise + history[l].noise +
                                   history[u].noise);
            double motion =
                .25 * (abs(delta[l]) + abs(delta[u]) + abs(delta[r1]) + abs(delta[down]));
            double strength =
                .25 * (abs(r - ref[l]) + abs(r - ref[u]) + abs(r - ref[r1]) + abs(r - ref[down]));
            double scale = model.scale.predict(local, variation, grad, flux, lum, spat, kind, seen,
                                               context, motion, history[i].energy, strength,
                                               abs(pred - r), nearby, cls);
            int ctx = (spat > local ? 1 : 0) + (variation > local ? 2 : 0);
            int lut = trim(cat(lum * .25), 0, 7);
            const bool inv = pred - low > high - pred;
            int edge = inv ? high : low;
            int pattern = (A == edge) + 2 * (B == edge) + 4 * (C == edge) + 8 * (M == edge) +
                          16 * (a && a[i] == edge) + 32 * (b && b[i] == edge);
            int id = (r == edge) + 2 * (min(abs(A - edge), abs(B - edge)) < 2) + 4 * (local < 1.) +
                     8 * (variation < .4) + 16 * inv + 32 * (min(pred - low, high - pred) < .25);
            double spatial = abs(.5 * (A + B) - edge);
            int nearest = int(min(abs(A - edge), abs(B - edge)));
            int across = kind ? trim(ir(4. * abs(edge - r) / (.5 + scale)), 0, 30) : 31;
            int shape = (local > variation ? 1 : 0) + (grad > 2 + lum * .22 ? 2 : 0) +
                        (flux > 1. + scale ? 4 : 0);
            {
              double local_aa = i ? signed_error[l] : 0., local_bb = i ? signed_error[u] : 0.,
                     cc = i ? signed_error[diag] : 0., dd = i ? signed_error[ur] : 0.;
              int binLum = lum < 12    ? 0
                           : lum < 48  ? 1
                           : lum < 128 ? 2
                           : lum < 300 ? 3
                           : lum < 900 ? 4
                                       : 5;
              int orient = abs(A - C) > abs(B - C) * 1.5   ? 0
                           : abs(B - C) > abs(A - C) * 1.5 ? 1
                                                           : 2;
              int slopes = (A < B) + 2 * (A + B < 2 * C) + 4 * (A == C || B == C);
              int pos = trim(cat(grad / (.25 + scale) * 8), 0, 7);
              int errbin =
                  (local_aa > 0) + 2 * (local_bb > 0) + 4 * (local_aa + local_bb + cc + dd > 0);
              int erract = trim(cat(abs(local_aa - local_bb) / (scale + .25) * 4), 0, 5);
              double signed_sum = local_aa + local_bb + cc + dd;
              int signed_bin = signed_sum > 2.0 * scale    ? 3
                               : signed_sum > .2 * scale   ? 2
                               : signed_sum >= -2. * scale ? 1
                                                           : 0;
              int residualShape = trim(cat(2 * abs(signed_sum) / (scale + .25)), 0, 5);
              int dshape =
                  (linked ? 4 : 0) + (abs(B - C) < 1. + scale ? 2 : 0) + (abs(A - C) < 1. + scale);
              int diagSign = (abs(A - r) > abs(B - r)) + 2 * (A + B < 2 * r);
              model.entropy.spatialContext(
                  binLum * 8 + pos, orient * 8 + slopes, erract * 8 + errbin,
                  binLum * 16 + 4 * signed_bin + diagSign,
                  2 * (residualShape * 8 + dshape) + (A + B + C + M <= 4 * low + scale));
            }
            {
              const double se = i ? signed_error[l] : 0., sf = i ? signed_error[u] : 0.,
                           sd = i ? signed_error[diag] : 0.;
              const double hx = abs(B - C) + abs(r - ref[l]), hy = abs(A - C) + abs(r - ref[u]);
              const int direction = hx > 2. * hy + 1. ? 2 : hy > 2. * hx + 1. ? 1 : 0;
              const int offs = (linked ? 1 : 0) + (kind ? 2 : 0);
              const auto sign3 = [&](double p) {
                return p < -.25 * scale ? 0 : p > .25 * scale ? 2 : 1;
              };
              const double contrast = (e - f) / (1. + scale);
              const int gr = trim(cat(grad / (.5 + scale) * 4), 0, 7);
              const int zbin = trim(cat(abs(pred - r) / (.5 + scale) * 4), 0, 7);
              const int ed = trim(int(abs(A - B) / (.5 + scale)), 0, 3);
              const int phase = (x0 & 1) + 2 * (y & 1);
              const int predside = sign3(pred - .5 * (A + B));
              const int signbin = sign3(se + sf + sd * .4);
              model.entropy.contextKeys(
                  offs * 12 + direction * 4 + ed, gr * 6 + direction * 2 + (A > B),
                  zbin * 6 + signbin * 2 + (kind != 0), phase * 12 + direction * 4 + ed,
                  sign3(contrast) * 12 + predside * 4 + offs,
                  (sign3(se) * 3 + sign3(sf)) * 4 + offs);
            }
            value = model.entropy.code(out, D ? 0 : v[i], pred, scale, lut, ctx, kind, pattern, id,
                                       spatial, nearest, across, shape, low, high);
            require(low <= value && value <= high, "decoder intensity range");
            if constexpr (D)
              v[i] = u16(value);
            else
              require(value == v[i], "encoder intensity mismatch");
            double residual = value - pred;
            signed_error[i] = residual;
            err[i] = abs(residual);
            model.scale.add(err[i]);
          }
          double target = value - basepred;
          primary[i] = value - pilot;
          innov[i] = .5 * (primary[i] + (value - spatialHead));
          if (!guide.empty()) {
            // The temporal field may depend on the weak head only. It must not
            // depend on whether the within-plane channel was requested.
            guide[size_t(t) * N + i] = float(primary[i]);
          }
          double weight = 1. / (.3 + norm * norm);
          double rho = weight * min(1., (3. + 4. * norm) / (abs(primary[i]) + .001));
          fit.update(ft, target, rho, cut, dim, cfg.decay);
          buf[i] = value - r;
          history[i].add(value, primary[i], seen);
          ++total.dense;
          total.mse0 += primary[i] * primary[i];
          total.mseS += (value - spatialHead) * (value - spatialHead);
          total.mseJ += (value - joint) * (value - joint);
        }
      if constexpr (D)
        copy_n(v, N, at(t, z));
      seen++;
    }
    older = last;
    last = z;
  }
};
