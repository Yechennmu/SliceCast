#pragma once
#include "fit.hpp"
struct Offset {
  int y, x;
};
struct Geometry {
  vector<Offset> causal, ring, outer;
  Geometry() {
    for (int y = -10; y <= 0; y++)
      for (int x = -10; x <= 10; x++)
        if (y < 0 || x < 0)
          causal.push_back({y, x});
    stable_sort(causal.begin(), causal.end(),
                [](Offset a, Offset b) { return a.y * a.y + a.x * a.x < b.y * b.y + b.x * b.x; });
    ring.push_back({0, 0});
    for (auto v : causal) {
      ring.push_back(v);
      ring.push_back({-v.y, -v.x});
      int a = -v.y, b = abs(v.x);
      if ((!a && b <= 4) || ((a == 1 || a == 2) && b <= 2) || ((a == 3 || a == 4) && !b))
        continue;
      outer.push_back(v); // explicitly exclude all 16 base deviation neighbors
    }
  }
};
inline const Geometry geometry;
struct Neighborhood {
  int h, w;
  vector<int> lag, far, sym;
  Neighborhood(int y, int x) : h(y), w(x) {
    for (auto v : geometry.causal)
      lag.push_back(v.y * w + v.x);
    for (auto v : geometry.outer)
      far.push_back(v.y * w + v.x);
    for (auto v : geometry.ring)
      sym.push_back(v.y * w + v.x);
  }
  int index(int row, int col, int i, Offset v, int offset) const {
    int a = row + v.y, b = col + v.x;
    return a < 0 || a >= h || b < 0 || b >= w ? -1 : i + offset;
  }
  inline void gather(double *f, int cut, int d, int sides, char mode, int row, int col, int i,
                     const vector<double> &u, const vector<double> &buf, const float *left,
                     const float *right) const {
    const bool inside = row >= 9 && row + 9 < h && col >= 9 && col + 9 < w;
    bool raw = mode == 'L';
    const auto &lookup = raw ? far : lag;
    const auto &src = raw ? buf : u;
    const auto &coords = raw ? geometry.outer : geometry.causal;
    for (int j = 0; j < cut - BaseDim; j++) {
      int k = inside ? i + lookup[j] : index(row, col, i, coords[j], lookup[j]);
      f[BaseDim + j] = k >= 0 ? src[k] : 0.;
    }
    for (int j = 0; j < (d - cut) / sides; j++) {
      int k = inside ? i + sym[j] : index(row, col, i, geometry.ring[j], sym[j]);
      if (mode == 'P' && k >= 0)
        k = k - k % w + (k % w + w / 2) % w;
      f[cut + sides * j] = left && k >= 0 ? left[k] : 0.;
      if (sides == 2)
        f[cut + 2 * j + 1] = right && k >= 0 ? right[k] : 0.;
    }
  }
};
