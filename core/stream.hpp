#pragma once
#include <cstdint>
#include <cstdlib>
#include <array>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <vector>
#include <memory>
#include <cstring>
#include <string>
#include <fstream>
#include <bit>
#include <type_traits>
#include <immintrin.h>
#include <tuple>
#include <cassert>
using namespace std;
static_assert(endian::native == endian::little, "little-endian build required");
// Integer range coder and time traversal adapted from the MedSDRC research implementation.
using u8 = uint8_t;
using u16 = uint16_t;
using u32 = uint32_t;
using u64 = uint64_t;
inline void require(bool ok, const char *m) {
  if (!ok)
    throw runtime_error(m);
}
template <class T> inline T trim(T x, T a, T b) { return min(b, max(a, x)); }
inline int ir(double x) { return int(floor(trim(x, -1.e9, 1.e9) + .5)); }
inline int ibit(unsigned x) { return int(bit_width(x)); }
inline int cat(double x) { return ibit((unsigned)min(abs(x), 1.e7)); }
constexpr int Q = 32768;
template <bool dec> struct Range {
  vector<u8> &s;
  size_t pos = 0;
  u32 range = ~u32(0), code = 0;
  u64 low = 0;
  size_t wait = 1;
  u8 cache = 0;
  u8 pop() {
    require(pos < s.size(), "truncated");
    return s[pos++];
  }
  void shift() {
    if (u32(low) < 0xff000000u || low >> 32) {
      u8 a = cache;
      do {
        s.push_back(u8(a + u8(low >> 32)));
        a = 255;
      } while (--wait);
      cache = u8(low >> 24);
    }
    ++wait;
    low = u32(low << 8);
  }
  Range(vector<u8> &s0) : s(s0) {
    if constexpr (dec)
      for (int j = 0; j < 5; j++)
        code = (code << 8) | pop();
  }
  int bit(unsigned p, int b) {
    p = trim(p, 1u, 32767u);
    const u32 div = (u64(range) * (Q - p)) >> 15;
    if constexpr (dec)
      b = code >= div;
    if (b) {
      range -= div;
      if constexpr (dec)
        code -= div;
      else
        low += div;
    } else
      range = div;
    while (range < (1u << 24)) {
      range <<= 8;
      if constexpr (dec)
        code = (code << 8) | pop();
      else
        shift();
    }
    return b;
  }
  void finish() {
    if constexpr (!dec) {
      for (int j = 0; j < 5; j++)
        shift();
    } else
      require(pos == s.size(), "trailing arithmetic bytes");
  }
};
struct Count {
  u16 n = 0, s = 0;
  inline void add(int b) {
    if (++n >= 8192) {
      s = (s + 1) >> 1;
      n = 4097;
    }
    s += b;
  }
  inline int post(int prior, int h) const { return (Q * s + h * prior + ((n + h) >> 1)) / (n + h); }
};
struct Path {
  int t, prev, next, prev2, next2, step;
};
inline vector<Path> schedule(int T, int level, bool cycle = false) {
  vector<Path> plan;
  vector<int> ready;
  auto emit = [&](int t, int step) {
    auto it = lower_bound(ready.begin(), ready.end(), t);
    int pos = int(it - ready.begin()), n = ready.size();
    require(pos == n || ready[pos] != t, "duplicate time");
    int a = pos > 0 ? ready[pos - 1] : -1, b = pos < n ? ready[pos] : -1;
    int aa = pos >= 2 ? ready[pos - 2] : -1, bb = pos + 1 < n ? ready[pos + 1] : -1;
    if (cycle && n > 1) {
      if (b < 0)
        b = ready[0];
      if (aa < 0 && n > 2)
        aa = ready[(pos + n - 2) % n];
      if (bb < 0 && n > 3)
        bb = ready[(pos + 1) % n];
    }
    plan.push_back({t, a, b, aa, bb, step});
    ready.insert(it, t);
  };
  const int hop = 1 << level;
  for (int t = 0; t < T; t += hop)
    emit(t, hop);
  for (int s = hop / 2; s; s /= 2)
    for (int t = s; t < T; t += s * 2)
      emit(t, s);
  require((int)plan.size() == T, "time count");
  return plan;
}
template <bool D> struct Side {
  Range<D> *ports[8]{};
  int n = 0;
  void add(Range<D> *r) {
    require(n < 8, "too many modes");
    ports[n++] = r;
  }
  inline int bit(unsigned p, int b) {
    int v = ports[0]->bit(p, b);
    if constexpr (!D)
      for (int j = 1; j < n; j++)
        ports[j]->bit(p, b);
    return v;
  }
};
