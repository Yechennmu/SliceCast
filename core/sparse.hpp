#pragma once
#include "stream.hpp"
struct Sparse {
  Count counts[32][40]{};
  template <bool D> inline int decodeBit(Side<D> &rc, int r, int j, int truth) {
    auto &c = counts[r][j];
    int p = c.post(j == 0 ? Q / 32 : Q / 2, 1);
    int b = rc.bit(p, truth);
    c.add(b);
    return b;
  }
  template <bool D> void encode(Side<D> &rc, u16 *cur, const u16 *src, int N, int w) {
    for (int i = 0; i < N; i++) {
      int c = 0;
      auto mark = [&](int j) { return int(src[j]) != int(cur[j]); };
      if (i % w)
        c += mark(i - 1);
      if (i >= w)
        c += 2 * mark(i - w);
      if (i >= w && i % w)
        c += 4 * mark(i - w - 1);
      if (i >= w && i % w < w - 1)
        c += 8 * mark(i - w + 1);
      if (!src[i])
        c += 16;
      int diff = D ? 0 : cur[i] - src[i], mag = abs(diff);
      int truth = decodeBit(rc, c, 0, mag != 0);
      int ans = 0;
      if (truth) {
        int exp = 0;
        while (exp < 15 && decodeBit(rc, c, 1 + exp, mag >= (2 << exp)))
          ++exp;
        ans = 1;
        for (int j = exp - 1; j >= 0; --j)
          ans = (ans << 1) | decodeBit(rc, c, 17 + j, (mag >> j) & 1);
        if (ans <= src[i] && (ans + src[i] > 65535 || decodeBit(rc, c, 33, diff < 0)))
          ans = -ans;
      }
      ans += src[i];
      require(0 <= ans && ans <= 65535, "sparse intensity");
      if constexpr (D)
        cur[i] = u16(ans);
      else
        require(cur[i] == ans, "sparse mismatch");
    }
  }
};
