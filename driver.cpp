// Native integer array transforms. The Python CLI adds the 36-byte
// envelope, verifies integrity, and restores the original NIfTI representation.
#include "core/engine.hpp"
#include <iostream>
#include <iomanip>
#include <string_view>
#include <thread>
#include <atomic>
#include <chrono>
#include <mutex>
using namespace std;
#ifdef BUILD_DECODER
constexpr bool decode = true;
#else
constexpr bool decode = false;
#endif

static void put32(ostream &o, u32 n) { o.write(reinterpret_cast<char *>(&n), 4); }
static u32 get32(istream &f) {
  u32 n{};
  require(bool(f.read(reinterpret_cast<char *>(&n), 4)), "truncated length");
  return n;
}
static int positive(const char *s) {
  string str = s;
  size_t n = 0;
  int x = stoi(str, &n);
  require(n == str.size() && x >= 1 && x <= 4096, "argument");
  return x;
}
static void emit_totals(const Totals &a) {
  cout << "\"dense\":" << a.dense << ",\"sparse\":" << a.sparse << ",\"copy\":" << a.skip
       << ",\"sse0\":" << a.mse0 << ",\"sseS\":" << a.mseS << ",\"sseJ\":" << a.mseJ
       << ",\"snapshots\":" << a.solves << ",\"ridge0\":" << a.loss << ",\"ridgeS\":" << a.sg
       << ",\"ridgeT\":" << a.tg;
}
int main(int argc, char **argv) {
  try {
    require(argc == (decode ? 6 : 7), "native T Z H W threads [mode]");
    const auto begin = chrono::steady_clock::now();
    int t = positive(argv[1]), z = positive(argv[2]), h = positive(argv[3]), w = positive(argv[4]);
    int nthreads = positive(argv[5]);
    u64 size = u64(t) * z * h * w;
    require(t >= 64 && t <= 512 && h >= 8 && w >= 8 && size <= 150000000 && nthreads <= 32,
            "volume size or thread limit");
    int groups = min(z, 4), bits = 12;
    vector<u16> x(size);
    vector<string> names(groups);
    vector<vector<vector<u8>>> streams(groups);
    vector<Totals> rows(groups);
    if constexpr (decode) {
      ifstream f("body", ios::binary);
      require(bool(f), "body");
      require(f.get() == groups, "group count");
      bits = f.get();
      require(bits == 12 || bits == 16, "bit depth");
      for (int j = 0; j < groups; j++) {
        int c = f.get();
        require(c >= 0 && allowed(char(c)), "mode tag");
        names[j] = string(1, char(c));
        require(names[j] == names[0], "mixed groups");
        u32 len = get32(f);
        u64 vox = u64((j + 1) * z / groups - j * z / groups) * t * h * w;
        require(len >= 5 && u64(len) <= vox * 96 + 512, "packet length");
        streams[j].resize(1);
        auto &pk = streams[j][0];
        pk.resize(len);
        require(bool(f.read(reinterpret_cast<char *>(pk.data()), len)), "short packet");
      }
      require(f.peek() == EOF, "extra packet bytes");
    } else {
      ifstream f("input", ios::binary);
      require(bool(f.read(reinterpret_cast<char *>(x.data()), size * 2)) && f.peek() == EOF,
              "raw array");
      bits = *max_element(x.begin(), x.end()) >= 4096 ? 16 : 12;
      string spec(argv[6]);
      require(spec.size() == 1, "one mode only");
      for (size_t i = 0; i < spec.size(); i++)
        require(allowed(spec[i]) && spec.find(spec[i]) == i, "mode");
      for (int j = 0; j < groups; j++) {
        names[j] = spec;
        streams[j].resize(spec.size());
      }
    }
    atomic<int> next{0};
    vector<thread> pool;
    vector<string> errors(groups);
    for (int n = 0; n < min(groups, nthreads); n++)
      pool.emplace_back([&] {
        while (true) {
          int j = next++;
          if (j >= groups)
            break;
          try {
            auto run = make_unique<Engine<decode>>(t, z, h, w, bits, names[j], x, streams[j]);
            for (int layer = j * z / groups; layer < (j + 1) * z / groups; layer++)
              run->layer(layer);
            run->finish();
            rows[j] = run->total;
          } catch (const exception &e) {
            errors[j] = e.what();
          }
        }
      });
    for (auto &job : pool)
      job.join();
    Totals total;
    for (int j = 0; j < groups; j++) {
      if (!errors[j].empty())
        throw runtime_error(errors[j]);
      total.add(rows[j]);
    }
    require(total.dense + total.skip + total.sparse == size, "incomplete volume");
    if constexpr (decode) {
      ofstream f("output", ios::binary);
      f.write(reinterpret_cast<const char *>(x.data()), size * 2);
      f.flush();
      require(bool(f), "write array");
    } else {
      for (size_t a = 0; a < names[0].size(); a++) {
        char op = names[0][a];
        ofstream f(string("body_") + op, ios::binary);
        f.put(char(groups));
        f.put(char(bits));
        for (int j = 0; j < groups; j++) {
          const auto &pk = streams[j][a];
          require(!pk.empty() && pk.size() <= UINT32_MAX, "packet length overflow");
          f.put(op);
          put32(f, u32(pk.size()));
          f.write(reinterpret_cast<const char *>(pk.data()), pk.size());
        }
        f.flush();
        require(bool(f), "write packet");
      }
    }
    cout << setprecision(16) << "{\"bits\":" << bits << ",\"groups\":[";
    for (int j = 0; j < groups; j++) {
      if (j)
        cout << ",";
      cout << "{";
      for (size_t a = 0; a < names[j].size(); a++) {
        if (a)
          cout << ",";
        cout << "\"" << names[j][a] << "\":" << streams[j][a].size();
      }
      cout << "}";
    }
    cout << "],";
    emit_totals(total);
    cout << ",\"native_s\":"
         << chrono::duration<double>(chrono::steady_clock::now() - begin).count() << "}\n";
  } catch (const exception &e) {
    cerr << e.what() << endl;
    return 2;
  }
}
