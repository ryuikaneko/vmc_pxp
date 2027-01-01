#include <algorithm>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>
using U = uint64_t;
int L;
std::vector<U> rows, states;
void visit(int r, U first, U prev, U state) {
  if (r == L) {
    if (!(first & prev))
      states.push_back(state);
    return;
  }
  for (U a : rows)
    if (!(a & prev))
      visit(r + 1, r ? first : a, a, state | (a << (r * L)));
}
template <typename T> void write(std::string file, const std::vector<T> &x) {
  std::ofstream f(file, std::ios::binary);
  f.write(reinterpret_cast<const char *>(x.data()), x.size() * sizeof(T));
  if (!f)
    throw std::runtime_error("Write failed: " + file);
}
int main(int argc, char **argv) {
  if (argc != 3)
    return 1;
  L = std::stoi(argv[1]);
  if (L != 2 && L != 4 && L != 6)
    return 2;
  for (U r = 0; r < (U(1) << L); ++r)
    if (!(r & ((r << 1) | (r >> (L - 1)))))
      rows.push_back(r);
  visit(0, 0, 0, 0);
  std::sort(states.begin(), states.end());
  std::unordered_map<U, int32_t> index;
  index.reserve(states.size());
  for (size_t i = 0; i < states.size(); i++)
    index.emplace(states[i], i);
  std::vector<U> neighbors;
  for (int y = 0; y < L; y++)
    for (int x = 0; x < L; x++) {
      U nb = 0;
      for (int a : {-1, 1}) {
        nb |= U(1) << (y * L + (x + a + L) % L);
        nb |= U(1) << (((y + a + L) % L) * L + x);
      }
      neighbors.push_back(nb);
    }
  std::vector<int32_t> indptr{0}, cols;
  cols.reserve(states.size() * (L * L / 2));
  for (U s : states) {
    for (int j = 0; j < L * L; j++)
      if (!(s & neighbors[j]))
        cols.push_back(index.at(s ^ (U(1) << j)));
    indptr.push_back(cols.size());
  }
  const std::string out = argv[2];
  write(out + "/states.u64", states);
  write(out + "/cols.i32", cols);
  write(out + "/indptr.i32", indptr);
  std::cerr << "states=" << states.size() << " nnz=" << cols.size() << '\n';
}
