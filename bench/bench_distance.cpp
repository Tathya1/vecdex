// Distance-kernel microbenchmark: nanoseconds per distance for each instruction set and dimension.
//
// The vectors are a small working set that stays in L1/L2, so this measures arithmetic throughput,
// not memory: graph search is dominated by cache misses, which this deliberately leaves out.
//
//   bench_distance [--iters N]
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "vecdex/distance.hpp"
#include "vecdex/synthetic.hpp"

using namespace vecdex;

namespace {

volatile float g_sink;  // keeps the compiler from discarding the results

double ns_per_call(DistanceFn fn, const Matrix& m, std::size_t iters) {
    const std::size_t n = m.rows();
    float acc = 0.0f;
    // warm-up
    for (std::size_t i = 0; i < n * 4; ++i) acc += fn(m.row(i % n), m.row((i * 7 + 1) % n), m.dim());
    const auto t0 = std::chrono::steady_clock::now();
    for (std::size_t i = 0; i < iters; ++i) acc += fn(m.row(i % n), m.row((i * 7 + 1) % n), m.dim());
    const auto t1 = std::chrono::steady_clock::now();
    g_sink = acc;
    return std::chrono::duration<double, std::nano>(t1 - t0).count() / static_cast<double>(iters);
}

}  // namespace

int main(int argc, char** argv) {
    std::size_t iters = 5'000'000;
    for (int i = 1; i + 1 < argc; ++i)
        if (std::strcmp(argv[i], "--iters") == 0) iters = std::strtoull(argv[i + 1], nullptr, 10);
    std::printf("| dim | kernel | scalar (ns) | avx2 (ns) | avx512 (ns) | avx2 speed-up | avx512 speed-up |\n");
    std::printf("|---|---|---|---|---|---|---|\n");
    for (std::size_t dim : {32u, 96u, 100u, 128u, 256u, 768u, 960u}) {
        Matrix m = clustered_gaussian({.rows = 64, .dim = dim, .clusters = 4, .spread = 0.5f, .seed = dim});
        for (int which = 0; which < 2; ++which) {
            double t[3] = {0, 0, 0};
            const Isa isas[3] = {Isa::kScalar, Isa::kAvx2, Isa::kAvx512};
            for (int j = 0; j < 3; ++j) {
                if (!isa_supported(isas[j])) continue;
                const Kernels& k = kernels(isas[j]);
                t[j] = ns_per_call(which == 0 ? k.l2 : k.dot, m, iters);
            }
            auto cell = [](double v) { return v > 0 ? std::to_string(v).substr(0, 5) : std::string("n/a"); };
            auto speed = [&](double v) { return v > 0 ? std::to_string(t[0] / v).substr(0, 4) + "x" : std::string("n/a"); };
            std::printf("| %zu | %s | %s | %s | %s | %s | %s |\n", dim, which == 0 ? "l2" : "dot", cell(t[0]).c_str(),
                        cell(t[1]).c_str(), cell(t[2]).c_str(), speed(t[1]).c_str(), speed(t[2]).c_str());
        }
    }
    return 0;
}
