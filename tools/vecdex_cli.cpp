// vecdex command-line tool.
//
//   vecdex gen   --rows N --dim D [--clusters C] [--spread S] [--seed X] --out FILE.fvecs
//   vecdex gt    --base B --queries Q --k K [--metric l2|ip|cosine] [--threads T] --out FILE.ivecs
//   vecdex recall --result R.ivecs --truth T.ivecs --k K
//   vecdex info  FILE.{fvecs,bvecs,ivecs}
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <map>
#include <string>

#include "vecdex/brute_force.hpp"
#include "vecdex/distance.hpp"
#include "vecdex/io.hpp"
#include "vecdex/synthetic.hpp"

using namespace vecdex;

namespace {

int usage() {
    std::fputs(
        "usage:\n"
        "  vecdex gen    --rows N --dim D [--clusters C] [--spread S] [--seed X] --out FILE.fvecs\n"
        "  vecdex gt     --base B --queries Q --k K [--metric l2|ip|cosine] [--threads T] --out FILE.ivecs\n"
        "  vecdex recall --result R.ivecs --truth T.ivecs --k K\n"
        "  vecdex info   FILE\n",
        stderr);
    return 2;
}

std::map<std::string, std::string> parse(int argc, char** argv, int from) {
    std::map<std::string, std::string> opts;
    for (int i = from; i < argc; ++i) {
        std::string a = argv[i];
        if (a.rfind("--", 0) != 0 || i + 1 >= argc) throw std::runtime_error("bad argument: " + a);
        opts[a.substr(2)] = argv[++i];
    }
    return opts;
}

const std::string& need(const std::map<std::string, std::string>& o, const std::string& k) {
    auto it = o.find(k);
    if (it == o.end()) throw std::runtime_error("missing --" + k);
    return it->second;
}

std::size_t num(const std::map<std::string, std::string>& o, const std::string& k, std::size_t def) {
    auto it = o.find(k);
    return it == o.end() ? def : std::stoull(it->second);
}

void normalize_rows(Matrix& m) {
    for (std::size_t i = 0; i < m.rows(); ++i) normalize(m.row(i), m.dim());
}

}  // namespace

int main(int argc, char** argv) try {
    if (argc < 2) return usage();
    const std::string cmd = argv[1];
    if (cmd == "info") {
        if (argc != 3) return usage();
        const std::string path = argv[2];
        if (path.size() > 6 && path.substr(path.size() - 6) == ".ivecs") {
            IdMatrix m = read_ivecs(path);
            std::printf("%s: %zu rows x %zu ids\n", path.c_str(), m.rows, m.k);
        } else {
            Matrix m = read_vectors(path);
            std::printf("%s: %zu vectors x %zu dims\n", path.c_str(), m.rows(), m.dim());
        }
        std::printf("distance kernels: %s\n", std::string(isa_name(Isa::kAuto)).c_str());
        return 0;
    }
    const auto o = parse(argc, argv, 2);
    if (cmd == "gen") {
        ClusterSpec spec;
        spec.rows = std::stoull(need(o, "rows"));
        spec.dim = std::stoull(need(o, "dim"));
        spec.clusters = num(o, "clusters", spec.clusters);
        spec.seed = num(o, "seed", spec.seed);
        if (o.count("spread")) spec.spread = std::stof(o.at("spread"));
        write_fvecs(need(o, "out"), clustered_gaussian(spec));
        return 0;
    }
    if (cmd == "gt") {
        Metric metric = Metric::kL2;
        if (o.count("metric") && !parse_metric(o.at("metric"), metric)) throw std::runtime_error("unknown metric");
        Matrix base = read_vectors(need(o, "base"));
        Matrix queries = read_vectors(need(o, "queries"));
        if (metric == Metric::kCosine) {
            normalize_rows(base);
            normalize_rows(queries);
        }
        const auto t0 = std::chrono::steady_clock::now();
        IdMatrix gt = ground_truth(base, queries, std::stoull(need(o, "k")), metric,
                                   static_cast<unsigned>(num(o, "threads", 0)));
        const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        write_ivecs(need(o, "out"), gt);
        std::fprintf(stderr, "ground truth: %zu queries x %zu base (%s, %s kernels) in %.2f s\n", queries.rows(),
                     base.rows(), std::string(metric_name(metric)).c_str(),
                     std::string(isa_name(Isa::kAuto)).c_str(), s);
        return 0;
    }
    if (cmd == "recall") {
        const std::size_t k = std::stoull(need(o, "k"));
        std::printf("recall@%zu = %.4f\n", k, recall_at_k(read_ivecs(need(o, "result")), read_ivecs(need(o, "truth")), k));
        return 0;
    }
    return usage();
} catch (const std::exception& e) {
    std::fprintf(stderr, "vecdex: %s\n", e.what());
    return 1;
}
