// vecdex command-line tool.
//
//   vecdex gen   --rows N --dim D [--clusters C] [--spread S] [--seed X] --out FILE.fvecs
//   vecdex gt    --base B --queries Q --k K [--metric l2|ip|cosine] [--threads T] --out FILE.ivecs
//   vecdex recall --result R.ivecs --truth T.ivecs --k K
//   vecdex bench --base B --queries Q --truth T [--metric M] [--m 16] [--ef-construction 200]
//                [--ef 10,20,40,...] [--k 10]       build an HNSW index, then recall and QPS per ef
//                [--threads-ab 1,16 --rounds R]     build one index per thread count in this process,
//                then search them in R interleaved rounds (graph quality vs machine load)
//                [--prefetch 0|1|2] [--prefetch-ab 0,1,2 --rounds R]   search prefetch modes; -ab runs the
//                listed modes in R interleaved rounds on the same index
//                [--save FILE]                      write a snapshot after building (and quantizing)
//                [--index FILE [--mmap 1] [--verify 0]]   open a snapshot instead of building
//   vecdex durable --base B --dir D [--rows N] [--sync 0|1] [--metric M] [--m 16] [--ef-construction 200]
//                inserts through the write-ahead log, then times recovery from the log alone and
//                from a checkpoint
//   vecdex info  FILE.{fvecs,bvecs,ivecs}
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "vecdex/brute_force.hpp"
#include "vecdex/distance.hpp"
#include "vecdex/durable.hpp"
#include "vecdex/hnsw.hpp"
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
        "  vecdex durable --base B --dir D [--rows N] [--sync 0|1] [--metric M] [--m 16] [--ef-construction 200]\n"
        "  vecdex bench  --base B --queries Q --truth T [--metric M] [--m 16] [--ef-construction 200]\n"
        "                [--ef 10,20,40,80,160,320] [--k 10] [--threads 1]\n"
        "                [--quantize int8 [--rerank R] [--drop-full 1]] [--threads-ab 1,16 --rounds R]\n"
        "                [--prefetch 0|1|2] [--prefetch-ab 0,1,2 --rounds R] [--save FILE]\n"
        "  vecdex bench  --index FILE [--mmap 1] [--verify 0] --queries Q --truth T [--ef ...] [--quantize int8 ...]\n"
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

std::vector<std::size_t> num_list(const std::string& list) {
    std::vector<std::size_t> out;
    for (std::size_t pos = 0; pos <= list.size();) {
        const std::size_t comma = list.find(',', pos);
        out.push_back(std::stoull(list.substr(pos, comma - pos)));
        if (comma == std::string::npos) break;
        pos = comma + 1;
    }
    return out;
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
    if (cmd == "bench") {
        Metric metric = Metric::kL2;
        if (o.count("metric") && !parse_metric(o.at("metric"), metric)) throw std::runtime_error("unknown metric");
        // --index FILE opens a saved snapshot instead of building (--base is then not needed).
        const bool from_snapshot = o.count("index") > 0;
        Matrix base;
        if (!from_snapshot) base = read_vectors(need(o, "base"));
        Matrix queries = read_vectors(need(o, "queries"));
        IdMatrix truth = read_ivecs(need(o, "truth"));
        const std::size_t k = num(o, "k", 10);
        HnswParams params;
        params.m = num(o, "m", params.m);
        params.ef_construction = num(o, "ef-construction", params.ef_construction);
        const std::vector<std::size_t> efs = num_list(o.count("ef") ? o.at("ef") : "10,20,40,80,160,320");
        if (o.count("threads-ab")) {
            // One index per listed build-thread count, all in this process, searched in interleaved
            // rounds: a QPS gap that persists across rounds comes from the graphs, not from changes
            // in the machine's load over time. Float search only.
            if (o.count("quantize")) throw std::runtime_error("--threads-ab does not support --quantize");
            if (from_snapshot) throw std::runtime_error("--threads-ab builds its indexes; it cannot use --index");
            const std::vector<std::size_t> counts = num_list(o.at("threads-ab"));
            std::vector<std::unique_ptr<HnswIndex>> indexes;
            for (std::size_t t : counts) {
                indexes.push_back(std::make_unique<HnswIndex>(base.dim(), metric, base.rows(), params));
                const auto b0 = std::chrono::steady_clock::now();
                indexes.back()->build(base, static_cast<unsigned>(t));
                if (o.count("prefetch")) indexes.back()->set_search_prefetch(static_cast<int>(num(o, "prefetch", 0)));
                const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - b0).count();
                const HnswStats st = indexes.back()->stats();
                std::printf("vecdex build: %.2f s, %zu build thread(s), %zu vectors x %zu dims, M=%zu, ef_construction=%zu, "
                            "%s kernels, max level %d, level-0 edges %zu, level-0 reachable %.6f\n",
                            s, t, base.rows(), base.dim(), params.m, params.ef_construction,
                            std::string(isa_name(Isa::kAuto)).c_str(), st.max_level, st.level0_edges,
                            indexes.back()->reachable_fraction());
                std::fflush(stdout);
            }
            // Work per query for each graph, untimed: distance evaluations, averaged over all queries.
            for (std::size_t i = 0; i < indexes.size(); ++i) {
                for (std::size_t ef : efs) {
                    std::size_t total = 0;
                    for (std::size_t q = 0; q < queries.rows(); ++q) total += indexes[i]->search_cost(queries.row(q), k, ef);
                    std::printf("cost build_threads=%zu ef=%-4zu distance_evals_per_query=%.1f\n", counts[i], ef,
                                static_cast<double>(total) / static_cast<double>(queries.rows()));
                }
                std::fflush(stdout);
            }
            IdMatrix out;
            out.rows = queries.rows();
            out.k = k;
            out.ids = std::make_unique<std::uint32_t[]>(out.rows * k);
            const std::size_t rounds = num(o, "rounds", 5);
            for (std::size_t r = 1; r <= rounds; ++r) {
                for (std::size_t i = 0; i < indexes.size(); ++i) {
                    for (std::size_t ef : efs) {
                        const auto q0 = std::chrono::steady_clock::now();
                        for (std::size_t q = 0; q < queries.rows(); ++q) {
                            auto nn = indexes[i]->search(queries.row(q), k, ef);
                            for (std::size_t j = 0; j < k; ++j) out.ids[q * k + j] = j < nn.size() ? nn[j].id : UINT32_MAX;
                        }
                        const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - q0).count();
                        std::printf("round=%zu build_threads=%zu ef=%-4zu recall@%zu=%.4f qps=%.0f\n", r, counts[i], ef, k,
                                    recall_at_k(out, truth, k), static_cast<double>(queries.rows()) / s);
                        std::fflush(stdout);
                    }
                }
            }
            return 0;
        }
        std::unique_ptr<HnswIndex> owned;
        auto t0 = std::chrono::steady_clock::now();
        if (from_snapshot) {
            // --mmap 1 maps the snapshot read-only instead of reading it into memory; --verify 0 skips
            // the section checksums (then opening does not touch most of the file).
            const bool use_mmap = num(o, "mmap", 0) == 1;
            const bool verify = num(o, "verify", 1) == 1;
            owned = use_mmap ? HnswIndex::open_mmap(o.at("index"), verify) : HnswIndex::load(o.at("index"));
            const double open_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            const HnswStats st = owned->stats();
            std::printf("vecdex open: %.3f s (%s%s), %zu vectors x %zu dims, M=%zu, %s, max level %d, %.1f MiB\n", open_s,
                        use_mmap ? "mmap" : "read into memory", verify ? ", checksums verified" : ", checksums skipped",
                        owned->size(), owned->dim(), owned->params().m, std::string(metric_name(owned->metric())).c_str(),
                        st.max_level, static_cast<double>(st.memory_bytes) / (1024.0 * 1024.0));
        } else {
            owned = std::make_unique<HnswIndex>(base.dim(), metric, base.rows(), params);
            const auto threads = static_cast<unsigned>(num(o, "threads", 1));
            owned->build(base, threads);
            const double build_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            const HnswStats st = owned->stats();
            std::printf("vecdex build: %.2f s, %u build thread(s), searches on 1 thread, %zu vectors x %zu dims, M=%zu, ef_construction=%zu, "
                        "%s kernels, max level %d, %.1f MiB\n",
                        build_s, threads, base.rows(), base.dim(), params.m, params.ef_construction,
                        std::string(isa_name(Isa::kAuto)).c_str(), st.max_level,
                        static_cast<double>(st.memory_bytes) / (1024.0 * 1024.0));
        }
        HnswIndex& index = *owned;
        // --quantize int8: search the int8 codes; --rerank R re-scores the best R with full vectors
        // (default: ef; 0 = off); --drop-full frees the full vectors first (implies --rerank 0).
        const bool int8 = o.count("quantize") && o.at("quantize") == "int8";
        if (o.count("quantize") && !int8) throw std::runtime_error("--quantize supports only int8");
        const bool drop = o.count("drop-full") && o.at("drop-full") == "1";
        if (int8) {
            if (!index.quantized()) index.quantize();
            if (drop && index.has_full_vectors()) index.drop_full_vectors();
            const HnswStats q = index.stats();
            std::printf("int8: vectors %.1f MiB, codes %.1f MiB, links %.1f MiB%s\n",
                        static_cast<double>(q.vector_bytes) / 1048576.0, static_cast<double>(q.code_bytes) / 1048576.0,
                        static_cast<double>(q.link_bytes) / 1048576.0, drop ? " (full vectors dropped)" : "");
        }
        if (o.count("save")) {
            t0 = std::chrono::steady_clock::now();
            index.save(o.at("save"));
            const double save_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            std::printf("saved %s in %.2f s\n", o.at("save").c_str(), save_s);
        }
        IdMatrix got;
        got.rows = queries.rows();
        got.k = k;
        got.ids = std::make_unique<std::uint32_t[]>(got.rows * k);
        auto sweep = [&](const char* prefix) {
            for (std::size_t ef : efs) {
                const std::size_t rerank = drop ? 0 : num(o, "rerank", ef);
                t0 = std::chrono::steady_clock::now();
                for (std::size_t q = 0; q < queries.rows(); ++q) {
                    auto nn = int8 ? index.search_quantized(queries.row(q), k, ef, rerank)
                                   : index.search(queries.row(q), k, ef);
                    for (std::size_t j = 0; j < k; ++j) got.ids[q * k + j] = j < nn.size() ? nn[j].id : UINT32_MAX;
                }
                const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                std::printf("%sef=%-4zu recall@%zu=%.4f qps=%.0f\n", prefix, ef, k, recall_at_k(got, truth, k),
                            static_cast<double>(queries.rows()) / s);
                std::fflush(stdout);
            }
        };
        if (o.count("prefetch-ab")) {
            // The listed prefetch modes on the same index, interleaved round by round, so drift in
            // the machine's load affects them all alike.
            const std::vector<std::size_t> modes = num_list(o.at("prefetch-ab"));
            const std::size_t rounds = num(o, "rounds", 5);
            for (std::size_t r = 1; r <= rounds; ++r) {
                for (std::size_t mode : modes) {
                    index.set_search_prefetch(static_cast<int>(mode));
                    const std::string prefix = "round=" + std::to_string(r) + " prefetch=" + std::to_string(mode) + " ";
                    sweep(prefix.c_str());
                }
            }
            return 0;
        }
        if (o.count("prefetch")) index.set_search_prefetch(static_cast<int>(num(o, "prefetch", 0)));
        std::printf("search prefetch mode %d\n", index.search_prefetch());
        sweep("");
        return 0;
    }
    if (cmd == "durable") {
        DurableOptions opts;
        if (o.count("metric") && !parse_metric(o.at("metric"), opts.metric)) throw std::runtime_error("unknown metric");
        Matrix base = read_vectors(need(o, "base"), num(o, "rows", static_cast<std::size_t>(-1)));
        opts.dim = base.dim();
        opts.capacity = base.rows();
        opts.params.m = num(o, "m", opts.params.m);
        opts.params.ef_construction = num(o, "ef-construction", opts.params.ef_construction);
        opts.sync_every_write = num(o, "sync", 1) == 1;
        const std::string dir = need(o, "dir");
        if (std::filesystem::exists(dir) && !std::filesystem::is_empty(dir))
            throw std::runtime_error(dir + " is not empty");
        auto secs = [](auto t0) { return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(); };
        {
            auto d = DurableIndex::open(dir, opts);
            auto t0 = std::chrono::steady_clock::now();
            for (std::size_t i = 0; i < base.rows(); ++i) d->add(base.row(i));
            const double s = secs(t0);
            std::printf("insert: %zu vectors x %zu dims in %.2f s (%.0f/s), %s, log %.1f MiB\n", base.rows(), base.dim(), s,
                        static_cast<double>(base.rows()) / s, opts.sync_every_write ? "fdatasync per insert" : "no per-insert sync",
                        static_cast<double>(d->log_bytes()) / 1048576.0);
        }
        {
            auto t0 = std::chrono::steady_clock::now();
            auto d = DurableIndex::open(dir, opts);
            std::printf("recover from log: %.2f s (%zu records replayed; replay rebuilds the graph)\n", secs(t0),
                        d->recovery().replayed);
            t0 = std::chrono::steady_clock::now();
            d->checkpoint();
            std::printf("checkpoint: %.2f s\n", secs(t0));
        }
        auto t0 = std::chrono::steady_clock::now();
        auto d = DurableIndex::open(dir, opts);
        std::printf("recover from checkpoint: %.3f s (%zu vectors, %zu records replayed)\n", secs(t0), d->index().size(),
                    d->recovery().replayed);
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
