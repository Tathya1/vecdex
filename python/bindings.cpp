// Python bindings (pybind11): vecdex.Index and vecdex.DurableIndex over NumPy arrays.
//
// Batch calls release the GIL and run on C++ threads, so Python threads (and the batch itself) get
// real parallelism. Arrays are taken as C-contiguous float32 (other dtypes are converted).
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <algorithm>
#include <atomic>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "vecdex/durable.hpp"
#include "vecdex/hnsw.hpp"

namespace py = pybind11;
using namespace vecdex;

namespace {

using FloatArray = py::array_t<float, py::array::c_style | py::array::forcecast>;
constexpr std::uint32_t kNone = UINT32_MAX;

Metric to_metric(const std::string& name) {
    Metric m;
    if (!parse_metric(name, m)) throw py::value_error("metric must be 'l2', 'ip' or 'cosine', not '" + name + "'");
    return m;
}

const float* row_ptr(const FloatArray& a, std::size_t dim, const char* what) {
    if (a.ndim() != 1 || static_cast<std::size_t>(a.shape(0)) != dim)
        throw py::value_error(std::string(what) + " must be a 1-D array of length " + std::to_string(dim));
    return a.data();
}

std::size_t check_matrix(const FloatArray& a, std::size_t dim, const char* what) {
    if (a.ndim() != 2 || static_cast<std::size_t>(a.shape(1)) != dim)
        throw py::value_error(std::string(what) + " must be a 2-D array with " + std::to_string(dim) + " columns");
    return static_cast<std::size_t>(a.shape(0));
}

py::tuple to_arrays(const std::vector<Neighbor>& nn) {
    py::array_t<std::uint32_t> ids(static_cast<py::ssize_t>(nn.size()));
    py::array_t<float> dists(static_cast<py::ssize_t>(nn.size()));
    auto i = ids.mutable_unchecked<1>();
    auto d = dists.mutable_unchecked<1>();
    for (std::size_t j = 0; j < nn.size(); ++j) {
        i(static_cast<py::ssize_t>(j)) = nn[j].id;
        d(static_cast<py::ssize_t>(j)) = nn[j].distance;
    }
    return py::make_tuple(ids, dists);
}

// Runs `one(q, out)` for every query on `threads` threads (0 = all cores) without the GIL and
// returns (ids, distances) of shape (n, k); missing results are id 2**32-1 and distance inf.
template <typename One>
py::tuple batch(std::size_t n, std::size_t k, unsigned threads, One&& one) {
    py::array_t<std::uint32_t> ids({static_cast<py::ssize_t>(n), static_cast<py::ssize_t>(k)});
    py::array_t<float> dists({static_cast<py::ssize_t>(n), static_cast<py::ssize_t>(k)});
    std::uint32_t* ip = ids.mutable_data();
    float* dp = dists.mutable_data();
    {
        py::gil_scoped_release release;
        if (threads == 0) threads = std::max(1u, std::thread::hardware_concurrency());
        std::atomic<std::size_t> next{0};
        std::atomic<bool> failed{false};
        std::string error;
        auto work = [&] {
            try {
                for (std::size_t q; !failed.load() && (q = next.fetch_add(1)) < n;) {
                    const std::vector<Neighbor> nn = one(q);
                    for (std::size_t j = 0; j < k; ++j) {
                        ip[q * k + j] = j < nn.size() ? nn[j].id : kNone;
                        dp[q * k + j] = j < nn.size() ? nn[j].distance : std::numeric_limits<float>::infinity();
                    }
                }
            } catch (const std::exception& e) {
                if (!failed.exchange(true)) error = e.what();
            }
        };
        std::vector<std::thread> pool;
        for (unsigned t = 1; t < std::min<std::size_t>(threads, std::max<std::size_t>(n, 1)); ++t) pool.emplace_back(work);
        work();
        for (auto& t : pool) t.join();
        if (failed) throw std::runtime_error(error);
    }
    return py::make_tuple(ids, dists);
}

py::dict stats_dict(const HnswStats& s) {
    py::dict d;
    d["nodes"] = s.nodes;
    d["max_level"] = s.max_level;
    d["level0_edges"] = s.level0_edges;
    d["upper_edges"] = s.upper_edges;
    d["deleted"] = s.deleted;
    d["memory_bytes"] = s.memory_bytes;
    d["vector_bytes"] = s.vector_bytes;
    d["code_bytes"] = s.code_bytes;
    d["link_bytes"] = s.link_bytes;
    return d;
}

// HnswIndex is not movable (atomics, mutexes), so Python holds it through a unique_ptr.
using IndexPtr = std::unique_ptr<HnswIndex>;

}  // namespace

PYBIND11_MODULE(_vecdex, m) {
    m.doc() = "HNSW vector search in C++20: SIMD kernels, int8 quantization, snapshots, write-ahead log";

    py::class_<HnswIndex, IndexPtr>(m, "Index")
        .def(py::init([](std::size_t dim, const std::string& metric, std::size_t capacity, std::size_t m_,
                         std::size_t ef_construction, std::uint64_t seed) {
                 return std::make_unique<HnswIndex>(dim, to_metric(metric), capacity,
                                                    HnswParams{.m = m_, .ef_construction = ef_construction, .seed = seed});
             }),
             py::arg("dim"), py::arg("metric") = "l2", py::arg("capacity"), py::arg("m") = 16,
             py::arg("ef_construction") = 200, py::arg("seed") = 100)
        .def(
            "add",
            [](HnswIndex& self, const FloatArray& v) {
                const float* p = row_ptr(v, self.dim(), "vector");
                py::gil_scoped_release release;
                return self.add(p);
            },
            py::arg("vector"), "Insert one vector; returns its id (0, 1, 2, ...).")
        .def(
            "add_batch",
            [](HnswIndex& self, const FloatArray& data, unsigned threads) {
                const std::size_t n = check_matrix(data, self.dim(), "data");
                const std::size_t first = self.size();
                if (first + n > self.capacity()) throw py::value_error("not enough capacity for the batch");
                {
                    py::gil_scoped_release release;
                    if (threads == 0) threads = std::max(1u, std::thread::hardware_concurrency());
                    std::atomic<std::size_t> next{0};
                    auto work = [&] {
                        for (std::size_t r; (r = next.fetch_add(1)) < n;) self.add(data.data() + r * self.dim());
                    };
                    std::vector<std::thread> pool;
                    for (unsigned t = 1; t < threads; ++t) pool.emplace_back(work);
                    work();
                    for (auto& t : pool) t.join();
                }
                return first;
            },
            py::arg("data"), py::arg("threads") = 0,
            "Insert every row on `threads` threads (0 = all cores). Ids are assigned as threads pick rows,\n"
            "so with more than one thread row i is not necessarily id first + i; use threads=1 for that.\n"
            "Returns the first id of the batch.")
        .def(
            "search",
            [](const HnswIndex& self, const FloatArray& q, std::size_t k, std::size_t ef) {
                const float* p = row_ptr(q, self.dim(), "query");
                std::vector<Neighbor> nn;
                {
                    py::gil_scoped_release release;
                    nn = self.search(p, k, ef);
                }
                return to_arrays(nn);
            },
            py::arg("query"), py::arg("k") = 10, py::arg("ef") = 64, "Returns (ids, distances), nearest first.")
        .def(
            "search_batch",
            [](const HnswIndex& self, const FloatArray& qs, std::size_t k, std::size_t ef, unsigned threads) {
                const std::size_t n = check_matrix(qs, self.dim(), "queries");
                const float* base = qs.data();
                const std::size_t dim = self.dim();
                return batch(n, k, threads, [&](std::size_t q) { return self.search(base + q * dim, k, ef); });
            },
            py::arg("queries"), py::arg("k") = 10, py::arg("ef") = 64, py::arg("threads") = 0,
            "Returns (ids, distances) of shape (n, k); missing results are id 2**32-1, distance inf.")
        .def("quantize", &HnswIndex::quantize, py::call_guard<py::gil_scoped_release>())
        .def_property_readonly("quantized", &HnswIndex::quantized)
        .def(
            "search_quantized",
            [](const HnswIndex& self, const FloatArray& q, std::size_t k, std::size_t ef, std::size_t rerank) {
                const float* p = row_ptr(q, self.dim(), "query");
                std::vector<Neighbor> nn;
                {
                    py::gil_scoped_release release;
                    nn = self.search_quantized(p, k, ef, rerank);
                }
                return to_arrays(nn);
            },
            py::arg("query"), py::arg("k") = 10, py::arg("ef") = 64, py::arg("rerank") = 64)
        .def(
            "search_quantized_batch",
            [](const HnswIndex& self, const FloatArray& qs, std::size_t k, std::size_t ef, std::size_t rerank,
               unsigned threads) {
                const std::size_t n = check_matrix(qs, self.dim(), "queries");
                const float* base = qs.data();
                const std::size_t dim = self.dim();
                return batch(n, k, threads,
                             [&](std::size_t q) { return self.search_quantized(base + q * dim, k, ef, rerank); });
            },
            py::arg("queries"), py::arg("k") = 10, py::arg("ef") = 64, py::arg("rerank") = 64, py::arg("threads") = 0)
        .def("drop_full_vectors", &HnswIndex::drop_full_vectors)
        .def("mark_deleted", &HnswIndex::mark_deleted, py::arg("id"))
        .def("is_deleted",
             [](const HnswIndex& self, std::uint32_t id) {
                 if (id >= self.size()) throw py::index_error("no node " + std::to_string(id));
                 return self.is_deleted(id);
             })
        .def("set_search_prefetch", &HnswIndex::set_search_prefetch, py::arg("mode"))
        .def(
            "save", [](const HnswIndex& self, const std::string& path) { self.save(path); }, py::arg("path"),
            py::call_guard<py::gil_scoped_release>())
        .def_static(
            "load", [](const std::string& path, std::size_t capacity) { return HnswIndex::load(path, capacity); },
            py::arg("path"), py::arg("capacity") = 0, py::call_guard<py::gil_scoped_release>())
        .def_static(
            "open_mmap", [](const std::string& path, bool verify) { return HnswIndex::open_mmap(path, verify); },
            py::arg("path"), py::arg("verify") = true, py::call_guard<py::gil_scoped_release>())
        .def(
            "vector",
            [](const HnswIndex& self, std::uint32_t id) {
                if (id >= self.size()) throw py::index_error("no node " + std::to_string(id));
                if (!self.has_full_vectors()) throw py::value_error("full vectors were dropped");
                py::array_t<float> out(static_cast<py::ssize_t>(self.dim()));
                std::memcpy(out.mutable_data(), self.vector(id), self.dim() * sizeof(float));
                return out;
            },
            py::arg("id"), "The stored vector (normalised, for cosine).")
        .def("__len__", &HnswIndex::size)
        .def_property_readonly("dim", &HnswIndex::dim)
        .def_property_readonly("capacity", &HnswIndex::capacity)
        .def_property_readonly("metric", [](const HnswIndex& self) { return std::string(metric_name(self.metric())); })
        .def_property_readonly("read_only", &HnswIndex::read_only)
        .def_property_readonly("deleted_count", &HnswIndex::deleted_count)
        .def("stats", [](const HnswIndex& self) { return stats_dict(self.stats()); })
        .def("__repr__", [](const HnswIndex& self) {
            return "<vecdex.Index dim=" + std::to_string(self.dim()) + " metric=" + std::string(metric_name(self.metric())) +
                   " size=" + std::to_string(self.size()) + "/" + std::to_string(self.capacity()) + ">";
        });

    py::class_<DurableIndex, std::unique_ptr<DurableIndex>>(m, "DurableIndex")
        .def(py::init([](const std::string& dir, std::size_t dim, std::size_t capacity, const std::string& metric,
                         std::size_t m_, std::size_t ef_construction, bool sync_every_write) {
                 DurableOptions o;
                 o.dim = dim;
                 o.capacity = capacity;
                 o.metric = to_metric(metric);
                 o.params.m = m_;
                 o.params.ef_construction = ef_construction;
                 o.sync_every_write = sync_every_write;
                 py::gil_scoped_release release;
                 return DurableIndex::open(dir, o);
             }),
             py::arg("dir"), py::arg("dim"), py::arg("capacity"), py::arg("metric") = "l2", py::arg("m") = 16,
             py::arg("ef_construction") = 200, py::arg("sync_every_write") = true,
             "Opens or creates a crash-safe index in `dir` (write-ahead log + snapshot).")
        .def(
            "add",
            [](DurableIndex& self, const FloatArray& v) {
                const float* p = row_ptr(v, self.index().dim(), "vector");
                py::gil_scoped_release release;
                return self.add(p);
            },
            py::arg("vector"))
        .def("remove", &DurableIndex::remove, py::arg("id"), py::call_guard<py::gil_scoped_release>())
        .def(
            "search",
            [](const DurableIndex& self, const FloatArray& q, std::size_t k, std::size_t ef) {
                const float* p = row_ptr(q, self.index().dim(), "query");
                std::vector<Neighbor> nn;
                {
                    py::gil_scoped_release release;
                    nn = self.search(p, k, ef);
                }
                return to_arrays(nn);
            },
            py::arg("query"), py::arg("k") = 10, py::arg("ef") = 64)
        .def("checkpoint", &DurableIndex::checkpoint, py::call_guard<py::gil_scoped_release>())
        .def("sync", &DurableIndex::sync, py::call_guard<py::gil_scoped_release>())
        .def("__len__", [](const DurableIndex& self) { return self.index().size(); })
        .def_property_readonly("last_seq", &DurableIndex::last_seq)
        .def_property_readonly("recovery", [](const DurableIndex& self) {
            const RecoveryInfo& r = self.recovery();
            py::dict d;
            d["had_snapshot"] = r.had_snapshot;
            d["snapshot_seq"] = r.snapshot_seq;
            d["replayed"] = r.replayed;
            d["skipped"] = r.skipped;
            d["torn_tail_bytes"] = r.torn_tail_bytes;
            return d;
        });
}
