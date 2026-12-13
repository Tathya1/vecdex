// A crash-safe index: an HnswIndex plus a write-ahead log and periodic snapshots in one directory.
//
//   dir/snapshot.vdx   the last checkpoint (HnswIndex::save), tagged with the last log sequence
//                      number it includes
//   dir/wal.log        every insert and delete since then, one checksummed record each
//
// add() and remove() append a record to the log, make it durable (fdatasync, unless sync is off),
// and only then change the in-memory index and return. So once add() has returned, the vector is
// on disk, whatever happens next. open() loads the snapshot and replays the log. A crash can leave
// the last record half-written; replay stops at the first record that is short or fails its CRC,
// and that tail is cut off so later appends do not follow garbage. checkpoint() writes a new
// snapshot (atomically) and then empties the log; a crash between the two is harmless because
// replay skips records the snapshot already contains.
//
// Writers (add, remove, checkpoint) are serialised by one mutex: log order is apply order, which
// is what makes ids replay identically. search() takes no lock and can run alongside them.
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include "vecdex/hnsw.hpp"

namespace vecdex {

struct DurableOptions {
    std::size_t dim = 0;
    Metric metric = Metric::kL2;
    std::size_t capacity = 0;  // maximum number of vectors ever added (deleted ones included)
    HnswParams params{};
    // true: every add()/remove() waits for fdatasync. false: the OS writes the log when it likes, so
    // a machine crash (not a process crash) can lose recent operations; sync() forces it.
    bool sync_every_write = true;
};

struct RecoveryInfo {
    bool had_snapshot = false;
    std::uint64_t snapshot_seq = 0;      // last log record the snapshot covered
    std::size_t replayed = 0;            // log records applied
    std::size_t skipped = 0;             // log records already in the snapshot
    std::size_t torn_tail_bytes = 0;     // bytes cut from the end of the log
};

class DurableIndex {
public:
    // Opens `dir` (created if missing), recovering whatever it holds. The dimension and metric must
    // match an existing snapshot.
    static std::unique_ptr<DurableIndex> open(const std::string& dir, const DurableOptions& options);
    ~DurableIndex();
    DurableIndex(const DurableIndex&) = delete;
    DurableIndex& operator=(const DurableIndex&) = delete;

    std::uint32_t add(const float* vec);
    // Returns false if the id was already deleted. Throws std::out_of_range for an unknown id.
    bool remove(std::uint32_t id);
    std::vector<Neighbor> search(const float* query, std::size_t k, std::size_t ef) const {
        return index_->search(query, k, ef);
    }
    // Snapshot everything applied so far, then empty the log.
    void checkpoint();
    // Make every appended record durable (only needed with sync_every_write = false).
    void sync();

    const HnswIndex& index() const noexcept { return *index_; }
    const RecoveryInfo& recovery() const noexcept { return recovery_; }
    std::uint64_t last_seq() const noexcept { return seq_; }
    std::size_t log_bytes() const noexcept { return log_bytes_; }

private:
    DurableIndex() = default;
    void append(std::uint8_t type, std::uint32_t id, const float* vec);

    std::string dir_;
    DurableOptions options_;
    std::unique_ptr<HnswIndex> index_;
    int log_fd_ = -1;
    std::size_t log_bytes_ = 0;
    std::uint64_t seq_ = 0;  // sequence number of the last record written
    RecoveryInfo recovery_;
    std::mutex write_mutex_;
    std::vector<char> buf_;
};

}  // namespace vecdex
