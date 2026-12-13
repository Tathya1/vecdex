#include "vecdex/durable.hpp"

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cerrno>
#include <cstring>
#include <filesystem>
#include <stdexcept>
#include <string>

#include "vecdex/crc32c.hpp"

namespace vecdex {
namespace {

// Log record: [u32 body_bytes][u32 crc32c(body)][body], body = [u64 seq][u8 type][3 x u8 0][u32 id]
// followed, for an insert, by dim float32 components.
constexpr std::uint8_t kAdd = 1, kRemove = 2;
constexpr std::size_t kFrame = 8, kBodyHead = 16;

[[noreturn]] void fail_errno(const std::string& what) {
    throw std::runtime_error(what + ": " + std::strerror(errno));
}

void write_all(int fd, const char* p, std::size_t n, const std::string& path) {
    while (n > 0) {
        const ssize_t w = ::write(fd, p, n);
        if (w < 0) {
            if (errno == EINTR) continue;
            fail_errno(path + ": write");
        }
        p += w;
        n -= static_cast<std::size_t>(w);
    }
}

void fsync_dir(const std::string& dir) {
    const int fd = ::open(dir.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC);
    if (fd < 0) fail_errno(dir + ": open");
    const int rc = ::fsync(fd);
    ::close(fd);
    if (rc != 0) fail_errno(dir + ": fsync");
}

std::vector<char> read_file(const std::string& path) {
    std::vector<char> data;
    const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) {
        if (errno == ENOENT) return data;
        fail_errno(path + ": open");
    }
    struct stat st {};
    if (::fstat(fd, &st) != 0) {
        ::close(fd);
        fail_errno(path + ": stat");
    }
    data.resize(static_cast<std::size_t>(st.st_size));
    std::size_t got = 0;
    while (got < data.size()) {
        const ssize_t r = ::read(fd, data.data() + got, data.size() - got);
        if (r < 0 && errno == EINTR) continue;
        if (r <= 0) {
            ::close(fd);
            fail_errno(path + ": read");
        }
        got += static_cast<std::size_t>(r);
    }
    ::close(fd);
    return data;
}

template <typename T>
T get(const char* p) {
    T v;
    std::memcpy(&v, p, sizeof v);
    return v;
}

}  // namespace

std::unique_ptr<DurableIndex> DurableIndex::open(const std::string& dir, const DurableOptions& options) {
    if (options.dim == 0 || options.capacity == 0) throw std::invalid_argument("DurableIndex needs dim and capacity");
    std::filesystem::create_directories(dir);
    std::unique_ptr<DurableIndex> d(new DurableIndex());
    d->dir_ = dir;
    d->options_ = options;
    const std::string snap = dir + "/snapshot.vdx", log = dir + "/wal.log";

    if (std::filesystem::exists(snap)) {
        d->index_ = HnswIndex::load(snap, options.capacity, &d->recovery_.snapshot_seq);
        if (d->index_->dim() != options.dim || d->index_->metric() != options.metric)
            throw std::runtime_error(snap + ": dimension or metric differs from the options");
        d->recovery_.had_snapshot = true;
        d->seq_ = d->recovery_.snapshot_seq;
    } else {
        d->index_ = std::make_unique<HnswIndex>(options.dim, options.metric, options.capacity, options.params);
    }

    // Replay the log up to the first record that is incomplete or fails its checksum.
    const std::vector<char> data = read_file(log);
    const std::size_t add_body = kBodyHead + options.dim * sizeof(float);
    std::size_t pos = 0;
    while (data.size() - pos >= kFrame) {
        const auto body_bytes = get<std::uint32_t>(data.data() + pos);
        const auto crc = get<std::uint32_t>(data.data() + pos + 4);
        if ((body_bytes != add_body && body_bytes != kBodyHead) || data.size() - pos - kFrame < body_bytes) break;
        const char* body = data.data() + pos + kFrame;
        if (crc32c(0, body, body_bytes) != crc) break;
        const auto seq = get<std::uint64_t>(body);
        const auto type = static_cast<std::uint8_t>(body[8]);
        const auto id = get<std::uint32_t>(body + 12);
        if ((type == kAdd) != (body_bytes == add_body) || (type != kAdd && type != kRemove)) break;
        if (seq <= d->recovery_.snapshot_seq) {
            ++d->recovery_.skipped;
        } else {
            if (seq != d->seq_ + 1) {
                throw std::runtime_error(log + ": sequence gap (" + std::to_string(d->seq_) + " then " +
                                         std::to_string(seq) + ")");
            }
            if (type == kAdd) {
                // Inserts are single-threaded here, as they were when logged, so ids come out the same.
                const std::uint32_t got = d->index_->add(reinterpret_cast<const float*>(body + kBodyHead));
                if (got != id) throw std::runtime_error(log + ": replayed insert got id " + std::to_string(got) +
                                                        ", log says " + std::to_string(id));
            } else {
                d->index_->mark_deleted(id);
            }
            d->seq_ = seq;
            ++d->recovery_.replayed;
        }
        pos += kFrame + body_bytes;
    }
    d->recovery_.torn_tail_bytes = data.size() - pos;

    d->log_fd_ = ::open(log.c_str(), O_WRONLY | O_CREAT | O_CLOEXEC, 0644);
    if (d->log_fd_ < 0) fail_errno(log + ": open");
    if (d->recovery_.torn_tail_bytes > 0) {
        // Cut the torn tail before appending, or the next record would sit behind garbage and never
        // be replayed.
        if (::ftruncate(d->log_fd_, static_cast<off_t>(pos)) != 0 || ::fsync(d->log_fd_) != 0) fail_errno(log);
    }
    if (::lseek(d->log_fd_, static_cast<off_t>(pos), SEEK_SET) < 0) fail_errno(log + ": seek");
    d->log_bytes_ = pos;
    fsync_dir(dir);  // the log file's directory entry, if it was just created
    return d;
}

DurableIndex::~DurableIndex() {
    if (log_fd_ >= 0) ::close(log_fd_);
}

void DurableIndex::append(std::uint8_t type, std::uint32_t id, const float* vec) {
    const std::size_t body_bytes = kBodyHead + (type == kAdd ? options_.dim * sizeof(float) : 0);
    buf_.assign(kFrame + body_bytes, 0);
    char* body = buf_.data() + kFrame;
    const std::uint64_t seq = seq_ + 1;
    std::memcpy(body, &seq, 8);
    body[8] = static_cast<char>(type);
    std::memcpy(body + 12, &id, 4);
    if (type == kAdd) std::memcpy(body + kBodyHead, vec, options_.dim * sizeof(float));
    const auto len = static_cast<std::uint32_t>(body_bytes);
    const std::uint32_t crc = crc32c(0, body, body_bytes);
    std::memcpy(buf_.data(), &len, 4);
    std::memcpy(buf_.data() + 4, &crc, 4);
    try {
        write_all(log_fd_, buf_.data(), buf_.size(), dir_ + "/wal.log");
        if (options_.sync_every_write && ::fdatasync(log_fd_) != 0) fail_errno(dir_ + "/wal.log: fdatasync");
    } catch (...) {
        // Drop whatever part of the record reached the file (e.g. the disk filled up), so the next
        // record does not land behind a torn one. Best effort: recovery would cut it anyway.
        if (::ftruncate(log_fd_, static_cast<off_t>(log_bytes_)) == 0) ::lseek(log_fd_, static_cast<off_t>(log_bytes_), SEEK_SET);
        throw;
    }
    log_bytes_ += buf_.size();
    seq_ = seq;
}

std::uint32_t DurableIndex::add(const float* vec) {
    std::lock_guard<std::mutex> guard(write_mutex_);
    const std::size_t id = index_->size();
    if (id >= options_.capacity) throw std::length_error("DurableIndex is full");
    append(kAdd, static_cast<std::uint32_t>(id), vec);
    const std::uint32_t got = index_->add(vec);
    if (got != id) throw std::logic_error("DurableIndex: id mismatch (index modified outside DurableIndex?)");
    return got;
}

bool DurableIndex::remove(std::uint32_t id) {
    std::lock_guard<std::mutex> guard(write_mutex_);
    if (id >= index_->size()) throw std::out_of_range("remove(): no node " + std::to_string(id));
    if (index_->is_deleted(id)) return false;
    append(kRemove, id, nullptr);
    return index_->mark_deleted(id);
}

void DurableIndex::sync() {
    std::lock_guard<std::mutex> guard(write_mutex_);
    if (::fdatasync(log_fd_) != 0) fail_errno(dir_ + "/wal.log: fdatasync");
}

void DurableIndex::checkpoint() {
    std::lock_guard<std::mutex> guard(write_mutex_);
    // 1. The snapshot records seq_, the last record it contains (save() is atomic and durable).
    index_->save(dir_ + "/snapshot.vdx", seq_);
    // 2. Only then empty the log. A crash before this point replays the old log over the new
    //    snapshot, skipping every record with seq <= seq_.
    if (::ftruncate(log_fd_, 0) != 0 || ::lseek(log_fd_, 0, SEEK_SET) < 0 || ::fsync(log_fd_) != 0)
        fail_errno(dir_ + "/wal.log: truncate");
    log_bytes_ = 0;
}

}  // namespace vecdex
