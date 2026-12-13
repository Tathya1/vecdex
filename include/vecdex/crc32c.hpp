// CRC-32C (Castagnoli), the checksum used by snapshots (and by iSCSI, ext4 and RocksDB). The SSE4.2
// crc32 instruction is used when the CPU has it, chosen at run time like the distance kernels.
#pragma once

#include <cstddef>
#include <cstdint>

namespace vecdex {

// Continues a running CRC: crc32c(crc32c(0, a), b) == crc32c(0, a + b).
std::uint32_t crc32c(std::uint32_t crc, const void* data, std::size_t bytes) noexcept;
std::uint32_t crc32c_scalar(std::uint32_t crc, const void* data, std::size_t bytes) noexcept;

}  // namespace vecdex
