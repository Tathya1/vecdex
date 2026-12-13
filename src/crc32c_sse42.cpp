// Compiled with -msse4.2; only called after a CPUID check.
#include <nmmintrin.h>

#include <cstddef>
#include <cstdint>
#include <cstring>

namespace vecdex::detail {

std::uint32_t crc32c_sse42(std::uint32_t crc, const void* data, std::size_t bytes) noexcept {
    const auto* p = static_cast<const unsigned char*>(data);
    std::uint64_t c = ~crc;
    for (; bytes >= 8; bytes -= 8, p += 8) {
        std::uint64_t w;
        std::memcpy(&w, p, 8);
        c = _mm_crc32_u64(c, w);
    }
    auto c32 = static_cast<std::uint32_t>(c);
    for (; bytes > 0; --bytes, ++p) c32 = _mm_crc32_u8(c32, *p);
    return ~c32;
}

}  // namespace vecdex::detail
