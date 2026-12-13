#include "vecdex/crc32c.hpp"

#include <array>

namespace vecdex {
namespace detail {
std::uint32_t crc32c_sse42(std::uint32_t crc, const void* data, std::size_t bytes) noexcept;
}

namespace {

constexpr std::array<std::uint32_t, 256> make_table() {
    std::array<std::uint32_t, 256> t{};
    for (std::uint32_t i = 0; i < 256; ++i) {
        std::uint32_t c = i;
        for (int k = 0; k < 8; ++k) c = (c >> 1) ^ (0x82F63B78u & (0u - (c & 1u)));  // reflected 0x1EDC6F41
        t[i] = c;
    }
    return t;
}
constexpr auto kTable = make_table();

using Fn = std::uint32_t (*)(std::uint32_t, const void*, std::size_t) noexcept;

Fn pick() noexcept {
#if VECDEX_X86
    __builtin_cpu_init();
    if (__builtin_cpu_supports("sse4.2")) return &detail::crc32c_sse42;
#endif
    return &crc32c_scalar;
}

}  // namespace

std::uint32_t crc32c_scalar(std::uint32_t crc, const void* data, std::size_t bytes) noexcept {
    const auto* p = static_cast<const unsigned char*>(data);
    crc = ~crc;
    for (std::size_t i = 0; i < bytes; ++i) crc = (crc >> 8) ^ kTable[(crc ^ p[i]) & 0xFFu];
    return ~crc;
}

std::uint32_t crc32c(std::uint32_t crc, const void* data, std::size_t bytes) noexcept {
    static const Fn fn = pick();
    return fn(crc, data, bytes);
}

}  // namespace vecdex
