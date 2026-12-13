#pragma once

#include "core/Types.hpp"

#include <cassert>
#include <cstdlib>
#include <cstring>

#ifdef _WIN32
#include <malloc.h>
#endif

namespace slime {

// Cache-line aligned (64-byte) linear Arena Allocator.
// Zero dynamic heap allocations (new/malloc) inside simulation loops.
class ArenaAllocator {
public:
    static constexpr usize ALIGNMENT = 64;

    ArenaAllocator() = default;
    ~ArenaAllocator() { shutdown(); }

    ArenaAllocator(const ArenaAllocator&)            = delete;
    ArenaAllocator& operator=(const ArenaAllocator&) = delete;

    [[nodiscard]] bool init(usize capacityBytes) {
        shutdown();
        m_capacity = alignUp(capacityBytes, ALIGNMENT);
#ifdef _WIN32
        m_base = static_cast<u8*>(_aligned_malloc(m_capacity, ALIGNMENT));
#else
        m_base = static_cast<u8*>(std::aligned_alloc(ALIGNMENT, m_capacity));
#endif
        if (!m_base) {
            m_capacity = 0;
            return false;
        }
        std::memset(m_base, 0, m_capacity);
        m_offset = 0;
        return true;
    }

    void shutdown() noexcept {
        if (m_base) {
#ifdef _WIN32
            _aligned_free(m_base);
#else
            std::free(m_base);
#endif
            m_base = nullptr;
        }
        m_capacity = 0;
        m_offset   = 0;
    }

    void reset() noexcept { m_offset = 0; }

    template <typename T>
    [[nodiscard]] T* alloc(usize count, bool zeroInit = false) noexcept {
        const usize alignedOff = alignUp(m_offset, ALIGNMENT);
        const usize bytes      = sizeof(T) * count;
        assert(alignedOff + bytes <= m_capacity && "ArenaAllocator capacity exceeded");
        if (alignedOff + bytes > m_capacity) {
            return nullptr;
        }
        T* ptr   = reinterpret_cast<T*>(m_base + alignedOff);
        m_offset = alignedOff + bytes;
        if (zeroInit && bytes > 0) {
            std::memset(ptr, 0, bytes);
        }
        return ptr;
    }

    [[nodiscard]] usize usedBytes() const noexcept { return m_offset; }
    [[nodiscard]] usize capacityBytes() const noexcept { return m_capacity; }

private:
    static constexpr usize alignUp(usize val, usize align) noexcept {
        return (val + (align - 1)) & ~(align - 1);
    }

    u8*   m_base     = nullptr;
    usize m_capacity = 0;
    usize m_offset   = 0;
};

} // namespace slime
