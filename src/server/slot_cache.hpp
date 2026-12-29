#pragma once

#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

namespace f8 {

struct SavedSlot {
    std::string path;
    std::vector<uint8_t> mem_blob;
    std::vector<int32_t> tokens;
    uint64_t last_used = 0;
};

// Count chat slots that currently hold a live cached session.
inline size_t count_active_chat_slots(const std::vector<SavedSlot>& slots) {
    size_t n = 0;
    for (const auto& s : slots) {
        if (!s.tokens.empty()) n++;
    }
    return n;
}

// Find a reusable empty slot (excluding protected_idx), or size_t(-1) if none exist.
inline size_t find_empty_chat_slot(const std::vector<SavedSlot>& slots,
                                   size_t protected_idx = size_t(-1)) {
    for (size_t i = 0; i < slots.size(); i++) {
        if (i == protected_idx) continue;
        if (slots[i].tokens.empty() && slots[i].mem_blob.empty()) return i;
    }
    return size_t(-1);
}

// Pick the least-recently-used slot index (excluding protected_idx), or size_t(-1).
inline size_t pick_lru_chat_slot(const std::vector<SavedSlot>& slots,
                                 size_t protected_idx = size_t(-1)) {
    size_t victim = size_t(-1);
    uint64_t oldest = std::numeric_limits<uint64_t>::max();
    for (size_t i = 0; i < slots.size(); i++) {
        if (i == protected_idx) continue;
        if (victim == size_t(-1) || slots[i].last_used < oldest) {
            victim = i;
            oldest = slots[i].last_used;
        }
    }
    return victim;
}

// Pick the least-recently-used RAM-backed chat slot index to evict for RAM budget
// (excluding skip_slot and protected_idx), or size_t(-1) if none can be evicted.
inline size_t pick_lru_ram_victim(const std::vector<SavedSlot>& slots,
                                  const SavedSlot* skip_slot,
                                  size_t protected_idx = size_t(-1)) {
    size_t victim = size_t(-1);
    uint64_t oldest = std::numeric_limits<uint64_t>::max();
    for (size_t i = 0; i < slots.size(); i++) {
        if (i == protected_idx) continue;
        if (&slots[i] == skip_slot) continue;
        if (slots[i].mem_blob.empty()) continue;
        if (victim == size_t(-1) || slots[i].last_used < oldest) {
            victim = i;
            oldest = slots[i].last_used;
        }
    }
    return victim;
}

// Evict LRU RAM-backed chat slots until `need_bytes` fits inside `budget_bytes`
// (or no evictable RAM slots remain). Calls `on_evict(idx, freed_tokens, freed_bytes)`
// before clearing each victim. Returns true if `used_bytes + need_bytes <= budget_bytes`.
template <typename OnEvictFn>
inline bool evict_lru_ram_for_budget(std::vector<SavedSlot>& slots,
                                     size_t& used_bytes,
                                     size_t budget_bytes,
                                     size_t need_bytes,
                                     const SavedSlot* skip_slot,
                                     size_t protected_idx,
                                     OnEvictFn&& on_evict) {
    if (budget_bytes == 0 || need_bytes == 0 || need_bytes > budget_bytes) return false;
    if (used_bytes <= budget_bytes - need_bytes) return true;
    // Verify enough evictable RAM exists before evicting any slot so a failed
    // fit never discards live cached chats unnecessarily.
    size_t evictable = 0;
    for (size_t i = 0; i < slots.size(); i++) {
        if (i == protected_idx || &slots[i] == skip_slot) continue;
        evictable += slots[i].mem_blob.size();
    }
    const size_t floor_used = (used_bytes >= evictable) ? (used_bytes - evictable) : 0u;
    if (floor_used > budget_bytes - need_bytes) return false;

    while (used_bytes > budget_bytes - need_bytes) {
        const size_t vi = pick_lru_ram_victim(slots, skip_slot, protected_idx);
        if (vi == size_t(-1)) return false;
        SavedSlot& victim = slots[vi];
        const size_t freed_bytes = victim.mem_blob.size();
        const size_t freed_tokens = victim.tokens.size();
        on_evict(vi, victim, freed_tokens, freed_bytes);
        used_bytes = (used_bytes >= freed_bytes) ? (used_bytes - freed_bytes) : 0u;
        std::vector<uint8_t>().swap(victim.mem_blob);
        victim.tokens.clear();
        victim.last_used = 0;
    }
    return true;
}

}  // namespace f8
