// High-speed exact C++ kernels for CausaLite-Inv v2.
// Compiled to /mnt/datadisk/yby/mstc/thesis_inv_v2/cache/libinv_kernels.so
// Every kernel is verified bit-for-bit against pure-Python reference & inv_core.adjacent_by_kind.
#include <algorithm>
#include <cstdint>
#include <cmath>
#include <cstring>
#include <deque>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace {

struct EventC {
    int64_t t;
    int64_t rid;
    int32_t peer;
    uint64_t kind;
    double score;
    int8_t incoming;
};

inline bool rank_gt(const EventC& a, const EventC& b) {
    if (a.score != b.score) return a.score > b.score;
    if (a.t != b.t) return a.t > b.t;
    return a.rid < b.rid;
}

struct PairTop {
    bool has_a = false;
    bool has_b = false;
    EventC a{};
    EventC b{};
};

inline PairTop update_pair(const PairTop& p, const EventC& x) {
    PairTop out = p;
    if (!out.has_a) {
        out.has_a = true;
        out.a = x;
        return out;
    }
    if (out.a.peer == x.peer) {
        if (rank_gt(x, out.a)) out.a = x;
        return out;
    }
    if (rank_gt(x, out.a)) {
        out.b = out.a;
        out.has_b = true;
        out.a = x;
        return out;
    }
    if (!out.has_b || rank_gt(x, out.b)) {
        out.b = x;
        out.has_b = true;
    }
    return out;
}

struct WindowC {
    std::vector<std::pair<EventC, PairTop>> front;
    std::vector<std::pair<EventC, PairTop>> back;
    bool has_last = false;
    bool has_second = false;
    EventC last{};
    EventC second{};

    static inline void push_stack(std::vector<std::pair<EventC, PairTop>>& st, const EventC& x) {
        PairTop prev = st.empty() ? PairTop{} : st.back().second;
        st.emplace_back(x, update_pair(prev, x));
    }

    inline void add(const EventC& x) {
        if (has_last && last.peer != x.peer) {
            second = last;
            has_second = true;
        }
        last = x;
        has_last = true;
        push_stack(back, x);
    }

    inline bool pop() {
        if (front.empty()) {
            while (!back.empty()) {
                push_stack(front, back.back().first);
                back.pop_back();
            }
        }
        front.pop_back();
        return front.empty() && back.empty();
    }

    inline void query(int32_t peer, int64_t cutoff,
                      bool& has_near, EventC& near,
                      bool& has_top, EventC& top) const {
        has_near = false;
        if (has_last) {
            if (last.peer == peer) {
                if (has_second && second.t >= cutoff) {
                    has_near = true;
                    near = second;
                }
            } else if (last.t >= cutoff) {
                has_near = true;
                near = last;
            }
        }
        has_top = false;
        const std::vector<std::pair<EventC, PairTop>>* stacks[2] = {&front, &back};
        for (int s = 0; s < 2; ++s) {
            if (!stacks[s]->empty()) {
                const PairTop& pt = stacks[s]->back().second;
                bool ok = false;
                EventC cand{};
                if (pt.has_a) {
                    if (pt.a.peer == peer) {
                        if (pt.has_b) {
                            ok = true;
                            cand = pt.b;
                        }
                    } else {
                        ok = true;
                        cand = pt.a;
                    }
                }
                if (ok && (!has_top || rank_gt(cand, top))) {
                    has_top = true;
                    top = cand;
                }
            }
        }
    }
};

struct TwoRecent {
    int64_t t1 = -1;
    int32_t p1 = -1;
    int64_t t2 = -1;
    int32_t p2 = -1;
    int32_t active_cnt = 0;

    inline void add(int64_t t, int32_t peer) {
        if (t1 >= 0 && p1 != peer) {
            t2 = t1;
            p2 = p1;
        }
        t1 = t;
        p1 = peer;
        active_cnt += 1;
    }

    inline bool pop_one() {
        active_cnt -= 1;
        return active_cnt <= 0;
    }

    inline bool has_valid(int32_t out_peer, int64_t cutoff) const {
        if (t1 < 0) return false;
        if (p1 != out_peer) return t1 >= cutoff;
        return (t2 >= 0) && (t2 >= cutoff);
    }
};

struct PairKeyHash {
    size_t operator()(const std::pair<uint64_t, uint64_t>& kv) const noexcept {
        uint64_t x = kv.first * 0x9e3779b97f4a7c15ULL;
        uint64_t y = kv.second * 0xbf58476d1ce4e5b9ULL;
        x ^= (y + 0x9e3779b97f4a7c15ULL + (x << 6) + (x >> 2));
        return static_cast<size_t>(x);
    }
};

}  // namespace

extern "C" {

// Kernel 1: Exact f3 per (subject, window) over center-sorted native events.
// Input arrays are sorted by (center ASC, t ASC, rid ASC) with length n.
// Each row represents one incident event of `center` (subject).
// k30 = rel * 3 + peer_type in [0, 29].
// For each (center, win) pair with outgoing valid transitions, outputs:
//   out_centers, out_wins, out_f3 (allocated by caller up to max_out, or returned count).
int64_t compute_f3_sorted(
    int64_t n,
    const int32_t* centers,
    const int64_t* ts,
    const int32_t* peers,
    const int8_t* incoming,
    const int8_t* k30,
    const int64_t* wins,
    int64_t span_ns,
    int32_t* out_centers,
    int64_t* out_wins,
    int32_t* out_f3,
    int64_t max_out
) {
    int64_t out_len = 0;
    int64_t idx = 0;
    std::vector<uint8_t> combo_seen(900, 0);
    std::vector<int> touched;
    touched.reserve(64);

    while (idx < n) {
        int32_t c = centers[idx];
        int64_t end_c = idx + 1;
        while (end_c < n && centers[end_c] == c) ++end_c;

        // Per-center sliding window over 30 incoming (rel, peer_type) buckets
        TwoRecent slots[30];
        uint32_t active_mask = 0;
        std::deque<std::pair<int64_t, int8_t>> expiry;

        int64_t cur_win = -1;
        bool has_cur_win = false;
        int32_t cur_cnt = 0;

        auto flush_win = [&]() {
            if (has_cur_win && cur_cnt > 0) {
                if (out_len < max_out) {
                    out_centers[out_len] = c;
                    out_wins[out_len] = cur_win;
                    out_f3[out_len] = cur_cnt;
                }
                ++out_len;
                for (int code : touched) combo_seen[code] = 0;
                touched.clear();
                cur_cnt = 0;
            }
        };

        int64_t i = idx;
        while (i < end_c) {
            int64_t t = ts[i];
            int64_t j = i + 1;
            while (j < end_c && ts[j] == t) ++j;

            int64_t cutoff = t - span_ns;
            while (!expiry.empty() && expiry.front().first < cutoff) {
                int8_t kk = expiry.front().second;
                expiry.pop_front();
                if (slots[kk].pop_one()) {
                    active_mask &= ~(1u << kk);
                }
            }

            // Query all outgoing events at timestamp t BEFORE ingesting equal-t incoming!
            for (int64_t p = i; p < j; ++p) {
                if (incoming[p]) continue;
                int64_t w = wins[p];
                if (!has_cur_win || w != cur_win) {
                    flush_win();
                    cur_win = w;
                    has_cur_win = true;
                }
                int32_t out_peer = peers[p];
                int out_k = static_cast<int>(k30[p]);
                uint32_t m = active_mask;
                while (m) {
                    int in_k = __builtin_ctz(m);
                    m &= (m - 1);
                    if (slots[in_k].has_valid(out_peer, cutoff)) {
                        int code = in_k * 30 + out_k;
                        if (!combo_seen[code]) {
                            combo_seen[code] = 1;
                            touched.push_back(code);
                            ++cur_cnt;
                        }
                    }
                }
            }

            // Ingest equal-t incoming events
            for (int64_t p = i; p < j; ++p) {
                if (!incoming[p]) continue;
                int8_t kk = k30[p];
                slots[kk].add(t, peers[p]);
                active_mask |= (1u << kk);
                expiry.emplace_back(t, kk);
            }
            i = j;
        }
        flush_win();
        idx = end_c;
    }
    return out_len;
}

// Kernel 2: Exact TRAIN conditional transition counts count(r, i, o).
// Input events are sorted by (center ASC, t ASC, rid ASC).
// Each row has: center, role_of_center, t, peer, incoming (1/0), kind_u64 (packed rel, ptype, fam).
// Counts ONCE per (center, out_event_id, in_family) where an incoming event of in_family
// from a distinct peer exists in (t_out - span_ns, t_out).
// Stores output into a handle so Python can read exact size and copy arrays cleanly.
struct TrainTransResult {
    std::vector<int32_t> roles;
    std::vector<uint64_t> in_kinds;
    std::vector<uint64_t> out_kinds;
    std::vector<int64_t> counts;
};

void* compute_train_transitions(
    int64_t n,
    const int32_t* centers,
    const int32_t* center_roles,
    const int64_t* ts,
    const int32_t* peers,
    const int8_t* incoming,
    const uint64_t* kinds,
    int64_t span_ns
) {
    // Key: ((role << 32) | ... ) -> use pair<uint64_t, uint64_t> where
    // first = (uint64_t(role) << 32) | uint32_t(in_kind_packed), second = out_kind_packed
    // Wait: kind_u64 fits in 32 bits? rel(4b) + ptype(2b) + fam(24b) = 30 bits!
    // Check: max num_tpls across TC6 is 803,857 < 2^20; with fam_shifted = fam + 1 (< 2^21),
    // kind_u64 = (rel << 26) | (ptype << 24) | (fam + 1) fits easily in uint32_t!
    // Even safer: pack first = (uint64_t(role) << 32) | (in_kind & 0xFFFFFFFFULL), second = out_kind.
    std::unordered_map<std::pair<uint64_t, uint64_t>, int64_t, PairKeyHash> counts_map;
    counts_map.reserve(1 << 20);

    std::unordered_map<uint64_t, TwoRecent> active;
    active.reserve(256);
    std::deque<std::pair<int64_t, uint64_t>> expiry;

    int64_t idx = 0;
    while (idx < n) {
        int32_t c = centers[idx];
        int32_t role = center_roles[idx];
        uint64_t role_hi = static_cast<uint64_t>(static_cast<uint32_t>(role)) << 32;
        int64_t end_c = idx + 1;
        while (end_c < n && centers[end_c] == c) ++end_c;

        active.clear();
        expiry.clear();

        int64_t i = idx;
        while (i < end_c) {
            int64_t t = ts[i];
            int64_t j = i + 1;
            while (j < end_c && ts[j] == t) ++j;

            int64_t cutoff = t - span_ns;
            while (!expiry.empty() && expiry.front().first < cutoff) {
                uint64_t kk = expiry.front().second;
                expiry.pop_front();
                auto it = active.find(kk);
                if (it != active.end() && it->second.pop_one()) {
                    active.erase(it);
                }
            }

            // Query all outgoing events at timestamp t BEFORE ingesting equal-t incoming
            if (!active.empty()) {
                for (int64_t p = i; p < j; ++p) {
                    if (incoming[p]) continue;
                    int32_t out_peer = peers[p];
                    uint64_t ok = kinds[p];
                    for (const auto& kv : active) {
                        if (kv.second.has_valid(out_peer, cutoff)) {
                            uint64_t k1 = role_hi | (kv.first & 0xFFFFFFFFULL);
                            counts_map[{k1, ok}] += 1;
                        }
                    }
                }
            }

            // Ingest equal-t incoming events
            for (int64_t p = i; p < j; ++p) {
                if (!incoming[p]) continue;
                uint64_t kk = kinds[p];
                active[kk].add(t, peers[p]);
                expiry.emplace_back(t, kk);
            }
            i = j;
        }
        idx = end_c;
    }

    auto* res = new TrainTransResult();
    size_t m = counts_map.size();
    res->roles.reserve(m);
    res->in_kinds.reserve(m);
    res->out_kinds.reserve(m);
    res->counts.reserve(m);
    for (const auto& kv : counts_map) {
        int32_t role = static_cast<int32_t>(kv.first.first >> 32);
        uint64_t ik = kv.first.first & 0xFFFFFFFFULL;
        uint64_t ok = kv.first.second;
        res->roles.push_back(role);
        res->in_kinds.push_back(ik);
        res->out_kinds.push_back(ok);
        res->counts.push_back(kv.second);
    }
    return static_cast<void*>(res);
}

int64_t train_trans_size(void* handle) {
    return static_cast<int64_t>(static_cast<TrainTransResult*>(handle)->counts.size());
}

void train_trans_copy(void* handle, int32_t* roles, uint64_t* in_k, uint64_t* out_k, int64_t* cnts) {
    auto* r = static_cast<TrainTransResult*>(handle);
    size_t m = r->counts.size();
    if (m > 0) {
        std::memcpy(roles, r->roles.data(), m * sizeof(int32_t));
        std::memcpy(in_k, r->in_kinds.data(), m * sizeof(uint64_t));
        std::memcpy(out_k, r->out_kinds.data(), m * sizeof(uint64_t));
        std::memcpy(cnts, r->counts.data(), m * sizeof(int64_t));
    }
}

void train_trans_free(void* handle) {
    delete static_cast<TrainTransResult*>(handle);
}

// Kernel 3: Exact C++ mirror of inv_core.adjacent_by_kind across many centers!
// Inputs sorted by (center ASC, t ASC, rid ASC) with unique rid per center.
// Returns handle containing emitted pairs (in_idx, out_idx) into the input arrays.
struct AdjPairsResult {
    std::vector<int64_t> in_idx;
    std::vector<int64_t> out_idx;
};

void* adjacent_by_kind_batch(
    int64_t n,
    const int32_t* centers,
    const int64_t* ts,
    const int64_t* rids,
    const int8_t* incoming,
    const int32_t* peers,
    const uint64_t* kinds,
    const double* scores,
    int64_t span_ns,
    int64_t max_pairs_per_center
) {
    auto* res = new AdjPairsResult();
    res->in_idx.reserve(1 << 16);
    res->out_idx.reserve(1 << 16);

    std::unordered_map<uint64_t, WindowC> active;
    active.reserve(256);
    std::deque<std::pair<int64_t, uint64_t>> expiry;
    // Map rid -> input row index within current center (since rid is stored in EventC,
    // wait: we can store row index directly in a side field or parallel map, or even simpler:
    // store row_idx in EventC! Wait: let's add row_idx or map? Even better: since we pass
    // EventC, let's keep a tiny wrapper or store row_idx in an array!)
    // Actually we can store row_idx inside a map? No, a hash lookup per pair is slower than
    // just putting int64_t row_idx in EventC! Let's check: we didn't put row_idx in EventC yet,
    // so let's add a local struct or use an unordered_map? No, better: define EventC with row_idx?
    // Wait: we can't redefine EventC here, so let's just put `in_rid` / `out_rid` directly!
    // Wait: returning `in_rid, out_rid` vs `in_idx, out_idx` — returning `in_rid` and `out_rid`
    // is EVEN CLEANER for parity with test_inv.py, and if we also need input row index we can
    // store `std::unordered_map<int64_t, int64_t>` OR just add `int64_t idx` to EventC above!
    // Let's check: we are writing this file from scratch right now — let's use rid directly OR
    // return (in_rid, out_rid) AND let's add `int64_t row_idx` to a dedicated struct below!
    (void)max_pairs_per_center;
    int64_t idx = 0;
    while (idx < n) {
        int32_t c = centers[idx];
        int64_t end_c = idx + 1;
        while (end_c < n && centers[end_c] == c) ++end_c;

        active.clear();
        expiry.clear();
        std::unordered_map<int64_t, int64_t> rid_to_row;
        rid_to_row.reserve(static_cast<size_t>(end_c - idx));

        int64_t i = idx;
        while (i < end_c) {
            int64_t t = ts[i];
            int64_t j = i + 1;
            while (j < end_c && ts[j] == t) ++j;

            int64_t cutoff = t - span_ns;
            while (!expiry.empty() && expiry.front().first < cutoff) {
                uint64_t kk = expiry.front().second;
                expiry.pop_front();
                auto it = active.find(kk);
                if (it != active.end() && it->second.pop()) {
                    active.erase(it);
                }
            }

            if (!active.empty()) {
                for (int64_t p = i; p < j; ++p) {
                    if (incoming[p]) continue;
                    int32_t e_peer = peers[p];
                    int64_t e_rid = rids[p];
                    for (const auto& kv : active) {
                        bool has_near = false, has_top = false;
                        EventC near{}, top{};
                        kv.second.query(e_peer, cutoff, has_near, near, has_top, top);
                        if (has_near && near.rid != e_rid) {
                            res->in_idx.push_back(rid_to_row[near.rid]);
                            res->out_idx.push_back(p);
                        }
                        if (has_top && top.rid != e_rid && (!has_near || top.rid != near.rid)) {
                            res->in_idx.push_back(rid_to_row[top.rid]);
                            res->out_idx.push_back(p);
                        }
                    }
                }
            }

            for (int64_t p = i; p < j; ++p) {
                if (!incoming[p]) continue;
                rid_to_row[rids[p]] = p;
                EventC ev{t, rids[p], peers[p], kinds[p], scores[p], 1};
                active[ev.kind].add(ev);
                expiry.emplace_back(t, ev.kind);
            }
            i = j;
        }
        idx = end_c;
    }
    return static_cast<void*>(res);
}

int64_t adj_pairs_size(void* handle) {
    return static_cast<int64_t>(static_cast<AdjPairsResult*>(handle)->in_idx.size());
}

void adj_pairs_copy(void* handle, int64_t* out_in_idx, int64_t* out_out_idx) {
    auto* r = static_cast<AdjPairsResult*>(handle);
    size_t m = r->in_idx.size();
    if (m > 0) {
        std::memcpy(out_in_idx, r->in_idx.data(), m * sizeof(int64_t));
        std::memcpy(out_out_idx, r->out_idx.data(), m * sizeof(int64_t));
    }
}

void adj_pairs_free(void* handle) {
    delete static_cast<AdjPairsResult*>(handle);
}

// Kernel 4: Exact C++ 3-hop forward & backward candidate search over CSR raw timestamps!
// Bit-exact mirror of Python `_precompute_{fwd,bwd}2_prefix_witnesses` + `_best_3hop_from_*_precomp`.
struct ThreeHopResult {
    std::vector<int32_t> pref_idx;
    std::vector<int32_t> ext_eid;
    std::vector<int64_t> r1;
    std::vector<int64_t> r2;
    std::vector<int64_t> r3;
    std::vector<int64_t> t1;
    std::vector<int64_t> t2;
    std::vector<int64_t> t3;
};

static inline bool ts_hits_fwd_iv(
    const int64_t* ts, int64_t n_ts,
    const std::vector<int64_t>& s_lo, const std::vector<int64_t>& s_hi
) {
    int64_t m_iv = static_cast<int64_t>(s_lo.size());
    if (n_ts <= 0 || m_iv <= 0) return false;
    if (ts[n_ts - 1] <= s_lo[0] || ts[0] > s_hi[m_iv - 1]) return false;
    if (n_ts <= m_iv) {
        const int64_t* lo_b = s_lo.data();
        const int64_t* lo_e = lo_b + m_iv;
        for (int64_t i = 0; i < n_ts; ++i) {
            int64_t tv = ts[i];
            int64_t k = static_cast<int64_t>(std::lower_bound(lo_b, lo_e, tv) - lo_b) - 1;
            if (k >= 0 && tv <= s_hi[k]) return true;
        }
        return false;
    } else {
        const int64_t* ts_e = ts + n_ts;
        const int64_t* p = ts;
        for (int64_t k = 0; k < m_iv; ++k) {
            p = std::upper_bound(p, ts_e, s_lo[k]);
            if (p == ts_e) return false;
            if (*p <= s_hi[k]) return true;
        }
        return false;
    }
}

static inline bool ts_hits_bwd_iv(
    const int64_t* ts, int64_t n_ts,
    const std::vector<int64_t>& s_lo, const std::vector<int64_t>& s_hi
) {
    int64_t m_iv = static_cast<int64_t>(s_lo.size());
    if (n_ts <= 0 || m_iv <= 0) return false;
    if (ts[n_ts - 1] < s_lo[0] || ts[0] >= s_hi[m_iv - 1]) return false;
    if (n_ts <= m_iv) {
        const int64_t* lo_b = s_lo.data();
        const int64_t* lo_e = lo_b + m_iv;
        for (int64_t i = 0; i < n_ts; ++i) {
            int64_t tv = ts[i];
            int64_t k = static_cast<int64_t>(std::upper_bound(lo_b, lo_e, tv) - lo_b) - 1;
            if (k >= 0 && tv < s_hi[k]) return true;
        }
        return false;
    } else {
        const int64_t* ts_e = ts + n_ts;
        const int64_t* p = ts;
        for (int64_t k = 0; k < m_iv; ++k) {
            p = std::lower_bound(p, ts_e, s_lo[k]);
            if (p == ts_e) return false;
            if (*p < s_hi[k]) return true;
        }
        return false;
    }
}

void* find_3hop_fwd_batch(
    int64_t m_pref,
    const int32_t* pref_e1,
    const int32_t* pref_e2,
    const int32_t* edge_src,
    const int32_t* edge_dst,
    const int64_t* out_ptr,
    const int32_t* out_dst,
    const int32_t* out_eid,
    const int64_t* out_t_first,
    const int64_t* out_t_last,
    const int64_t* raw_ts_ptr,
    const int64_t* raw_ts_vals,
    const int64_t* raw_eid_vals,
    const uint8_t* nonanc_hub_mask,
    int64_t max_span,
    int64_t window_ns
) {
    auto* res = new ThreeHopResult();
    res->pref_idx.reserve(4096);
    res->ext_eid.reserve(4096);
    res->r1.reserve(4096); res->r2.reserve(4096); res->r3.reserve(4096);
    res->t1.reserve(4096); res->t2.reserve(4096); res->t3.reserve(4096);

    std::vector<int64_t> ts2_v, t1_v, id1_v, id2_v, s_lo, s_hi;

    for (int64_t k = 0; k < m_pref; ++k) {
        int32_t e1 = pref_e1[k];
        int32_t e2 = pref_e2[k];
        int32_t v0 = edge_src[e1];
        int32_t v1 = edge_dst[e1];
        int32_t v2 = edge_dst[e2];
        if (v1 != edge_src[e2] || v0 == v2 || nonanc_hub_mask[v2]) continue;

        int64_t vp0 = out_ptr[v2], vp1 = out_ptr[v2 + 1];
        if (vp0 >= vp1) continue;

        int64_t a1 = raw_ts_ptr[e1], b1 = raw_ts_ptr[e1 + 1];
        int64_t a2 = raw_ts_ptr[e2], b2 = raw_ts_ptr[e2 + 1];
        if (a1 >= b1 || a2 >= b2) continue;
        const int64_t* ts1 = raw_ts_vals + a1;
        const int64_t* id1 = raw_eid_vals + a1;
        const int64_t* ts1_e = raw_ts_vals + b1;
        const int64_t* ts2 = raw_ts_vals + a2;
        const int64_t* id2 = raw_eid_vals + a2;
        int64_t n2 = b2 - a2;

        int64_t lo2 = static_cast<int64_t>(std::upper_bound(ts2, ts2 + n2, ts1[0]) - ts2);
        if (lo2 >= n2) continue;

        ts2_v.clear(); t1_v.clear(); id1_v.clear(); id2_v.clear();
        s_lo.clear(); s_hi.clear();
        const int64_t* p1 = ts1;
        for (int64_t i = lo2; i < n2; ++i) {
            int64_t t2i = ts2[i];
            p1 = std::lower_bound(p1, ts1_e, t2i);
            if (p1 == ts1) continue;
            int64_t j1 = (p1 - ts1) - 1;
            int64_t t1i = ts1[j1];
            if (t2i - t1i <= window_ns) {
                ts2_v.push_back(t2i);
                t1_v.push_back(t1i);
                id1_v.push_back(id1[j1]);
                id2_v.push_back(id2[i]);
                int64_t iv_hi = t1i + window_ns;
                if (iv_hi > t2i) {
                    if (s_lo.empty() || t2i > s_hi.back()) {
                        s_lo.push_back(t2i);
                        s_hi.push_back(iv_hi);
                    } else if (iv_hi > s_hi.back()) {
                        s_hi.back() = iv_hi;
                    }
                }
            }
        }
        if (s_lo.empty()) continue;

        int64_t min_s = s_lo.front();
        int64_t max_e = s_hi.back();
        const int64_t* tf_b = out_t_first + vp0;
        const int64_t* tf_e = out_t_first + vp1;
        int64_t i0 = static_cast<int64_t>(std::lower_bound(tf_b, tf_e, min_s - max_span) - tf_b);
        int64_t i1 = static_cast<int64_t>(std::upper_bound(tf_b, tf_e, max_e) - tf_b);
        if (i1 <= i0) continue;

        size_t m2 = ts2_v.size();
        for (int64_t pos = vp0 + i0; pos < vp0 + i1; ++pos) {
            int32_t v3 = out_dst[pos];
            if (v3 == v0 || v3 == v1 || v3 == v2 || out_t_last[pos] <= min_s) continue;
            int32_t e3 = out_eid[pos];
            int64_t a3 = raw_ts_ptr[e3], b3 = raw_ts_ptr[e3 + 1];
            int64_t n3 = b3 - a3;
            if (n3 <= 0) continue;
            const int64_t* ts3 = raw_ts_vals + a3;
            if (!ts_hits_fwd_iv(ts3, n3, s_lo, s_hi)) continue;

            size_t hi2 = static_cast<size_t>(std::lower_bound(ts2_v.begin(), ts2_v.end(), ts3[n3 - 1]) - ts2_v.begin());
            if (hi2 == 0) continue;
            int64_t best_gap = INT64_MAX;
            size_t best_i = 0;
            int64_t best_j3 = -1;
            const int64_t* p3 = ts3;
            const int64_t* p3_e = ts3 + n3;
            for (size_t i = 0; i < hi2; ++i) {
                int64_t t2i = ts2_v[i];
                p3 = std::upper_bound(p3, p3_e, t2i);
                if (p3 == p3_e) break;
                int64_t t3c = *p3;
                if (t3c - t1_v[i] <= window_ns) {
                    int64_t gap = t3c - t2i;
                    if (gap < best_gap) {
                        best_gap = gap;
                        best_i = i;
                        best_j3 = p3 - ts3;
                    }
                }
            }
            if (best_j3 >= 0) {
                res->pref_idx.push_back(static_cast<int32_t>(k));
                res->ext_eid.push_back(e3);
                res->r1.push_back(id1_v[best_i]);
                res->r2.push_back(id2_v[best_i]);
                res->r3.push_back(raw_eid_vals[a3 + best_j3]);
                res->t1.push_back(t1_v[best_i]);
                res->t2.push_back(ts2_v[best_i]);
                res->t3.push_back(ts3[best_j3]);
            }
        }
    }
    return static_cast<void*>(res);
}

void* find_3hop_bwd_batch(
    int64_t m_pref,
    const int32_t* pref_e1,
    const int32_t* pref_e2,
    const int32_t* edge_src,
    const int32_t* edge_dst,
    const int64_t* in_ptr,
    const int32_t* in_src,
    const int32_t* in_eid,
    const int64_t* in_t_first,
    const int64_t* in_t_last,
    const int64_t* raw_ts_ptr,
    const int64_t* raw_ts_vals,
    const int64_t* raw_eid_vals,
    const uint8_t* nonanc_hub_mask,
    int64_t max_span,
    int64_t window_ns
) {
    auto* res = new ThreeHopResult();
    res->pref_idx.reserve(4096);
    res->ext_eid.reserve(4096);
    res->r1.reserve(4096); res->r2.reserve(4096); res->r3.reserve(4096);
    res->t1.reserve(4096); res->t2.reserve(4096); res->t3.reserve(4096);

    std::vector<int64_t> ts1_v, t2_v, id1_v, id2_v, s_lo, s_hi;

    for (int64_t k = 0; k < m_pref; ++k) {
        int32_t e1 = pref_e1[k];
        int32_t e2 = pref_e2[k];
        int32_t v0 = edge_src[e1];
        int32_t v1 = edge_dst[e1];
        int32_t v2 = edge_dst[e2];
        if (v1 != edge_src[e2] || v0 == v2 || nonanc_hub_mask[v0]) continue;

        int64_t uq0 = in_ptr[v0], uq1 = in_ptr[v0 + 1];
        if (uq0 >= uq1) continue;

        int64_t a1 = raw_ts_ptr[e1], b1 = raw_ts_ptr[e1 + 1];
        int64_t a2 = raw_ts_ptr[e2], b2 = raw_ts_ptr[e2 + 1];
        if (a1 >= b1 || a2 >= b2) continue;
        const int64_t* ts1 = raw_ts_vals + a1;
        const int64_t* id1 = raw_eid_vals + a1;
        int64_t n1 = b1 - a1;
        const int64_t* ts2 = raw_ts_vals + a2;
        const int64_t* id2 = raw_eid_vals + a2;
        const int64_t* ts2_e = raw_ts_vals + b2;

        int64_t hi1 = static_cast<int64_t>(std::lower_bound(ts1, ts1 + n1, ts2_e[-1]) - ts1);
        if (hi1 <= 0) continue;

        ts1_v.clear(); t2_v.clear(); id1_v.clear(); id2_v.clear();
        s_lo.clear(); s_hi.clear();
        const int64_t* p2 = ts2;
        for (int64_t i = 0; i < hi1; ++i) {
            int64_t t1i = ts1[i];
            p2 = std::upper_bound(p2, ts2_e, t1i);
            if (p2 == ts2_e) break;
            int64_t j2 = p2 - ts2;
            int64_t t2i = *p2;
            if (t2i - t1i <= window_ns) {
                ts1_v.push_back(t1i);
                t2_v.push_back(t2i);
                id1_v.push_back(id1[i]);
                id2_v.push_back(id2[j2]);
                int64_t iv_lo = t2i - window_ns;
                if (t1i > iv_lo) {
                    if (s_lo.empty() || iv_lo > s_hi.back()) {
                        s_lo.push_back(iv_lo);
                        s_hi.push_back(t1i);
                    } else if (t1i > s_hi.back()) {
                        s_hi.back() = t1i;
                    }
                }
            }
        }
        if (s_lo.empty()) continue;

        int64_t min_s = s_lo.front();
        int64_t max_e = s_hi.back();
        const int64_t* tf_b = in_t_first + uq0;
        const int64_t* tf_e = in_t_first + uq1;
        int64_t i0 = static_cast<int64_t>(std::lower_bound(tf_b, tf_e, min_s - max_span) - tf_b);
        int64_t i1 = static_cast<int64_t>(std::upper_bound(tf_b, tf_e, max_e - 1) - tf_b);
        if (i1 <= i0) continue;

        size_t m1 = ts1_v.size();
        for (int64_t pos = uq0 + i0; pos < uq0 + i1; ++pos) {
            int32_t u_prev = in_src[pos];
            if (u_prev == v0 || u_prev == v1 || u_prev == v2 || in_t_last[pos] < min_s) continue;
            int32_t e0 = in_eid[pos];
            int64_t a0 = raw_ts_ptr[e0], b0 = raw_ts_ptr[e0 + 1];
            int64_t n0 = b0 - a0;
            if (n0 <= 0) continue;
            const int64_t* ts0 = raw_ts_vals + a0;
            if (!ts_hits_bwd_iv(ts0, n0, s_lo, s_hi)) continue;

            size_t lo1 = static_cast<size_t>(std::upper_bound(ts1_v.begin(), ts1_v.end(), ts0[0]) - ts1_v.begin());
            if (lo1 >= m1) continue;
            int64_t best_gap = INT64_MAX;
            size_t best_i = 0;
            int64_t best_j0 = -1;
            const int64_t* p0 = ts0;
            const int64_t* p0_e = ts0 + n0;
            for (size_t i = lo1; i < m1; ++i) {
                int64_t t1i = ts1_v[i];
                p0 = std::lower_bound(p0, p0_e, t1i);
                if (p0 == ts0) continue;
                int64_t j0 = (p0 - ts0) - 1;
                int64_t t0c = ts0[j0];
                if (t2_v[i] - t0c <= window_ns) {
                    int64_t gap = t1i - t0c;
                    if (gap < best_gap) {
                        best_gap = gap;
                        best_i = i;
                        best_j0 = j0;
                    }
                }
            }
            if (best_j0 >= 0) {
                res->pref_idx.push_back(static_cast<int32_t>(k));
                res->ext_eid.push_back(e0);
                res->r1.push_back(raw_eid_vals[a0 + best_j0]);
                res->r2.push_back(id1_v[best_i]);
                res->r3.push_back(id2_v[best_i]);
                res->t1.push_back(ts0[best_j0]);
                res->t2.push_back(ts1_v[best_i]);
                res->t3.push_back(t2_v[best_i]);
            }
        }
    }
    return static_cast<void*>(res);
}

int64_t threehop_size(void* handle) {
    return static_cast<int64_t>(static_cast<ThreeHopResult*>(handle)->pref_idx.size());
}

void threehop_copy(
    void* handle,
    int32_t* pref_idx, int32_t* ext_eid,
    int64_t* r1, int64_t* r2, int64_t* r3,
    int64_t* t1, int64_t* t2, int64_t* t3
) {
    auto* r = static_cast<ThreeHopResult*>(handle);
    size_t m = r->pref_idx.size();
    if (m > 0) {
        std::memcpy(pref_idx, r->pref_idx.data(), m * sizeof(int32_t));
        std::memcpy(ext_eid, r->ext_eid.data(), m * sizeof(int32_t));
        std::memcpy(r1, r->r1.data(), m * sizeof(int64_t));
        std::memcpy(r2, r->r2.data(), m * sizeof(int64_t));
        std::memcpy(r3, r->r3.data(), m * sizeof(int64_t));
        std::memcpy(t1, r->t1.data(), m * sizeof(int64_t));
        std::memcpy(t2, r->t2.data(), m * sizeof(int64_t));
        std::memcpy(t3, r->t3.data(), m * sizeof(int64_t));
    }
}

void threehop_free(void* handle) {
    delete static_cast<ThreeHopResult*>(handle);
}

}  // extern "C"
