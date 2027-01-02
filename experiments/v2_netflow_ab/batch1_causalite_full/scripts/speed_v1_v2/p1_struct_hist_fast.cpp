// Zero-loss C++17 streaming structural history extractor + Post-VAL binary snapshot
// + fused streaming J_act_k8 (f3 + active_sw) tracker.
//
// Exact bit-for-bit mirror of `struct_hist_kernel.cpp` AND `inv_kernels.cpp::compute_f3_sorted`!
// Additions over original `struct_hist_kernel.cpp`:
//   1. `she_save_state` / `she_load_state`: exact sparse Post-VAL state serialization/deserialization.
//   2. `she_begin_stream` / `she_feed_stream_chunk` / `she_end_stream`: zero-disk-mmap in-RAM chunk output
//      with automatic equal-t_ns sorting by raw_id ASC (safe for PyArrow row-group streaming!).
//   3. `she_enable_f3` / `she_get_f3_size` / `she_copy_f3` / `she_get_active_size` / `she_copy_active`:
//      computes exact per-(subject, win) f3 and active_sw in the SAME single pass over TEST raw events!
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace {

static const bool INFLOW_REL[10] = {
    false, // 0 EVENT_CONNECT
    true,  // 1 EVENT_EXECUTE
    true,  // 2 EVENT_OPEN
    true,  // 3 EVENT_READ
    true,  // 4 EVENT_RECVFROM
    true,  // 5 EVENT_RECVMSG
    false, // 6 EVENT_SENDMSG
    false, // 7 EVENT_SENDTO
    false, // 8 EVENT_WRITE
    false  // 9 EVENT_CLONE (incl. FORK)
};

static inline uint16_t f32_to_f16(float x) {
    uint32_t bits;
    std::memcpy(&bits, &x, sizeof(bits));
    uint32_t sign = (bits >> 16) & 0x8000u;
    int32_t exp = static_cast<int32_t>((bits >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = bits & 0x007FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return static_cast<uint16_t>(sign);
        mant = (mant | 0x00800000u) >> (1 - exp);
        return static_cast<uint16_t>(sign | ((mant + 0x00001000u) >> 13));
    } else if (exp >= 31) {
        return static_cast<uint16_t>(sign | 0x7C00u);
    }
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | ((mant + 0x00001000u) >> 13));
}

static inline uint16_t log1p_f16(double x) {
    if (x <= 0.0) return 0;
    return f32_to_f16(static_cast<float>(std::log1p(x)));
}

static inline uint16_t clamp_u16(uint32_t v) {
    return (v > 65535u) ? static_cast<uint16_t>(65535u) : static_cast<uint16_t>(v);
}

static inline uint8_t log1p_u8_q16(uint32_t v) {
    if (v == 0) return 0;
    double lg = std::log1p(static_cast<double>(v)) * 16.0;
    if (lg >= 255.0) return 255;
    return static_cast<uint8_t>(std::llround(lg));
}

struct SmallIntSet {
    int32_t s[4] = {0, 0, 0, 0};
    uint8_t n = 0;
    std::unordered_set<int32_t>* big = nullptr;

    SmallIntSet() = default;
    ~SmallIntSet() { delete big; }
    SmallIntSet(const SmallIntSet&) = delete;
    SmallIntSet& operator=(const SmallIntSet&) = delete;
    SmallIntSet(SmallIntSet&& o) noexcept : n(o.n), big(o.big) {
        std::memcpy(s, o.s, sizeof(s));
        o.big = nullptr;
        o.n = 0;
    }
    SmallIntSet& operator=(SmallIntSet&& o) noexcept {
        if (this != &o) {
            delete big;
            std::memcpy(s, o.s, sizeof(s));
            n = o.n;
            big = o.big;
            o.big = nullptr;
            o.n = 0;
        }
        return *this;
    }

    inline uint32_t size() const {
        return big ? static_cast<uint32_t>(big->size()) : static_cast<uint32_t>(n);
    }

    inline void insert(int32_t v) {
        if (big) {
            if (big->size() < 65535u) big->insert(v);
            return;
        }
        for (uint8_t i = 0; i < n; ++i) {
            if (s[i] == v) return;
        }
        if (n < 4) {
            s[n++] = v;
        } else {
            big = new std::unordered_set<int32_t>();
            big->reserve(16);
            for (uint8_t i = 0; i < 4; ++i) big->insert(s[i]);
            big->insert(v);
        }
    }

    inline void dump(std::vector<int32_t>& out) const {
        out.clear();
        if (big) {
            out.reserve(big->size());
            for (int32_t v : *big) out.push_back(v);
        } else {
            for (uint8_t i = 0; i < n; ++i) out.push_back(s[i]);
        }
    }

    inline void load_from(const int32_t* vals, uint32_t cnt) {
        delete big;
        big = nullptr;
        n = 0;
        if (cnt <= 4) {
            for (uint32_t i = 0; i < cnt; ++i) s[i] = vals[i];
            n = static_cast<uint8_t>(cnt);
        } else {
            big = new std::unordered_set<int32_t>();
            big->reserve(cnt * 2);
            for (uint32_t i = 0; i < cnt; ++i) big->insert(vals[i]);
        }
    }
};

struct SubjDirStat {
    SmallIntSet written_objs;
    uint8_t rw_flags = 0; // bit 0: read, bit 1: written
};

struct SubjState {
    int32_t last_in_node = -1;
    int32_t last_in_dir = 0;
    int64_t last_in_ts = -1;
    uint32_t n_in = 0;
    uint32_t n_out = 0;
    uint32_t n_dirs_written = 0;
    uint32_t n_dirs_read = 0;
    int8_t last_in_rel = -1;
    int8_t last_in_ptype = -1;
    uint8_t has_last_in = 0;
};

struct ObjState {
    int64_t first_seen_ts = -1;
    int64_t last_write_ts = -1;
    int32_t last_writer = -1;
    int32_t last_writer_role = -1;
    int32_t last_writer_in_dir = 0;
    uint32_t write_cnt = 0;
    SmallIntSet consumers;
    int8_t last_writer_in_rel = -1;
    int8_t last_writer_in_ptype = -1;
    int8_t last_write_dir_class = -1;
    uint8_t has_writer = 0;
    uint8_t writer_ambig = 0;
};

struct ObjStatePOD {
    int64_t first_seen_ts;
    int64_t last_write_ts;
    int32_t last_writer;
    int32_t last_writer_role;
    int32_t last_writer_in_dir;
    uint32_t write_cnt;
    int8_t last_writer_in_rel;
    int8_t last_writer_in_ptype;
    int8_t last_write_dir_class;
    uint8_t has_writer;
    uint8_t writer_ambig;
    uint8_t pad[3];
};

struct TripleKey {
    int32_t s;
    int32_t d;
    int8_t r;
    bool operator==(const TripleKey& o) const noexcept {
        return s == o.s && d == o.d && r == o.r;
    }
};

struct TripleKeyHash {
    size_t operator()(const TripleKey& k) const noexcept {
        uint64_t h = (static_cast<uint64_t>(static_cast<uint32_t>(k.s)) * 0x9e3779b97f4a7c15ULL) ^
                     (static_cast<uint64_t>(static_cast<uint32_t>(k.d)) * 0xbf58476d1ce4e5b9ULL) ^
                     (static_cast<uint64_t>(static_cast<uint8_t>(k.r)) * 0x94d049bb133111ebULL);
        h ^= (h >> 30);
        h *= 0xbf58476d1ce4e5b9ULL;
        h ^= (h >> 27);
        return static_cast<size_t>(h);
    }
};

struct RawEv {
    int64_t t_ns;
    int64_t raw_id;
    int32_t src;
    int32_t dst;
    int8_t rel;
};

struct WriteSnap {
    int32_t obj_nid;
    int32_t writer_nid;
    int32_t writer_in_dir;
    int8_t writer_in_rel;
    int8_t writer_in_ptype;
    int8_t write_dir_class;
};

// Fixed 48-byte binary-compatible struct mapped directly as numpy structured dtype!
struct EventHistCompact {
    int32_t src_subj_last_in_dir;     // offset 0
    int32_t src_obj_writer_role;      // offset 4
    int32_t src_obj_writer_in_dir;    // offset 8
    int32_t dst_subj_last_in_dir;     // offset 12
    int32_t dst_obj_writer_role;      // offset 16
    uint16_t src_to_dst_dir_c;        // offset 20
    uint16_t src_dt_in_log16;         // offset 22
    uint16_t src_n_in_log16;          // offset 24
    uint16_t src_n_out_log16;         // offset 26
    uint16_t src_obj_age_log16;       // offset 28
    uint16_t dst_obj_age_log16;       // offset 30
    uint16_t dst_obj_consumers;       // offset 32
    uint16_t flags;                   // offset 34
    int8_t src_subj_last_in_rel;      // offset 36
    int8_t src_subj_last_in_ptype;    // offset 37
    int8_t dst_subj_last_in_rel;      // offset 38
    int8_t dst_subj_last_in_ptype;    // offset 39
    int8_t src_obj_writer_in_rel;     // offset 40
    int8_t src_obj_writer_in_ptype;   // offset 41
    int8_t src_obj_write_dir_class;   // offset 42
    int8_t dst_obj_write_dir_class;   // offset 43
    int8_t y_head2_trans;             // offset 44
    int8_t y_head3_dir_class;         // offset 45
    int8_t y_head4_consume_rel;       // offset 46
    uint8_t src_n_dirs_read_q16;      // offset 47
};
static_assert(sizeof(EventHistCompact) == 48, "EventHistCompact must be exactly 48 bytes");

// ---- Exact Streaming F3 State (mirrors inv_kernels.cpp::TwoRecent) ----
struct TwoRecent {
    int64_t t1 = -1;
    int64_t t2 = -1;
    int32_t p1 = -1;
    int32_t p2 = -1;

    inline void add(int64_t t, int32_t peer) {
        if (t1 >= 0 && p1 != peer) {
            t2 = t1;
            p2 = p1;
        }
        t1 = t;
        p1 = peer;
    }

    inline bool has_valid(int32_t out_peer, int64_t cutoff) const {
        if (t1 < 0) return false;
        if (p1 != out_peer) return t1 >= cutoff;
        return (t2 >= 0) && (t2 >= cutoff);
    }
};

struct F3InSmall {
    uint32_t mask = 0;
    uint8_t n_inline = 0;
    uint8_t k_inline[4] = {0, 0, 0, 0};
    TwoRecent v_inline[4];
    TwoRecent* full30 = nullptr;

    F3InSmall() = default;
    ~F3InSmall() { delete[] full30; }
    F3InSmall(const F3InSmall&) = delete;
    F3InSmall& operator=(const F3InSmall&) = delete;
    F3InSmall(F3InSmall&& o) noexcept
        : mask(o.mask), n_inline(o.n_inline), full30(o.full30) {
        std::memcpy(k_inline, o.k_inline, sizeof(k_inline));
        std::memcpy(v_inline, o.v_inline, sizeof(v_inline));
        o.full30 = nullptr;
        o.mask = 0;
        o.n_inline = 0;
    }
    F3InSmall& operator=(F3InSmall&& o) noexcept {
        if (this != &o) {
            delete[] full30;
            mask = o.mask;
            n_inline = o.n_inline;
            full30 = o.full30;
            std::memcpy(k_inline, o.k_inline, sizeof(k_inline));
            std::memcpy(v_inline, o.v_inline, sizeof(v_inline));
            o.full30 = nullptr;
            o.mask = 0;
            o.n_inline = 0;
        }
        return *this;
    }

    inline void add(int in_k, int64_t t, int32_t peer) {
        mask |= (1u << in_k);
        if (full30) {
            full30[in_k].add(t, peer);
            return;
        }
        for (uint8_t i = 0; i < n_inline; ++i) {
            if (k_inline[i] == static_cast<uint8_t>(in_k)) {
                v_inline[i].add(t, peer);
                return;
            }
        }
        if (n_inline < 4) {
            k_inline[n_inline] = static_cast<uint8_t>(in_k);
            v_inline[n_inline].add(t, peer);
            ++n_inline;
            return;
        }
        full30 = new TwoRecent[30]();
        for (uint8_t i = 0; i < 4; ++i) {
            full30[k_inline[i]] = v_inline[i];
        }
        full30[in_k].add(t, peer);
    }

    inline const TwoRecent& get(int in_k) const {
        if (full30) return full30[in_k];
        for (uint8_t i = 0; i < n_inline; ++i) {
            if (k_inline[i] == static_cast<uint8_t>(in_k)) return v_inline[i];
        }
        return v_inline[0]; // unreachable if bit is set in mask
    }
};

struct F3WinBitset {
    int32_t nid = -1;
    int32_t cnt = 0;
    uint64_t bits[15] = {0};
};

struct StructHistEngine {
    int32_t num_nodes = 0;
    int64_t tick_ns = 900000000000LL;
    std::vector<int8_t> node_types;
    std::vector<int32_t> node_roles;
    std::vector<int32_t> node_dirs;
    std::vector<int32_t> node_to_subj;
    std::vector<int32_t> node_to_obj;

    std::vector<SubjState> subjs;
    std::vector<ObjState> objs;
    std::unordered_map<uint64_t, SubjDirStat> sd_map;

    // Current split aggregation mapping & verification buffers (borrowed non-owning pointers!)
    int64_t split_n_agg = 0;
    const int32_t* p_agg_src = nullptr;
    const int32_t* p_agg_dst = nullptr;
    const int8_t* p_agg_rel = nullptr;
    const int64_t* p_agg_tf = nullptr;
    const int64_t* p_agg_tl = nullptr;
    const int32_t* p_agg_cnt = nullptr;
    const int32_t* p_agg_to_pair = nullptr;

    bool tick_ranges_mono = false;
    std::unordered_map<int64_t, std::pair<int32_t, int32_t>> tick_agg_span;
    std::unordered_map<int64_t, std::vector<int32_t>> tick_agg_rows;
    int64_t loaded_tick = std::numeric_limits<int64_t>::min();
    std::unordered_map<TripleKey, int32_t, TripleKeyHash> cur_tick_map;

    std::vector<int32_t> ver_cnt;
    std::vector<uint8_t> ver_flags; // bit0: saw tf, bit1: saw tl, bit2: out-of-range

    // Stream-mode reusable RAM output buffers (zero disk mmap!)
    bool stream_mode = false;
    bool emit_outputs = true; // false during pure warmup (TRAIN/VAL state-only)!
    int64_t total_written = 0;
    std::vector<int32_t> chunk_agg;
    std::vector<int32_t> chunk_pair;
    std::vector<int64_t> chunk_tns;
    std::vector<EventHistCompact> chunk_hist;

    // Streaming monotonicity & cross-chunk equal-t_ns buffer
    bool has_prev_ev = false;
    int64_t prev_t = 0;
    int64_t error_code = 0; // 0=ok, 1=non-monotone t_ns, 2=agg_not_found
    std::vector<RawEv> pending;

    // ---- Fused Streaming F3 + active_sw Tracker (enabled on TEST!) ----
    bool track_f3 = false;
    int64_t f3_span_ns = 900000000000LL;
    std::vector<int64_t> last_act_win;       // size num_subjs
    std::vector<int32_t> act_nids;
    std::vector<int64_t> act_wins;
    std::vector<int32_t> subj_to_f3_pool;    // size num_subjs, -1 if never had incoming
    std::vector<F3InSmall> f3_in_pool;
    int64_t f3_cur_win = std::numeric_limits<int64_t>::min();
    std::vector<int32_t> subj_to_cur_win_slot; // size num_subjs, -1 if not touched in f3_cur_win
    std::vector<int32_t> cur_win_touched_si;
    std::vector<F3WinBitset> cur_win_bits;
    std::vector<int32_t> f3_out_centers;
    std::vector<int64_t> f3_out_wins;
    std::vector<int32_t> f3_out_vals;

    void reset_f3_state() {
        size_t ns = subjs.size();
        last_act_win.assign(ns, std::numeric_limits<int64_t>::min());
        act_nids.clear();
        act_wins.clear();
        subj_to_f3_pool.assign(ns, -1);
        f3_in_pool.clear();
        f3_cur_win = std::numeric_limits<int64_t>::min();
        subj_to_cur_win_slot.assign(ns, -1);
        cur_win_touched_si.clear();
        cur_win_bits.clear();
        f3_out_centers.clear();
        f3_out_wins.clear();
        f3_out_vals.clear();
    }

    void flush_f3_cur_win() {
        for (size_t idx = 0; idx < cur_win_touched_si.size(); ++idx) {
            int32_t si = cur_win_touched_si[idx];
            const F3WinBitset& wb = cur_win_bits[idx];
            if (wb.cnt > 0) {
                f3_out_centers.push_back(wb.nid);
                f3_out_wins.push_back(f3_cur_win);
                f3_out_vals.push_back(wb.cnt);
            }
            subj_to_cur_win_slot[si] = -1;
        }
        cur_win_touched_si.clear();
        cur_win_bits.clear();
    }

    void ensure_tick_map(int64_t tick) {
        if (tick == loaded_tick) return;
        loaded_tick = tick;
        cur_tick_map.clear();
        if (tick_ranges_mono) {
            auto it = tick_agg_span.find(tick);
            if (it != tick_agg_span.end()) {
                int32_t a = it->second.first;
                int32_t b = it->second.second;
                cur_tick_map.reserve(static_cast<size_t>(b - a) * 2 + 16);
                for (int32_t ae = a; ae < b; ++ae) {
                    cur_tick_map[TripleKey{p_agg_src[ae], p_agg_dst[ae], p_agg_rel[ae]}] = ae;
                }
            }
        } else {
            auto it = tick_agg_rows.find(tick);
            if (it != tick_agg_rows.end()) {
                cur_tick_map.reserve(it->second.size() * 2 + 16);
                for (int32_t ae : it->second) {
                    cur_tick_map[TripleKey{p_agg_src[ae], p_agg_dst[ae], p_agg_rel[ae]}] = ae;
                }
            }
        }
    }

    inline uint64_t sd_key(int32_t s_idx, int32_t dir_id) const {
        return (static_cast<uint64_t>(static_cast<uint32_t>(s_idx)) << 32) |
               static_cast<uint64_t>(static_cast<uint32_t>(dir_id));
    }

    void process_group(std::vector<RawEv>& grp) {
        if (grp.empty() || error_code != 0) return;
        // Deterministic raw_id ASC order within equal-t_ns group!
        if (grp.size() > 1) {
            std::sort(grp.begin(), grp.end(), [](const RawEv& a, const RawEv& b) {
                return a.raw_id < b.raw_id;
            });
        }

        const int64_t t_ns = grp[0].t_ns;
        const int64_t tick = t_ns / tick_ns;
        if (split_n_agg > 0) {
            ensure_tick_map(tick);
        }

        // ---- Fused F3 + active_sw Phase 1 (active_sw + outgoing queries BEFORE equal-t incoming!) ----
        if (track_f3) {
            if (tick != f3_cur_win) {
                flush_f3_cur_win();
                f3_cur_win = tick;
            }
            const int64_t cutoff = t_ns - f3_span_ns;
            for (const RawEv& ev : grp) {
                const int8_t st = node_types[ev.src];
                const int8_t dt = node_types[ev.dst];
                if (st == 0) {
                    int32_t si = node_to_subj[ev.src];
                    if (last_act_win[si] != tick) {
                        last_act_win[si] = tick;
                        act_nids.push_back(ev.src);
                        act_wins.push_back(tick);
                    }
                    int32_t pidx = subj_to_f3_pool[si];
                    if (pidx >= 0) {
                        const F3InSmall& f3s = f3_in_pool[pidx];
                        uint32_t m = f3s.mask;
                        if (m) {
                            int out_k = static_cast<int>(ev.rel) * 3 + static_cast<int>(dt);
                            int32_t out_peer = ev.dst;
                            int32_t wslot = subj_to_cur_win_slot[si];
                            while (m) {
                                int in_k = __builtin_ctz(m);
                                m &= (m - 1);
                                if (f3s.get(in_k).has_valid(out_peer, cutoff)) {
                                    if (wslot < 0) {
                                        wslot = static_cast<int32_t>(cur_win_bits.size());
                                        subj_to_cur_win_slot[si] = wslot;
                                        cur_win_touched_si.push_back(si);
                                        F3WinBitset wb{};
                                        wb.nid = ev.src;
                                        cur_win_bits.push_back(wb);
                                    }
                                    int code = in_k * 30 + out_k;
                                    uint64_t bit = 1ULL << (code & 63);
                                    uint64_t& word = cur_win_bits[wslot].bits[code >> 6];
                                    if ((word & bit) == 0ULL) {
                                        word |= bit;
                                        cur_win_bits[wslot].cnt += 1;
                                    }
                                }
                            }
                        }
                    }
                }
                if (dt == 0) {
                    int32_t si = node_to_subj[ev.dst];
                    if (last_act_win[si] != tick) {
                        last_act_win[si] = tick;
                        act_nids.push_back(ev.dst);
                        act_wins.push_back(tick);
                    }
                }
            }
            // F3 Phase 2: Ingest equal-t incoming events
            for (const RawEv& ev : grp) {
                if (node_types[ev.dst] == 0) {
                    int32_t si = node_to_subj[ev.dst];
                    int32_t pidx = subj_to_f3_pool[si];
                    if (pidx < 0) {
                        pidx = static_cast<int32_t>(f3_in_pool.size());
                        subj_to_f3_pool[si] = pidx;
                        f3_in_pool.emplace_back();
                    }
                    int in_k = static_cast<int>(ev.rel) * 3 + static_cast<int>(node_types[ev.src]);
                    f3_in_pool[pidx].add(in_k, t_ns, ev.src);
                }
            }
        }

        std::vector<WriteSnap> w_snaps;
        w_snaps.reserve(grp.size());

        // ============================================================
        // PHASE 1: STRICTLY READ-ONLY PRE-t_ns STATE EXTRACTION
        // ============================================================
        for (const RawEv& ev : grp) {
            int32_t ae = -1;
            int32_t pr = -1;
            if (split_n_agg > 0) {
                auto it = cur_tick_map.find(TripleKey{ev.src, ev.dst, ev.rel});
                if (it == cur_tick_map.end()) {
                    error_code = 2;
                    return;
                }
                ae = it->second;
                pr = p_agg_to_pair[ae];
                ver_cnt[ae] += 1;
                int64_t exp_tf = p_agg_tf[ae];
                int64_t exp_tl = p_agg_tl[ae];
                uint8_t vf = ver_flags[ae];
                if (t_ns == exp_tf) vf |= 1u;
                if (t_ns == exp_tl) vf |= 2u;
                if (t_ns < exp_tf || t_ns > exp_tl) vf |= 4u;
                ver_flags[ae] = vf;
            }

            const int8_t st = node_types[ev.src];
            const int8_t dt = node_types[ev.dst];
            const int32_t sdir = node_dirs[ev.src];
            const int32_t ddir = node_dirs[ev.dst];
            const bool is_in = INFLOW_REL[static_cast<int>(ev.rel)];

            const SubjState* ss_src = (st == 0) ? &subjs[node_to_subj[ev.src]] : nullptr;
            const ObjState* os_src = (st != 0) ? &objs[node_to_obj[ev.src]] : nullptr;

            // Compute cur_dir_cls needed for both EventHistCompact and WriteSnap!
            uint16_t src_to_dst_dir_c = 0;
            int8_t cur_dir_cls = -1;
            if (st == 0 && dt == 1 && ddir > 0) {
                int32_t si = node_to_subj[ev.src];
                auto it_sd = sd_map.find(sd_key(si, ddir));
                if (it_sd != sd_map.end()) {
                    src_to_dst_dir_c = clamp_u16(it_sd->second.written_objs.size());
                    uint8_t rwf = it_sd->second.rw_flags;
                    cur_dir_cls = (rwf & 2u) ? 2 : ((rwf & 1u) ? 1 : 0);
                } else {
                    src_to_dst_dir_c = 0;
                    cur_dir_cls = 0;
                }
            }

            if (st == 0 && !is_in && dt != 0) {
                WriteSnap ws{};
                ws.obj_nid = ev.dst;
                ws.writer_nid = ev.src;
                ws.writer_in_dir = ss_src ? ss_src->last_in_dir : 0;
                ws.writer_in_rel = ss_src ? ss_src->last_in_rel : -1;
                ws.writer_in_ptype = ss_src ? ss_src->last_in_ptype : -1;
                ws.write_dir_class = cur_dir_cls;
                w_snaps.push_back(ws);
            }

            if (emit_outputs) {
                EventHistCompact h{};
                h.src_subj_last_in_dir = 0;
                h.src_obj_writer_role = -1;
                h.src_obj_writer_in_dir = 0;
                h.dst_subj_last_in_dir = 0;
                h.dst_obj_writer_role = -1;
                h.src_to_dst_dir_c = src_to_dst_dir_c;
                h.src_subj_last_in_rel = -1;
                h.src_subj_last_in_ptype = -1;
                h.dst_subj_last_in_rel = -1;
                h.dst_subj_last_in_ptype = -1;
                h.src_obj_writer_in_rel = -1;
                h.src_obj_writer_in_ptype = -1;
                h.src_obj_write_dir_class = -1;
                h.dst_obj_write_dir_class = -1;
                h.y_head2_trans = -1;
                h.y_head3_dir_class = -1;
                h.y_head4_consume_rel = -1;
                h.src_n_dirs_read_q16 = 0;
                uint16_t fl = 0;
                if (ddir > 0) fl |= (1u << 10);
                if (sdir > 0) fl |= (1u << 11);

                if (st == 0) {
                    h.src_subj_last_in_dir = ss_src->last_in_dir;
                    h.src_subj_last_in_rel = ss_src->last_in_rel;
                    h.src_subj_last_in_ptype = ss_src->last_in_ptype;
                    if (ss_src->has_last_in) {
                        fl |= (1u << 0);
                        double dt_s = static_cast<double>(t_ns - ss_src->last_in_ts) * 1e-9;
                        h.src_dt_in_log16 = log1p_f16(dt_s);
                    }
                    h.src_n_in_log16 = log1p_f16(static_cast<double>(ss_src->n_in));
                    h.src_n_out_log16 = log1p_f16(static_cast<double>(ss_src->n_out));
                    h.src_obj_age_log16 = log1p_f16(static_cast<double>(ss_src->n_dirs_written));
                    h.src_n_dirs_read_q16 = log1p_u8_q16(ss_src->n_dirs_read);
                } else {
                    if (os_src->first_seen_ts >= 0) {
                        fl |= (1u << 6);
                        h.src_obj_age_log16 = log1p_f16(static_cast<double>(t_ns - os_src->first_seen_ts) * 1e-9);
                    }
                    if (os_src->has_writer) {
                        fl |= (1u << 2);
                        if (os_src->writer_ambig) fl |= (1u << 3);
                        h.src_obj_writer_role = os_src->last_writer_role;
                        h.src_obj_writer_in_dir = os_src->last_writer_in_dir;
                        h.src_obj_writer_in_rel = os_src->last_writer_in_rel;
                        h.src_obj_writer_in_ptype = os_src->last_writer_in_ptype;
                        h.src_obj_write_dir_class = os_src->last_write_dir_class;
                        if (os_src->last_write_ts >= 0) {
                            h.src_dt_in_log16 = log1p_f16(static_cast<double>(t_ns - os_src->last_write_ts) * 1e-9);
                        }
                    }
                    h.src_n_in_log16 = log1p_f16(static_cast<double>(os_src->write_cnt));
                    h.src_n_out_log16 = log1p_f16(static_cast<double>(os_src->consumers.size()));
                }

                if (dt == 0) {
                    const SubjState& ss_dst = subjs[node_to_subj[ev.dst]];
                    h.dst_subj_last_in_dir = ss_dst.last_in_dir;
                    h.dst_subj_last_in_rel = ss_dst.last_in_rel;
                    h.dst_subj_last_in_ptype = ss_dst.last_in_ptype;
                    if (ss_dst.has_last_in) fl |= (1u << 1);
                    h.dst_obj_age_log16 = log1p_f16(static_cast<double>(ss_dst.n_in));
                    h.dst_obj_consumers = clamp_u16(ss_dst.n_out);
                } else {
                    const ObjState& os_dst = objs[node_to_obj[ev.dst]];
                    if (os_dst.first_seen_ts >= 0) {
                        fl |= (1u << 7);
                        h.dst_obj_age_log16 = log1p_f16(static_cast<double>(t_ns - os_dst.first_seen_ts) * 1e-9);
                    }
                    if (os_dst.has_writer) {
                        fl |= (1u << 4);
                        if (os_dst.writer_ambig) fl |= (1u << 5);
                        h.dst_obj_writer_role = os_dst.last_writer_role;
                        h.dst_obj_write_dir_class = os_dst.last_write_dir_class;
                    }
                    h.dst_obj_consumers = clamp_u16(os_dst.consumers.size());
                }

                if (st == 0 && !is_in) {
                    fl |= (1u << 8);
                    if (ss_src && ss_src->has_last_in) {
                        if (ev.dst == ss_src->last_in_node) h.y_head2_trans = 0;
                        else if (ddir > 0 && ddir == ss_src->last_in_dir) h.y_head2_trans = 1;
                        else h.y_head2_trans = 2;
                    }
                    if (dt == 1 && ddir > 0) h.y_head3_dir_class = cur_dir_cls;
                }
                if (st != 0 && dt == 0 && is_in) {
                    if (os_src && os_src->has_writer && !os_src->writer_ambig) {
                        fl |= (1u << 9);
                        h.y_head4_consume_rel = ev.rel;
                    }
                }
                h.flags = fl;

                chunk_agg.push_back(ae);
                chunk_pair.push_back(pr);
                chunk_tns.push_back(t_ns);
                chunk_hist.push_back(h);
            }
            total_written += 1;
        }

        // ============================================================
        // PHASE 2: STRICTLY POST-READ STATE UPDATES + SAME-NS AMBIGUITY
        // ============================================================
        std::unordered_map<int32_t, int32_t> obj_ns_writer;
        if (!w_snaps.empty()) {
            obj_ns_writer.reserve(w_snaps.size() * 2);
            for (const WriteSnap& ws : w_snaps) {
                auto it = obj_ns_writer.find(ws.obj_nid);
                if (it == obj_ns_writer.end()) obj_ns_writer[ws.obj_nid] = ws.writer_nid;
                else if (it->second != ws.writer_nid) it->second = -2;
            }
        }

        for (const RawEv& ev : grp) {
            const int8_t st = node_types[ev.src];
            const int8_t dt = node_types[ev.dst];
            const bool is_in = INFLOW_REL[static_cast<int>(ev.rel)];
            if (st != 0) {
                ObjState& os = objs[node_to_obj[ev.src]];
                if (os.first_seen_ts < 0) os.first_seen_ts = t_ns;
                if (dt == 0 && is_in) os.consumers.insert(ev.dst);
            }
            if (dt != 0) {
                ObjState& os = objs[node_to_obj[ev.dst]];
                if (os.first_seen_ts < 0) os.first_seen_ts = t_ns;
            }
        }

        for (const WriteSnap& ws : w_snaps) {
            ObjState& os = objs[node_to_obj[ws.obj_nid]];
            os.write_cnt += 1;
            os.last_write_ts = t_ns;
            os.has_writer = 1;
            int32_t wn = obj_ns_writer[ws.obj_nid];
            if (wn == -2) {
                os.writer_ambig = 1;
                os.last_writer = -1;
                os.last_writer_role = -1;
                os.last_writer_in_dir = 0;
                os.last_writer_in_rel = -1;
                os.last_writer_in_ptype = -1;
                os.last_write_dir_class = -1;
            } else {
                os.writer_ambig = 0;
                os.last_writer = ws.writer_nid;
                os.last_writer_role = node_roles[ws.writer_nid];
                os.last_writer_in_dir = ws.writer_in_dir;
                os.last_writer_in_rel = ws.writer_in_rel;
                os.last_writer_in_ptype = ws.writer_in_ptype;
                os.last_write_dir_class = ws.write_dir_class;
            }
        }

        for (const RawEv& ev : grp) {
            const int8_t st = node_types[ev.src];
            const int8_t dt = node_types[ev.dst];
            const bool is_in = INFLOW_REL[static_cast<int>(ev.rel)];
            if (dt == 0 && is_in) {
                int32_t si = node_to_subj[ev.dst];
                SubjState& ss = subjs[si];
                ss.last_in_node = ev.src;
                ss.last_in_rel = ev.rel;
                ss.last_in_ptype = st;
                ss.last_in_dir = node_dirs[ev.src];
                ss.last_in_ts = t_ns;
                ss.n_in += 1;
                ss.has_last_in = 1;
                if (st == 1 && node_dirs[ev.src] > 0) {
                    SubjDirStat& sds = sd_map[sd_key(si, node_dirs[ev.src])];
                    if ((sds.rw_flags & 1u) == 0) {
                        sds.rw_flags |= 1u;
                        ss.n_dirs_read += 1;
                    }
                }
            }
            if (st == 0 && !is_in) {
                int32_t si = node_to_subj[ev.src];
                SubjState& ss = subjs[si];
                ss.n_out += 1;
                if (dt == 1 && node_dirs[ev.dst] > 0) {
                    SubjDirStat& sds = sd_map[sd_key(si, node_dirs[ev.dst])];
                    if ((sds.rw_flags & 2u) == 0) {
                        sds.rw_flags |= 2u;
                        ss.n_dirs_written += 1;
                    }
                    sds.written_objs.insert(ev.dst);
                }
            }
        }
    }
};

static const uint64_t SHE_SNAP_MAGIC = 0x534845534E415031ULL; // "SHESNAP1"

}  // namespace

extern "C" {

void* she_create(
    int32_t num_nodes,
    const int8_t* node_types,
    const int32_t* node_roles,
    const int32_t* node_dirs,
    int64_t tick_ns
) {
    auto* eng = new StructHistEngine();
    eng->num_nodes = num_nodes;
    eng->tick_ns = tick_ns;
    eng->node_types.assign(node_types, node_types + num_nodes);
    eng->node_roles.assign(node_roles, node_roles + num_nodes);
    eng->node_dirs.assign(node_dirs, node_dirs + num_nodes);
    eng->node_to_subj.assign(num_nodes, -1);
    eng->node_to_obj.assign(num_nodes, -1);

    int32_t ns = 0, no = 0;
    for (int32_t i = 0; i < num_nodes; ++i) {
        if (node_types[i] == 0) eng->node_to_subj[i] = ns++;
        else eng->node_to_obj[i] = no++;
    }
    eng->subjs.resize(static_cast<size_t>(ns));
    eng->objs.resize(static_cast<size_t>(no));
    eng->sd_map.reserve(1 << 18);
    return static_cast<void*>(eng);
}

void she_destroy(void* ptr) {
    delete static_cast<StructHistEngine*>(ptr);
}

void she_begin_stream(
    void* ptr,
    int64_t n_agg,
    const int32_t* agg_src,
    const int32_t* agg_dst,
    const int8_t* agg_rel,
    const int64_t* agg_tf,
    const int64_t* agg_tl,
    const int32_t* agg_cnt,
    const int32_t* agg_to_pair,
    int32_t emit_outputs,
    int32_t track_f3,
    int64_t f3_span_ns
) {
    auto* eng = static_cast<StructHistEngine*>(ptr);
    eng->stream_mode = true;
    eng->emit_outputs = (emit_outputs != 0);
    eng->track_f3 = (track_f3 != 0);
    eng->f3_span_ns = f3_span_ns;
    eng->total_written = 0;
    eng->chunk_agg.clear();
    eng->chunk_pair.clear();
    eng->chunk_tns.clear();
    eng->chunk_hist.clear();
    eng->split_n_agg = n_agg;
    eng->tick_ranges_mono = false;
    eng->tick_agg_span.clear();
    eng->tick_agg_rows.clear();
    eng->cur_tick_map.clear();
    eng->loaded_tick = std::numeric_limits<int64_t>::min();
    eng->pending.clear();
    eng->has_prev_ev = false;
    eng->error_code = 0;

    if (eng->track_f3) {
        eng->reset_f3_state();
    }

    if (n_agg > 0) {
        eng->p_agg_src = agg_src;
        eng->p_agg_dst = agg_dst;
        eng->p_agg_rel = agg_rel;
        eng->p_agg_tf = agg_tf;
        eng->p_agg_tl = agg_tl;
        eng->p_agg_cnt = agg_cnt;
        eng->p_agg_to_pair = agg_to_pair;
        eng->ver_cnt.assign(static_cast<size_t>(n_agg), 0);
        eng->ver_flags.assign(static_cast<size_t>(n_agg), 0);
        // Fast check: are ticks non-decreasing? If so, store O(num_ticks) spans (0 extra RAM!).
        bool mono = true;
        int64_t prev_tk = agg_tf[0] / eng->tick_ns;
        for (int64_t i = 1; i < n_agg; ++i) {
            int64_t tk = agg_tf[i] / eng->tick_ns;
            if (tk < prev_tk) { mono = false; break; }
            prev_tk = tk;
        }
        eng->tick_ranges_mono = mono;
        if (mono) {
            int32_t s_i = 0;
            int64_t cur_tk = agg_tf[0] / eng->tick_ns;
            for (int64_t i = 1; i < n_agg; ++i) {
                int64_t tk = agg_tf[i] / eng->tick_ns;
                if (tk != cur_tk) {
                    eng->tick_agg_span[cur_tk] = {s_i, static_cast<int32_t>(i)};
                    s_i = static_cast<int32_t>(i);
                    cur_tk = tk;
                }
            }
            eng->tick_agg_span[cur_tk] = {s_i, static_cast<int32_t>(n_agg)};
        } else {
            for (int64_t i = 0; i < n_agg; ++i) {
                int64_t tk = agg_tf[i] / eng->tick_ns;
                eng->tick_agg_rows[tk].push_back(static_cast<int32_t>(i));
            }
        }
    } else {
        eng->p_agg_src = nullptr; eng->p_agg_dst = nullptr; eng->p_agg_rel = nullptr;
        eng->p_agg_tf = nullptr; eng->p_agg_tl = nullptr; eng->p_agg_cnt = nullptr; eng->p_agg_to_pair = nullptr;
        std::vector<int32_t>().swap(eng->ver_cnt);
        std::vector<uint8_t>().swap(eng->ver_flags);
    }
}

// Feed chunk of events (must be non-decreasing in t_ns; equal-t_ns events are auto-sorted by raw_id ASC).
// Returns: >= 0 = number of completed events in chunk_agg/chunk_pair/chunk_hist (when emit_outputs=1);
//          < 0 = negative error_code.
int64_t she_feed_stream_chunk(
    void* ptr,
    int64_t n,
    const int64_t* t_ns,
    const int64_t* raw_id,
    const int32_t* src,
    const int32_t* dst,
    const int8_t* rel
) {
    auto* eng = static_cast<StructHistEngine*>(ptr);
    if (eng->error_code != 0) return -eng->error_code;
    eng->chunk_agg.clear();
    eng->chunk_pair.clear();
    eng->chunk_tns.clear();
    eng->chunk_hist.clear();
    if (eng->emit_outputs && n > 0) {
        size_t cap = static_cast<size_t>(n) + eng->pending.size() + 64;
        if (eng->chunk_agg.capacity() < cap) {
            eng->chunk_agg.reserve(cap);
            eng->chunk_pair.reserve(cap);
            eng->chunk_tns.reserve(cap);
            eng->chunk_hist.reserve(cap);
        }
    }
    for (int64_t i = 0; i < n; ++i) {
        int64_t tv = t_ns[i];
        int64_t rv = raw_id[i];
        if (eng->has_prev_ev && tv < eng->prev_t) {
            eng->error_code = 1;
            return -1;
        }
        eng->has_prev_ev = true;
        eng->prev_t = tv;

        if (!eng->pending.empty() && tv != eng->pending[0].t_ns) {
            eng->process_group(eng->pending);
            eng->pending.clear();
            if (eng->error_code != 0) return -eng->error_code;
        }
        eng->pending.push_back(RawEv{tv, rv, src[i], dst[i], rel[i]});
    }
    return static_cast<int64_t>(eng->chunk_agg.size());
}

int64_t she_end_stream(void* ptr, int64_t* out_final_chunk_n, int64_t* out_total_written) {
    auto* eng = static_cast<StructHistEngine*>(ptr);
    eng->chunk_agg.clear();
    eng->chunk_pair.clear();
    eng->chunk_tns.clear();
    eng->chunk_hist.clear();
    if (eng->error_code == 0 && !eng->pending.empty()) {
        eng->process_group(eng->pending);
        eng->pending.clear();
    }
    if (eng->track_f3) {
        eng->flush_f3_cur_win();
    }
    if (out_final_chunk_n) *out_final_chunk_n = static_cast<int64_t>(eng->chunk_agg.size());
    if (out_total_written) *out_total_written = eng->total_written;
    if (eng->error_code != 0) return -eng->error_code;

    int64_t mismatches = 0;
    for (int64_t i = 0; i < eng->split_n_agg; ++i) {
        if (eng->ver_cnt[i] != eng->p_agg_cnt[i] ||
            (eng->p_agg_cnt[i] > 0 && eng->ver_flags[i] != 3u)) {
            mismatches += 1;
        }
    }
    eng->tick_agg_span.clear();
    eng->tick_agg_rows.clear();
    eng->cur_tick_map.clear();
    std::vector<int32_t>().swap(eng->ver_cnt);
    std::vector<uint8_t>().swap(eng->ver_flags);
    eng->p_agg_src = nullptr; eng->p_agg_dst = nullptr; eng->p_agg_rel = nullptr;
    eng->p_agg_tf = nullptr; eng->p_agg_tl = nullptr; eng->p_agg_cnt = nullptr; eng->p_agg_to_pair = nullptr;
    return mismatches;
}

void she_copy_stream_chunk(
    void* ptr,
    int32_t* out_agg,
    int32_t* out_pair,
    int64_t* out_tns,
    void* out_hist
) {
    auto* eng = static_cast<StructHistEngine*>(ptr);
    size_t m = eng->chunk_agg.size();
    if (m == 0) return;
    if (out_agg) std::memcpy(out_agg, eng->chunk_agg.data(), m * sizeof(int32_t));
    if (out_pair) std::memcpy(out_pair, eng->chunk_pair.data(), m * sizeof(int32_t));
    if (out_tns) std::memcpy(out_tns, eng->chunk_tns.data(), m * sizeof(int64_t));
    if (out_hist) std::memcpy(out_hist, eng->chunk_hist.data(), m * sizeof(EventHistCompact));
}

int64_t she_get_f3_size(void* ptr) {
    return static_cast<int64_t>(static_cast<StructHistEngine*>(ptr)->f3_out_centers.size());
}
void she_copy_f3(void* ptr, int32_t* centers, int64_t* wins, int32_t* vals) {
    auto* eng = static_cast<StructHistEngine*>(ptr);
    size_t m = eng->f3_out_centers.size();
    if (m > 0) {
        std::memcpy(centers, eng->f3_out_centers.data(), m * sizeof(int32_t));
        std::memcpy(wins, eng->f3_out_wins.data(), m * sizeof(int64_t));
        std::memcpy(vals, eng->f3_out_vals.data(), m * sizeof(int32_t));
    }
}
int64_t she_get_active_size(void* ptr) {
    return static_cast<int64_t>(static_cast<StructHistEngine*>(ptr)->act_nids.size());
}
void she_copy_active(void* ptr, int32_t* nids, int64_t* wins) {
    auto* eng = static_cast<StructHistEngine*>(ptr);
    size_t m = eng->act_nids.size();
    if (m > 0) {
        std::memcpy(nids, eng->act_nids.data(), m * sizeof(int32_t));
        std::memcpy(wins, eng->act_wins.data(), m * sizeof(int64_t));
    }
}

// =============================================================================
// Exact Sparse Binary State Serialization (Post-VAL Snapshot)
// =============================================================================
int64_t she_save_state(void* ptr, const char* path) {
    auto* eng = static_cast<StructHistEngine*>(ptr);
    FILE* fp = std::fopen(path, "wb");
    if (!fp) return -1;
    std::vector<char> iobuf(4 * 1024 * 1024);
    std::setvbuf(fp, iobuf.data(), _IOFBF, iobuf.size());

    // Count non-default subjects and objects
    uint64_t n_subjs_nz = 0;
    for (const SubjState& s : eng->subjs) {
        if (s.has_last_in || s.n_in || s.n_out || s.n_dirs_written || s.n_dirs_read) ++n_subjs_nz;
    }
    uint64_t n_objs_nz = 0;
    for (const ObjState& o : eng->objs) {
        if (o.first_seen_ts >= 0 || o.has_writer || o.write_cnt || o.consumers.size() > 0) ++n_objs_nz;
    }
    uint64_t n_sd = static_cast<uint64_t>(eng->sd_map.size());

    uint64_t hdr[8] = {
        SHE_SNAP_MAGIC,
        static_cast<uint64_t>(eng->num_nodes),
        static_cast<uint64_t>(eng->tick_ns),
        static_cast<uint64_t>(eng->subjs.size()),
        static_cast<uint64_t>(eng->objs.size()),
        n_subjs_nz,
        n_objs_nz,
        n_sd
    };
    if (std::fwrite(hdr, sizeof(uint64_t), 8, fp) != 8) { std::fclose(fp); return -2; }

    // 1. SubjStates
    for (size_t i = 0; i < eng->subjs.size(); ++i) {
        const SubjState& s = eng->subjs[i];
        if (!(s.has_last_in || s.n_in || s.n_out || s.n_dirs_written || s.n_dirs_read)) continue;
        int32_t idx = static_cast<int32_t>(i);
        if (std::fwrite(&idx, sizeof(int32_t), 1, fp) != 1 ||
            std::fwrite(&s, sizeof(SubjState), 1, fp) != 1) { std::fclose(fp); return -3; }
    }

    // 2. ObjStates
    std::vector<int32_t> tmp_set;
    for (size_t i = 0; i < eng->objs.size(); ++i) {
        const ObjState& o = eng->objs[i];
        if (!(o.first_seen_ts >= 0 || o.has_writer || o.write_cnt || o.consumers.size() > 0)) continue;
        int32_t idx = static_cast<int32_t>(i);
        ObjStatePOD pod{};
        pod.first_seen_ts = o.first_seen_ts;
        pod.last_write_ts = o.last_write_ts;
        pod.last_writer = o.last_writer;
        pod.last_writer_role = o.last_writer_role;
        pod.last_writer_in_dir = o.last_writer_in_dir;
        pod.write_cnt = o.write_cnt;
        pod.last_writer_in_rel = o.last_writer_in_rel;
        pod.last_writer_in_ptype = o.last_writer_in_ptype;
        pod.last_write_dir_class = o.last_write_dir_class;
        pod.has_writer = o.has_writer;
        pod.writer_ambig = o.writer_ambig;
        o.consumers.dump(tmp_set);
        uint32_t nc = static_cast<uint32_t>(tmp_set.size());
        if (std::fwrite(&idx, sizeof(int32_t), 1, fp) != 1 ||
            std::fwrite(&pod, sizeof(ObjStatePOD), 1, fp) != 1 ||
            std::fwrite(&nc, sizeof(uint32_t), 1, fp) != 1) { std::fclose(fp); return -4; }
        if (nc > 0 && std::fwrite(tmp_set.data(), sizeof(int32_t), nc, fp) != nc) { std::fclose(fp); return -4; }
    }

    // 3. sd_map
    for (const auto& kv : eng->sd_map) {
        uint64_t k = kv.first;
        uint8_t rwf = kv.second.rw_flags;
        kv.second.written_objs.dump(tmp_set);
        uint32_t nw = static_cast<uint32_t>(tmp_set.size());
        if (std::fwrite(&k, sizeof(uint64_t), 1, fp) != 1 ||
            std::fwrite(&rwf, sizeof(uint8_t), 1, fp) != 1 ||
            std::fwrite(&nw, sizeof(uint32_t), 1, fp) != 1) { std::fclose(fp); return -5; }
        if (nw > 0 && std::fwrite(tmp_set.data(), sizeof(int32_t), nw, fp) != nw) { std::fclose(fp); return -5; }
    }

    int rc = std::fclose(fp);
    return (rc == 0) ? static_cast<int64_t>(n_subjs_nz + n_objs_nz + n_sd) : -6;
}

int64_t she_load_state(void* ptr, const char* path) {
    auto* eng = static_cast<StructHistEngine*>(ptr);
    FILE* fp = std::fopen(path, "rb");
    if (!fp) return -1;
    std::vector<char> iobuf(4 * 1024 * 1024);
    std::setvbuf(fp, iobuf.data(), _IOFBF, iobuf.size());

    uint64_t hdr[8] = {0};
    if (std::fread(hdr, sizeof(uint64_t), 8, fp) != 8) { std::fclose(fp); return -2; }
    if (hdr[0] != SHE_SNAP_MAGIC ||
        static_cast<int32_t>(hdr[1]) != eng->num_nodes ||
        static_cast<int64_t>(hdr[2]) != eng->tick_ns ||
        hdr[3] != static_cast<uint64_t>(eng->subjs.size()) ||
        hdr[4] != static_cast<uint64_t>(eng->objs.size())) {
        std::fclose(fp);
        return -3;
    }
    uint64_t n_subjs_nz = hdr[5];
    uint64_t n_objs_nz = hdr[6];
    uint64_t n_sd = hdr[7];

    // Reset existing states cleanly
    std::fill(eng->subjs.begin(), eng->subjs.end(), SubjState{});
    eng->objs.clear();
    eng->objs.resize(static_cast<size_t>(hdr[4]));
    eng->sd_map.clear();
    eng->sd_map.reserve(static_cast<size_t>(n_sd) * 2 + 16);

    for (uint64_t i = 0; i < n_subjs_nz; ++i) {
        int32_t idx = -1;
        SubjState s{};
        if (std::fread(&idx, sizeof(int32_t), 1, fp) != 1 ||
            std::fread(&s, sizeof(SubjState), 1, fp) != 1) { std::fclose(fp); return -4; }
        if (idx < 0 || static_cast<size_t>(idx) >= eng->subjs.size()) { std::fclose(fp); return -4; }
        eng->subjs[idx] = s;
    }

    std::vector<int32_t> tmp_set;
    for (uint64_t i = 0; i < n_objs_nz; ++i) {
        int32_t idx = -1;
        ObjStatePOD pod{};
        uint32_t nc = 0;
        if (std::fread(&idx, sizeof(int32_t), 1, fp) != 1 ||
            std::fread(&pod, sizeof(ObjStatePOD), 1, fp) != 1 ||
            std::fread(&nc, sizeof(uint32_t), 1, fp) != 1) { std::fclose(fp); return -5; }
        if (idx < 0 || static_cast<size_t>(idx) >= eng->objs.size()) { std::fclose(fp); return -5; }
        ObjState& o = eng->objs[idx];
        o.first_seen_ts = pod.first_seen_ts;
        o.last_write_ts = pod.last_write_ts;
        o.last_writer = pod.last_writer;
        o.last_writer_role = pod.last_writer_role;
        o.last_writer_in_dir = pod.last_writer_in_dir;
        o.write_cnt = pod.write_cnt;
        o.last_writer_in_rel = pod.last_writer_in_rel;
        o.last_writer_in_ptype = pod.last_writer_in_ptype;
        o.last_write_dir_class = pod.last_write_dir_class;
        o.has_writer = pod.has_writer;
        o.writer_ambig = pod.writer_ambig;
        if (nc > 0) {
            tmp_set.resize(nc);
            if (std::fread(tmp_set.data(), sizeof(int32_t), nc, fp) != nc) { std::fclose(fp); return -5; }
            o.consumers.load_from(tmp_set.data(), nc);
        }
    }

    for (uint64_t i = 0; i < n_sd; ++i) {
        uint64_t k = 0;
        uint8_t rwf = 0;
        uint32_t nw = 0;
        if (std::fread(&k, sizeof(uint64_t), 1, fp) != 1 ||
            std::fread(&rwf, sizeof(uint8_t), 1, fp) != 1 ||
            std::fread(&nw, sizeof(uint32_t), 1, fp) != 1) { std::fclose(fp); return -6; }
        SubjDirStat& sds = eng->sd_map[k];
        sds.rw_flags = rwf;
        if (nw > 0) {
            tmp_set.resize(nw);
            if (std::fread(tmp_set.data(), sizeof(int32_t), nw, fp) != nw) { std::fclose(fp); return -6; }
            sds.written_objs.load_from(tmp_set.data(), nw);
        }
    }

    std::fclose(fp);
    return static_cast<int64_t>(n_subjs_nz + n_objs_nz + n_sd);
}

}  // extern "C"
