// Single-pass causal C++ structural history extractor + 3-level mapping verifier.
// Shared across all 5 seeds per dataset (seed-independent).
// Strict semantics:
//   - Input events streamed in strictly monotonic (t_ns ASC, raw_id ASC) order across chunks.
//   - Trailing equal-t_ns group is buffered across chunk boundaries (never split!).
//   - For each equal-t_ns group: Phase 1 reads all pre-t_ns states (ZERO mutation);
//     Phase 2 detects same-ns multi-writer ambiguity and applies updates deterministically.
//   - Maps every raw event -> agg_row (events_{split}.npz) -> pair_row (window pair index)
//     and verifies count / t_first / t_last with ZERO mismatch per aggregated row!
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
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

    // Current split aggregation mapping & verification buffers
    int64_t split_n_agg = 0;
    std::vector<int32_t> agg_src;
    std::vector<int32_t> agg_dst;
    std::vector<int8_t> agg_rel;
    std::vector<int64_t> agg_tf;
    std::vector<int64_t> agg_tl;
    std::vector<int32_t> agg_cnt;
    std::vector<int32_t> agg_to_pair;

    // Tick -> sorted agg_row indices for O(1) per-tick hash build
    std::unordered_map<int64_t, std::vector<int32_t>> tick_agg_rows;
    int64_t loaded_tick = INT64_MIN;
    std::unordered_map<TripleKey, int32_t, TripleKeyHash> cur_tick_map;

    // Per-agg verification counters
    std::vector<int32_t> ver_cnt;
    std::vector<int64_t> ver_tf;
    std::vector<int64_t> ver_tl;

    // Output mmap pointers for current split
    int64_t out_cap = 0;
    int64_t out_pos = 0;
    int32_t* out_agg_row = nullptr;
    int32_t* out_pair_row = nullptr;
    int64_t* out_t_ns = nullptr;
    int64_t* out_raw_id = nullptr;
    EventHistCompact* out_hist = nullptr;

    // Streaming monotonicity & cross-chunk equal-t_ns buffer
    bool has_prev_ev = false;
    int64_t prev_t = 0;
    int64_t prev_rid = 0;
    int64_t error_code = 0; // 0=ok, 1=non-monotone, 2=agg_not_found, 3=out_overflow
    std::vector<RawEv> pending;

    void ensure_tick_map(int64_t tick) {
        if (tick == loaded_tick) return;
        loaded_tick = tick;
        cur_tick_map.clear();
        auto it = tick_agg_rows.find(tick);
        if (it != tick_agg_rows.end()) {
            cur_tick_map.reserve(it->second.size() * 2 + 16);
            for (int32_t ae : it->second) {
                cur_tick_map[TripleKey{agg_src[ae], agg_dst[ae], agg_rel[ae]}] = ae;
            }
        }
    }

    inline uint64_t sd_key(int32_t s_idx, int32_t dir_id) const {
        return (static_cast<uint64_t>(static_cast<uint32_t>(s_idx)) << 32) |
               static_cast<uint64_t>(static_cast<uint32_t>(dir_id));
    }

    void process_group(const std::vector<RawEv>& grp) {
        if (grp.empty() || error_code != 0) return;
        const int64_t t_ns = grp[0].t_ns;
        const int64_t tick = t_ns / tick_ns;
        ensure_tick_map(tick);

        std::vector<WriteSnap> w_snaps;
        w_snaps.reserve(grp.size());

        // ============================================================
        // PHASE 1: STRICTLY READ-ONLY PRE-t_ns STATE EXTRACTION
        // ============================================================
        for (const RawEv& ev : grp) {
            if (out_pos >= out_cap) {
                error_code = 3;
                return;
            }
            int32_t ae = -1;
            int32_t pr = -1;
            if (split_n_agg > 0) {
                auto it = cur_tick_map.find(TripleKey{ev.src, ev.dst, ev.rel});
                if (it == cur_tick_map.end()) {
                    error_code = 2;
                    return;
                }
                ae = it->second;
                pr = agg_to_pair[ae];
                ver_cnt[ae] += 1;
                if (t_ns < ver_tf[ae]) ver_tf[ae] = t_ns;
                if (t_ns > ver_tl[ae]) ver_tl[ae] = t_ns;
            }

            EventHistCompact h{};
            h.src_subj_last_in_dir = 0;
            h.src_obj_writer_role = -1;
            h.src_obj_writer_in_dir = 0;
            h.dst_subj_last_in_dir = 0;
            h.dst_obj_writer_role = -1;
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

            const int8_t st = node_types[ev.src];
            const int8_t dt = node_types[ev.dst];
            const int32_t sdir = node_dirs[ev.src];
            const int32_t ddir = node_dirs[ev.dst];
            const bool is_in = INFLOW_REL[static_cast<int>(ev.rel)];
            if (ddir > 0) fl |= (1u << 10);
            if (sdir > 0) fl |= (1u << 11);

            // Read src pre-event state (strictly indexed by static node_type[src], independent of rel!)
            const SubjState* ss_src = nullptr;
            const ObjState* os_src = nullptr;
            if (st == 0) {
                int32_t si = node_to_subj[ev.src];
                ss_src = &subjs[si];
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
                int32_t oi = node_to_obj[ev.src];
                os_src = &objs[oi];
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

            // Read dst pre-event state (strictly indexed by static node_type[dst], independent of rel!)
            if (dt == 0) {
                int32_t si = node_to_subj[ev.dst];
                const SubjState& ss_dst = subjs[si];
                h.dst_subj_last_in_dir = ss_dst.last_in_dir;
                h.dst_subj_last_in_rel = ss_dst.last_in_rel;
                h.dst_subj_last_in_ptype = ss_dst.last_in_ptype;
                if (ss_dst.has_last_in) fl |= (1u << 1);
                h.dst_obj_age_log16 = log1p_f16(static_cast<double>(ss_dst.n_in));
                h.dst_obj_consumers = clamp_u16(ss_dst.n_out);
            } else {
                int32_t oi = node_to_obj[ev.dst];
                const ObjState& os_dst = objs[oi];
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

            // Subject -> dst parent_dir stats (computed purely from static (st==0, dt==1, ddir>0), independent of rel!)
            int8_t cur_dir_cls = -1;
            if (st == 0 && dt == 1 && ddir > 0) {
                int32_t si = node_to_subj[ev.src];
                auto it_sd = sd_map.find(sd_key(si, ddir));
                if (it_sd != sd_map.end()) {
                    h.src_to_dst_dir_c = clamp_u16(it_sd->second.written_objs.size());
                    uint8_t rwf = it_sd->second.rw_flags;
                    cur_dir_cls = (rwf & 2u) ? 2 : ((rwf & 1u) ? 1 : 0);
                } else {
                    h.src_to_dst_dir_c = 0;
                    cur_dir_cls = 0;
                }
            }

            // Supervision targets for Heads 2, 3, 4 (never fed as inputs!)
            if (st == 0 && !is_in) {
                fl |= (1u << 8);
                if (ss_src && ss_src->has_last_in) {
                    if (ev.dst == ss_src->last_in_node) {
                        h.y_head2_trans = 0; // same object
                    } else if (ddir > 0 && ddir == ss_src->last_in_dir) {
                        h.y_head2_trans = 1; // same parent dir, different object
                    } else {
                        h.y_head2_trans = 2; // cross dir / cross type
                    }
                }
                if (dt == 1 && ddir > 0) {
                    h.y_head3_dir_class = cur_dir_cls;
                }
                if (dt != 0) {
                    // Snapshot writer's pre-t_ns input & dir class for Phase 2 ObjState update
                    WriteSnap ws{};
                    ws.obj_nid = ev.dst;
                    ws.writer_nid = ev.src;
                    ws.writer_in_dir = ss_src ? ss_src->last_in_dir : 0;
                    ws.writer_in_rel = ss_src ? ss_src->last_in_rel : -1;
                    ws.writer_in_ptype = ss_src ? ss_src->last_in_ptype : -1;
                    ws.write_dir_class = cur_dir_cls;
                    w_snaps.push_back(ws);
                }
            }

            if (st != 0 && dt == 0 && is_in) {
                if (os_src && os_src->has_writer && !os_src->writer_ambig) {
                    fl |= (1u << 9);
                    h.y_head4_consume_rel = ev.rel;
                }
            }

            h.flags = fl;
            if (out_agg_row) out_agg_row[out_pos] = ae;
            if (out_pair_row) out_pair_row[out_pos] = pr;
            if (out_t_ns) out_t_ns[out_pos] = t_ns;
            if (out_raw_id) out_raw_id[out_pos] = ev.raw_id;
            if (out_hist) out_hist[out_pos] = h;
            out_pos += 1;
        }

        // ============================================================
        // PHASE 2: STRICTLY POST-READ STATE UPDATES + SAME-NS AMBIGUITY
        // ============================================================
        // 2a. Detect same-ns multi-writer ambiguity on each written object
        std::unordered_map<int32_t, int32_t> obj_ns_writer;
        if (!w_snaps.empty()) {
            obj_ns_writer.reserve(w_snaps.size() * 2);
            for (const WriteSnap& ws : w_snaps) {
                auto it = obj_ns_writer.find(ws.obj_nid);
                if (it == obj_ns_writer.end()) {
                    obj_ns_writer[ws.obj_nid] = ws.writer_nid;
                } else if (it->second != ws.writer_nid) {
                    it->second = -2; // ambiguous: >= 2 distinct writers at exact same t_ns!
                }
            }
        }

        // 2b. Apply object first_seen + consumer updates
        for (const RawEv& ev : grp) {
            const int8_t st = node_types[ev.src];
            const int8_t dt = node_types[ev.dst];
            const bool is_in = INFLOW_REL[static_cast<int>(ev.rel)];
            if (st != 0) {
                ObjState& os = objs[node_to_obj[ev.src]];
                if (os.first_seen_ts < 0) os.first_seen_ts = t_ns;
                if (dt == 0 && is_in) {
                    os.consumers.insert(ev.dst);
                }
            }
            if (dt != 0) {
                ObjState& os = objs[node_to_obj[ev.dst]];
                if (os.first_seen_ts < 0) os.first_seen_ts = t_ns;
            }
        }

        // 2c. Apply object write updates using pre-t_ns snapshots & same-ns ambiguity map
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

        // 2d. Apply subject state & (subj, dir) updates in deterministic raw_id ASC order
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

} // namespace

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

void she_begin_split(
    void* ptr,
    int64_t n_agg,
    const int32_t* agg_src,
    const int32_t* agg_dst,
    const int8_t* agg_rel,
    const int64_t* agg_tf,
    const int64_t* agg_tl,
    const int32_t* agg_cnt,
    const int32_t* agg_to_pair,
    int64_t out_cap,
    int32_t* out_agg_row,
    int32_t* out_pair_row,
    int64_t* out_t_ns,
    int64_t* out_raw_id,
    void* out_hist
) {
    auto* eng = static_cast<StructHistEngine*>(ptr);
    eng->split_n_agg = n_agg;
    eng->tick_agg_rows.clear();
    eng->cur_tick_map.clear();
    eng->loaded_tick = INT64_MIN;
    eng->pending.clear();
    eng->has_prev_ev = false;
    eng->error_code = 0;

    if (n_agg > 0) {
        eng->agg_src.assign(agg_src, agg_src + n_agg);
        eng->agg_dst.assign(agg_dst, agg_dst + n_agg);
        eng->agg_rel.assign(agg_rel, agg_rel + n_agg);
        eng->agg_tf.assign(agg_tf, agg_tf + n_agg);
        eng->agg_tl.assign(agg_tl, agg_tl + n_agg);
        eng->agg_cnt.assign(agg_cnt, agg_cnt + n_agg);
        eng->agg_to_pair.assign(agg_to_pair, agg_to_pair + n_agg);
        eng->ver_cnt.assign(static_cast<size_t>(n_agg), 0);
        eng->ver_tf.assign(static_cast<size_t>(n_agg), INT64_MAX);
        eng->ver_tl.assign(static_cast<size_t>(n_agg), INT64_MIN);
        for (int64_t i = 0; i < n_agg; ++i) {
            int64_t tk = agg_tf[i] / eng->tick_ns;
            eng->tick_agg_rows[tk].push_back(static_cast<int32_t>(i));
        }
    } else {
        eng->agg_src.clear(); eng->agg_dst.clear(); eng->agg_rel.clear();
        eng->agg_tf.clear(); eng->agg_tl.clear(); eng->agg_cnt.clear(); eng->agg_to_pair.clear();
        eng->ver_cnt.clear(); eng->ver_tf.clear(); eng->ver_tl.clear();
    }

    eng->out_cap = out_cap;
    eng->out_pos = 0;
    eng->out_agg_row = out_agg_row;
    eng->out_pair_row = out_pair_row;
    eng->out_t_ns = out_t_ns;
    eng->out_raw_id = out_raw_id;
    eng->out_hist = static_cast<EventHistCompact*>(out_hist);
}

int64_t she_feed_chunk(
    void* ptr,
    int64_t n,
    const int64_t* t_ns,
    const int64_t* raw_id,
    const int32_t* src,
    const int32_t* dst,
    const int8_t* rel
) {
    auto* eng = static_cast<StructHistEngine*>(ptr);
    if (eng->error_code != 0) return eng->error_code;
    for (int64_t i = 0; i < n; ++i) {
        int64_t tv = t_ns[i];
        int64_t rv = raw_id[i];
        if (eng->has_prev_ev) {
            if (tv < eng->prev_t || (tv == eng->prev_t && rv < eng->prev_rid)) {
                eng->error_code = 1;
                return 1;
            }
        }
        eng->has_prev_ev = true;
        eng->prev_t = tv;
        eng->prev_rid = rv;

        if (!eng->pending.empty() && tv != eng->pending[0].t_ns) {
            eng->process_group(eng->pending);
            eng->pending.clear();
            if (eng->error_code != 0) return eng->error_code;
        }
        eng->pending.push_back(RawEv{tv, rv, src[i], dst[i], rel[i]});
    }
    return eng->error_code;
}

// Flush trailing equal-t_ns group and verify count / t_first / t_last on ALL agg rows!
// Returns: >= 0 = number of mismatched agg rows (must be 0!); < 0 = negative error_code.
int64_t she_end_split(void* ptr, int64_t* out_written_events) {
    auto* eng = static_cast<StructHistEngine*>(ptr);
    if (eng->error_code == 0 && !eng->pending.empty()) {
        eng->process_group(eng->pending);
        eng->pending.clear();
    }
    if (out_written_events) *out_written_events = eng->out_pos;
    if (eng->error_code != 0) return -eng->error_code;

    int64_t mismatches = 0;
    for (int64_t i = 0; i < eng->split_n_agg; ++i) {
        if (eng->ver_cnt[i] != eng->agg_cnt[i] ||
            eng->ver_tf[i] != eng->agg_tf[i] ||
            eng->ver_tl[i] != eng->agg_tl[i]) {
            mismatches += 1;
        }
    }
    // Free per-split mapping tables promptly
    eng->tick_agg_rows.clear();
    eng->cur_tick_map.clear();
    return mismatches;
}

} // extern "C"
