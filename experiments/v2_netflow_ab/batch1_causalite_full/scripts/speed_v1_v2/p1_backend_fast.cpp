// Bit-exact C++17 backend acceleration for CausaLite P1:
//   1. fast_find_directed_weak_pairs  (exact mirror of paper2.backend.IntervalTemporalGraph.find_directed_weak_pairs)
//   2. fast_trace_local_directed_batch (exact mirror of paper2.backend.IntervalTemporalGraph.trace_local_directed)
//   3. fast_compute_m1b_corroboration (exact mirror of ch3_trans_backend._compute_m1b_corroboration)
//
// Preserves exact float64 arithmetic, int64 timestamps, stable tie-breaking, and UUID byte comparison.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <deque>
#include <limits>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

namespace {

struct PairKeyHash {
    size_t operator()(uint64_t x) const noexcept {
        x ^= x >> 33;
        x *= 0xff51afd7ed558ccdULL;
        x ^= x >> 33;
        x *= 0xc4ceb9fe1a85ec53ULL;
        x ^= x >> 33;
        return static_cast<size_t>(x);
    }
};

struct CoarseKey {
    int32_t ar;
    int32_t pc;
    int8_t rg;
    bool operator==(const CoarseKey& o) const noexcept {
        return ar == o.ar && pc == o.pc && rg == o.rg;
    }
};

struct CoarseKeyHash {
    size_t operator()(const CoarseKey& k) const noexcept {
        uint64_t h = static_cast<uint64_t>(static_cast<uint32_t>(k.ar)) * 0x9e3779b97f4a7c15ULL;
        h ^= static_cast<uint64_t>(static_cast<uint32_t>(k.pc)) * 0xbf58476d1ce4e5b9ULL;
        h ^= static_cast<uint64_t>(static_cast<uint8_t>(k.rg)) * 0x94d049bb133111ebULL;
        h ^= h >> 30;
        h *= 0xbf58476d1ce4e5b9ULL;
        h ^= h >> 27;
        return static_cast<size_t>(h);
    }
};

static inline uint64_t pack_u32_pair(int32_t a, int32_t b) noexcept {
    if (a > b) std::swap(a, b);
    return (static_cast<uint64_t>(static_cast<uint32_t>(a)) << 32) |
           static_cast<uint64_t>(static_cast<uint32_t>(b));
}

struct WeakPairRec {
    int32_t e1;
    int32_t e2;
    int32_t hops;
    double pair_score;
};

struct WeakPairsResult {
    std::vector<int32_t> e1;
    std::vector<int32_t> e2;
    std::vector<int32_t> hops;
    std::vector<double> score;
};

struct TracesResult {
    std::vector<int32_t> ptr;   // length num_seeds + 1
    std::vector<int32_t> eids;
};

struct CorrobResult {
    std::vector<int32_t> nids;
    std::vector<double> corrob;
    std::vector<int8_t> is_terminal;
    std::vector<int32_t> top_eids; // 3 per node, -1 padded
    std::vector<int32_t> n_top;
};

// Exact mirror of Python:
// (int(g.t_first[e]), un[int(g.src[e])], un[int(g.dst[e])], int(g.rel[e]), int(e))
// where un is fixed-width S36 zero-padded ASCII bytes.
static inline bool tie_edge_lt(
    int32_t e1,
    int32_t e2,
    const int64_t* t_first,
    const int32_t* src,
    const int32_t* dst,
    const int8_t* rel,
    const char* un_bytes,
    int32_t un_stride
) noexcept {
    if (t_first[e1] != t_first[e2]) return t_first[e1] < t_first[e2];
    int c1 = std::memcmp(
        un_bytes + static_cast<int64_t>(src[e1]) * un_stride,
        un_bytes + static_cast<int64_t>(src[e2]) * un_stride,
        static_cast<size_t>(un_stride)
    );
    if (c1 != 0) return c1 < 0;
    int c2 = std::memcmp(
        un_bytes + static_cast<int64_t>(dst[e1]) * un_stride,
        un_bytes + static_cast<int64_t>(dst[e2]) * un_stride,
        static_cast<size_t>(un_stride)
    );
    if (c2 != 0) return c2 < 0;
    if (rel[e1] != rel[e2]) return rel[e1] < rel[e2];
    return e1 < e2;
}

}  // namespace

extern "C" {

// =============================================================================
// 1. Exact Weak-Pair Discovery
// =============================================================================
void* fast_find_directed_weak_pairs(
    int32_t num_nodes,
    int32_t num_edges,
    const int32_t* src,
    const int32_t* dst,
    const int64_t* t_first,
    const int64_t* t_last,
    const int32_t* edge_actor,
    const int32_t* edge_peer,
    const int8_t* rel_group,
    const int32_t* node_role_id,
    const int32_t* node_cat_id,
    const int32_t* node_deg_dense,
    const uint8_t* is_hub,
    const uint8_t* is_high_deg_subject,
    const int32_t* out_ptr,
    const int32_t* out_eid,
    const int32_t* out_dst,
    const int64_t* out_t_first,
    const int64_t* out_t_last,
    int32_t n_weak,
    const int32_t* weak_eids,
    const float* q_scores,
    int64_t window_ns,
    int32_t max_hops,
    int32_t max_bfs_edges,
    int64_t interval_max_span_ns,
    int32_t use_interval,
    int32_t top_k_subject_fanout
) {
    auto* res = new WeakPairsResult();
    if (n_weak < 2 || num_nodes <= 0 || num_edges <= 0) {
        return static_cast<void*>(res);
    }

    // 1. Stable sort weak_eids by t_first ASC
    std::vector<int32_t> w_sorted(weak_eids, weak_eids + n_weak);
    std::stable_sort(w_sorted.begin(), w_sorted.end(), [&](int32_t a, int32_t b) {
        return t_first[a] < t_first[b];
    });

    // 2. Build CSR weak_by_src over [0..num_nodes-1] + per-weak-edge pair/coarse keys
    std::vector<int32_t> w_cnt(static_cast<size_t>(num_nodes), 0);
    for (int32_t e : w_sorted) {
        w_cnt[src[e]] += 1;
    }
    std::vector<int32_t> w_ptr(static_cast<size_t>(num_nodes) + 1, 0);
    for (int32_t u = 0; u < num_nodes; ++u) {
        w_ptr[u + 1] = w_ptr[u] + w_cnt[u];
    }
    std::vector<int32_t> w_fill = w_ptr;
    std::vector<int64_t> ws_tf(static_cast<size_t>(n_weak));
    std::vector<int64_t> ws_tl(static_cast<size_t>(n_weak));
    std::vector<int32_t> ws_eid(static_cast<size_t>(n_weak));
    std::vector<uint64_t> ws_pair(static_cast<size_t>(n_weak));
    std::vector<CoarseKey> ws_ckey(static_cast<size_t>(n_weak));
    std::vector<uint64_t> w_ord_pair(static_cast<size_t>(n_weak));
    std::vector<CoarseKey> w_ord_ckey(static_cast<size_t>(n_weak));

    for (int32_t idx = 0; idx < n_weak; ++idx) {
        int32_t e = w_sorted[idx];
        int32_t u = src[e];
        int32_t v = dst[e];
        uint64_t pk = pack_u32_pair(u, v);
        CoarseKey ck{node_role_id[edge_actor[e]], node_cat_id[edge_peer[e]], rel_group[e]};
        w_ord_pair[idx] = pk;
        w_ord_ckey[idx] = ck;
        int32_t pos = w_fill[u]++;
        ws_tf[pos] = t_first[e];
        ws_tl[pos] = t_last[e];
        ws_eid[pos] = e;
        ws_pair[pos] = pk;
        ws_ckey[pos] = ck;
    }

    const int32_t top_k_wp = std::max<int32_t>(16, top_k_subject_fanout / 2);
    std::unordered_map<uint64_t, WeakPairRec, PairKeyHash> best_pair_by_key;
    best_pair_by_key.reserve(static_cast<size_t>(n_weak) * 2);

    // Generation-stamped scratch arrays (zero per-seed allocations!)
    std::vector<uint32_t> reach_gen(static_cast<size_t>(num_nodes), 0);
    std::vector<int64_t> reach_t(static_cast<size_t>(num_nodes), 0);
    uint32_t cur_rgen = 0;

    std::vector<uint32_t> dst_gen(static_cast<size_t>(num_nodes), 0);
    std::vector<int64_t> dst_arr(static_cast<size_t>(num_nodes), 0);
    std::vector<double> dst_maxq(static_cast<size_t>(num_nodes), 0.0);
    uint32_t cur_dgen = 0;

    std::vector<int32_t> touched_dsts;
    touched_dsts.reserve(256);

    struct BfsItem {
        int32_t w;
        int64_t tw;
        int32_t hop;
    };
    std::vector<BfsItem> bfs_q;
    bfs_q.reserve(512);

    for (int32_t wi = 0; wi < n_weak; ++wi) {
        int32_t e1 = w_sorted[wi];
        int32_t v1 = dst[e1];
        if (is_hub[v1]) continue;

        int64_t t1 = t_first[e1];
        int64_t t_hi = t1 + window_ns;
        uint64_t p1_key = w_ord_pair[wi];
        CoarseKey c1_key = w_ord_ckey[wi];
        double q1 = static_cast<double>(q_scores[e1]);

        if (++cur_rgen == 0) {
            std::fill(reach_gen.begin(), reach_gen.end(), 0);
            cur_rgen = 1;
        }
        reach_gen[v1] = cur_rgen;
        reach_t[v1] = t1;
        bfs_q.clear();
        bfs_q.push_back(BfsItem{v1, t1, 0});
        size_t q_head = 0;
        int32_t edges_seen = 0;

        while (q_head < bfs_q.size() && edges_seen < max_bfs_edges) {
            BfsItem cur = bfs_q[q_head++];
            int32_t w = cur.w;
            int64_t tw = cur.tw;
            int32_t hop = cur.hop;
            if (reach_gen[w] == cur_rgen && tw > reach_t[w]) continue;

            // Check weak_by_src[w]
            int32_t wp0 = w_ptr[w];
            int32_t wp1 = w_ptr[w + 1];
            if (wp0 < wp1) {
                int64_t lo_s = use_interval ? (tw - interval_max_span_ns) : tw;
                auto it_lo = std::lower_bound(ws_tf.begin() + wp0, ws_tf.begin() + wp1, lo_s);
                auto it_hi = std::upper_bound(ws_tf.begin() + wp0, ws_tf.begin() + wp1, t_hi);
                int32_t j0 = static_cast<int32_t>(it_lo - ws_tf.begin());
                int32_t j1 = static_cast<int32_t>(it_hi - ws_tf.begin());
                for (int32_t j = j0; j < j1; ++j) {
                    if (ws_tl[j] < tw) continue;
                    int32_t e2 = ws_eid[j];
                    if (e2 == e1) continue;
                    if (ws_pair[j] == p1_key || ws_ckey[j] == c1_key) continue;
                    double q2 = static_cast<double>(q_scores[e2]);
                    double pscore = std::min(q1, q2) + 0.5 * std::max(q1, q2) - 0.15 * static_cast<double>(hop);
                    uint64_t pkey = pack_u32_pair(e1, e2);
                    auto it = best_pair_by_key.find(pkey);
                    if (it == best_pair_by_key.end() || pscore > it->second.pair_score) {
                        best_pair_by_key[pkey] = WeakPairRec{e1, e2, hop, pscore};
                    }
                }
            }

            if (hop >= max_hops) continue;

            int32_t p0 = out_ptr[w];
            int32_t p1 = out_ptr[w + 1];
            if (p0 >= p1) continue;

            int64_t lo_search = use_interval ? (tw - interval_max_span_ns) : tw;
            const int64_t* tf_beg = out_t_first + p0;
            const int64_t* tf_end = out_t_first + p1;
            int32_t lo_e = static_cast<int32_t>(std::lower_bound(tf_beg, tf_end, lo_search) - tf_beg);
            int32_t hi_e = static_cast<int32_t>(std::upper_bound(tf_beg, tf_end, t_hi) - tf_beg);
            if (lo_e >= hi_e) continue;

            if (++cur_dgen == 0) {
                std::fill(dst_gen.begin(), dst_gen.end(), 0);
                cur_dgen = 1;
            }
            touched_dsts.clear();

            for (int32_t p = p0 + lo_e; p < p0 + hi_e; ++p) {
                if (out_t_last[p] < tw) continue;
                int32_t d_np = out_dst[p];
                if (d_np == w || is_hub[d_np]) continue;
                int64_t tf_np = out_t_first[p];
                int64_t arr_t = (use_interval && tf_np < tw) ? tw : tf_np;
                double qv = static_cast<double>(q_scores[out_eid[p]]);
                if (dst_gen[d_np] != cur_dgen) {
                    dst_gen[d_np] = cur_dgen;
                    dst_arr[d_np] = arr_t;
                    dst_maxq[d_np] = qv;
                    touched_dsts.push_back(d_np);
                } else {
                    if (arr_t < dst_arr[d_np]) dst_arr[d_np] = arr_t;
                    if (qv > dst_maxq[d_np]) dst_maxq[d_np] = qv;
                }
            }

            if (touched_dsts.empty()) continue;

            if (is_high_deg_subject[w]) {
                std::stable_sort(touched_dsts.begin(), touched_dsts.end(), [&](int32_t a, int32_t b) {
                    int ia = (w_ptr[a] < w_ptr[a + 1]) ? 0 : 1;
                    int ib = (w_ptr[b] < w_ptr[b + 1]) ? 0 : 1;
                    if (ia != ib) return ia < ib;
                    if (dst_maxq[a] != dst_maxq[b]) return dst_maxq[a] > dst_maxq[b];
                    if (node_deg_dense[a] != node_deg_dense[b]) return node_deg_dense[a] < node_deg_dense[b];
                    return dst_arr[a] < dst_arr[b];
                });
                if (static_cast<int32_t>(touched_dsts.size()) > top_k_wp) {
                    touched_dsts.resize(static_cast<size_t>(top_k_wp));
                }
            } else {
                std::stable_sort(touched_dsts.begin(), touched_dsts.end(), [&](int32_t a, int32_t b) {
                    int ia = (w_ptr[a] < w_ptr[a + 1]) ? 0 : 1;
                    int ib = (w_ptr[b] < w_ptr[b + 1]) ? 0 : 1;
                    if (ia != ib) return ia < ib;
                    if (node_deg_dense[a] != node_deg_dense[b]) return node_deg_dense[a] < node_deg_dense[b];
                    return dst_arr[a] < dst_arr[b];
                });
            }

            for (int32_t d_node : touched_dsts) {
                if (edges_seen >= max_bfs_edges) break;
                ++edges_seen;
                int64_t arr_t = dst_arr[d_node];
                if (reach_gen[d_node] != cur_rgen || arr_t < reach_t[d_node]) {
                    reach_gen[d_node] = cur_rgen;
                    reach_t[d_node] = arr_t;
                    bfs_q.push_back(BfsItem{d_node, arr_t, hop + 1});
                }
            }
        }
    }

    std::vector<WeakPairRec> out_recs;
    out_recs.reserve(best_pair_by_key.size());
    for (const auto& kv : best_pair_by_key) {
        out_recs.push_back(kv.second);
    }
    std::sort(out_recs.begin(), out_recs.end(), [](const WeakPairRec& a, const WeakPairRec& b) {
        if (a.pair_score != b.pair_score) return a.pair_score > b.pair_score;
        if (a.hops != b.hops) return a.hops < b.hops;
        if (a.e1 != b.e1) return a.e1 < b.e1;
        return a.e2 < b.e2;
    });

    size_t m = out_recs.size();
    res->e1.resize(m);
    res->e2.resize(m);
    res->hops.resize(m);
    res->score.resize(m);
    for (size_t i = 0; i < m; ++i) {
        res->e1[i] = out_recs[i].e1;
        res->e2[i] = out_recs[i].e2;
        res->hops[i] = out_recs[i].hops;
        res->score[i] = out_recs[i].pair_score;
    }
    return static_cast<void*>(res);
}

int64_t weak_pairs_size(void* h) {
    return static_cast<int64_t>(static_cast<WeakPairsResult*>(h)->e1.size());
}
void weak_pairs_copy(void* h, int32_t* e1, int32_t* e2, int32_t* hops, double* score) {
    auto* r = static_cast<WeakPairsResult*>(h);
    size_t m = r->e1.size();
    if (m > 0) {
        std::memcpy(e1, r->e1.data(), m * sizeof(int32_t));
        std::memcpy(e2, r->e2.data(), m * sizeof(int32_t));
        std::memcpy(hops, r->hops.data(), m * sizeof(int32_t));
        std::memcpy(score, r->score.data(), m * sizeof(double));
    }
}
void weak_pairs_free(void* h) {
    delete static_cast<WeakPairsResult*>(h);
}

// =============================================================================
// 2. Exact Batch Local Directed Trace
// =============================================================================
void* fast_trace_local_directed_batch(
    int32_t num_nodes,
    int32_t num_edges,
    const int32_t* src,
    const int32_t* dst,
    const int64_t* t_first,
    const int64_t* t_last,
    const int32_t* node_deg_dense,
    const uint8_t* is_hub,
    const uint8_t* is_passive_hub,
    const uint8_t* is_high_deg_subject,
    const int32_t* out_ptr,
    const int32_t* out_eid,
    const int32_t* out_dst,
    const int8_t* out_rel,
    const int64_t* out_t_first,
    const int64_t* out_t_last,
    const int32_t* in_ptr,
    const int32_t* in_eid,
    const int32_t* in_src,
    const int8_t* in_rel,
    const int64_t* in_t_first,
    const int64_t* in_t_last,
    const float* q_scores,
    double tau_weak,
    int64_t window_ns,
    int32_t max_hops,
    int32_t max_edges,
    int64_t interval_max_span_ns,
    int32_t use_interval,
    int32_t is_adaptive_passive,
    int32_t top_k_subject_fanout,
    int32_t n_tasks,
    const int32_t* seed_ptr,
    const int32_t* seed_eids_flat
) {
    auto* res = new TracesResult();
    res->ptr.resize(static_cast<size_t>(n_tasks) + 1, 0);
    if (n_tasks <= 0 || num_nodes <= 0 || num_edges <= 0) {
        return static_cast<void*>(res);
    }

    std::vector<uint32_t> col_gen(static_cast<size_t>(num_edges), 0);
    uint32_t cur_cgen = 0;
    std::vector<int32_t> collected;
    collected.reserve(static_cast<size_t>(max_edges) + 16);

    std::vector<uint32_t> best_gen(static_cast<size_t>(num_nodes), 0);
    std::vector<int64_t> best_t(static_cast<size_t>(num_nodes), 0);
    uint32_t cur_bgen = 0;

    struct QItem {
        int32_t w;
        int64_t tw;
        int32_t hop;
    };
    std::vector<QItem> q_buf;
    q_buf.reserve(512);

    struct NRBest {
        int32_t e_end;   // earliest (fwd) or latest (bwd)
        int32_t e_best;
        int64_t best_tm; // earliest_arr (fwd) or latest_dep (bwd)
    };
    struct CandItem {
        int8_t neg_is_cand;
        double neg_q_best;
        int8_t neg_is_nh;
        int32_t deg;
        int64_t tm_key;  // best_arr (fwd) or -best_dep (bwd)
        int32_t node;
        int32_t e_end;
        int32_t e_best;
        int64_t best_tm;
    };
    std::unordered_map<uint64_t, NRBest, PairKeyHash> best_by_nr;
    best_by_nr.reserve(256);
    std::vector<CandItem> cand_items;
    cand_items.reserve(256);

    for (int32_t ti = 0; ti < n_tasks; ++ti) {
        int32_t s0 = seed_ptr[ti];
        int32_t s1 = seed_ptr[ti + 1];
        if (s0 >= s1) {
            res->ptr[ti + 1] = static_cast<int32_t>(res->eids.size());
            continue;
        }
        int32_t n_seeds = s1 - s0;

        if (++cur_cgen == 0) {
            std::fill(col_gen.begin(), col_gen.end(), 0);
            cur_cgen = 1;
        }
        collected.clear();

        int64_t t_min_seed = std::numeric_limits<int64_t>::max();
        int64_t t_max_seed = std::numeric_limits<int64_t>::min();
        for (int32_t si = s0; si < s1; ++si) {
            int32_t e = seed_eids_flat[si];
            if (t_first[e] < t_min_seed) t_min_seed = t_first[e];
            if (t_last[e] > t_max_seed) t_max_seed = t_last[e];
            if (col_gen[e] != cur_cgen) {
                col_gen[e] = cur_cgen;
                collected.push_back(e);
            }
        }
        int64_t t_lo_global = t_min_seed - window_ns;
        int64_t t_hi_global = t_max_seed + window_ns;

        // --- Forward trace ---
        if (++cur_bgen == 0) {
            std::fill(best_gen.begin(), best_gen.end(), 0);
            cur_bgen = 1;
        }
        q_buf.clear();
        for (int32_t si = s0; si < s1; ++si) {
            int32_t e = seed_eids_flat[si];
            int32_t v = dst[e];
            int64_t tv = t_first[e];
            bool can_exp = is_adaptive_passive ? (!is_passive_hub[v]) : (!is_hub[v]);
            if (can_exp) {
                if (best_gen[v] != cur_bgen || tv < best_t[v]) {
                    best_gen[v] = cur_bgen;
                    best_t[v] = tv;
                    q_buf.push_back(QItem{v, tv, 0});
                }
            }
        }

        int32_t fwd_budget = max_edges / 2 + n_seeds;
        size_t qh = 0;
        while (qh < q_buf.size() && static_cast<int32_t>(collected.size()) < fwd_budget) {
            QItem cur = q_buf[qh++];
            int32_t w = cur.w;
            int64_t tw = cur.tw;
            int32_t hop = cur.hop;
            if (hop >= max_hops || (best_gen[w] == cur_bgen && tw > best_t[w])) continue;

            int32_t p0 = out_ptr[w];
            int32_t p1 = out_ptr[w + 1];
            if (p0 >= p1) continue;
            int64_t lo_s = use_interval ? (tw - interval_max_span_ns) : tw;
            const int64_t* tf_b = out_t_first + p0;
            const int64_t* tf_e = out_t_first + p1;
            int32_t lo = static_cast<int32_t>(std::lower_bound(tf_b, tf_e, lo_s) - tf_b);
            int32_t hi = static_cast<int32_t>(std::upper_bound(tf_b, tf_e, t_hi_global) - tf_b);
            if (lo >= hi) continue;

            best_by_nr.clear();
            for (int32_t p = p0 + lo; p < p0 + hi; ++p) {
                if (out_t_last[p] < tw) continue;
                int32_t d_np = out_dst[p];
                if (d_np == w) continue;
                int64_t tf_np = out_t_first[p];
                int64_t arr_t = (use_interval && tf_np < tw) ? tw : tf_np;
                int32_t eid_np = out_eid[p];
                uint64_t k_nr = (static_cast<uint64_t>(static_cast<uint32_t>(d_np)) << 8) |
                                static_cast<uint64_t>(static_cast<uint8_t>(out_rel[p]));
                auto it = best_by_nr.find(k_nr);
                if (it == best_by_nr.end()) {
                    best_by_nr.emplace(k_nr, NRBest{eid_np, eid_np, arr_t});
                } else {
                    if (arr_t < it->second.best_tm) {
                        it->second.e_end = eid_np;
                        it->second.best_tm = arr_t;
                    }
                    if (static_cast<double>(q_scores[eid_np]) > static_cast<double>(q_scores[it->second.e_best])) {
                        it->second.e_best = eid_np;
                    }
                }
            }

            cand_items.clear();
            for (const auto& kv : best_by_nr) {
                int32_t d_node = static_cast<int32_t>(kv.first >> 8);
                const NRBest& nb = kv.second;
                double qb = static_cast<double>(q_scores[nb.e_best]);
                int8_t neg_cand = (qb >= tau_weak) ? -1 : 0;
                int8_t neg_nh = (!is_hub[d_node]) ? -1 : 0;
                cand_items.push_back(CandItem{
                    neg_cand, -qb, neg_nh, node_deg_dense[d_node],
                    nb.best_tm, d_node, nb.e_end, nb.e_best, nb.best_tm
                });
            }
            std::sort(cand_items.begin(), cand_items.end(), [](const CandItem& a, const CandItem& b) {
                if (a.neg_is_cand != b.neg_is_cand) return a.neg_is_cand < b.neg_is_cand;
                if (a.neg_q_best != b.neg_q_best) return a.neg_q_best < b.neg_q_best;
                if (a.neg_is_nh != b.neg_is_nh) return a.neg_is_nh < b.neg_is_nh;
                if (a.deg != b.deg) return a.deg < b.deg;
                if (a.tm_key != b.tm_key) return a.tm_key < b.tm_key;
                if (a.node != b.node) return a.node < b.node;
                if (a.e_end != b.e_end) return a.e_end < b.e_end;
                return a.e_best < b.e_best;
            });

            size_t lim = cand_items.size();
            if (is_high_deg_subject[w]) {
                size_t kept = 0;
                for (size_t ci = 0; ci < cand_items.size(); ++ci) {
                    if (cand_items[ci].neg_is_cand == -1) {
                        if (kept != ci) cand_items[kept] = cand_items[ci];
                        ++kept;
                        if (static_cast<int32_t>(kept) >= top_k_subject_fanout) break;
                    }
                }
                lim = kept;
            }

            for (size_t ci = 0; ci < lim; ++ci) {
                if (static_cast<int32_t>(collected.size()) >= fwd_budget) break;
                const CandItem& it = cand_items[ci];
                if (col_gen[it.e_end] != cur_cgen) {
                    col_gen[it.e_end] = cur_cgen;
                    collected.push_back(it.e_end);
                }
                if (it.e_best != it.e_end && static_cast<int32_t>(collected.size()) < fwd_budget) {
                    if (col_gen[it.e_best] != cur_cgen) {
                        col_gen[it.e_best] = cur_cgen;
                        collected.push_back(it.e_best);
                    }
                }
                if (!is_hub[it.node]) {
                    if (best_gen[it.node] != cur_bgen || it.best_tm < best_t[it.node]) {
                        best_gen[it.node] = cur_bgen;
                        best_t[it.node] = it.best_tm;
                        if (hop + 1 < max_hops) {
                            q_buf.push_back(QItem{it.node, it.best_tm, hop + 1});
                        }
                    }
                }
            }
        }

        // --- Backward trace ---
        if (++cur_bgen == 0) {
            std::fill(best_gen.begin(), best_gen.end(), 0);
            cur_bgen = 1;
        }
        q_buf.clear();
        for (int32_t si = s0; si < s1; ++si) {
            int32_t e = seed_eids_flat[si];
            int32_t u = src[e];
            int64_t tu = use_interval ? t_last[e] : t_first[e];
            bool can_exp = is_adaptive_passive ? (!is_passive_hub[u]) : (!is_hub[u]);
            if (can_exp) {
                if (best_gen[u] != cur_bgen || tu > best_t[u]) {
                    best_gen[u] = cur_bgen;
                    best_t[u] = tu;
                    q_buf.push_back(QItem{u, tu, 0});
                }
            }
        }

        qh = 0;
        while (qh < q_buf.size() && static_cast<int32_t>(collected.size()) < max_edges) {
            QItem cur = q_buf[qh++];
            int32_t w = cur.w;
            int64_t tw = cur.tw;
            int32_t hop = cur.hop;
            if (hop >= max_hops || (best_gen[w] == cur_bgen && tw < best_t[w])) continue;

            int32_t p0 = in_ptr[w];
            int32_t p1 = in_ptr[w + 1];
            if (p0 >= p1) continue;
            int64_t lo_s = use_interval ? (t_lo_global - interval_max_span_ns) : t_lo_global;
            const int64_t* tf_b = in_t_first + p0;
            const int64_t* tf_e = in_t_first + p1;
            int32_t lo = static_cast<int32_t>(std::lower_bound(tf_b, tf_e, lo_s) - tf_b);
            int32_t hi = static_cast<int32_t>(std::upper_bound(tf_b, tf_e, tw) - tf_b);
            if (lo >= hi) continue;

            best_by_nr.clear();
            for (int32_t p = p0 + lo; p < p0 + hi; ++p) {
                int64_t tl_np = in_t_last[p];
                int64_t tf_np = in_t_first[p];
                if (tl_np < t_lo_global || tf_np > tw) continue;
                int32_t s_np = in_src[p];
                if (s_np == w) continue;
                int64_t dep_t = use_interval ? std::min(tw, tl_np) : tf_np;
                int32_t eid_np = in_eid[p];
                uint64_t k_nr = (static_cast<uint64_t>(static_cast<uint32_t>(s_np)) << 8) |
                                static_cast<uint64_t>(static_cast<uint8_t>(in_rel[p]));
                auto it = best_by_nr.find(k_nr);
                if (it == best_by_nr.end()) {
                    best_by_nr.emplace(k_nr, NRBest{eid_np, eid_np, dep_t});
                } else {
                    if (dep_t > it->second.best_tm) {
                        it->second.e_end = eid_np;
                        it->second.best_tm = dep_t;
                    }
                    if (static_cast<double>(q_scores[eid_np]) > static_cast<double>(q_scores[it->second.e_best])) {
                        it->second.e_best = eid_np;
                    }
                }
            }

            cand_items.clear();
            for (const auto& kv : best_by_nr) {
                int32_t s_node = static_cast<int32_t>(kv.first >> 8);
                const NRBest& nb = kv.second;
                double qb = static_cast<double>(q_scores[nb.e_best]);
                int8_t neg_cand = (qb >= tau_weak) ? -1 : 0;
                int8_t neg_nh = (!is_hub[s_node]) ? -1 : 0;
                cand_items.push_back(CandItem{
                    neg_cand, -qb, neg_nh, node_deg_dense[s_node],
                    -nb.best_tm, s_node, nb.e_end, nb.e_best, nb.best_tm
                });
            }
            std::sort(cand_items.begin(), cand_items.end(), [](const CandItem& a, const CandItem& b) {
                if (a.neg_is_cand != b.neg_is_cand) return a.neg_is_cand < b.neg_is_cand;
                if (a.neg_q_best != b.neg_q_best) return a.neg_q_best < b.neg_q_best;
                if (a.neg_is_nh != b.neg_is_nh) return a.neg_is_nh < b.neg_is_nh;
                if (a.deg != b.deg) return a.deg < b.deg;
                if (a.tm_key != b.tm_key) return a.tm_key < b.tm_key;
                if (a.node != b.node) return a.node < b.node;
                if (a.e_end != b.e_end) return a.e_end < b.e_end;
                return a.e_best < b.e_best;
            });

            size_t lim = cand_items.size();
            if (is_high_deg_subject[w]) {
                size_t kept = 0;
                for (size_t ci = 0; ci < cand_items.size(); ++ci) {
                    if (cand_items[ci].neg_is_cand == -1) {
                        if (kept != ci) cand_items[kept] = cand_items[ci];
                        ++kept;
                        if (static_cast<int32_t>(kept) >= top_k_subject_fanout) break;
                    }
                }
                lim = kept;
            }

            for (size_t ci = 0; ci < lim; ++ci) {
                if (static_cast<int32_t>(collected.size()) >= max_edges) break;
                const CandItem& it = cand_items[ci];
                if (col_gen[it.e_end] != cur_cgen) {
                    col_gen[it.e_end] = cur_cgen;
                    collected.push_back(it.e_end);
                }
                if (it.e_best != it.e_end && static_cast<int32_t>(collected.size()) < max_edges) {
                    if (col_gen[it.e_best] != cur_cgen) {
                        col_gen[it.e_best] = cur_cgen;
                        collected.push_back(it.e_best);
                    }
                }
                if (!is_hub[it.node]) {
                    if (best_gen[it.node] != cur_bgen || it.best_tm > best_t[it.node]) {
                        best_gen[it.node] = cur_bgen;
                        best_t[it.node] = it.best_tm;
                        if (hop + 1 < max_hops) {
                            q_buf.push_back(QItem{it.node, it.best_tm, hop + 1});
                        }
                    }
                }
            }
        }

        std::sort(collected.begin(), collected.end(), [&](int32_t a, int32_t b) {
            if (t_first[a] != t_first[b]) return t_first[a] < t_first[b];
            return a < b;
        });
        res->eids.insert(res->eids.end(), collected.begin(), collected.end());
        res->ptr[ti + 1] = static_cast<int32_t>(res->eids.size());
    }
    return static_cast<void*>(res);
}

int64_t traces_total_eids(void* h) {
    return static_cast<int64_t>(static_cast<TracesResult*>(h)->eids.size());
}
void traces_copy(void* h, int32_t* ptr_out, int32_t* eids_out) {
    auto* r = static_cast<TracesResult*>(h);
    std::memcpy(ptr_out, r->ptr.data(), r->ptr.size() * sizeof(int32_t));
    if (!r->eids.empty()) {
        std::memcpy(eids_out, r->eids.data(), r->eids.size() * sizeof(int32_t));
    }
}
void traces_free(void* h) {
    delete static_cast<TracesResult*>(h);
}

// =============================================================================
// 3. Exact M1b_CrossStage_Hard Corroboration for a Region
// =============================================================================
void* fast_compute_m1b_corroboration(
    int32_t num_nodes,
    const int32_t* src,
    const int32_t* dst,
    const int64_t* t_first,
    const int64_t* t_last,
    const int8_t* rel,
    const int8_t* rel_group,
    const int8_t* edge_stage,
    const int32_t* edge_actor,
    const int32_t* edge_peer,
    const int8_t* node_types,
    const int32_t* node_role_id,
    const int32_t* node_cat_id,
    const uint8_t* is_hub,
    const float* gamma_real,
    const float* q_scores,
    const char* un_bytes,
    int32_t un_stride,
    int32_t use_interval,
    double tau_weak,
    int64_t window_ns,
    int32_t max_corrob_hops,
    int32_t top_m_groups,
    double hop_decay,
    int32_t n_reg,
    const int32_t* reg_eids,
    int32_t n_terms,
    const int32_t* term_nids,
    const int32_t* term_nom_eids
) {
    auto* res = new CorrobResult();
    if (n_reg <= 0) return static_cast<void*>(res);

    // Collect distinct nodes in non-self-loop region edges, sorted ASC
    std::vector<int32_t> nodes_in_rec;
    nodes_in_rec.reserve(static_cast<size_t>(n_reg) * 2);
    for (int32_t i = 0; i < n_reg; ++i) {
        int32_t eid = reg_eids[i];
        int32_t u = src[eid];
        int32_t v = dst[eid];
        if (u == v) continue;
        nodes_in_rec.push_back(u);
        nodes_in_rec.push_back(v);
    }
    if (nodes_in_rec.empty()) return static_cast<void*>(res);
    std::sort(nodes_in_rec.begin(), nodes_in_rec.end());
    nodes_in_rec.erase(std::unique(nodes_in_rec.begin(), nodes_in_rec.end()), nodes_in_rec.end());
    const int32_t V = static_cast<int32_t>(nodes_in_rec.size());

    // Map global node -> local [0..V-1] via binary search (V <= ~4000, super fast and zero O(num_nodes) alloc!)
    auto to_loc = [&](int32_t gn) -> int32_t {
        auto it = std::lower_bound(nodes_in_rec.begin(), nodes_in_rec.end(), gn);
        return (it != nodes_in_rec.end() && *it == gn) ? static_cast<int32_t>(it - nodes_in_rec.begin()) : -1;
    };

    // Map terminals -> local node index
    std::vector<int32_t> loc_nom_eid(static_cast<size_t>(V), -1);
    for (int32_t i = 0; i < n_terms; ++i) {
        int32_t lv = to_loc(term_nids[i]);
        if (lv >= 0) loc_nom_eid[lv] = term_nom_eids[i];
    }

    // Per-region-edge properties (indexed by local edge index r in 0..n_reg-1)
    std::vector<double> r_base_supp(static_cast<size_t>(n_reg), 0.0);
    std::vector<uint64_t> r_pair(static_cast<size_t>(n_reg));
    std::vector<CoarseKey> r_coarse(static_cast<size_t>(n_reg));
    std::vector<int8_t> r_stage(static_cast<size_t>(n_reg));
    std::unordered_map<int32_t, int32_t> eid_to_r;
    eid_to_r.reserve(static_cast<size_t>(n_reg) * 2);

    struct AdjE {
        int64_t tf;
        int64_t tl;
        int32_t nbr_loc;
        int32_t r_idx;
    };
    std::vector<std::vector<AdjE>> fwd(static_cast<size_t>(V));
    std::vector<std::vector<AdjE>> bwd(static_cast<size_t>(V));

    for (int32_t r = 0; r < n_reg; ++r) {
        int32_t eid = reg_eids[r];
        eid_to_r[eid] = r;
        int32_t u = src[eid];
        int32_t v = dst[eid];
        double qv = static_cast<double>(q_scores[eid]);
        if (qv >= tau_weak) {
            double w_fam = std::sqrt(static_cast<double>(gamma_real[u]) * static_cast<double>(gamma_real[v]));
            r_base_supp[r] = w_fam * qv;
        }
        r_pair[r] = pack_u32_pair(u, v);
        r_coarse[r] = CoarseKey{node_role_id[edge_actor[eid]], node_cat_id[edge_peer[eid]], rel_group[eid]};
        r_stage[r] = edge_stage[eid];
        if (u == v) continue;
        int32_t lu = to_loc(u);
        int32_t lv = to_loc(v);
        int64_t tf_e = t_first[eid];
        int64_t tl_e = t_last[eid];
        fwd[lu].push_back(AdjE{tf_e, tl_e, lv, r});
        bwd[lv].push_back(AdjE{tf_e, tl_e, lu, r});
    }
    for (int32_t i = 0; i < V; ++i) {
        std::stable_sort(fwd[i].begin(), fwd[i].end(), [](const AdjE& a, const AdjE& b) { return a.tf < b.tf; });
        std::stable_sort(bwd[i].begin(), bwd[i].end(), [](const AdjE& a, const AdjE& b) { return a.tf < b.tf; });
    }

    // Precompute hop_decay^dh for dh=0..max_corrob_hops
    std::vector<double> decay_pow(static_cast<size_t>(max_corrob_hops) + 2, 1.0);
    for (int32_t d = 1; d <= max_corrob_hops + 1; ++d) {
        decay_pow[d] = std::pow(hop_decay, static_cast<double>(d));
    }

    std::vector<uint8_t> loc_is_hub(static_cast<size_t>(V), 0);
    for (int32_t i = 0; i < V; ++i) loc_is_hub[i] = is_hub[nodes_in_rec[i]];

    std::vector<uint32_t> e_gen(static_cast<size_t>(n_reg), 0);
    std::vector<int32_t> e_min_hop(static_cast<size_t>(n_reg), 999);
    std::vector<int32_t> touched_r;
    touched_r.reserve(256);
    uint32_t cur_egen = 0;

    std::vector<uint32_t> n_gen(static_cast<size_t>(V), 0);
    std::vector<int64_t> n_best_t(static_cast<size_t>(V), 0);
    uint32_t cur_ngen = 0;

    struct CItem {
        int32_t w;
        int64_t tw;
        int32_t hop;
    };
    std::vector<CItem> q_buf;
    q_buf.reserve(256);

    struct GMax {
        double wd;
        int8_t st;
        int32_t eid;
        int32_t dh;
    };
    std::unordered_map<CoarseKey, GMax, CoarseKeyHash> coarse_gmax;
    coarse_gmax.reserve(64);
    std::vector<GMax> ranked;
    ranked.reserve(64);

    for (int32_t lx = 0; lx < V; ++lx) {
        int32_t x = nodes_in_rec[lx];
        int32_t nom_eid = loc_nom_eid[lx];
        bool is_terminal = (nom_eid >= 0);
        int32_t nom_r = -1;
        uint64_t nom_pair = 0;
        CoarseKey nom_coarse{0, 0, 0};
        int8_t nom_st = -1;
        int64_t nom_tf = 0, nom_tl = 0;
        bool has_nom = false;
        if (nom_eid >= 0) {
            has_nom = true;
            auto it_r = eid_to_r.find(nom_eid);
            if (it_r != eid_to_r.end()) {
                nom_r = it_r->second;
                nom_pair = r_pair[nom_r];
                nom_coarse = r_coarse[nom_r];
                nom_st = r_stage[nom_r];
            } else {
                nom_pair = pack_u32_pair(src[nom_eid], dst[nom_eid]);
                nom_coarse = CoarseKey{node_role_id[edge_actor[nom_eid]], node_cat_id[edge_peer[nom_eid]], rel_group[nom_eid]};
                nom_st = edge_stage[nom_eid];
            }
            nom_tf = t_first[nom_eid];
            nom_tl = t_last[nom_eid];
        }

        bool is_passive_x = (node_types[x] == 1 || node_types[x] == 2);
        int64_t t_anchor_lo = 0, t_anchor_hi = 0;
        bool nom_in = false, nom_out = false;
        if (has_nom) {
            t_anchor_lo = nom_tf - window_ns;
            t_anchor_hi = nom_tl + window_ns;
            nom_in = (dst[nom_eid] == x);
            nom_out = (src[nom_eid] == x);
        } else {
            bool any_inc = (!fwd[lx].empty() || !bwd[lx].empty());
            if (any_inc) {
                int64_t mn = std::numeric_limits<int64_t>::max();
                int64_t mx = std::numeric_limits<int64_t>::min();
                for (const AdjE& a : fwd[lx]) { if (a.tf < mn) mn = a.tf; if (a.tl > mx) mx = a.tl; }
                for (const AdjE& a : bwd[lx]) { if (a.tf < mn) mn = a.tf; if (a.tl > mx) mx = a.tl; }
                t_anchor_lo = mn - window_ns;
                t_anchor_hi = mx + window_ns;
            }
        }

        if (++cur_egen == 0) {
            std::fill(e_gen.begin(), e_gen.end(), 0);
            cur_egen = 1;
        }
        touched_r.clear();
        auto record_edge = [&](int32_t r_idx, int32_t dh) {
            if (e_gen[r_idx] != cur_egen) {
                e_gen[r_idx] = cur_egen;
                e_min_hop[r_idx] = dh;
                touched_r.push_back(r_idx);
            } else if (dh < e_min_hop[r_idx]) {
                e_min_hop[r_idx] = dh;
            }
        };

        // Forward BFS
        int64_t f_lo = (is_passive_x && has_nom && nom_in) ? nom_tf : t_anchor_lo;
        if (++cur_ngen == 0) { std::fill(n_gen.begin(), n_gen.end(), 0); cur_ngen = 1; }
        q_buf.clear();
        for (const AdjE& a : fwd[lx]) {
            if (a.tl < f_lo || a.tf > t_anchor_hi) continue;
            record_edge(a.r_idx, 0);
            if (!loc_is_hub[a.nbr_loc]) {
                int64_t arr = use_interval ? std::max(f_lo, a.tf) : a.tf;
                if (n_gen[a.nbr_loc] != cur_ngen || arr < n_best_t[a.nbr_loc]) {
                    n_gen[a.nbr_loc] = cur_ngen;
                    n_best_t[a.nbr_loc] = arr;
                    q_buf.push_back(CItem{a.nbr_loc, arr, 1});
                }
            }
        }
        size_t qh = 0;
        while (qh < q_buf.size()) {
            CItem cur = q_buf[qh++];
            if (cur.hop > max_corrob_hops || (n_gen[cur.w] == cur_ngen && cur.tw > n_best_t[cur.w])) continue;
            for (const AdjE& a : fwd[cur.w]) {
                if (a.tl < cur.tw || a.tf > t_anchor_hi) continue;
                record_edge(a.r_idx, cur.hop);
                if (cur.hop < max_corrob_hops && !loc_is_hub[a.nbr_loc]) {
                    int64_t arr = use_interval ? std::max(cur.tw, a.tf) : a.tf;
                    if (n_gen[a.nbr_loc] != cur_ngen || arr < n_best_t[a.nbr_loc]) {
                        n_gen[a.nbr_loc] = cur_ngen;
                        n_best_t[a.nbr_loc] = arr;
                        q_buf.push_back(CItem{a.nbr_loc, arr, cur.hop + 1});
                    }
                }
            }
        }

        // Backward BFS
        int64_t b_hi = (is_passive_x && has_nom && nom_out) ? nom_tl : t_anchor_hi;
        if (++cur_ngen == 0) { std::fill(n_gen.begin(), n_gen.end(), 0); cur_ngen = 1; }
        q_buf.clear();
        for (const AdjE& a : bwd[lx]) {
            if (a.tl < t_anchor_lo || a.tf > b_hi) continue;
            record_edge(a.r_idx, 0);
            if (!loc_is_hub[a.nbr_loc]) {
                int64_t dep = use_interval ? std::min(b_hi, a.tl) : a.tf;
                if (n_gen[a.nbr_loc] != cur_ngen || dep > n_best_t[a.nbr_loc]) {
                    n_gen[a.nbr_loc] = cur_ngen;
                    n_best_t[a.nbr_loc] = dep;
                    q_buf.push_back(CItem{a.nbr_loc, dep, 1});
                }
            }
        }
        qh = 0;
        while (qh < q_buf.size()) {
            CItem cur = q_buf[qh++];
            if (cur.hop > max_corrob_hops || (n_gen[cur.w] == cur_ngen && cur.tw < n_best_t[cur.w])) continue;
            for (const AdjE& a : bwd[cur.w]) {
                if (a.tf > cur.tw || a.tl < t_anchor_lo) continue;
                record_edge(a.r_idx, cur.hop);
                if (cur.hop < max_corrob_hops && !loc_is_hub[a.nbr_loc]) {
                    int64_t dep = use_interval ? std::min(cur.tw, a.tl) : a.tf;
                    if (n_gen[a.nbr_loc] != cur_ngen || dep > n_best_t[a.nbr_loc]) {
                        n_gen[a.nbr_loc] = cur_ngen;
                        n_best_t[a.nbr_loc] = dep;
                        q_buf.push_back(CItem{a.nbr_loc, dep, cur.hop + 1});
                    }
                }
            }
        }

        double gamma_x = static_cast<double>(gamma_real[x]);
        double self_q = (is_terminal && nom_eid >= 0) ? static_cast<double>(q_scores[nom_eid]) : 0.0;

        coarse_gmax.clear();
        for (int32_t r_idx : touched_r) {
            double bw = r_base_supp[r_idx];
            if (bw <= 0.0) continue;
            int32_t eid = reg_eids[r_idx];
            if (has_nom && (eid == nom_eid || r_pair[r_idx] == nom_pair || r_coarse[r_idx] == nom_coarse)) {
                continue;
            }
            int32_t dh = e_min_hop[r_idx];
            double wd = bw * decay_pow[dh];
            CoarseKey cg = r_coarse[r_idx];
            auto it = coarse_gmax.find(cg);
            if (it == coarse_gmax.end() || wd > it->second.wd ||
                (wd == it->second.wd && tie_edge_lt(eid, it->second.eid, t_first, src, dst, rel, un_bytes, un_stride))) {
                coarse_gmax[cg] = GMax{wd, r_stage[r_idx], eid, dh};
            }
        }

        if (coarse_gmax.empty()) continue;
        size_t min_req = is_terminal ? 1u : 2u;
        if (coarse_gmax.size() < min_req) continue;

        bool ok_st = false;
        if (is_terminal) {
            for (const auto& kv : coarse_gmax) {
                if (kv.second.st != nom_st) { ok_st = true; break; }
            }
        } else {
            int8_t first_st = coarse_gmax.begin()->second.st;
            for (const auto& kv : coarse_gmax) {
                if (kv.second.st != first_st) { ok_st = true; break; }
            }
        }
        if (!ok_st) continue;

        ranked.clear();
        for (const auto& kv : coarse_gmax) ranked.push_back(kv.second);
        std::sort(ranked.begin(), ranked.end(), [&](const GMax& a, const GMax& b) {
            if (a.wd != b.wd) return a.wd > b.wd;
            return tie_edge_lt(a.eid, b.eid, t_first, src, dst, rel, un_bytes, un_stride);
        });
        int32_t k = std::min<int32_t>(static_cast<int32_t>(ranked.size()), top_m_groups);

        double sc = 0.0;
        if (is_terminal) {
            double s_c = 0.0;
            for (int32_t i = 0; i < k; ++i) s_c += ranked[i].wd;
            double ext = 0.25 * (s_c / static_cast<double>(k)) * (1.0 + 0.5 * std::log(static_cast<double>(k)));
            sc = gamma_x * (self_q + ext);
        } else {
            int32_t k_rest = k - 1;
            double rest = 0.0;
            if (k_rest > 0) {
                double s_r = 0.0;
                for (int32_t i = 1; i < k; ++i) s_r += ranked[i].wd;
                rest = 0.25 * (s_r / static_cast<double>(k_rest)) * (1.0 + 0.5 * std::log(static_cast<double>(k_rest)));
            }
            sc = gamma_x * 0.85 * (ranked[0].wd + rest);
        }

        res->nids.push_back(x);
        res->corrob.push_back(sc);
        res->is_terminal.push_back(is_terminal ? 1 : 0);
        res->n_top.push_back(k);
        for (int32_t i = 0; i < 3; ++i) {
            res->top_eids.push_back(i < k ? ranked[i].eid : -1);
        }
    }
    return static_cast<void*>(res);
}

int64_t corrob_size(void* h) {
    return static_cast<int64_t>(static_cast<CorrobResult*>(h)->nids.size());
}
void corrob_copy(void* h, int32_t* nids, double* corrob, int8_t* is_term, int32_t* top_eids, int32_t* n_top) {
    auto* r = static_cast<CorrobResult*>(h);
    size_t m = r->nids.size();
    if (m > 0) {
        std::memcpy(nids, r->nids.data(), m * sizeof(int32_t));
        std::memcpy(corrob, r->corrob.data(), m * sizeof(double));
        std::memcpy(is_term, r->is_terminal.data(), m * sizeof(int8_t));
        std::memcpy(top_eids, r->top_eids.data(), m * 3 * sizeof(int32_t));
        std::memcpy(n_top, r->n_top.data(), m * sizeof(int32_t));
    }
}
void corrob_free(void* h) {
    delete static_cast<CorrobResult*>(h);
}

// =============================================================================
// 4. Exact Fast Familiarity + QuantilePOT Transform (2-level L2 coarse index + OpenMP)
// =============================================================================
void fast_pot_build_coarse(
    const double* sorted_dev,
    int64_t n_dev,
    int32_t n_coarse,
    int64_t step,
    double* coarse_vals
) {
    for (int32_t b = 0; b < n_coarse; ++b) {
        int64_t idx = static_cast<int64_t>(b) * step;
        if (idx >= n_dev) idx = n_dev - 1;
        coarse_vals[b] = sorted_dev[idx];
    }
}

void fast_fam_pot_transform(
    const double* sorted_dev,
    int64_t n_dev,
    const double* coarse_vals,
    int32_t n_coarse,
    int64_t step,
    double u_anchor,
    double q_u,
    double sigma_ln10,
    const float* raw_scores,
    const int32_t* src,
    const int32_t* dst,
    const float* gamma,
    int64_t n_edges,
    float* out_q,
    int32_t num_threads
) {
    const double inv_n1 = 1.0 / static_cast<double>(n_dev + 1);
    const double inv_sigma_ln10 = 1.0 / sigma_ln10;
    const bool use_par = (n_edges >= 16384 && num_threads > 1);
    #pragma omp parallel for schedule(static) num_threads(num_threads) if(use_par)
    for (int64_t i = 0; i < n_edges; ++i) {
        float rs = raw_scores[i];
        float x_f32;
        if (rs > 0.0f) {
            float w = std::sqrt(gamma[src[i]] * gamma[dst[i]]);
            x_f32 = w * rs;
        } else {
            x_f32 = rs;
        }
        double sc = static_cast<double>(x_f32);
        if (!std::isfinite(sc)) {
            out_q[i] = std::numeric_limits<float>::quiet_NaN();
            continue;
        }
        double q;
        if (sc > u_anchor) {
            q = q_u + (sc - u_anchor) * inv_sigma_ln10;
        } else {
            // 2-level exact lower_bound matching np.searchsorted(sorted_dev, sc, side="left")
            int32_t b = static_cast<int32_t>(
                std::lower_bound(coarse_vals, coarse_vals + n_coarse, sc) - coarse_vals
            );
            int64_t lo = (b == 0) ? 0 : static_cast<int64_t>(b - 1) * step;
            int64_t hi = (b >= n_coarse) ? n_dev : std::min<int64_t>(static_cast<int64_t>(b) * step + 1, n_dev);
            int64_t idx = static_cast<int64_t>(
                std::lower_bound(sorted_dev + lo, sorted_dev + hi, sc) - sorted_dev
            );
            double n_ge = static_cast<double>(n_dev - idx);
            double p_emp = (n_ge + 1.0) * inv_n1;
            q = -std::log10(p_emp);
        }
        out_q[i] = static_cast<float>(q);
    }
}

// =============================================================================
// 5. Exact O(N + E) Compact Node Remap + Counting-Sort CSR Builder
// =============================================================================
int32_t fast_extract_unique_nodes(
    int32_t num_edges,
    const int32_t* src,
    const int32_t* dst,
    uint32_t* mark_gen,
    uint32_t cur_gen,
    int32_t* out_ids,
    int32_t* lut
) {
    int32_t n = 0;
    for (int32_t e = 0; e < num_edges; ++e) {
        int32_t u = src[e];
        if (mark_gen[u] != cur_gen) {
            mark_gen[u] = cur_gen;
            out_ids[n++] = u;
        }
        int32_t v = dst[e];
        if (mark_gen[v] != cur_gen) {
            mark_gen[v] = cur_gen;
            out_ids[n++] = v;
        }
    }
    std::sort(out_ids, out_ids + n);
    for (int32_t i = 0; i < n; ++i) {
        lut[out_ids[i]] = i;
    }
    return n;
}

void fast_build_compact_csr(
    int32_t num_nodes,
    int32_t num_edges,
    const int32_t* g_src,
    const int32_t* g_dst,
    const int32_t* lut,
    const int8_t* rel,
    const int64_t* t_first,
    const int64_t* t_last,
    int32_t* c_src,
    int32_t* c_dst,
    int32_t* out_ptr,
    int32_t* out_eid,
    int32_t* out_dst,
    int8_t* out_rel,
    int64_t* out_t_first,
    int64_t* out_t_last,
    int32_t* in_ptr,
    int32_t* in_eid,
    int32_t* in_src,
    int8_t* in_rel,
    int64_t* in_t_first,
    int64_t* in_t_last
) {
    std::vector<int32_t> o_cnt(static_cast<size_t>(num_nodes), 0);
    std::vector<int32_t> i_cnt(static_cast<size_t>(num_nodes), 0);
    for (int32_t e = 0; e < num_edges; ++e) {
        int32_t u = lut[g_src[e]];
        int32_t v = lut[g_dst[e]];
        c_src[e] = u;
        c_dst[e] = v;
        o_cnt[u] += 1;
        i_cnt[v] += 1;
    }
    out_ptr[0] = 0;
    in_ptr[0] = 0;
    for (int32_t i = 0; i < num_nodes; ++i) {
        out_ptr[i + 1] = out_ptr[i] + o_cnt[i];
        in_ptr[i + 1] = in_ptr[i] + i_cnt[i];
    }
    std::vector<int32_t> o_fill(out_ptr, out_ptr + num_nodes);
    std::vector<int32_t> i_fill(in_ptr, in_ptr + num_nodes);
    for (int32_t e = 0; e < num_edges; ++e) {
        int32_t u = c_src[e];
        int32_t v = c_dst[e];
        int8_t r = rel[e];
        int64_t tf = t_first[e];
        int64_t tl = t_last[e];

        int32_t op = o_fill[u]++;
        out_eid[op] = e;
        out_dst[op] = v;
        out_rel[op] = r;
        out_t_first[op] = tf;
        out_t_last[op] = tl;

        int32_t ip = i_fill[v]++;
        in_eid[ip] = e;
        in_src[ip] = u;
        in_rel[ip] = r;
        in_t_first[ip] = tf;
        in_t_last[ip] = tl;
    }
}

}  // extern "C"
