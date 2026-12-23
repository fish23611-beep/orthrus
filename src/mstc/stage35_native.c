#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <limits.h>
#include <stdio.h>

/*
 * Stage 3.5 High-Performance Exact Native Kernels:
 *   1. compute_train_gaps_exact_ns: exact int64 ns consecutive gaps + zero-gap source breakdown.
 *   2. simulate_multiscale_c64_exact: exact HistoryStore(C=64) + MultiScaleNeighborLoader(8,8,8)
 *      preserving exact descending (timestamp_ns, event_id) order, earliest microbatch query time t_B(v),
 *      per-endpoint/per-scale stats (all queries vs visible-history queries), and optional 64-bit
 *      sampled-ID signature streaming to/from disk for zero-double-RAM Qorig vs Qpos diff on CADETS_E5.
 *   3. d1_exact_first_appear_c: exact chronological undirected-pair first-appearance reference
 *      producing exact per-node 6th & 201st unique-neighbor crossing batches + per-event flag hashes.
 *   4. d1_capped_stream_c: lazy sparse D1_capped (cap = max(bridge_max_deg, hub_deg) + 1 = 201)
 *      with immediate free() of saturated endpoint's neighbor list while unsaturated peer continues.
 */

static inline uint64_t splitmix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

static inline uint64_t mix_id(uint64_t h, int64_t val) {
    return splitmix64(h ^ (uint64_t)(val + 0x517cc1b727220a95ULL));
}

/* ============================================================================
 * 1. Exact TRAIN consecutive time-gap extractor (int64 ns)
 * ============================================================================ */
int64_t compute_train_gaps_exact_ns(
    int32_t n_nodes,
    int64_t n_events,
    const int64_t *src,
    const int64_t *dst,
    const int64_t *t_ns,
    int64_t *out_gaps_ns,
    int64_t *out_diag /* length 8 */
) {
    int64_t *last_seen = (int64_t *)malloc((size_t)n_nodes * sizeof(int64_t));
    if (!last_seen) return -1;
    for (int32_t i = 0; i < n_nodes; i++) last_seen[i] = -1;

    int64_t w = 0;
    int64_t n_zero = 0;
    int64_t zero_non_sl = 0;
    int64_t zero_sl = 0;
    int64_t sl_events = 0;
    int64_t sl_pos_dual = 0;
    int64_t neg_clamped = 0;
    int64_t ms_quant = 0;

    for (int64_t i = 0; i < n_events; i++) {
        int64_t u = src[i];
        int64_t v = dst[i];
        int64_t ti = t_ns[i];
        if ((ti % 1000000LL) == 0) ms_quant++;
        int is_sl = (u == v);
        if (is_sl) sl_events++;

        int64_t lu = last_seen[u];
        int64_t lv = last_seen[v];
        if (lu >= 0) {
            int64_t du = ti - lu;
            if (du < 0) { neg_clamped++; du = 0; }
            out_gaps_ns[w++] = du;
            if (du == 0) {
                n_zero++;
                if (is_sl) zero_sl++; else zero_non_sl++;
            } else if (is_sl) {
                sl_pos_dual++;
            }
        }
        if (lv >= 0) {
            int64_t dv = ti - lv;
            if (dv < 0) { neg_clamped++; dv = 0; }
            out_gaps_ns[w++] = dv;
            if (dv == 0) {
                n_zero++;
                if (is_sl) zero_sl++; else zero_non_sl++;
            } else if (is_sl) {
                sl_pos_dual++;
            }
        }
        last_seen[u] = ti;
        last_seen[v] = ti;
    }

    free(last_seen);
    out_diag[0] = w;
    out_diag[1] = n_zero;
    out_diag[2] = w - n_zero;
    out_diag[3] = zero_non_sl;
    out_diag[4] = zero_sl;
    out_diag[5] = sl_events;
    out_diag[6] = sl_pos_dual;
    out_diag[7] = ms_quant;
    return w;
}

/* ============================================================================
 * 2. Exact C=64 Multi-Scale HistoryStore + Sampling Simulator
 *
 * Maintains per-node ring buffer in EXACT HistoryStore descending
 * (timestamp_ns, event_id) order! Because events arrive in non-decreasing
 * timestamp_ns and strictly increasing event_id (within a commit pass:
 * all src insertions for the batch precede dst insertions, matching
 * history_store.py:216-225 & 313-317!), pushing into a ring buffer in
 * chronological order means iterating BACKWARD from newest to oldest gives
 * exact descending (timestamp_ns, event_id) order (with small local tie swap
 * if needed when equal timestamps span src/dst).
 *
 * Wait: in HistoryStore.insert(src, dst, eid, ts):
 *   nodes_a = [src_0..src_{B-1}, dst_0..dst_{B-1}]
 *   sort descending by (ts, eid), stable!
 * Because eid is strictly increasing 0,1,2,...:
 *   For any node w, events with higher eid come strictly earlier in descending
 *   order; only for a self-loop (u==v at same i) do two entries share (ts, eid),
 *   and src-record (dir=0) precedes dst-record (dir=1).
 *   When we push src BEFORE dst at step i, iterating backwards sees dst then src
 *   for that self-loop; so if we push dst BEFORE src on self-loops, iterating
 *   backwards sees src (dir=0) FIRST then dst (dir=1) — 100% BIT-EXACT match
 *   to HistoryStore._insert_vectorized!
 *
 * Stats layout (`stats_out[2][24]` int64, index 0=src, 1=dst):
 *   0: total_queries
 *   1: queries_with_visible_hist (any slot with delta > 0)
 *   2: queries_zero_hist (no slot with delta > 0)
 *   3: sum_visible_slots_in_ring (total delta > 0 slots across queries)
 *   4: non_empty_short
 *   5: non_empty_med
 *   6: non_empty_long
 *   7: sum_sampled_short (capped at budget_s=8)
 *   8: sum_sampled_med (capped at budget_m=8)
 *   9: sum_sampled_long (capped at budget_l=8)
 *  10: sum_avail_short (all in-range slots in C=64)
 *  11: sum_avail_med
 *  12: sum_avail_long
 *  13: diff_all_sig (compared against ref sig file, if sig_mode==2)
 *  14: diff_visible_sig (among queries_with_visible_hist)
 *  15: diff_short_sig
 *  16: diff_med_sig
 *  17: diff_long_sig
 *  18: queries_zero_delta_present (has at least one slot with delta == 0)
 *  19: sum_zero_delta_slots
 *  20: ev_hist0 (only filled in stats_out[0])
 *  21: ev_hist1 (only filled in stats_out[0])
 *  22: ev_hist2 (only filled in stats_out[0])
 *  23: reserved
 * ============================================================================ */

static inline void push_hist_slot(
    int64_t *ts_ring,
    int64_t *eid_ring,
    int32_t *ring_head,
    int32_t *ring_cnt,
    int32_t cap,
    int64_t node,
    int64_t ts,
    int64_t eid
) {
    int32_t pos = ring_head[node];
    int64_t off = node * (int64_t)cap + pos;
    ts_ring[off] = ts;
    eid_ring[off] = eid;
    pos++;
    if (pos >= cap) pos = 0;
    ring_head[node] = pos;
    if (ring_cnt[node] < cap) ring_cnt[node]++;
}

static inline void eval_one_query(
    const int64_t *ts_ring,
    const int64_t *eid_ring,
    const int32_t *ring_head,
    const int32_t *ring_cnt,
    int32_t cap,
    int64_t node,
    int64_t ref_t,
    int64_t tau_short_ns,
    int64_t tau_medium_ns,
    int32_t b_s,
    int32_t b_m,
    int32_t b_l,
    int64_t *st,
    int *out_has_vis,
    uint64_t *out_sigs /* [4]: all, short, med, long */
) {
    int32_t cnt = ring_cnt[node];
    int32_t head = ring_head[node];
    int64_t base = node * (int64_t)cap;

    int32_t vis = 0, zslots = 0;
    int32_t av_s = 0, av_m = 0, av_l = 0;
    int32_t sm_s = 0, sm_m = 0, sm_l = 0;
    uint64_t hs = 0x1111111111111111ULL;
    uint64_t hm = 0x2222222222222222ULL;
    uint64_t hl = 0x3333333333333333ULL;

    /* Walk backward from newest slot (head-1) to oldest -> exact descending (ts, eid) */
    int32_t idx = head - 1;
    if (idx < 0) idx = cap - 1;
    for (int32_t k = 0; k < cnt; k++) {
        int64_t ts = ts_ring[base + idx];
        int64_t eid = eid_ring[base + idx];
        int64_t delta = ref_t - ts;
        if (delta == 0) {
            zslots++;
        } else if (delta > 0) {
            vis++;
            if (tau_short_ns > 0 && delta <= tau_short_ns) {
                av_s++;
                if (sm_s < b_s) {
                    hs = mix_id(hs, eid);
                    sm_s++;
                }
            } else if (tau_medium_ns > 0 && delta > tau_short_ns && delta <= tau_medium_ns) {
                av_m++;
                if (sm_m < b_m) {
                    hm = mix_id(hm, eid);
                    sm_m++;
                }
            } else if (delta > tau_medium_ns) {
                av_l++;
                if (sm_l < b_l) {
                    hl = mix_id(hl, eid);
                    sm_l++;
                }
            }
        }
        idx--;
        if (idx < 0) idx = cap - 1;
    }

    st[0] += 1;
    if (vis > 0) {
        st[1] += 1;
        *out_has_vis = 1;
    } else {
        st[2] += 1;
        *out_has_vis = 0;
    }
    st[3] += vis;
    if (sm_s > 0) st[4] += 1;
    if (sm_m > 0) st[5] += 1;
    if (sm_l > 0) st[6] += 1;
    st[7] += sm_s;
    st[8] += sm_m;
    st[9] += sm_l;
    st[10] += av_s;
    st[11] += av_m;
    st[12] += av_l;
    if (zslots > 0) {
        st[18] += 1;
        st[19] += zslots;
    }

    out_sigs[1] = hs ^ (uint64_t)sm_s;
    out_sigs[2] = hm ^ (uint64_t)sm_m;
    out_sigs[3] = hl ^ (uint64_t)sm_l;
    out_sigs[0] = splitmix64(out_sigs[1] ^ splitmix64(out_sigs[2] ^ splitmix64(out_sigs[3])));
}

/*
 * sig_mode:
 *   0 = no signature I/O
 *   1 = write [4 x uint64] per endpoint (8 uint64 per event = 64 B/event? Use uint32[4] = 32 B/ev!)
 *       Even better: use uint32[4] per endpoint (16 B per endpoint = 32 B/ev -> 1.1 GB temp for 37M, deleted right after!)
 *   2 = read reference uint32[4] per endpoint from sig_path and accumulate diff counters in st[13..17]
 */
int simulate_multiscale_c64_exact(
    int32_t n_nodes,
    int32_t capacity,
    int32_t batch_size,
    int64_t tau_short_ns,
    int64_t tau_medium_ns,
    int32_t b_s,
    int32_t b_m,
    int32_t b_l,
    int64_t n_events,
    const int64_t *src,
    const int64_t *dst,
    const int64_t *t_ns,
    const int64_t *event_id,
    int64_t *ts_ring,
    int64_t *eid_ring,
    int32_t *ring_head,
    int32_t *ring_cnt,
    int64_t *stats_out, /* [48]: 24 for src, 24 for dst */
    int32_t sig_mode,
    const char *sig_path
) {
    int64_t *ref_t = (int64_t *)malloc((size_t)n_nodes * sizeof(int64_t));
    int64_t *touched = (int64_t *)malloc((size_t)(batch_size * 2 + 8) * sizeof(int64_t));
    if (!ref_t || !touched) {
        free(ref_t);
        free(touched);
        return -1;
    }
    for (int32_t i = 0; i < n_nodes; i++) ref_t[i] = INT64_MAX;

    FILE *fp = NULL;
    const size_t CHUNK_EV = 65536;
    uint32_t *sig_buf = NULL;
    size_t sig_pos = 0;
    size_t sig_avail = 0;

    if (sig_mode == 1 && sig_path && sig_path[0]) {
        fp = fopen(sig_path, "wb");
        if (!fp) { free(ref_t); free(touched); return -2; }
        sig_buf = (uint32_t *)malloc(CHUNK_EV * 8 * sizeof(uint32_t));
        if (!sig_buf) { fclose(fp); free(ref_t); free(touched); return -3; }
    } else if (sig_mode == 2 && sig_path && sig_path[0]) {
        fp = fopen(sig_path, "rb");
        if (!fp) { free(ref_t); free(touched); return -2; }
        sig_buf = (uint32_t *)malloc(CHUNK_EV * 8 * sizeof(uint32_t));
        if (!sig_buf) { fclose(fp); free(ref_t); free(touched); return -3; }
    }

    int64_t *st_src = stats_out;
    int64_t *st_dst = stats_out + 24;

    for (int64_t b0 = 0; b0 < n_events; b0 += batch_size) {
        int64_t b1 = b0 + batch_size;
        if (b1 > n_events) b1 = n_events;

        int32_t n_touched = 0;
        for (int64_t i = b0; i < b1; i++) {
            int64_t u = src[i];
            int64_t v = dst[i];
            int64_t ti = t_ns[i];
            if (ref_t[u] == INT64_MAX) touched[n_touched++] = u;
            if (ti < ref_t[u]) ref_t[u] = ti;
            if (ref_t[v] == INT64_MAX) touched[n_touched++] = v;
            if (ti < ref_t[v]) ref_t[v] = ti;
        }

        for (int64_t i = b0; i < b1; i++) {
            int64_t u = src[i];
            int64_t v = dst[i];
            int u_vis = 0, v_vis = 0;
            uint64_t u_sigs[4], v_sigs[4];

            eval_one_query(
                ts_ring, eid_ring, ring_head, ring_cnt, capacity,
                u, ref_t[u], tau_short_ns, tau_medium_ns, b_s, b_m, b_l,
                st_src, &u_vis, u_sigs
            );
            eval_one_query(
                ts_ring, eid_ring, ring_head, ring_cnt, capacity,
                v, ref_t[v], tau_short_ns, tau_medium_ns, b_s, b_m, b_l,
                st_dst, &v_vis, v_sigs
            );

            int hh = u_vis + v_vis;
            if (hh == 0) st_src[20] += 1;
            else if (hh == 1) st_src[21] += 1;
            else st_src[22] += 1;

            if (sig_mode == 1) {
                uint32_t *p = sig_buf + sig_pos * 8;
                p[0] = (uint32_t)(u_sigs[0] ^ (u_sigs[0] >> 32));
                p[1] = (uint32_t)(u_sigs[1] ^ (u_sigs[1] >> 32));
                p[2] = (uint32_t)(u_sigs[2] ^ (u_sigs[2] >> 32));
                p[3] = (uint32_t)(u_sigs[3] ^ (u_sigs[3] >> 32));
                p[4] = (uint32_t)(v_sigs[0] ^ (v_sigs[0] >> 32));
                p[5] = (uint32_t)(v_sigs[1] ^ (v_sigs[1] >> 32));
                p[6] = (uint32_t)(v_sigs[2] ^ (v_sigs[2] >> 32));
                p[7] = (uint32_t)(v_sigs[3] ^ (v_sigs[3] >> 32));
                sig_pos++;
                if (sig_pos == CHUNK_EV) {
                    fwrite(sig_buf, sizeof(uint32_t), sig_pos * 8, fp);
                    sig_pos = 0;
                }
            } else if (sig_mode == 2) {
                if (sig_pos == sig_avail) {
                    sig_avail = fread(sig_buf, sizeof(uint32_t) * 8, CHUNK_EV, fp);
                    sig_pos = 0;
                }
                if (sig_pos < sig_avail) {
                    uint32_t *p = sig_buf + sig_pos * 8;
                    uint32_t ua = (uint32_t)(u_sigs[0] ^ (u_sigs[0] >> 32));
                    uint32_t us = (uint32_t)(u_sigs[1] ^ (u_sigs[1] >> 32));
                    uint32_t um = (uint32_t)(u_sigs[2] ^ (u_sigs[2] >> 32));
                    uint32_t ul = (uint32_t)(u_sigs[3] ^ (u_sigs[3] >> 32));
                    if (ua != p[0]) { st_src[13] += 1; if (u_vis) st_src[14] += 1; }
                    if (us != p[1]) st_src[15] += 1;
                    if (um != p[2]) st_src[16] += 1;
                    if (ul != p[3]) st_src[17] += 1;

                    uint32_t va = (uint32_t)(v_sigs[0] ^ (v_sigs[0] >> 32));
                    uint32_t vs = (uint32_t)(v_sigs[1] ^ (v_sigs[1] >> 32));
                    uint32_t vm = (uint32_t)(v_sigs[2] ^ (v_sigs[2] >> 32));
                    uint32_t vl = (uint32_t)(v_sigs[3] ^ (v_sigs[3] >> 32));
                    if (va != p[4]) { st_dst[13] += 1; if (v_vis) st_dst[14] += 1; }
                    if (vs != p[5]) st_dst[15] += 1;
                    if (vm != p[6]) st_dst[16] += 1;
                    if (vl != p[7]) st_dst[17] += 1;
                    sig_pos++;
                }
            }
        }

        /* Commit microbatch after query */
        for (int64_t i = b0; i < b1; i++) {
            int64_t u = src[i];
            int64_t v = dst[i];
            int64_t ti = t_ns[i];
            int64_t eid = event_id[i];
            if (u == v) {
                /* Push dst-entry then src-entry so backward walk hits src first */
                push_hist_slot(ts_ring, eid_ring, ring_head, ring_cnt, capacity, u, ti, eid);
                push_hist_slot(ts_ring, eid_ring, ring_head, ring_cnt, capacity, u, ti, eid);
            } else {
                push_hist_slot(ts_ring, eid_ring, ring_head, ring_cnt, capacity, u, ti, eid);
                push_hist_slot(ts_ring, eid_ring, ring_head, ring_cnt, capacity, v, ti, eid);
            }
        }

        for (int32_t k = 0; k < n_touched; k++) {
            ref_t[touched[k]] = INT64_MAX;
        }
    }

    if (sig_mode == 1 && sig_pos > 0 && fp) {
        fwrite(sig_buf, sizeof(uint32_t), sig_pos * 8, fp);
    }
    if (fp) fclose(fp);
    free(sig_buf);
    free(ref_t);
    free(touched);
    return 0;
}

/* ============================================================================
 * 3. Exact Chronological D1 Reference (Section 6.2)
 *    Hash table over unique undirected pairs (u < v) recording first appearance
 *    in chronological order -> exact per-node 6th & 201st unique neighbor arrival
 *    batch_id -> exact per-event decision flags & order-sensitive hash!
 * ============================================================================ */

static inline uint64_t hash_pair_u64(uint64_t key) {
    return splitmix64(key);
}

int d1_exact_first_appear_c(
    int32_t n_nodes,
    int64_t n_events,
    int32_t batch_size,
    int32_t bridge_max_deg,
    int32_t hub_deg,
    const int64_t *src,
    const int64_t *dst,
    int32_t *out_bridge_loss_batch, /* [n_nodes], -1 if never crossed */
    int32_t *out_hub_cross_batch,   /* [n_nodes], -1 if never crossed */
    int32_t *out_final_deg,         /* [n_nodes] */
    uint8_t *out_flags,             /* optional [n_events], bit0=src_hub, bit1=dst_hub, bit2=src_br_ok, bit3=dst_br_ok */
    uint64_t *out_summary           /* [10] */
) {
    for (int32_t i = 0; i < n_nodes; i++) {
        out_bridge_loss_batch[i] = -1;
        out_hub_cross_batch[i] = -1;
        out_final_deg[i] = 0;
    }

    /* Growable open-addressing hash set for unique undirected pairs (u << 32 | v) */
    size_t ht_cap = 1 << 20;
    while (ht_cap < (size_t)n_events / 2 && ht_cap < (size_t)(1ULL << 27)) ht_cap <<= 1;
    uint64_t *ht_keys = (uint64_t *)calloc(ht_cap, sizeof(uint64_t));
    if (!ht_keys) return -1;
    size_t ht_mask = ht_cap - 1;
    size_t ht_size = 0;

    int32_t k_bridge = bridge_max_deg + 1;
    int32_t k_hub = hub_deg + 1;

    /* Pass 1: chronological scan in microbatch order!
     * Because pairs are encountered in exact ascending batch_id order,
     * the FIRST time an undirected pair {u, v} (u != v) is inserted into the hash set,
     * incrementing out_final_deg[u] and out_final_deg[v] IMMEDIATELY gives their exact
     * 6th and 201st unique-neighbor arrival batch_id WITHOUT storing all pairs!
     * Wait: let's double check! Within the same microbatch b, all new edges in batch b
     * have the exact same batch_id b, and across batches b1 < b2, all batch b1 edges are
     * processed strictly before batch b2 edges! Therefore the count reaching k_bridge or
     * k_hub during batch b is 100% IDENTICAL to sorting all incident pairs by first_batch_id
     * and taking arrival[k-1]!!
     */
    for (int64_t i = 0; i < n_events; i++) {
        int64_t a = src[i];
        int64_t b = dst[i];
        if (a == b) continue;
        uint64_t lo = (uint64_t)(a < b ? a : b);
        uint64_t hi = (uint64_t)(a < b ? b : a);
        /* Encode non-zero key by adding 1 to hi (hi >= 1 already since lo < hi) */
        uint64_t key = (lo << 32) | (hi + 1ULL);

        if ((ht_size + 1) * 10 >= ht_cap * 7) {
            size_t new_cap = ht_cap << 1;
            uint64_t *new_keys = (uint64_t *)calloc(new_cap, sizeof(uint64_t));
            if (!new_keys) { free(ht_keys); return -2; }
            size_t new_mask = new_cap - 1;
            for (size_t j = 0; j < ht_cap; j++) {
                uint64_t k0 = ht_keys[j];
                if (k0 == 0) continue;
                size_t p = (size_t)hash_pair_u64(k0) & new_mask;
                while (new_keys[p] != 0) p = (p + 1) & new_mask;
                new_keys[p] = k0;
            }
            free(ht_keys);
            ht_keys = new_keys;
            ht_cap = new_cap;
            ht_mask = new_mask;
        }

        size_t pos = (size_t)hash_pair_u64(key) & ht_mask;
        int found = 0;
        while (ht_keys[pos] != 0) {
            if (ht_keys[pos] == key) { found = 1; break; }
            pos = (pos + 1) & ht_mask;
        }
        if (!found) {
            ht_keys[pos] = key;
            ht_size++;
            int32_t bid = (int32_t)(i / batch_size);
            int32_t du = ++out_final_deg[lo];
            if (du == k_bridge) out_bridge_loss_batch[lo] = bid;
            if (du == k_hub) out_hub_cross_batch[lo] = bid;
            int32_t dv = ++out_final_deg[hi];
            if (dv == k_bridge) out_bridge_loss_batch[hi] = bid;
            if (dv == k_hub) out_hub_cross_batch[hi] = bid;
        }
    }
    free(ht_keys);

    /* Pass 2: Evaluate exact per-event decision-time predicates & rolling hashes */
    uint64_t h_flags = 0xabcdef0123456789ULL;
    uint64_t cnt_src_hub = 0, cnt_dst_hub = 0, cnt_src_br = 0, cnt_dst_br = 0;
    for (int64_t i = 0; i < n_events; i++) {
        int32_t bid = (int32_t)(i / batch_size);
        int64_t u = src[i];
        int64_t v = dst[i];
        int32_t hu = out_hub_cross_batch[u];
        int32_t hv = out_hub_cross_batch[v];
        int32_t bu = out_bridge_loss_batch[u];
        int32_t bv = out_bridge_loss_batch[v];
        uint8_t sh = (hu >= 0 && bid >= hu) ? 1 : 0;
        uint8_t dh = (hv >= 0 && bid >= hv) ? 1 : 0;
        uint8_t sb = (bu >= 0 && bid >= bu) ? 0 : 1;
        uint8_t db = (bv >= 0 && bid >= bv) ? 0 : 1;
        uint8_t f = (uint8_t)(sh | (dh << 1) | (sb << 2) | (db << 3));
        if (out_flags) out_flags[i] = f;
        cnt_src_hub += sh;
        cnt_dst_hub += dh;
        cnt_src_br += sb;
        cnt_dst_br += db;
        h_flags = splitmix64(h_flags ^ ((uint64_t)i * 17ULL + (uint64_t)f));
    }

    uint64_t n_br_crossed = 0, n_hub_crossed = 0;
    for (int32_t i = 0; i < n_nodes; i++) {
        if (out_bridge_loss_batch[i] >= 0) n_br_crossed++;
        if (out_hub_cross_batch[i] >= 0) n_hub_crossed++;
    }

    out_summary[0] = (uint64_t)ht_size;
    out_summary[1] = n_br_crossed;
    out_summary[2] = n_hub_crossed;
    out_summary[3] = cnt_src_hub;
    out_summary[4] = cnt_dst_hub;
    out_summary[5] = cnt_src_br;
    out_summary[6] = cnt_dst_br;
    out_summary[7] = h_flags;
    out_summary[8] = 0;
    out_summary[9] = 0;
    return 0;
}

/* ============================================================================
 * 4. Lazy Sparse Capped D1 Streaming Tracker (Section 4.4)
 *    cap = max(bridge_max_deg, hub_deg) + 1 = 201.
 *    - Zero N x 201 preallocation; zero pre-created per-node containers.
 *    - Allocates compact sorted int32 array per node lazily on first edge
 *      (initial capacity 4, doubles up to cap).
 *    - Immediately calls free() on saturated endpoint when count hits `cap`
 *      while unsaturated peer continues adding normally!
 * ============================================================================ */

typedef struct {
    int32_t *arr;
    uint16_t cnt;
    uint16_t alloc;
} LazyNbrList;

static inline void capped_add_one(
    LazyNbrList *lists,
    uint8_t *saturated,
    int32_t *out_bridge_loss_batch,
    int32_t *out_hub_cross_batch,
    int32_t node,
    int32_t peer,
    int32_t bid,
    int32_t k_bridge,
    int32_t cap,
    uint64_t *cur_active_lists,
    uint64_t *peak_active_lists,
    uint64_t *cur_alloc_bytes,
    uint64_t *peak_alloc_bytes
) {
    if (saturated[node]) return;
    LazyNbrList *lst = &lists[node];
    if (lst->arr == NULL) {
        lst->alloc = 4;
        lst->arr = (int32_t *)malloc((size_t)lst->alloc * sizeof(int32_t));
        lst->arr[0] = peer;
        lst->cnt = 1;
        (*cur_active_lists)++;
        if (*cur_active_lists > *peak_active_lists) *peak_active_lists = *cur_active_lists;
        *cur_alloc_bytes += (uint64_t)lst->alloc * sizeof(int32_t);
        if (*cur_alloc_bytes > *peak_alloc_bytes) *peak_alloc_bytes = *cur_alloc_bytes;
    } else {
        /* Binary search in small sorted array (<= 200 elements -> <= 8 comparisons!) */
        int32_t lo = 0, hi = (int32_t)lst->cnt;
        while (lo < hi) {
            int32_t mid = (lo + hi) >> 1;
            if (lst->arr[mid] < peer) lo = mid + 1;
            else hi = mid;
        }
        if (lo < (int32_t)lst->cnt && lst->arr[lo] == peer) return; /* duplicate */

        if (lst->cnt == lst->alloc) {
            uint16_t old_alloc = lst->alloc;
            uint16_t new_alloc = (uint16_t)(old_alloc * 2);
            if (new_alloc > (uint16_t)cap) new_alloc = (uint16_t)cap;
            lst->arr = (int32_t *)realloc(lst->arr, (size_t)new_alloc * sizeof(int32_t));
            lst->alloc = new_alloc;
            *cur_alloc_bytes += (uint64_t)(new_alloc - old_alloc) * sizeof(int32_t);
            if (*cur_alloc_bytes > *peak_alloc_bytes) *peak_alloc_bytes = *cur_alloc_bytes;
        }
        if (lo < (int32_t)lst->cnt) {
            memmove(&lst->arr[lo + 1], &lst->arr[lo], (size_t)(lst->cnt - lo) * sizeof(int32_t));
        }
        lst->arr[lo] = peer;
        lst->cnt++;
    }

    if ((int32_t)lst->cnt == k_bridge && out_bridge_loss_batch[node] < 0) {
        out_bridge_loss_batch[node] = bid;
    }
    if ((int32_t)lst->cnt >= cap) {
        /* Immediately mark saturated and FREE this endpoint's neighbor buffer! */
        saturated[node] = 1;
        *cur_alloc_bytes -= (uint64_t)lst->alloc * sizeof(int32_t);
        (*cur_active_lists)--;
        free(lst->arr);
        lst->arr = NULL;
        lst->alloc = 0;
        if (out_hub_cross_batch[node] < 0) out_hub_cross_batch[node] = bid;
    }
}

int d1_capped_stream_c(
    int32_t n_nodes,
    int64_t n_events,
    int32_t batch_size,
    int32_t bridge_max_deg,
    int32_t hub_deg,
    const int64_t *src,
    const int64_t *dst,
    int32_t *out_bridge_loss_batch, /* [n_nodes], -1 if never crossed */
    int32_t *out_hub_cross_batch,   /* [n_nodes], -1 if never crossed */
    uint8_t *out_flags,             /* optional [n_events] */
    uint64_t *out_summary           /* [10] */
) {
    LazyNbrList *lists = (LazyNbrList *)calloc((size_t)n_nodes, sizeof(LazyNbrList));
    uint8_t *saturated = (uint8_t *)calloc((size_t)n_nodes, sizeof(uint8_t));
    if (!lists || !saturated) {
        free(lists);
        free(saturated);
        return -1;
    }
    for (int32_t i = 0; i < n_nodes; i++) {
        out_bridge_loss_batch[i] = -1;
        out_hub_cross_batch[i] = -1;
    }

    int32_t k_bridge = bridge_max_deg + 1;
    int32_t cap = (bridge_max_deg > hub_deg ? bridge_max_deg : hub_deg) + 1;
    uint64_t cur_active_lists = 0, peak_active_lists = 0;
    uint64_t cur_alloc_bytes = 0, peak_alloc_bytes = 0;

    uint64_t h_flags = 0xabcdef0123456789ULL;
    uint64_t cnt_src_hub = 0, cnt_dst_hub = 0, cnt_src_br = 0, cnt_dst_br = 0;

    for (int64_t b0 = 0; b0 < n_events; b0 += batch_size) {
        int64_t b1 = b0 + batch_size;
        if (b1 > n_events) b1 = n_events;
        int32_t bid = (int32_t)(b0 / batch_size);

        /* Step 1: Commit batch arrivals */
        for (int64_t i = b0; i < b1; i++) {
            int32_t u = (int32_t)src[i];
            int32_t v = (int32_t)dst[i];
            if (u == v) continue;
            capped_add_one(
                lists, saturated, out_bridge_loss_batch, out_hub_cross_batch,
                u, v, bid, k_bridge, cap,
                &cur_active_lists, &peak_active_lists, &cur_alloc_bytes, &peak_alloc_bytes
            );
            capped_add_one(
                lists, saturated, out_bridge_loss_batch, out_hub_cross_batch,
                v, u, bid, k_bridge, cap,
                &cur_active_lists, &peak_active_lists, &cur_alloc_bytes, &peak_alloc_bytes
            );
        }

        /* Step 2: Read decision-time flags at batch close */
        for (int64_t i = b0; i < b1; i++) {
            int32_t u = (int32_t)src[i];
            int32_t v = (int32_t)dst[i];
            int32_t du = saturated[u] ? cap : (int32_t)lists[u].cnt;
            int32_t dv = saturated[v] ? cap : (int32_t)lists[v].cnt;
            uint8_t sh = (du > hub_deg) ? 1 : 0;
            uint8_t dh = (dv > hub_deg) ? 1 : 0;
            uint8_t sb = (du <= bridge_max_deg) ? 1 : 0;
            uint8_t db = (dv <= bridge_max_deg) ? 1 : 0;
            uint8_t f = (uint8_t)(sh | (dh << 1) | (sb << 2) | (db << 3));
            if (out_flags) out_flags[i] = f;
            cnt_src_hub += sh;
            cnt_dst_hub += dh;
            cnt_src_br += sb;
            cnt_dst_br += db;
            h_flags = splitmix64(h_flags ^ ((uint64_t)i * 17ULL + (uint64_t)f));
        }
    }

    uint64_t n_br_crossed = 0, n_hub_crossed = 0;
    for (int32_t i = 0; i < n_nodes; i++) {
        if (lists[i].arr) free(lists[i].arr);
        if (out_bridge_loss_batch[i] >= 0) n_br_crossed++;
        if (out_hub_cross_batch[i] >= 0) n_hub_crossed++;
    }
    free(lists);
    free(saturated);

    out_summary[0] = peak_active_lists;
    out_summary[1] = n_br_crossed;
    out_summary[2] = n_hub_crossed;
    out_summary[3] = cnt_src_hub;
    out_summary[4] = cnt_dst_hub;
    out_summary[5] = cnt_src_br;
    out_summary[6] = cnt_dst_br;
    out_summary[7] = h_flags;
    out_summary[8] = peak_alloc_bytes;
    out_summary[9] = cur_active_lists;
    return 0;
}

/* ============================================================================
 * 5. Streaming Lazy Sparse Capped D1 Handle (Bit-Identical to Python CappedCausalDegreeTracker)
 * ============================================================================ */

typedef struct {
    int32_t n_nodes;
    int32_t bridge_max_deg;
    int32_t hub_deg;
    int32_t k_bridge;
    int32_t cap;
    int32_t batch_idx;
    LazyNbrList *lists;
    uint8_t *saturated;
    int32_t *bridge_loss_batch;
    int32_t *hub_cross_batch;
    uint64_t cur_active_lists;
    uint64_t peak_active_lists;
    uint64_t cur_alloc_bytes;
    uint64_t peak_alloc_bytes;
    uint64_t saturated_count;
} D1StreamHandle;

void *d1_stream_create(int32_t n_nodes, int32_t bridge_max_deg, int32_t hub_deg) {
    if (n_nodes < 0) return NULL;
    int32_t alloc_n = n_nodes > 0 ? n_nodes : 1;
    D1StreamHandle *h = (D1StreamHandle *)calloc(1, sizeof(D1StreamHandle));
    if (!h) return NULL;
    h->n_nodes = n_nodes;
    h->bridge_max_deg = bridge_max_deg;
    h->hub_deg = hub_deg;
    h->k_bridge = bridge_max_deg + 1;
    h->cap = (bridge_max_deg > hub_deg ? bridge_max_deg : hub_deg) + 1;
    h->batch_idx = 0;
    h->lists = (LazyNbrList *)calloc((size_t)alloc_n, sizeof(LazyNbrList));
    h->saturated = (uint8_t *)calloc((size_t)alloc_n, sizeof(uint8_t));
    h->bridge_loss_batch = (int32_t *)malloc((size_t)alloc_n * sizeof(int32_t));
    h->hub_cross_batch = (int32_t *)malloc((size_t)alloc_n * sizeof(int32_t));
    if (!h->lists || !h->saturated || !h->bridge_loss_batch || !h->hub_cross_batch) {
        free(h->lists);
        free(h->saturated);
        free(h->bridge_loss_batch);
        free(h->hub_cross_batch);
        free(h);
        return NULL;
    }
    for (int32_t i = 0; i < alloc_n; i++) {
        h->bridge_loss_batch[i] = -1;
        h->hub_cross_batch[i] = -1;
    }
    return (void *)h;
}

int32_t d1_stream_update_batch(
    void *handle,
    int64_t n_events,
    const int64_t *src,
    const int64_t *dst
) {
    D1StreamHandle *h = (D1StreamHandle *)handle;
    if (!h) return -1;
    int32_t bid = h->batch_idx++;
    for (int64_t i = 0; i < n_events; i++) {
        int32_t u = (int32_t)src[i];
        int32_t v = (int32_t)dst[i];
        if (u == v) continue;
        if (u < 0 || u >= h->n_nodes || v < 0 || v >= h->n_nodes) return -2;
        uint8_t su0 = h->saturated[u];
        capped_add_one(
            h->lists, h->saturated, h->bridge_loss_batch, h->hub_cross_batch,
            u, v, bid, h->k_bridge, h->cap,
            &h->cur_active_lists, &h->peak_active_lists, &h->cur_alloc_bytes, &h->peak_alloc_bytes
        );
        if (!su0 && h->saturated[u]) h->saturated_count++;
        uint8_t sv0 = h->saturated[v];
        capped_add_one(
            h->lists, h->saturated, h->bridge_loss_batch, h->hub_cross_batch,
            v, u, bid, h->k_bridge, h->cap,
            &h->cur_active_lists, &h->peak_active_lists, &h->cur_alloc_bytes, &h->peak_alloc_bytes
        );
        if (!sv0 && h->saturated[v]) h->saturated_count++;
    }
    return bid;
}

int d1_stream_query_batch_flags(
    void *handle,
    int64_t n_events,
    const int64_t *src,
    const int64_t *dst,
    uint8_t *out_flags
) {
    D1StreamHandle *h = (D1StreamHandle *)handle;
    if (!h || !out_flags) return -1;
    for (int64_t i = 0; i < n_events; i++) {
        int32_t u = (int32_t)src[i];
        int32_t v = (int32_t)dst[i];
        int32_t du = h->saturated[u] ? h->cap : (int32_t)h->lists[u].cnt;
        int32_t dv = h->saturated[v] ? h->cap : (int32_t)h->lists[v].cnt;
        uint8_t sh = (du > h->hub_deg) ? 1 : 0;
        uint8_t dh = (dv > h->hub_deg) ? 1 : 0;
        uint8_t sb = (du <= h->bridge_max_deg) ? 1 : 0;
        uint8_t db = (dv <= h->bridge_max_deg) ? 1 : 0;
        out_flags[i] = (uint8_t)(sh | (dh << 1) | (sb << 2) | (db << 3));
    }
    return 0;
}

int32_t d1_stream_capped_degree(void *handle, int32_t node) {
    D1StreamHandle *h = (D1StreamHandle *)handle;
    if (!h || node < 0 || node >= h->n_nodes) return 0;
    return h->saturated[node] ? h->cap : (int32_t)h->lists[node].cnt;
}

void d1_stream_counts(void *handle, uint64_t *out_counts) {
    D1StreamHandle *h = (D1StreamHandle *)handle;
    if (!h || !out_counts) return;
    out_counts[0] = h->cur_active_lists;
    out_counts[1] = h->saturated_count;
    out_counts[2] = h->peak_active_lists;
    out_counts[3] = h->peak_alloc_bytes;
}

void d1_stream_free(void *handle) {
    D1StreamHandle *h = (D1StreamHandle *)handle;
    if (!h) return;
    for (int32_t i = 0; i < h->n_nodes; i++) {
        if (h->lists[i].arr) free(h->lists[i].arr);
    }
    free(h->lists);
    free(h->saturated);
    free(h->bridge_loss_batch);
    free(h->hub_cross_batch);
    free(h);
}
