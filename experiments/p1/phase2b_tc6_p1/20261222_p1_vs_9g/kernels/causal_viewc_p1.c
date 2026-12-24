
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <omp.h>

typedef struct {
    uint64_t key;
    uint32_t epoch;
} HashSlot;

static inline uint64_t hash64(uint64_t x) {
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

static inline int hash_insert_epoch(HashSlot *ht, uint64_t mask, uint32_t ep, uint64_t key) {
    uint64_t idx = hash64(key) & mask;
    while (1) {
        if (ht[idx].epoch != ep) {
            ht[idx].epoch = ep;
            ht[idx].key = key;
            return 1;
        }
        if (ht[idx].key == key) return 0;
        idx = (idx + 1) & mask;
    }
}

static inline int hash_insert_global(uint64_t *ht, uint64_t mask, uint64_t key_plus1) {
    uint64_t idx = hash64(key_plus1) & mask;
    while (1) {
        uint64_t cur = ht[idx];
        if (cur == 0) {
            ht[idx] = key_plus1;
            return 1;
        }
        if (cur == key_plus1) return 0;
        idx = (idx + 1) & mask;
    }
}

/* Streaming strictly-causal View C 2-hop extractor:
   Events MUST be sorted by t_first (and thus win = t_first / tick_ns).
   For every active node l in [0, num_active), its 221-dim View C feature is materialized
   EXACTLY at the end of window eval_win[l] using ONLY events with (t_first / tick_ns) <= eval_win[l].
   Events from any window > eval_win[l] are NEVER seen before materializing node l.
*/
void extract_causal_prefix_viewc_c(
    int64_t num_events,
    int32_t num_active,
    int32_t num_rels,
    int64_t tick_ns,
    const int32_t *src,
    const int32_t *dst,
    const int64_t *t_first,
    const int32_t *count,
    const int8_t *rel,
    const int8_t *node_types,
    const int32_t *node_to_local,
    const int8_t *active_node_types,
    const int64_t *eval_win,          // [num_active]: causal evaluation window for each active node
    const int32_t *due_order,         // [num_active]: active node indices sorted ascending by eval_win[l]
    int32_t apply_zscore,
    const float *means_3xD,
    const float *inv_std_3xD,
    float clip_val,
    float *out_z                      // [num_active, 3*(6*num_rels+7)+2]
) {
    const int C6R = 6 * num_rels;
    const int D1 = C6R + 7;
    const int D_TOT = 3 * D1 + 2;
    const float eps = 1e-8f;

    double log1p_lut[4096];
    for (int c = 0; c < 4096; ++c) log1p_lut[c] = log1p((double)c);

    double *c_bar = (double *)calloc((size_t)(num_active > 0 ? num_active : 1) * C6R, sizeof(double));
    int32_t *W_v = (int32_t *)calloc((size_t)(num_active > 0 ? num_active : 1), sizeof(int32_t));
    double *sum_dout_w = (double *)calloc((size_t)(num_active > 0 ? num_active : 1), sizeof(double));
    double *sum_din_w = (double *)calloc((size_t)(num_active > 0 ? num_active : 1), sizeof(double));
    double *max_tot_w = (double *)calloc((size_t)(num_active > 0 ? num_active : 1), sizeof(double));
    float *r1_cur = (float *)calloc((size_t)(num_active > 0 ? num_active : 1) * D1, sizeof(float));

    uint32_t *win_seen_ep = (uint32_t *)calloc((size_t)(num_active > 0 ? num_active : 1), sizeof(uint32_t));
    double *win_tot = (double *)calloc((size_t)(num_active > 0 ? num_active : 1), sizeof(double));
    int32_t *win_dout = (int32_t *)calloc((size_t)(num_active > 0 ? num_active : 1), sizeof(int32_t));
    int32_t *win_din = (int32_t *)calloc((size_t)(num_active > 0 ? num_active : 1), sizeof(int32_t));
    int32_t *win_touched = (int32_t *)malloc((size_t)(num_active > 0 ? num_active : 1) * sizeof(int32_t));

    // Dynamic per-window edge dedup hash
    uint64_t wcap = 65536;
    HashSlot *win_edge_ht = (HashSlot *)calloc(wcap, sizeof(HashSlot));
    uint64_t wmask = wcap - 1;

    // Global causal unique directed adjacency stored as O(1)-append intrusive singly-linked lists
    uint64_t gcap = 1024;
    uint64_t target_g = (uint64_t)(num_events > 0 ? num_events : 1) * 2 + 1024;
    while (gcap < target_g) gcap <<= 1;
    uint64_t *glob_edge_ht = (uint64_t *)calloc(gcap, sizeof(uint64_t));
    uint64_t gmask = gcap - 1;

    int64_t max_ue = (num_events > 0 ? num_events : 1);
    int32_t *out_head = (int32_t *)malloc((size_t)(num_active > 0 ? num_active : 1) * sizeof(int32_t));
    int32_t *in_head = (int32_t *)malloc((size_t)(num_active > 0 ? num_active : 1) * sizeof(int32_t));
    for (int32_t l = 0; l < num_active; ++l) { out_head[l] = -1; in_head[l] = -1; }
    int32_t *out_next = (int32_t *)malloc((size_t)max_ue * sizeof(int32_t));
    int32_t *out_dst = (int32_t *)malloc((size_t)max_ue * sizeof(int32_t));
    int32_t *in_next = (int32_t *)malloc((size_t)max_ue * sizeof(int32_t));
    int32_t *in_src = (int32_t *)malloc((size_t)max_ue * sizeof(int32_t));
    int32_t *g_deg_out = (int32_t *)calloc((size_t)(num_active > 0 ? num_active : 1), sizeof(int32_t));
    int32_t *g_deg_in = (int32_t *)calloc((size_t)(num_active > 0 ? num_active : 1), sizeof(int32_t));
    int32_t n_ue = 0;

    int32_t due_ptr = 0;
    uint32_t ep = 0;
    int64_t i = 0;

    // Helper macro to materialize due nodes in [due_start, due_end)
    #define MATERIALIZE_DUE(d0, d1) do { \
        int32_t _cnt = (d1) - (d0); \
        if (_cnt > 0) { \
            _Pragma("omp parallel for schedule(dynamic, 256) if(_cnt >= 64)") \
            for (int32_t _k = (d0); _k < (d1); ++_k) { \
                int32_t l = due_order[_k]; \
                float tmp[221]; \
                float *zrow = apply_zscore ? tmp : (out_z + (size_t)l * D_TOT); \
                memcpy(zrow, r1_cur + (size_t)l * D1, (size_t)D1 * sizeof(float)); \
                float *z_out = zrow + D1; \
                float *z_in = zrow + 2 * D1; \
                int32_t dout = g_deg_out[l]; \
                if (dout > 0) { \
                    double acc[73]; \
                    memset(acc, 0, sizeof(acc)); \
                    for (int32_t e = out_head[l]; e >= 0; e = out_next[e]) { \
                        const float *nr = r1_cur + (size_t)out_dst[e] * D1; \
                        for (int k = 0; k < D1; ++k) acc[k] += (double)nr[k]; \
                    } \
                    double inv = 1.0 / (double)dout; \
                    for (int k = 0; k < D1; ++k) z_out[k] = (float)(acc[k] * inv); \
                    zrow[3 * D1 + 0] = 1.0f; \
                } else { \
                    memset(z_out, 0, (size_t)D1 * sizeof(float)); \
                    zrow[3 * D1 + 0] = 0.0f; \
                } \
                int32_t din = g_deg_in[l]; \
                if (din > 0) { \
                    double acc[73]; \
                    memset(acc, 0, sizeof(acc)); \
                    for (int32_t e = in_head[l]; e >= 0; e = in_next[e]) { \
                        const float *nr = r1_cur + (size_t)in_src[e] * D1; \
                        for (int k = 0; k < D1; ++k) acc[k] += (double)nr[k]; \
                    } \
                    double inv = 1.0 / (double)din; \
                    for (int k = 0; k < D1; ++k) z_in[k] = (float)(acc[k] * inv); \
                    zrow[3 * D1 + 1] = 1.0f; \
                } else { \
                    memset(z_in, 0, (size_t)D1 * sizeof(float)); \
                    zrow[3 * D1 + 1] = 0.0f; \
                } \
                if (apply_zscore) { \
                    int c = (int)active_node_types[l]; \
                    if (c < 0 || c > 2) c = 0; \
                    const float *mu = means_3xD + (size_t)c * D_TOT; \
                    const float *isd = inv_std_3xD + (size_t)c * D_TOT; \
                    float *dst_z = out_z + (size_t)l * D_TOT; \
                    for (int d = 0; d < D_TOT; ++d) { \
                        float v = (tmp[d] - mu[d]) * isd[d]; \
                        if (v > clip_val) v = clip_val; \
                        else if (v < -clip_val) v = -clip_val; \
                        dst_z[d] = v; \
                    } \
                } \
            } \
        } \
    } while (0)

    while (i < num_events) {
        int64_t ct = t_first[i] / tick_ns;
        // Flush any due nodes strictly BEFORE ct (edge case if eval_win < ct)
        int32_t pre_start = due_ptr;
        while (due_ptr < num_active && eval_win[due_order[due_ptr]] < ct) ++due_ptr;
        MATERIALIZE_DUE(pre_start, due_ptr);

        int64_t j = i + 1;
        while (j < num_events && (t_first[j] / tick_ns) == ct) ++j;
        int64_t win_len = j - i;
        if ((uint64_t)(win_len * 3) > wcap) {
            while (wcap < (uint64_t)(win_len * 3)) wcap <<= 1;
            free(win_edge_ht);
            win_edge_ht = (HashSlot *)calloc(wcap, sizeof(HashSlot));
            wmask = wcap - 1;
        }
        ++ep;
        int32_t n_touched = 0;

        for (int64_t p = i; p < j; ++p) {
            int32_t u_raw = src[p];
            int32_t v_raw = dst[p];
            int32_t ul = node_to_local[u_raw];
            int32_t vl = node_to_local[v_raw];
            if (ul < 0 || vl < 0) continue;

            int32_t cp = count[p];
            double w = (cp >= 0 && cp < 4096) ? log1p_lut[cp] : log1p((double)cp);
            int32_t r = (int32_t)rel[p];
            if (r < 0) r = 0;
            if (r >= num_rels) r = num_rels - 1;
            int32_t ut = (int32_t)node_types[u_raw];
            int32_t vt = (int32_t)node_types[v_raw];

            if (win_seen_ep[ul] != ep) {
                win_seen_ep[ul] = ep;
                win_tot[ul] = 0.0;
                win_dout[ul] = 0;
                win_din[ul] = 0;
                win_touched[n_touched++] = ul;
            }
            if (win_seen_ep[vl] != ep) {
                win_seen_ep[vl] = ep;
                win_tot[vl] = 0.0;
                win_dout[vl] = 0;
                win_din[vl] = 0;
                win_touched[n_touched++] = vl;
            }

            c_bar[(size_t)ul * C6R + (size_t)(vt * num_rels + r)] += w;
            c_bar[(size_t)vl * C6R + (size_t)((3 + ut) * num_rels + r)] += w;
            win_tot[ul] += w;
            win_tot[vl] += w;

            if (ul != vl) {
                uint64_t pair_k = (((uint64_t)(uint32_t)ul) << 32) | (uint64_t)(uint32_t)vl;
                if (hash_insert_epoch(win_edge_ht, wmask, ep, pair_k)) {
                    win_dout[ul] += 1;
                    win_din[vl] += 1;
                    if (hash_insert_global(glob_edge_ht, gmask, pair_k + 1ULL)) {
                        int32_t eid = n_ue++;
                        out_dst[eid] = vl;
                        out_next[eid] = out_head[ul];
                        out_head[ul] = eid;
                        in_src[eid] = ul;
                        in_next[eid] = in_head[vl];
                        in_head[vl] = eid;
                        g_deg_out[ul] += 1;
                        g_deg_in[vl] += 1;
                    }
                }
            }
        }

        // Update window counters and r1_cur for touched nodes ONLY
        #pragma omp parallel for schedule(static) if(n_touched >= 256)
        for (int32_t t = 0; t < n_touched; ++t) {
            int32_t l = win_touched[t];
            W_v[l] += 1;
            sum_dout_w[l] += (double)win_dout[l];
            sum_din_w[l] += (double)win_din[l];
            if (win_tot[l] > max_tot_w[l]) max_tot_w[l] = win_tot[l];

            double *cb = c_bar + (size_t)l * C6R;
            float *row = r1_cur + (size_t)l * D1;
            float tot_out = 0.0f;
            float tot_in = 0.0f;
            for (int k = 0; k < 3 * num_rels; ++k) tot_out += (float)cb[k];
            for (int k = 3 * num_rels; k < C6R; ++k) tot_in += (float)cb[k];
            float tot_all = tot_out + tot_in;
            float denom = tot_all + eps;
            float ent = 0.0f;
            for (int k = 0; k < C6R; ++k) {
                float pk = (float)cb[k] / denom;
                row[k] = pk;
                ent -= pk * logf(pk + eps);
            }
            float wv = (W_v[l] > 0) ? (float)W_v[l] : 1.0f;
            float mean_win_act = tot_all / wv;
            row[C6R + 0] = log1pf(tot_out / wv);
            row[C6R + 1] = log1pf(tot_in / wv);
            row[C6R + 2] = log1pf((float)sum_dout_w[l] / wv);
            row[C6R + 3] = log1pf((float)sum_din_w[l] / wv);
            row[C6R + 4] = ent;
            row[C6R + 5] = (tot_out - tot_in) / (tot_all + eps);
            row[C6R + 6] = log1pf((float)max_tot_w[l] / (mean_win_act + eps));
        }

        // Materialize all nodes due at window ct!
        int32_t d_start = due_ptr;
        while (due_ptr < num_active && eval_win[due_order[due_ptr]] <= ct) ++due_ptr;
        MATERIALIZE_DUE(d_start, due_ptr);

        i = j;
    }

    // Flush any remaining due nodes after final event window
    MATERIALIZE_DUE(due_ptr, num_active);

    #undef MATERIALIZE_DUE

    free(c_bar); free(W_v); free(sum_dout_w); free(sum_din_w); free(max_tot_w); free(r1_cur);
    free(win_seen_ep); free(win_tot); free(win_dout); free(win_din); free(win_touched);
    free(win_edge_ht); free(glob_edge_ht);
    free(out_head); free(in_head); free(out_next); free(out_dst); free(in_next); free(in_src);
    free(g_deg_out); free(g_deg_in);
}


typedef struct {
    int32_t num_nodes;
    int32_t num_rels;
    int32_t C6R;
    int32_t D1;
    int32_t D_TOT;
    int32_t n_local;
    int32_t cap_nodes;
    int32_t *node_to_local;
    int8_t *local_nt;
    double *c_bar;
    int32_t *W_v;
    double *sum_dout_w;
    double *sum_din_w;
    double *max_tot_w;
    float *r1_cur;
    uint32_t *win_seen_ep;
    double *win_tot;
    int32_t *win_dout;
    int32_t *win_din;
    int32_t *win_touched;
    uint32_t ep;
    uint64_t wcap;
    HashSlot *win_edge_ht;
    uint64_t gcap;
    uint64_t g_used;
    uint64_t *glob_edge_ht;
    uint64_t ucap;
    uint64_t u_used;
    uint64_t *undir_edge_ht;
    int32_t *out_head;
    int32_t *in_head;
    int32_t *g_deg_out;
    int32_t *g_deg_in;
    int32_t n_ue;
    int32_t cap_ue;
    int32_t *out_next;
    int32_t *out_dst;
    int32_t *in_next;
    int32_t *in_src;
    double log1p_lut[4096];
} VCStreamState;

static void _vc_rehash_u64(uint64_t **ht_ptr, uint64_t *cap_ptr) {
    uint64_t old_cap = *cap_ptr;
    uint64_t new_cap = old_cap << 1;
    uint64_t *old_ht = *ht_ptr;
    uint64_t *new_ht = (uint64_t *)calloc(new_cap, sizeof(uint64_t));
    uint64_t mask = new_cap - 1;
    for (uint64_t i = 0; i < old_cap; ++i) {
        uint64_t k = old_ht[i];
        if (k != 0) {
            uint64_t idx = hash64(k) & mask;
            while (new_ht[idx] != 0) idx = (idx + 1) & mask;
            new_ht[idx] = k;
        }
    }
    free(old_ht);
    *ht_ptr = new_ht;
    *cap_ptr = new_cap;
}

static void _vc_ensure_node_cap(VCStreamState *st, int32_t need) {
    if (need <= st->cap_nodes) return;
    int32_t old_c = st->cap_nodes;
    int32_t new_c = old_c;
    while (new_c < need) new_c <<= 1;
    int32_t add = new_c - old_c;
    st->local_nt = (int8_t *)realloc(st->local_nt, (size_t)new_c * sizeof(int8_t));
    memset(st->local_nt + old_c, 0, (size_t)add * sizeof(int8_t));
    st->c_bar = (double *)realloc(st->c_bar, (size_t)new_c * st->C6R * sizeof(double));
    memset(st->c_bar + (size_t)old_c * st->C6R, 0, (size_t)add * st->C6R * sizeof(double));
    st->W_v = (int32_t *)realloc(st->W_v, (size_t)new_c * sizeof(int32_t));
    memset(st->W_v + old_c, 0, (size_t)add * sizeof(int32_t));
    st->sum_dout_w = (double *)realloc(st->sum_dout_w, (size_t)new_c * sizeof(double));
    memset(st->sum_dout_w + old_c, 0, (size_t)add * sizeof(double));
    st->sum_din_w = (double *)realloc(st->sum_din_w, (size_t)new_c * sizeof(double));
    memset(st->sum_din_w + old_c, 0, (size_t)add * sizeof(double));
    st->max_tot_w = (double *)realloc(st->max_tot_w, (size_t)new_c * sizeof(double));
    memset(st->max_tot_w + old_c, 0, (size_t)add * sizeof(double));
    st->r1_cur = (float *)realloc(st->r1_cur, (size_t)new_c * st->D1 * sizeof(float));
    memset(st->r1_cur + (size_t)old_c * st->D1, 0, (size_t)add * st->D1 * sizeof(float));
    st->win_seen_ep = (uint32_t *)realloc(st->win_seen_ep, (size_t)new_c * sizeof(uint32_t));
    memset(st->win_seen_ep + old_c, 0, (size_t)add * sizeof(uint32_t));
    st->win_tot = (double *)realloc(st->win_tot, (size_t)new_c * sizeof(double));
    memset(st->win_tot + old_c, 0, (size_t)add * sizeof(double));
    st->win_dout = (int32_t *)realloc(st->win_dout, (size_t)new_c * sizeof(int32_t));
    memset(st->win_dout + old_c, 0, (size_t)add * sizeof(int32_t));
    st->win_din = (int32_t *)realloc(st->win_din, (size_t)new_c * sizeof(int32_t));
    memset(st->win_din + old_c, 0, (size_t)add * sizeof(int32_t));
    st->win_touched = (int32_t *)realloc(st->win_touched, (size_t)new_c * sizeof(int32_t));
    st->out_head = (int32_t *)realloc(st->out_head, (size_t)new_c * sizeof(int32_t));
    st->in_head = (int32_t *)realloc(st->in_head, (size_t)new_c * sizeof(int32_t));
    for (int32_t i = old_c; i < new_c; ++i) { st->out_head[i] = -1; st->in_head[i] = -1; }
    st->g_deg_out = (int32_t *)realloc(st->g_deg_out, (size_t)new_c * sizeof(int32_t));
    memset(st->g_deg_out + old_c, 0, (size_t)add * sizeof(int32_t));
    st->g_deg_in = (int32_t *)realloc(st->g_deg_in, (size_t)new_c * sizeof(int32_t));
    memset(st->g_deg_in + old_c, 0, (size_t)add * sizeof(int32_t));
    st->cap_nodes = new_c;
}

static void _vc_ensure_ue_cap(VCStreamState *st, int32_t need) {
    if (need <= st->cap_ue) return;
    int32_t new_c = st->cap_ue;
    while (new_c < need) new_c <<= 1;
    st->out_next = (int32_t *)realloc(st->out_next, (size_t)new_c * sizeof(int32_t));
    st->out_dst = (int32_t *)realloc(st->out_dst, (size_t)new_c * sizeof(int32_t));
    st->in_next = (int32_t *)realloc(st->in_next, (size_t)new_c * sizeof(int32_t));
    st->in_src = (int32_t *)realloc(st->in_src, (size_t)new_c * sizeof(int32_t));
    st->cap_ue = new_c;
}

void *vc_stream_create(int32_t num_nodes, int32_t num_rels) {
    VCStreamState *st = (VCStreamState *)calloc(1, sizeof(VCStreamState));
    st->num_nodes = num_nodes;
    st->num_rels = num_rels;
    st->C6R = 6 * num_rels;
    st->D1 = st->C6R + 7;
    st->D_TOT = 3 * st->D1 + 2;
    st->n_local = 0;
    st->cap_nodes = 16384;
    st->node_to_local = (int32_t *)malloc((size_t)(num_nodes > 0 ? num_nodes : 1) * sizeof(int32_t));
    for (int32_t i = 0; i < num_nodes; ++i) st->node_to_local[i] = -1;
    st->local_nt = (int8_t *)calloc((size_t)st->cap_nodes, sizeof(int8_t));
    st->c_bar = (double *)calloc((size_t)st->cap_nodes * st->C6R, sizeof(double));
    st->W_v = (int32_t *)calloc((size_t)st->cap_nodes, sizeof(int32_t));
    st->sum_dout_w = (double *)calloc((size_t)st->cap_nodes, sizeof(double));
    st->sum_din_w = (double *)calloc((size_t)st->cap_nodes, sizeof(double));
    st->max_tot_w = (double *)calloc((size_t)st->cap_nodes, sizeof(double));
    st->r1_cur = (float *)calloc((size_t)st->cap_nodes * st->D1, sizeof(float));
    st->win_seen_ep = (uint32_t *)calloc((size_t)st->cap_nodes, sizeof(uint32_t));
    st->win_tot = (double *)calloc((size_t)st->cap_nodes, sizeof(double));
    st->win_dout = (int32_t *)calloc((size_t)st->cap_nodes, sizeof(int32_t));
    st->win_din = (int32_t *)calloc((size_t)st->cap_nodes, sizeof(int32_t));
    st->win_touched = (int32_t *)malloc((size_t)st->cap_nodes * sizeof(int32_t));
    st->ep = 0;
    st->wcap = 65536;
    st->win_edge_ht = (HashSlot *)calloc(st->wcap, sizeof(HashSlot));
    st->gcap = 262144;
    st->g_used = 0;
    st->glob_edge_ht = (uint64_t *)calloc(st->gcap, sizeof(uint64_t));
    st->ucap = 262144;
    st->u_used = 0;
    st->undir_edge_ht = (uint64_t *)calloc(st->ucap, sizeof(uint64_t));
    st->out_head = (int32_t *)malloc((size_t)st->cap_nodes * sizeof(int32_t));
    st->in_head = (int32_t *)malloc((size_t)st->cap_nodes * sizeof(int32_t));
    for (int32_t i = 0; i < st->cap_nodes; ++i) { st->out_head[i] = -1; st->in_head[i] = -1; }
    st->g_deg_out = (int32_t *)calloc((size_t)st->cap_nodes, sizeof(int32_t));
    st->g_deg_in = (int32_t *)calloc((size_t)st->cap_nodes, sizeof(int32_t));
    st->n_ue = 0;
    st->cap_ue = 131072;
    st->out_next = (int32_t *)malloc((size_t)st->cap_ue * sizeof(int32_t));
    st->out_dst = (int32_t *)malloc((size_t)st->cap_ue * sizeof(int32_t));
    st->in_next = (int32_t *)malloc((size_t)st->cap_ue * sizeof(int32_t));
    st->in_src = (int32_t *)malloc((size_t)st->cap_ue * sizeof(int32_t));
    for (int c = 0; c < 4096; ++c) st->log1p_lut[c] = log1p((double)c);
    return (void *)st;
}

void vc_stream_destroy(void *ptr) {
    if (!ptr) return;
    VCStreamState *st = (VCStreamState *)ptr;
    free(st->node_to_local); free(st->local_nt);
    free(st->c_bar); free(st->W_v); free(st->sum_dout_w); free(st->sum_din_w); free(st->max_tot_w); free(st->r1_cur);
    free(st->win_seen_ep); free(st->win_tot); free(st->win_dout); free(st->win_din); free(st->win_touched);
    free(st->win_edge_ht); free(st->glob_edge_ht); free(st->undir_edge_ht);
    free(st->out_head); free(st->in_head); free(st->g_deg_out); free(st->g_deg_in);
    free(st->out_next); free(st->out_dst); free(st->in_next); free(st->in_src);
    free(st);
}

void vc_stream_ingest_window(
    void *ptr,
    int64_t win_len,
    const int32_t *src,
    const int32_t *dst,
    const int32_t *count,
    const int8_t *rel,
    const int8_t *node_types,
    int32_t *deg_causal_out
) {
    VCStreamState *st = (VCStreamState *)ptr;
    if (win_len <= 0) return;
    const int C6R = st->C6R;
    const int D1 = st->D1;
    const int num_rels = st->num_rels;
    const float eps = 1e-8f;

    if ((uint64_t)(win_len * 3) > st->wcap) {
        while (st->wcap < (uint64_t)(win_len * 3)) st->wcap <<= 1;
        free(st->win_edge_ht);
        st->win_edge_ht = (HashSlot *)calloc(st->wcap, sizeof(HashSlot));
    }
    uint64_t wmask = st->wcap - 1;
    st->ep += 1;
    uint32_t ep = st->ep;
    int32_t n_touched = 0;

    for (int64_t p = 0; p < win_len; ++p) {
        int32_t u_raw = src[p];
        int32_t v_raw = dst[p];
        int32_t ul = st->node_to_local[u_raw];
        if (ul < 0) {
            _vc_ensure_node_cap(st, st->n_local + 1);
            ul = st->n_local++;
            st->node_to_local[u_raw] = ul;
            st->local_nt[ul] = node_types[u_raw];
        }
        int32_t vl = st->node_to_local[v_raw];
        if (vl < 0) {
            _vc_ensure_node_cap(st, st->n_local + 1);
            vl = st->n_local++;
            st->node_to_local[v_raw] = vl;
            st->local_nt[vl] = node_types[v_raw];
        }

        int32_t cp = count[p];
        double w = (cp >= 0 && cp < 4096) ? st->log1p_lut[cp] : log1p((double)cp);
        int32_t r = (int32_t)rel[p];
        if (r < 0) r = 0;
        if (r >= num_rels) r = num_rels - 1;
        int32_t ut = (int32_t)node_types[u_raw];
        int32_t vt = (int32_t)node_types[v_raw];

        if (st->win_seen_ep[ul] != ep) {
            st->win_seen_ep[ul] = ep;
            st->win_tot[ul] = 0.0;
            st->win_dout[ul] = 0;
            st->win_din[ul] = 0;
            st->win_touched[n_touched++] = ul;
        }
        if (st->win_seen_ep[vl] != ep) {
            st->win_seen_ep[vl] = ep;
            st->win_tot[vl] = 0.0;
            st->win_dout[vl] = 0;
            st->win_din[vl] = 0;
            st->win_touched[n_touched++] = vl;
        }

        st->c_bar[(size_t)ul * C6R + (size_t)(vt * num_rels + r)] += w;
        st->c_bar[(size_t)vl * C6R + (size_t)((3 + ut) * num_rels + r)] += w;
        st->win_tot[ul] += w;
        st->win_tot[vl] += w;

        if (ul != vl) {
            uint64_t pair_k = (((uint64_t)(uint32_t)ul) << 32) | (uint64_t)(uint32_t)vl;
            if (hash_insert_epoch(st->win_edge_ht, wmask, ep, pair_k)) {
                st->win_dout[ul] += 1;
                st->win_din[vl] += 1;
                if ((st->g_used + 1) * 2 >= st->gcap) _vc_rehash_u64(&st->glob_edge_ht, &st->gcap);
                if (hash_insert_global(st->glob_edge_ht, st->gcap - 1, pair_k + 1ULL)) {
                    st->g_used += 1;
                    _vc_ensure_ue_cap(st, st->n_ue + 1);
                    int32_t eid = st->n_ue++;
                    st->out_dst[eid] = vl;
                    st->out_next[eid] = st->out_head[ul];
                    st->out_head[ul] = eid;
                    st->in_src[eid] = ul;
                    st->in_next[eid] = st->in_head[vl];
                    st->in_head[vl] = eid;
                    st->g_deg_out[ul] += 1;
                    st->g_deg_in[vl] += 1;
                }
            }
            if (deg_causal_out != NULL) {
                uint32_t umin = (uint32_t)(ul < vl ? ul : vl);
                uint32_t umax = (uint32_t)(ul < vl ? vl : ul);
                uint64_t uk = (((uint64_t)umin) << 32) | (uint64_t)umax;
                if ((st->u_used + 1) * 2 >= st->ucap) _vc_rehash_u64(&st->undir_edge_ht, &st->ucap);
                if (hash_insert_global(st->undir_edge_ht, st->ucap - 1, uk + 1ULL)) {
                    st->u_used += 1;
                    deg_causal_out[u_raw] += 1;
                    deg_causal_out[v_raw] += 1;
                }
            }
        }
    }

    #pragma omp parallel for schedule(static) if(n_touched >= 256)
    for (int32_t t = 0; t < n_touched; ++t) {
        int32_t l = st->win_touched[t];
        st->W_v[l] += 1;
        st->sum_dout_w[l] += (double)st->win_dout[l];
        st->sum_din_w[l] += (double)st->win_din[l];
        if (st->win_tot[l] > st->max_tot_w[l]) st->max_tot_w[l] = st->win_tot[l];

        double *cb = st->c_bar + (size_t)l * C6R;
        float *row = st->r1_cur + (size_t)l * D1;
        float tot_out = 0.0f;
        float tot_in = 0.0f;
        for (int k = 0; k < 3 * num_rels; ++k) tot_out += (float)cb[k];
        for (int k = 3 * num_rels; k < C6R; ++k) tot_in += (float)cb[k];
        float tot_all = tot_out + tot_in;
        float denom = tot_all + eps;
        float ent = 0.0f;
        for (int k = 0; k < C6R; ++k) {
            float pk = (float)cb[k] / denom;
            row[k] = pk;
            ent -= pk * logf(pk + eps);
        }
        float wv = (st->W_v[l] > 0) ? (float)st->W_v[l] : 1.0f;
        float mean_win_act = tot_all / wv;
        row[C6R + 0] = log1pf(tot_out / wv);
        row[C6R + 1] = log1pf(tot_in / wv);
        row[C6R + 2] = log1pf((float)st->sum_dout_w[l] / wv);
        row[C6R + 3] = log1pf((float)st->sum_din_w[l] / wv);
        row[C6R + 4] = ent;
        row[C6R + 5] = (tot_out - tot_in) / (tot_all + eps);
        row[C6R + 6] = log1pf((float)st->max_tot_w[l] / (mean_win_act + eps));
    }
}

void vc_stream_materialize(
    void *ptr,
    int32_t n_q,
    const int32_t *query_nids,
    const int8_t *node_types,
    int32_t apply_zscore,
    const float *means_3xD,
    const float *inv_std_3xD,
    float clip_val,
    float *out_z
) {
    VCStreamState *st = (VCStreamState *)ptr;
    const int D1 = st->D1;
    const int D_TOT = st->D_TOT;
    #pragma omp parallel for schedule(dynamic, 32) if(n_q >= 64)
    for (int32_t q = 0; q < n_q; ++q) {
        int32_t nid = query_nids[q];
        int32_t l = st->node_to_local[nid];
        float tmp[221];
        float *zrow = apply_zscore ? tmp : (out_z + (size_t)q * D_TOT);
        if (l < 0) {
            memset(zrow, 0, (size_t)D_TOT * sizeof(float));
        } else {
            memcpy(zrow, st->r1_cur + (size_t)l * D1, (size_t)D1 * sizeof(float));
            float *z_out = zrow + D1;
            float *z_in = zrow + 2 * D1;
            int32_t dout = st->g_deg_out[l];
            if (dout > 0) {
                double acc[73];
                memset(acc, 0, sizeof(acc));
                for (int32_t e = st->out_head[l]; e >= 0; e = st->out_next[e]) {
                    const float *nr = st->r1_cur + (size_t)st->out_dst[e] * D1;
                    for (int k = 0; k < D1; ++k) acc[k] += (double)nr[k];
                }
                double inv = 1.0 / (double)dout;
                for (int k = 0; k < D1; ++k) z_out[k] = (float)(acc[k] * inv);
                zrow[3 * D1 + 0] = 1.0f;
            } else {
                memset(z_out, 0, (size_t)D1 * sizeof(float));
                zrow[3 * D1 + 0] = 0.0f;
            }
            int32_t din = st->g_deg_in[l];
            if (din > 0) {
                double acc[73];
                memset(acc, 0, sizeof(acc));
                for (int32_t e = st->in_head[l]; e >= 0; e = st->in_next[e]) {
                    const float *nr = st->r1_cur + (size_t)st->in_src[e] * D1;
                    for (int k = 0; k < D1; ++k) acc[k] += (double)nr[k];
                }
                double inv = 1.0 / (double)din;
                for (int k = 0; k < D1; ++k) z_in[k] = (float)(acc[k] * inv);
                zrow[3 * D1 + 1] = 1.0f;
            } else {
                memset(z_in, 0, (size_t)D1 * sizeof(float));
                zrow[3 * D1 + 1] = 0.0f;
            }
        }
        if (apply_zscore) {
            int c = (int)node_types[nid];
            if (c < 0 || c > 2) c = 0;
            const float *mu = means_3xD + (size_t)c * D_TOT;
            const float *isd = inv_std_3xD + (size_t)c * D_TOT;
            float *dst_z = out_z + (size_t)q * D_TOT;
            for (int d = 0; d < D_TOT; ++d) {
                float v = (tmp[d] - mu[d]) * isd[d];
                if (v > clip_val) v = clip_val;
                else if (v < -clip_val) v = -clip_val;
                dst_z[d] = v;
            }
        }
    }
}
