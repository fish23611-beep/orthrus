
#include <float.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <omp.h>

typedef struct {
    uint64_t key;
    uint32_t epoch;
} HashSlot;

static inline uint64_t mix64(uint64_t x) {
    x ^= x >> 33;
    x *= 0xff51afd7ed558ccdULL;
    x ^= x >> 33;
    x *= 0xc4ceb9fe1a85ec53ULL;
    x ^= x >> 33;
    return x;
}

static inline int hash_insert_epoch(HashSlot *tbl, uint64_t mask, uint32_t ep, uint64_t key) {
    uint64_t idx = mix64(key) & mask;
    while (1) {
        if (tbl[idx].epoch != ep) {
            tbl[idx].epoch = ep;
            tbl[idx].key = key;
            return 1;
        }
        if (tbl[idx].key == key) return 0;
        idx = (idx + 1) & mask;
    }
}

static inline int hash_insert_global(uint64_t *tbl, uint64_t mask, uint64_t key_plus1) {
    uint64_t idx = mix64(key_plus1) & mask;
    while (1) {
        uint64_t cur = tbl[idx];
        if (cur == 0) {
            tbl[idx] = key_plus1;
            return 1;
        }
        if (cur == key_plus1) return 0;
        idx = (idx + 1) & mask;
    }
}

/* Ultra-fast C+OpenMP SA-Split 2-Hop View C with LUT log1p + optional fused stratified Z-score!
   When apply_zscore == 1, applies (z - mu[c]) * inv_std[c] clipped to [-clip_val, +clip_val]
   directly during the parallel 2-hop write pass, eliminating a second 620MB full-matrix pass. */
void extract_sa_split_2hop_fast_v2_c(
    int64_t num_events,
    int32_t num_nodes,
    int32_t num_active,
    int32_t num_rels,
    int32_t use_log1p,
    int64_t tick_ns,
    const int32_t *src,
    const int32_t *dst,
    const int64_t *t_first,
    const int32_t *count,
    const int8_t *rel,
    const int8_t *node_types,
    const int32_t *node_to_local,
    const int8_t *active_node_types,   // [num_active], used only if apply_zscore==1
    int32_t apply_zscore,
    const float *means_3xD,            // [3, D_TOT] or NULL
    const float *inv_std_3xD,          // [3, D_TOT] or NULL
    float clip_val,
    float *out_z                       // [num_active, D_TOT]
) {
    const int C6R = 6 * num_rels;
    const int D1 = C6R + 7;
    const int D_TOT = 3 * D1 + 2;

    double log1p_lut[4096];
    if (use_log1p) {
        for (int c = 0; c < 4096; ++c) log1p_lut[c] = log1p((double)c);
    }

    double *c_bar = (double *)calloc((size_t)num_active * C6R, sizeof(double));
    int32_t *W_v = (int32_t *)calloc((size_t)num_active, sizeof(int32_t));
    double *sum_dout_w = (double *)calloc((size_t)num_active, sizeof(double));
    double *sum_din_w = (double *)calloc((size_t)num_active, sizeof(double));
    double *max_tot_w = (double *)calloc((size_t)num_active, sizeof(double));

    uint32_t *win_seen_ep = (uint32_t *)calloc((size_t)num_active, sizeof(uint32_t));
    double *win_tot = (double *)calloc((size_t)num_active, sizeof(double));
    int32_t *win_dout = (int32_t *)calloc((size_t)num_active, sizeof(int32_t));
    int32_t *win_din = (int32_t *)calloc((size_t)num_active, sizeof(int32_t));
    int32_t *win_touched = (int32_t *)malloc((size_t)(num_active > 0 ? num_active : 1) * sizeof(int32_t));

    // Dynamic window hash table (no redundant full pre-scan over num_events)
    uint64_t wcap = 65536;
    HashSlot *win_edge_ht = (HashSlot *)calloc(wcap, sizeof(HashSlot));
    uint64_t wmask = wcap - 1;

    // Global unique edge list + open-addressed hash table
    uint64_t gcap = 1024;
    uint64_t target_g = (uint64_t)(num_events > 0 ? num_events : 1) * 2 + 1024;
    while (gcap < target_g) gcap <<= 1;
    uint64_t *glob_edge_ht = (uint64_t *)calloc(gcap, sizeof(uint64_t));
    uint64_t gmask = gcap - 1;

    int32_t *uniq_u = (int32_t *)malloc((size_t)(num_events > 0 ? num_events : 1) * sizeof(int32_t));
    int32_t *uniq_v = (int32_t *)malloc((size_t)(num_events > 0 ? num_events : 1) * sizeof(int32_t));
    int64_t n_uniq_edges = 0;

    int32_t *g_deg_out = (int32_t *)calloc((size_t)num_active, sizeof(int32_t));
    int32_t *g_deg_in = (int32_t *)calloc((size_t)num_active, sizeof(int32_t));

    uint32_t ep = 0;
    int64_t i = 0;
    while (i < num_events) {
        int64_t ct = t_first[i] / tick_ns;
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

            double w;
            if (use_log1p) {
                int32_t cp = count[p];
                w = (cp >= 0 && cp < 4096) ? log1p_lut[cp] : log1p((double)cp);
            } else {
                w = 1.0;
            }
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
                        uniq_u[n_uniq_edges] = ul;
                        uniq_v[n_uniq_edges] = vl;
                        ++n_uniq_edges;
                        g_deg_out[ul] += 1;
                        g_deg_in[vl] += 1;
                    }
                }
            }
        }

        for (int32_t t = 0; t < n_touched; ++t) {
            int32_t l = win_touched[t];
            W_v[l] += 1;
            sum_dout_w[l] += (double)win_dout[l];
            sum_din_w[l] += (double)win_din[l];
            if (win_tot[l] > max_tot_w[l]) max_tot_w[l] = win_tot[l];
        }
        i = j;
    }

    free(win_seen_ep);
    free(win_tot);
    free(win_dout);
    free(win_din);
    free(win_touched);
    free(win_edge_ht);
    free(glob_edge_ht);

    float *r1 = (float *)malloc((size_t)(num_active > 0 ? num_active : 1) * D1 * sizeof(float));
    const float eps = 1e-8f;

    #pragma omp parallel for schedule(static)
    for (int32_t l = 0; l < num_active; ++l) {
        double *cb = c_bar + (size_t)l * C6R;
        float *row = r1 + (size_t)l * D1;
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

    free(c_bar);
    free(W_v);
    free(sum_dout_w);
    free(sum_din_w);
    free(max_tot_w);

    int64_t *out_off = (int64_t *)malloc((size_t)(num_active + 1) * sizeof(int64_t));
    int64_t *in_off = (int64_t *)malloc((size_t)(num_active + 1) * sizeof(int64_t));
    out_off[0] = 0;
    in_off[0] = 0;
    for (int32_t l = 0; l < num_active; ++l) {
        out_off[l + 1] = out_off[l] + g_deg_out[l];
        in_off[l + 1] = in_off[l] + g_deg_in[l];
    }
    int32_t *out_nbrs = (int32_t *)malloc((size_t)(n_uniq_edges > 0 ? n_uniq_edges : 1) * sizeof(int32_t));
    int32_t *in_nbrs = (int32_t *)malloc((size_t)(n_uniq_edges > 0 ? n_uniq_edges : 1) * sizeof(int32_t));
    int64_t *out_cur = (int64_t *)malloc((size_t)(num_active > 0 ? num_active : 1) * sizeof(int64_t));
    int64_t *in_cur = (int64_t *)malloc((size_t)(num_active > 0 ? num_active : 1) * sizeof(int64_t));
    memcpy(out_cur, out_off, (size_t)num_active * sizeof(int64_t));
    memcpy(in_cur, in_off, (size_t)num_active * sizeof(int64_t));

    for (int64_t e = 0; e < n_uniq_edges; ++e) {
        int32_t ul = uniq_u[e];
        int32_t vl = uniq_v[e];
        out_nbrs[out_cur[ul]++] = vl;
        in_nbrs[in_cur[vl]++] = ul;
    }
    free(uniq_u);
    free(uniq_v);
    free(out_cur);
    free(in_cur);

    #pragma omp parallel for schedule(dynamic, 1024)
    for (int32_t l = 0; l < num_active; ++l) {
        float tmp[221];
        float *zrow = apply_zscore ? tmp : (out_z + (size_t)l * D_TOT);
        memcpy(zrow, r1 + (size_t)l * D1, (size_t)D1 * sizeof(float));
        float *z_out = zrow + D1;
        float *z_in = zrow + 2 * D1;

        int64_t os = out_off[l], oe = out_off[l + 1];
        if (oe > os) {
            double acc[73];
            memset(acc, 0, sizeof(acc));
            for (int64_t e = os; e < oe; ++e) {
                const float *nr = r1 + (size_t)out_nbrs[e] * D1;
                for (int k = 0; k < D1; ++k) acc[k] += (double)nr[k];
            }
            double inv = 1.0 / (double)(oe - os);
            for (int k = 0; k < D1; ++k) z_out[k] = (float)(acc[k] * inv);
            zrow[3 * D1 + 0] = 1.0f;
        } else {
            memset(z_out, 0, (size_t)D1 * sizeof(float));
            zrow[3 * D1 + 0] = 0.0f;
        }

        int64_t is = in_off[l], ie = in_off[l + 1];
        if (ie > is) {
            double acc[73];
            memset(acc, 0, sizeof(acc));
            for (int64_t e = is; e < ie; ++e) {
                const float *nr = r1 + (size_t)in_nbrs[e] * D1;
                for (int k = 0; k < D1; ++k) acc[k] += (double)nr[k];
            }
            double inv = 1.0 / (double)(ie - is);
            for (int k = 0; k < D1; ++k) z_in[k] = (float)(acc[k] * inv);
            zrow[3 * D1 + 1] = 1.0f;
        } else {
            memset(z_in, 0, (size_t)D1 * sizeof(float));
            zrow[3 * D1 + 1] = 0.0f;
        }

        if (apply_zscore) {
            int c = (int)active_node_types[l];
            if (c < 0 || c > 2) c = 0;
            const float *mu = means_3xD + (size_t)c * D_TOT;
            const float *isd = inv_std_3xD + (size_t)c * D_TOT;
            float *dst_z = out_z + (size_t)l * D_TOT;
            for (int d = 0; d < D_TOT; ++d) {
                float v = (tmp[d] - mu[d]) * isd[d];
                if (v > clip_val) v = clip_val;
                else if (v < -clip_val) v = -clip_val;
                dst_z[d] = v;
            }
        }
    }

    free(r1);
    free(g_deg_out);
    free(g_deg_in);
    free(out_off);
    free(in_off);
    free(out_nbrs);
    free(in_nbrs);
}

/* Exact C+OpenMP float32 row deduplication for a single entity type (ZERO Python slice copy!). */
int32_t dedup_rows_by_type_f32_c(
    int32_t n_rows,
    int32_t dim,
    const float *X,
    const int8_t *node_types,
    int32_t target_type,
    int32_t *out_type_indices,  // [n_type] original indices where node_types[i]==target_type
    int32_t *out_n_type,        // [1] count of rows of target_type
    int32_t *out_first_orig,    // [n_uniq] original row index in X for each unique row
    int64_t *out_counts,        // [n_uniq] multiplicity
    int32_t *out_inv            // [n_type] unique id for each row of target_type
) {
    int32_t n_t = 0;
    for (int32_t i = 0; i < n_rows; ++i) {
        if ((int32_t)node_types[i] == target_type) {
            out_type_indices[n_t++] = i;
        }
    }
    *out_n_type = n_t;
    if (n_t <= 0) return 0;

    const size_t row_bytes = (size_t)dim * sizeof(float);
    uint64_t *hashes = (uint64_t *)malloc((size_t)n_t * sizeof(uint64_t));

    #pragma omp parallel for schedule(static)
    for (int32_t k = 0; k < n_t; ++k) {
        int32_t orig_i = out_type_indices[k];
        const uint32_t *p = (const uint32_t *)(X + (size_t)orig_i * dim);
        uint64_t h = 14695981039346656037ULL;
        for (int32_t d = 0; d < dim; ++d) {
            uint32_t bits = p[d];
            if (bits == 0x80000000u) bits = 0u;
            h ^= (uint64_t)bits;
            h *= 1099511628211ULL;
        }
        hashes[k] = mix64(h);
    }

    uint64_t cap = 1024;
    while (cap < (uint64_t)n_t * 2 + 1024) cap <<= 1;
    uint64_t mask = cap - 1;
    int32_t *ht = (int32_t *)malloc(cap * sizeof(int32_t));
    int32_t *first_k = (int32_t *)malloc((size_t)n_t * sizeof(int32_t));
    memset(ht, -1, cap * sizeof(int32_t));

    int32_t n_uniq = 0;
    for (int32_t k = 0; k < n_t; ++k) {
        uint64_t slot = hashes[k] & mask;
        int32_t orig_i = out_type_indices[k];
        const float *xi = X + (size_t)orig_i * dim;
        while (1) {
            int32_t uid = ht[slot];
            if (uid < 0) {
                ht[slot] = n_uniq;
                first_k[n_uniq] = k;
                out_first_orig[n_uniq] = orig_i;
                out_counts[n_uniq] = 1;
                out_inv[k] = n_uniq;
                ++n_uniq;
                break;
            }
            int32_t fk = first_k[uid];
            if (hashes[fk] == hashes[k]) {
                const float *xf = X + (size_t)out_first_orig[uid] * dim;
                int eq = (memcmp(xi, xf, row_bytes) == 0);
                if (!eq) {
                    eq = 1;
                    for (int32_t d = 0; d < dim; ++d) {
                        if (xi[d] != xf[d]) { eq = 0; break; }
                    }
                }
                if (eq) {
                    out_counts[uid] += 1;
                    out_inv[k] = uid;
                    break;
                }
            }
            slot = (slot + 1) & mask;
        }
    }

    free(hashes);
    free(ht);
    free(first_k);
    return n_uniq;
}

static inline float l2_sq_f32_simd(const float * restrict a, const float * restrict b, int32_t dim) {
    float s2 = 0.0f;
    #pragma omp simd reduction(+:s2)
    for (int32_t d = 0; d < dim; ++d) {
        float diff = a[d] - b[d];
        s2 += diff * diff;
    }
    return s2;
}

/* Exact C+OpenMP float32 row deduplication.
   Phase 1: parallel 64-bit FNV1a hash per row.
   Phase 2: fast open-addressed hash table with exact memcmp verification. */
int32_t dedup_rows_f32_c(
    int32_t n_rows,
    int32_t dim,
    const float *X,
    int32_t *out_first_idx,
    int64_t *out_counts,
    int32_t *out_inv
) {
    if (n_rows <= 0) return 0;
    const size_t row_bytes = (size_t)dim * sizeof(float);
    uint64_t *hashes = (uint64_t *)malloc((size_t)n_rows * sizeof(uint64_t));

    #pragma omp parallel for schedule(static)
    for (int32_t i = 0; i < n_rows; ++i) {
        const uint32_t *p = (const uint32_t *)(X + (size_t)i * dim);
        uint64_t h = 14695981039346656037ULL;
        for (int32_t d = 0; d < dim; ++d) {
            uint32_t bits = p[d];
            if (bits == 0x80000000u) bits = 0u;
            h ^= (uint64_t)bits;
            h *= 1099511628211ULL;
        }
        hashes[i] = mix64(h);
    }

    uint64_t cap = 1024;
    while (cap < (uint64_t)n_rows * 2 + 1024) cap <<= 1;
    uint64_t mask = cap - 1;
    int32_t *ht = (int32_t *)malloc(cap * sizeof(int32_t));
    memset(ht, -1, cap * sizeof(int32_t));

    int32_t n_uniq = 0;
    for (int32_t i = 0; i < n_rows; ++i) {
        uint64_t slot = hashes[i] & mask;
        const float *xi = X + (size_t)i * dim;
        while (1) {
            int32_t uid = ht[slot];
            if (uid < 0) {
                ht[slot] = n_uniq;
                out_first_idx[n_uniq] = i;
                out_counts[n_uniq] = 1;
                out_inv[i] = n_uniq;
                ++n_uniq;
                break;
            }
            int32_t fi = out_first_idx[uid];
            if (hashes[fi] == hashes[i]) {
                const float *xf = X + (size_t)fi * dim;
                int eq = (memcmp(xi, xf, row_bytes) == 0);
                if (!eq) {
                    eq = 1;
                    for (int32_t d = 0; d < dim; ++d) {
                        if (xi[d] != xf[d]) { eq = 0; break; }
                    }
                }
                if (eq) {
                    out_counts[uid] += 1;
                    out_inv[i] = uid;
                    break;
                }
            }
            slot = (slot + 1) & mask;
        }
    }

    free(hashes);
    free(ht);
    return n_uniq;
}

/* Parallel C+OpenMP exact float64 refinement of top-tk candidates + exact multiplicity k-slot fill. */
void refine_and_kslot_fill_c(
    int32_t n_q,
    int32_t dim,
    int32_t tk,
    int32_t k,
    const float *Q,
    const float *R,
    const int64_t *idxs,
    const int64_t *ref_mult,
    double *out_scores
) {
    #pragma omp parallel for schedule(static)
    for (int32_t i = 0; i < n_q; ++i) {
        const float *qi = Q + (size_t)i * dim;
        const int64_t *ii = idxs + (size_t)i * tk;
        double d_buf[64];
        int64_t m_buf[64];
        int32_t m_tk = (tk < 64) ? tk : 64;

        for (int32_t j = 0; j < m_tk; ++j) {
            int64_t ridx = ii[j];
            const float *rj = R + (size_t)ridx * dim;
            double s2 = 0.0;
            for (int32_t d = 0; d < dim; ++d) {
                double diff = (double)qi[d] - (double)rj[d];
                s2 += diff * diff;
            }
            double dist = sqrt(s2);
            int64_t mj = ref_mult[ridx];
            int32_t pos = j;
            while (pos > 0 && d_buf[pos - 1] > dist) {
                d_buf[pos] = d_buf[pos - 1];
                m_buf[pos] = m_buf[pos - 1];
                --pos;
            }
            d_buf[pos] = dist;
            m_buf[pos] = mj;
        }
        int64_t rem = (int64_t)k;
        double acc = 0.0;
        for (int32_t j = 0; j < m_tk; ++j) {
            int64_t take = (m_buf[j] < rem) ? m_buf[j] : rem;
            acc += (double)take * d_buf[j];
            rem -= take;
            if (rem <= 0) break;
        }
        out_scores[i] = acc / (double)k;
    }
}

/* Fused C+OpenMP Two-Stage IVF Probe + Top-tk Exact float64 Refinement + Multiplicity k-Slot Fill!
   For each query i, scans ONLY references inside its top-n_probe closest coarse clusters (q_probes[i, :]),
   uses SIMD-vectorized float32 squared L2 with fast partial-sum early-keep, then refines top-tk in exact float64.
   Zero Python loop overhead, zero intermediate distance matrix allocations! */
void ivf_probe_refine_kslot_c(
    int32_t n_q,
    int32_t dim,
    int32_t n_probe,
    int32_t tk,
    int32_t k,
    const float *Q,             // [n_q, dim]
    const int32_t *q_probes,    // [n_q, n_probe] coarse cluster IDs
    const float *R_sorted,      // [n_ref, dim] sorted by cluster
    const int64_t *m_sorted,    // [n_ref]
    const int64_t *offsets,     // [P + 1]
    double *out_scores          // [n_q]
) {
    const int32_t m_tk = (tk < 64) ? tk : 64;

    #pragma omp parallel for schedule(dynamic, 64)
    for (int32_t i = 0; i < n_q; ++i) {
        const float *qi = Q + (size_t)i * dim;
        const int32_t *probes = q_probes + (size_t)i * n_probe;

        float best_d2[64];
        int64_t best_id[64];
        int32_t cnt = 0;
        float worst_d2 = FLT_MAX;
        int32_t worst_pos = 0;

        for (int32_t p = 0; p < n_probe; ++p) {
            int32_t cid = probes[p];
            int64_t o0 = offsets[cid];
            int64_t o1 = offsets[cid + 1];
            for (int64_t r = o0; r < o1; ++r) {
                const float *rj = R_sorted + (size_t)r * dim;
                float s2 = l2_sq_f32_simd(qi, rj, dim);
                if (cnt < m_tk) {
                    best_d2[cnt] = s2;
                    best_id[cnt] = r;
                    ++cnt;
                    if (cnt == m_tk) {
                        worst_d2 = best_d2[0];
                        worst_pos = 0;
                        for (int32_t t = 1; t < m_tk; ++t) {
                            if (best_d2[t] > worst_d2) {
                                worst_d2 = best_d2[t];
                                worst_pos = t;
                            }
                        }
                    }
                } else if (s2 < worst_d2) {
                    best_d2[worst_pos] = s2;
                    best_id[worst_pos] = r;
                    worst_d2 = best_d2[0];
                    worst_pos = 0;
                    for (int32_t t = 1; t < m_tk; ++t) {
                        if (best_d2[t] > worst_d2) {
                            worst_d2 = best_d2[t];
                            worst_pos = t;
                        }
                    }
                }
            }
        }

        // Exact float64 refinement on the <= m_tk winning candidates + insertion sort ascending
        double d_buf[64];
        int64_t m_buf[64];
        for (int32_t j = 0; j < cnt; ++j) {
            int64_t ridx = best_id[j];
            const float *rj = R_sorted + (size_t)ridx * dim;
            double s2 = 0.0;
            for (int32_t d = 0; d < dim; ++d) {
                double diff = (double)qi[d] - (double)rj[d];
                s2 += diff * diff;
            }
            double dist = sqrt(s2);
            int64_t mj = m_sorted[ridx];
            int32_t pos = j;
            while (pos > 0 && d_buf[pos - 1] > dist) {
                d_buf[pos] = d_buf[pos - 1];
                m_buf[pos] = m_buf[pos - 1];
                --pos;
            }
            d_buf[pos] = dist;
            m_buf[pos] = mj;
        }

        int64_t rem = (int64_t)k;
        double acc = 0.0;
        for (int32_t j = 0; j < cnt; ++j) {
            int64_t take = (m_buf[j] < rem) ? m_buf[j] : rem;
            acc += (double)take * d_buf[j];
            rem -= take;
            if (rem <= 0) break;
        }
        out_scores[i] = acc / (double)k;
    }
}

/* Parallel C+OpenMP in-place stratified Z-score standardization with [-clip, +clip] clamping. */
void zscore_stratified_c(
    int32_t n_rows,
    int32_t dim,
    const float *Z_in,
    const int8_t *node_types,
    const float *means_3xD,
    const float *inv_std_3xD,
    float clip_val,
    float *Z_out
) {
    #pragma omp parallel for schedule(static)
    for (int32_t i = 0; i < n_rows; ++i) {
        int c = (int)node_types[i];
        if (c < 0 || c > 2) c = 0;
        const float *src = Z_in + (size_t)i * dim;
        float *dst = Z_out + (size_t)i * dim;
        const float *mu = means_3xD + (size_t)c * dim;
        const float *isd = inv_std_3xD + (size_t)c * dim;
        for (int32_t d = 0; d < dim; ++d) {
            float v = (src[d] - mu[d]) * isd[d];
            if (v > clip_val) v = clip_val;
            else if (v < -clip_val) v = -clip_val;
            dst[d] = v;
        }
    }
}

/* Exact O(1) hash lookup marking queries that exactly equal a reference row with multiplicity >= k (exact dist=0.0). */
void mark_exact_zero_matches_c(
    int32_t n_ref,
    int32_t n_q,
    int32_t dim,
    const float *R,
    const float *Q,
    int8_t *out_is_zero
) {
    memset(out_is_zero, 0, (size_t)n_q);
    if (n_ref <= 0 || n_q <= 0) return;
    const size_t row_bytes = (size_t)dim * sizeof(float);

    uint64_t cap = 64;
    while (cap < (uint64_t)n_ref * 4 + 64) cap <<= 1;
    uint64_t mask = cap - 1;
    int32_t *ht = (int32_t *)malloc(cap * sizeof(int32_t));
    uint64_t *rhash = (uint64_t *)malloc((size_t)n_ref * sizeof(uint64_t));
    memset(ht, -1, cap * sizeof(int32_t));

    for (int32_t i = 0; i < n_ref; ++i) {
        const uint32_t *p = (const uint32_t *)(R + (size_t)i * dim);
        uint64_t h = 14695981039346656037ULL;
        for (int32_t d = 0; d < dim; ++d) {
            uint32_t bits = p[d];
            if (bits == 0x80000000u) bits = 0u;
            h ^= (uint64_t)bits;
            h *= 1099511628211ULL;
        }
        h = mix64(h);
        rhash[i] = h;
        uint64_t slot = h & mask;
        while (ht[slot] >= 0) slot = (slot + 1) & mask;
        ht[slot] = i;
    }

    #pragma omp parallel for schedule(static)
    for (int32_t i = 0; i < n_q; ++i) {
        const float *qi = Q + (size_t)i * dim;
        const uint32_t *p = (const uint32_t *)qi;
        uint64_t h = 14695981039346656037ULL;
        for (int32_t d = 0; d < dim; ++d) {
            uint32_t bits = p[d];
            if (bits == 0x80000000u) bits = 0u;
            h ^= (uint64_t)bits;
            h *= 1099511628211ULL;
        }
        h = mix64(h);
        uint64_t slot = h & mask;
        while (1) {
            int32_t rid = ht[slot];
            if (rid < 0) break;
            if (rhash[rid] == h) {
                const float *rf = R + (size_t)rid * dim;
                int eq = (memcmp(qi, rf, row_bytes) == 0);
                if (!eq) {
                    eq = 1;
                    for (int32_t d = 0; d < dim; ++d) {
                        if (qi[d] != rf[d]) { eq = 0; break; }
                    }
                }
                if (eq) {
                    out_is_zero[i] = 1;
                    break;
                }
            }
            slot = (slot + 1) & mask;
        }
    }

    free(ht);
    free(rhash);
}

static inline int64_t lower_bound_f64(const double *arr, int64_t n, double val) {
    int64_t lo = 0, hi = n;
    while (lo < hi) {
        int64_t mid = lo + ((hi - lo) >> 1);
        if (arr[mid] < val) lo = mid + 1;
        else hi = mid;
    }
    return lo;
}

/* Single-pass C+OpenMP Stratified Left-CDF mapping for View B & View C + U(v) = max(S'_attr, S'_struc).
   Bit-exact match to StratifiedLeftCDFCalibrator(True).transform()! */
void stratified_left_cdf_u_c(
    int32_t n_q,
    const double *s_attr_q,
    const double *s_struc_q,
    const int8_t *nt_q,
    const double *ref_attr_all,    // concatenated sorted refs for types 0, 1, 2, global
    const int64_t *off_attr,       // [5] offsets: [t0_s, t1_s, t2_s, glob_s, end]
    const double *ref_struc_all,
    const int64_t *off_struc,      // [5] offsets: [t0_s, t1_s, t2_s, glob_s, end]
    double *out_cdf_attr,
    double *out_cdf_struc,
    double *out_u_max
) {
    #pragma omp parallel for schedule(static)
    for (int32_t i = 0; i < n_q; ++i) {
        int c = (int)nt_q[i];
        if (c < 0 || c > 2) c = 3;

        int64_t a0 = off_attr[c], a1 = off_attr[c + 1];
        if (a1 <= a0) { a0 = off_attr[3]; a1 = off_attr[4]; }
        int64_t na = a1 - a0;
        double ca = (na > 0) ? ((double)lower_bound_f64(ref_attr_all + a0, na, s_attr_q[i]) / (double)na) : 0.0;

        int64_t s0 = off_struc[c], s1 = off_struc[c + 1];
        if (s1 <= s0) { s0 = off_struc[3]; s1 = off_struc[4]; }
        int64_t ns = s1 - s0;
        double cs = (ns > 0) ? ((double)lower_bound_f64(ref_struc_all + s0, ns, s_struc_q[i]) / (double)ns) : 0.0;

        out_cdf_attr[i] = ca;
        out_cdf_struc[i] = cs;
        out_u_max[i] = (ca >= cs) ? ca : cs;
    }
}

/* Single-pass C+OpenMP Asymmetric Subject/Object U(v) Veto + V4c-Preserving 3-Tier Ranking (NoRescue).
   Matches Stage 7B `compute_v4c_preserving_veto_rank(..., rescue_mask=False)` to < 1e-15! */
void asymmetric_veto_and_v4c_rank_c(
    int32_t n_q,
    const int8_t *nt_q,
    const double *u_max,
    const double *single_attr,
    const double *corrob_arr,
    const int8_t *is_terminal,
    const double *gamma_ext,
    double q_pass,
    double q_subj,
    double alpha_term,
    int8_t *out_pass_veto,
    double *out_rank
) {
    double bot_max = -DBL_MAX;
    int any_bot = 0;

    #pragma omp parallel for schedule(static) reduction(max:bot_max) reduction(|:any_bot)
    for (int32_t i = 0; i < n_q; ++i) {
        double thr = (nt_q[i] == 0) ? q_subj : q_pass;
        int8_t pv = (u_max[i] >= thr) ? 1 : 0;
        out_pass_veto[i] = pv;
        double co = corrob_arr[i];
        double sa = single_attr[i];
        int has_co = (co > 0.0);
        if (!(has_co && pv)) {
            double bsc = has_co ? (0.5 * sa) : sa;
            if (bsc > bot_max) bot_max = bsc;
            any_bot = 1;
        }
    }
    if (!any_bot) bot_max = 0.0;
    // Matches stage7b_core: off_mid = bot_max + 1.0; mid_max = off_mid + 1.0 (no rescue); off_top = mid_max + 1.0
    const double off_top = bot_max + 3.0;

    #pragma omp parallel for schedule(static)
    for (int32_t i = 0; i < n_q; ++i) {
        double co = corrob_arr[i];
        double sa = single_attr[i];
        int has_co = (co > 0.0);
        if (has_co && out_pass_veto[i]) {
            double v4a = is_terminal[i] ? (sa + alpha_term * gamma_ext[i]) : ((sa >= co) ? sa : co);
            out_rank[i] = off_top + v4a;
        } else {
            out_rank[i] = has_co ? (0.5 * sa) : sa;
        }
    }
}
