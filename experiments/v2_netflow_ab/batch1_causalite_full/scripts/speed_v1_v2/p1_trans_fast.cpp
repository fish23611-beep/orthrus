// Bit-exact C++17 OpenMP accelerators for CausaLite-Trans inference:
//   1. fast_assemble_trans_batch: packs all 22 int64 indices + 32 float32 continuous features
//      for a batch of EventHistCompact rows in 1 OpenMP pass (zero per-column NumPy allocs).
//   2. fast_combine_tail_scores: 2-level L2-cache coarse-pivot empirical upper-tail calibration
//      and head combination (exact mirror of recover_frozen_scores._combine_all_outputs with oof_blocks=0).
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>

namespace {

// Fixed 48-byte struct identical to struct_hist_kernel.cpp::EventHistCompact
struct EventHistCompact {
    int32_t src_subj_last_in_dir;
    int32_t src_obj_writer_role;
    int32_t src_obj_writer_in_dir;
    int32_t dst_subj_last_in_dir;
    int32_t dst_obj_writer_role;
    uint16_t src_to_dst_dir_c;
    uint16_t src_dt_in_log16;
    uint16_t src_n_in_log16;
    uint16_t src_n_out_log16;
    uint16_t src_obj_age_log16;
    uint16_t dst_obj_age_log16;
    uint16_t dst_obj_consumers;
    uint16_t flags;
    int8_t src_subj_last_in_rel;
    int8_t src_subj_last_in_ptype;
    int8_t dst_subj_last_in_rel;
    int8_t dst_subj_last_in_ptype;
    int8_t src_obj_writer_in_rel;
    int8_t src_obj_writer_in_ptype;
    int8_t src_obj_write_dir_class;
    int8_t dst_obj_write_dir_class;
    int8_t y_head2_trans;
    int8_t y_head3_dir_class;
    int8_t y_head4_consume_rel;
    uint8_t src_n_dirs_read_q16;
};
static_assert(sizeof(EventHistCompact) == 48, "EventHistCompact must be 48 bytes");

// Exact IEEE-754 binary16 -> binary32 conversion (bit-exact across all 65,536 values!)
static inline float f16_to_f32(uint16_t h) noexcept {
    uint32_t sign = (static_cast<uint32_t>(h & 0x8000u)) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t out;
    if (exp == 0) {
        if (mant == 0) {
            out = sign;
        } else {
            // Subnormal binary16 -> normal binary32
            exp = 1;
            while ((mant & 0x0400u) == 0) {
                mant <<= 1;
                --exp;
            }
            mant &= 0x03FFu;
            uint32_t f_exp = exp + (127 - 15);
            out = sign | (f_exp << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        // Inf or NaN (preserve quiet/payload bits matching NumPy)
        out = sign | 0x7F800000u | (mant << 13);
    } else {
        uint32_t f_exp = exp + (127 - 15);
        out = sign | (f_exp << 23) | (mant << 13);
    }
    float f;
    std::memcpy(&f, &out, sizeof(f));
    return f;
}

static inline int32_t clip_i32(int32_t v, int32_t lo, int32_t hi) noexcept {
    return (v < lo) ? lo : ((v > hi) ? hi : v);
}

static inline float fast_tail_one(
    const float* ref,
    int64_t n_ref,
    const float* coarse,
    int32_t n_coarse,
    int64_t step,
    double den,
    float val
) noexcept {
    int32_t b = static_cast<int32_t>(std::lower_bound(coarse, coarse + n_coarse, val) - coarse);
    int64_t lo = (b == 0) ? 0 : static_cast<int64_t>(b - 1) * step;
    int64_t hi = (b >= n_coarse) ? n_ref : std::min<int64_t>(static_cast<int64_t>(b) * step + 1, n_ref);
    int64_t idx = static_cast<int64_t>(std::lower_bound(ref + lo, ref + hi, val) - ref);
    double cnt_ge = static_cast<double>(n_ref - idx);
    return static_cast<float>(-std::log((1.0 + cnt_ge) / den));
}

}  // namespace

extern "C" {

void test_f16_table(float* out_65536) {
    for (uint32_t i = 0; i < 65536u; ++i) {
        out_65536[i] = f16_to_f32(static_cast<uint16_t>(i));
    }
}

void fast_assemble_trans_batch(
    int64_t n,
    const void* hist_ptr,
    const int32_t* agg_row,
    const int32_t* pair_local,
    const int32_t* agg_src,
    const int32_t* agg_dst,
    const int8_t* agg_rel,
    const int8_t* node_types,
    const int32_t* node_role_v,
    const int32_t* node_dir_v,
    const int32_t* node_cat_v,
    const int32_t* dir_train_vocab,
    int32_t n_dirs_t,
    const int32_t* role_train_vocab,
    int32_t n_roles_t,
    const uint16_t* pair_hsd,  // shape [n_pairs, 128] float16 bits (optional: may be nullptr)
    int32_t* out_i32,          // shape [n, 22]
    float* out_cont,           // shape [n, 32] (h1: 0..18, h23: 18..24, h4: 24..32)
    uint16_t* out_hsd,         // shape [n, 128] float16 bits (written if pair_hsd && out_hsd)
    int32_t num_threads
) {
    const auto* hs = static_cast<const EventHistCompact*>(hist_ptr);
    const bool copy_hsd = (pair_hsd != nullptr && out_hsd != nullptr && pair_local != nullptr);
    const bool use_par = (n >= 4096 && num_threads > 1);
    #pragma omp parallel for schedule(static) num_threads(num_threads) if(use_par)
    for (int64_t i = 0; i < n; ++i) {
        const EventHistCompact& h = hs[i];
        int32_t ar = agg_row[i];
        int32_t src = agg_src[ar];
        int32_t dst = agg_dst[ar];
        int8_t rel = agg_rel[ar];

        if (copy_hsd) {
            int64_t pl = static_cast<int64_t>(pair_local[i]);
            std::memcpy(out_hsd + i * 128, pair_hsd + pl * 128, 128 * sizeof(uint16_t));
        }

        uint16_t fl = h.flags;
        float f_b0 = (fl & 1u) ? 1.0f : 0.0f;
        float f_b1 = (fl & 2u) ? 1.0f : 0.0f;
        float f_b2 = (fl & 4u) ? 1.0f : 0.0f;
        float f_b3 = (fl & 8u) ? 1.0f : 0.0f;
        float f_b4 = (fl & 16u) ? 1.0f : 0.0f;
        float f_b5 = (fl & 32u) ? 1.0f : 0.0f;
        float f_b6 = (fl & 64u) ? 1.0f : 0.0f;
        float f_b7 = (fl & 128u) ? 1.0f : 0.0f;
        float f_b10 = (fl & 1024u) ? 1.0f : 0.0f;
        float f_b11 = (fl & 2048u) ? 1.0f : 0.0f;

        float s_dt = f16_to_f32(h.src_dt_in_log16);
        float s_nin = f16_to_f32(h.src_n_in_log16);
        float s_nout = f16_to_f32(h.src_n_out_log16);
        float s_age = f16_to_f32(h.src_obj_age_log16);
        float d_age = f16_to_f32(h.dst_obj_age_log16);
        float d_cons = std::log1p(static_cast<float>(h.dst_obj_consumers));
        float s_dr_log = static_cast<float>(h.src_n_dirs_read_q16) * (1.0f / 16.0f);
        float c_log = std::log1p(static_cast<float>(h.src_to_dst_dir_c));

        float* c = out_cont + i * 32;
        // h1_cont (18)
        c[0] = c_log;  c[1] = s_dt;  c[2] = s_nin; c[3] = s_nout;
        c[4] = s_age;  c[5] = d_age; c[6] = d_cons; c[7] = s_dr_log;
        c[8] = f_b0;   c[9] = f_b1;  c[10] = f_b2; c[11] = f_b3;
        c[12] = f_b4;  c[13] = f_b5; c[14] = f_b6; c[15] = f_b7;
        c[16] = f_b10; c[17] = f_b11;
        // h23_cont (6)
        c[18] = s_dt;  c[19] = s_nin; c[20] = s_nout;
        c[21] = s_age; c[22] = s_dr_log; c[23] = f_b0;
        // h4_cont (8)
        c[24] = s_age; c[25] = s_dt;  c[26] = s_nin; c[27] = s_nout;
        c[28] = f_b2;  c[29] = f_b3;  c[30] = f_b6;  c[31] = f_b11;

        auto map_dir = [&](int32_t v) -> int32_t {
            int32_t idx = (v >= 0 && v < n_dirs_t) ? v : 0;
            return dir_train_vocab[idx];
        };
        auto map_role = [&](int32_t v) -> int32_t {
            int32_t idx = (v >= 0 && v < n_roles_t) ? v : 0;
            return role_train_vocab[idx];
        };

        int32_t* idx_out = out_i32 + i * 22;
        idx_out[0] = clip_i32(static_cast<int32_t>(h.src_subj_last_in_rel) + 1, 0, 10);
        idx_out[1] = clip_i32(static_cast<int32_t>(h.src_subj_last_in_ptype) + 1, 0, 3);
        idx_out[2] = map_dir(h.src_subj_last_in_dir);
        idx_out[3] = clip_i32(static_cast<int32_t>(h.dst_subj_last_in_rel) + 1, 0, 10);
        idx_out[4] = clip_i32(static_cast<int32_t>(h.dst_subj_last_in_ptype) + 1, 0, 3);
        idx_out[5] = map_dir(h.dst_subj_last_in_dir);
        idx_out[6] = map_role(h.src_obj_writer_role);
        idx_out[7] = clip_i32(static_cast<int32_t>(h.src_obj_writer_in_rel) + 1, 0, 10);
        idx_out[8] = clip_i32(static_cast<int32_t>(h.src_obj_writer_in_ptype) + 1, 0, 3);
        idx_out[9] = map_dir(h.src_obj_writer_in_dir);
        idx_out[10] = clip_i32(static_cast<int32_t>(h.src_obj_write_dir_class) + 1, 0, 3);
        idx_out[11] = map_role(h.dst_obj_writer_role);
        idx_out[12] = clip_i32(static_cast<int32_t>(h.dst_obj_write_dir_class) + 1, 0, 3);
        idx_out[13] = node_role_v[src];
        idx_out[14] = clip_i32(static_cast<int32_t>(node_types[src]), 0, 3);
        idx_out[15] = node_dir_v[src];
        idx_out[16] = node_cat_v[src];
        idx_out[17] = static_cast<int32_t>(rel);
        idx_out[18] = static_cast<int32_t>(h.y_head2_trans);
        idx_out[19] = static_cast<int32_t>(h.y_head3_dir_class);
        int32_t y4a = static_cast<int32_t>(h.y_head4_consume_rel);
        idx_out[20] = y4a;
        idx_out[21] = (y4a >= 0) ? node_role_v[dst] : -1;
    }
}

void fast_ref_build_coarse_f32(
    const float* sorted_ref,
    int64_t n_ref,
    int32_t n_coarse,
    int64_t step,
    float* coarse_vals
) {
    for (int32_t b = 0; b < n_coarse; ++b) {
        int64_t idx = static_cast<int64_t>(b) * step;
        if (idx >= n_ref) idx = n_ref - 1;
        coarse_vals[b] = sorted_ref[idx];
    }
}

void fast_combine_tail_scores(
    int64_t n,
    const float* x1,
    const float* x2,
    const float* x3,
    const float* x4a,
    const float* x4b,
    const float* u_fb,  // may be nullptr if x1 is always finite
    const float* r1, int64_t n1, const float* c1, int32_t nc1, int64_t s1,
    const float* r2, int64_t n2, const float* c2, int32_t nc2, int64_t s2,
    const float* r3, int64_t n3, const float* c3, int32_t nc3, int64_t s3,
    const float* r4a, int64_t n4a, const float* c4a, int32_t nc4a, int64_t s4a,
    const float* r4b, int64_t n4b, const float* c4b, int32_t nc4b, int64_t s4b,
    const float* rfb, int64_t nfb, const float* cfb, int32_t ncfb, int64_t sfb,
    float* out_str,
    float* out_ctx,
    uint8_t* out_cmask,
    int32_t num_threads
) {
    const double den1 = 1.0 + static_cast<double>(n1);
    const double den2 = 1.0 + static_cast<double>(n2);
    const double den3 = 1.0 + static_cast<double>(n3);
    const double den4a = 1.0 + static_cast<double>(n4a);
    const double den4b = 1.0 + static_cast<double>(n4b);
    const double denfb = 1.0 + static_cast<double>(nfb);

    const bool use_par = (n >= 8192 && num_threads > 1);
    #pragma omp parallel for schedule(static) num_threads(num_threads) if(use_par)
    for (int64_t i = 0; i < n; ++i) {
        double ctx_sum = 0.0;
        int32_t ctx_cnt = 0;
        uint8_t cm = 0;

        float v2 = x2[i];
        if (std::isfinite(v2)) {
            float t2 = fast_tail_one(r2, n2, c2, nc2, s2, den2, v2);
            ctx_sum += static_cast<double>(t2);
            ctx_cnt += 1;
            cm |= 1u;
        }
        float v3 = x3[i];
        if (std::isfinite(v3)) {
            float t3 = fast_tail_one(r3, n3, c3, nc3, s3, den3, v3);
            ctx_sum += static_cast<double>(t3);
            ctx_cnt += 1;
            cm |= 2u;
        }
        float v4a = x4a[i];
        float v4b = x4b[i];
        if (std::isfinite(v4a) && std::isfinite(v4b)) {
            float t4a = fast_tail_one(r4a, n4a, c4a, nc4a, s4a, den4a, v4a);
            float t4b = fast_tail_one(r4b, n4b, c4b, nc4b, s4b, den4b, v4b);
            float t4 = 0.5f * (t4a + t4b);
            ctx_sum += static_cast<double>(t4);
            ctx_cnt += 1;
            cm |= 4u;
        }

        out_cmask[i] = cm;
        out_ctx[i] = (ctx_cnt > 0) ? static_cast<float>(ctx_sum / static_cast<double>(ctx_cnt)) : 0.0f;

        double tot = ctx_sum;
        int32_t cnt = ctx_cnt;
        float v1 = x1[i];
        if (std::isfinite(v1)) {
            float t1 = fast_tail_one(r1, n1, c1, nc1, s1, den1, v1);
            tot += static_cast<double>(t1);
            cnt += 1;
        }
        if (cnt > 0) {
            out_str[i] = static_cast<float>(tot / static_cast<double>(cnt));
        } else if (u_fb && rfb && nfb > 0) {
            out_str[i] = fast_tail_one(rfb, nfb, cfb, ncfb, sfb, denfb, u_fb[i]);
        } else {
            out_str[i] = 0.0f;
        }
    }
}

}  // extern "C"
