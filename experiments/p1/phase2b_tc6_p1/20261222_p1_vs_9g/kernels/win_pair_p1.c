
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

static inline uint16_t f32_to_f16(float x) {
    uint32_t bits;
    memcpy(&bits, &x, sizeof(bits));
    uint32_t sign = (bits >> 16) & 0x8000u;
    int32_t exp = (int32_t)((bits >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = bits & 0x007FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return (uint16_t)sign;
        mant = (mant | 0x00800000u) >> (1 - exp);
        return (uint16_t)(sign | ((mant + 0x00001000u) >> 13));
    } else if (exp >= 31) {
        return (uint16_t)(sign | 0x7C00u);
    }
    return (uint16_t)(sign | ((uint32_t)exp << 10) | ((mant + 0x00001000u) >> 13));
}

typedef struct {
    float decayed[30];
    float peer_ema[64];
    float peer_wsum;
    int64_t last_t;
    int8_t prev_stage;
    int8_t seen;
} NodeStateV2;

static const double LOG1P_DAY = 11.366754533489012;

static inline void read_node_state(
    const NodeStateV2 *st,
    int64_t t_eval,
    uint16_t *out_cont,
    int8_t *out_pstage,
    uint16_t *out_ema
) {
    if (!st->seen) {
        memset(out_cont, 0, 32 * sizeof(uint16_t));
        *out_pstage = 0;
        memset(out_ema, 0, 64 * sizeof(uint16_t));
        return;
    }
    double dt_sec = (double)(t_eval - st->last_t) * 1e-9;
    if (dt_sec < 0.0) dt_sec = 0.0;
    float d0 = (dt_sec > 2000.0) ? 0.0f : expf((float)(-dt_sec / 60.0));
    float d1 = (dt_sec > 30000.0) ? 0.0f : expf((float)(-dt_sec / 900.0));
    float d2 = (dt_sec > 2500000.0) ? 0.0f : expf((float)(-dt_sec / 86400.0));
    float decays[3] = {d0, d1, d2};
    for (int s = 0; s < 3; ++s) {
        float fac = decays[s];
        int base = s * 10;
        for (int c = 0; c < 10; ++c) {
            out_cont[base + c] = f32_to_f16(log1pf(st->decayed[base + c] * fac));
        }
    }
    double dt_clamped = (dt_sec > 86400.0) ? 86400.0 : dt_sec;
    out_cont[30] = f32_to_f16(1.0f);
    out_cont[31] = f32_to_f16((float)(log1p(dt_clamped) / LOG1P_DAY));
    *out_pstage = st->prev_stage;
    if (st->peer_wsum > 1e-6f) {
        float inv = 1.0f / st->peer_wsum;
        for (int k = 0; k < 64; ++k) out_ema[k] = f32_to_f16(st->peer_ema[k] * inv);
    } else {
        memset(out_ema, 0, 64 * sizeof(uint16_t));
    }
}

static inline void update_node_state(
    NodeStateV2 *st,
    int64_t t_cur,
    int dir_is_out,
    int stage_1to5,
    int rel_id,
    int32_t raw_cnt,
    const float *peer_w2v
) {
    if (!st->seen) {
        st->seen = 1;
        st->last_t = t_cur;
    } else {
        double dt_sec = (double)(t_cur - st->last_t) * 1e-9;
        if (dt_sec > 0.0) {
            float d0 = (dt_sec > 2000.0) ? 0.0f : expf((float)(-dt_sec / 60.0));
            float d1 = (dt_sec > 30000.0) ? 0.0f : expf((float)(-dt_sec / 900.0));
            float d2 = (dt_sec > 2500000.0) ? 0.0f : expf((float)(-dt_sec / 86400.0));
            float dp = (dt_sec > 250000.0) ? 0.0f : expf((float)(-dt_sec / 3600.0));
            for (int c = 0; c < 10; ++c) st->decayed[c] *= d0;
            for (int c = 10; c < 20; ++c) st->decayed[c] *= d1;
            for (int c = 20; c < 30; ++c) st->decayed[c] *= d2;
            st->peer_wsum *= dp;
            for (int k = 0; k < 64; ++k) st->peer_ema[k] *= dp;
            st->last_t = t_cur;
        }
    }
    float w = log1pf((float)raw_cnt);
    if (stage_1to5 >= 1 && stage_1to5 <= 5) {
        int ch = (dir_is_out ? 5 : 0) + (stage_1to5 - 1);
        st->decayed[0 + ch] += w;
        st->decayed[10 + ch] += w;
        st->decayed[20 + ch] += w;
    }
    st->peer_wsum += w;
    for (int k = 0; k < 64; ++k) st->peer_ema[k] += w * peer_w2v[k];
    if (rel_id != 2 && stage_1to5 >= 1 && stage_1to5 <= 5) {
        st->prev_stage = (int8_t)stage_1to5;
    }
}

void *alloc_states(int64_t num_nodes) {
    return calloc((size_t)num_nodes, sizeof(NodeStateV2));
}

void free_states(void *ptr) {
    free(ptr);
}

void scan_split_win_pairs(
    void *states_ptr,
    int64_t num_events,
    int64_t num_pairs,
    int64_t tick_ns,
    const int32_t *ev_src,
    const int32_t *ev_dst,
    const int64_t *ev_t_first,
    const int32_t *ev_count,
    const int8_t *ev_rel,
    const int8_t *ev_stage,
    const int32_t *node_tpl_id,
    const float *tpl_w2v_64,
    const int64_t *pair_tick,
    const int32_t *pair_src,
    const int32_t *pair_dst,
    uint16_t *out_cont_f16,
    int8_t *out_pstage_i8,
    uint16_t *out_ema_f16
) {
    NodeStateV2 *states = (NodeStateV2 *)states_ptr;
    int64_t ei = 0;
    int64_t pi = 0;
    while (ei < num_events) {
        int64_t cur_tick = ev_t_first[ei] / tick_ns;
        int64_t ej = ei + 1;
        while (ej < num_events && (ev_t_first[ej] / tick_ns) == cur_tick) ++ej;

        int64_t t_win_start = cur_tick * tick_ns;
        while (pi < num_pairs && pair_tick[pi] == cur_tick) {
            int32_t u = pair_src[pi];
            int32_t v = pair_dst[pi];
            uint16_t *rc = out_cont_f16 + pi * 64;
            int8_t *rp = out_pstage_i8 + pi * 2;
            uint16_t *re = out_ema_f16 + pi * 128;
            read_node_state(&states[u], t_win_start, rc, &rp[0], re);
            read_node_state(&states[v], t_win_start, rc + 32, &rp[1], re + 64);
            ++pi;
        }
        for (int64_t p = ei; p < ej; ++p) {
            int32_t u = ev_src[p];
            int32_t v = ev_dst[p];
            int64_t tc = ev_t_first[p];
            const float *wu = tpl_w2v_64 + (int64_t)node_tpl_id[u] * 64;
            const float *wv = tpl_w2v_64 + (int64_t)node_tpl_id[v] * 64;
            update_node_state(&states[u], tc, 1, (int)ev_stage[p], (int)ev_rel[p], ev_count[p], wv);
            update_node_state(&states[v], tc, 0, (int)ev_stage[p], (int)ev_rel[p], ev_count[p], wu);
        }
        ei = ej;
    }
}
