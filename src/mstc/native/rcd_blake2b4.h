// Four independent BLAKE2b-128 messages, exact scalar input encoding and rounds.
// This is a target-specific opt-in; long prefixes keep the scalar implementation.
#if defined(__x86_64__) && defined(__GNUC__)
#include <immintrin.h>
#define MSTC_AVX2 __attribute__((target("avx2")))
template<int N> MSTC_AVX2 inline __m256i rotate4(__m256i x) {
#ifdef MSTC_TEST_ROTATE_SHUFFLE
    if (N==32) return _mm256_shuffle_epi32(x,_MM_SHUFFLE(2,3,0,1));
    if (N==24) return _mm256_shuffle_epi8(x,_mm256_setr_epi8(
        3,4,5,6,7,0,1,2,11,12,13,14,15,8,9,10,
        3,4,5,6,7,0,1,2,11,12,13,14,15,8,9,10));
    if (N==16) return _mm256_shuffle_epi8(x,_mm256_setr_epi8(
        2,3,4,5,6,7,0,1,10,11,12,13,14,15,8,9,
        2,3,4,5,6,7,0,1,10,11,12,13,14,15,8,9));
#endif
    return _mm256_or_si256(_mm256_srli_epi64(x,N),_mm256_slli_epi64(x,64-N));
}
MSTC_AVX2 inline void mix4(__m256i& a,__m256i& b,__m256i& c,__m256i& d,__m256i x,__m256i y) {
    a=_mm256_add_epi64(_mm256_add_epi64(a,b),x);d=rotate4<32>(_mm256_xor_si256(d,a));
    c=_mm256_add_epi64(c,d);b=rotate4<24>(_mm256_xor_si256(b,c));
    a=_mm256_add_epi64(_mm256_add_epi64(a,b),y);d=rotate4<16>(_mm256_xor_si256(d,a));
    c=_mm256_add_epi64(c,d);b=rotate4<63>(_mm256_xor_si256(b,c));
}
#ifdef MSTC_TEST_ROTATE_SHUFFLE
template<unsigned Words>
#endif
MSTC_AVX2 void ranks4_avx2(const Blake2b& base,const int64_t* nodes,
                          std::array<unsigned char,16>* output) {
    alignas(32) unsigned char blocks[4][128]={};
    int64_t counts[4];
    for (size_t lane=0;lane<4;++lane) {
        std::memcpy(blocks[lane],base.buffer,base.used);
        char decimal[21];auto end=std::to_chars(decimal,decimal+sizeof(decimal),nodes[lane]).ptr;
        const size_t length=static_cast<size_t>(end-decimal);
        std::memcpy(blocks[lane]+base.used,decimal,length);
        counts[lane]=static_cast<int64_t>(base.count+base.used+length);
    }
    __m256i m[16],v[16];
#ifdef MSTC_TEST_ROTATE_SHUFFLE
    for (size_t i=0;i<16;++i) m[i]=i<Words?_mm256_set_epi64x(
        load64(blocks[3]+8*i),load64(blocks[2]+8*i),load64(blocks[1]+8*i),load64(blocks[0]+8*i)):_mm256_setzero_si256();
#else
    for (size_t i=0;i<16;++i) m[i]=_mm256_set_epi64x(
        load64(blocks[3]+8*i),load64(blocks[2]+8*i),load64(blocks[1]+8*i),load64(blocks[0]+8*i));
#endif
    for (size_t i=0;i<8;++i) {v[i]=_mm256_set1_epi64x(base.h[i]);v[i+8]=_mm256_set1_epi64x(IV[i]);}
    v[12]=_mm256_xor_si256(v[12],_mm256_set_epi64x(counts[3],counts[2],counts[1],counts[0]));
    v[14]=_mm256_xor_si256(v[14],_mm256_set1_epi64x(-1));
#pragma GCC unroll 12
    for (unsigned round=0;round<12;++round) {
        const auto* s=SIGMA[round];
        mix4(v[0],v[4],v[8],v[12],m[s[0]],m[s[1]]);
        mix4(v[1],v[5],v[9],v[13],m[s[2]],m[s[3]]);
        mix4(v[2],v[6],v[10],v[14],m[s[4]],m[s[5]]);
        mix4(v[3],v[7],v[11],v[15],m[s[6]],m[s[7]]);
        mix4(v[0],v[5],v[10],v[15],m[s[8]],m[s[9]]);
        mix4(v[1],v[6],v[11],v[12],m[s[10]],m[s[11]]);
        mix4(v[2],v[7],v[8],v[13],m[s[12]],m[s[13]]);
        mix4(v[3],v[4],v[9],v[14],m[s[14]],m[s[15]]);
    }
    alignas(32) uint64_t words[2][4];
    for (size_t i=0;i<2;++i) _mm256_store_si256(reinterpret_cast<__m256i*>(words[i]),
        _mm256_xor_si256(_mm256_set1_epi64x(base.h[i]),_mm256_xor_si256(v[i],v[i+8])));
    for (size_t lane=0;lane<4;++lane) {
        std::memcpy(output[lane].data(),&words[0][lane],8);
        std::memcpy(output[lane].data()+8,&words[1][lane],8);
    }
}
#endif

bool use_avx2_hash() {
    const char* requested=std::getenv("MSTC_RCD_HASH_BACKEND");
    const bool automatic = requested == nullptr || std::strcmp(requested, "auto") == 0;
    if (requested && std::strcmp(requested, "scalar") == 0) return false;
    if (!automatic && std::strcmp(requested, "avx2") != 0) {
        throw std::runtime_error("MSTC_RCD_HASH_BACKEND must be auto, scalar or avx2");
    }
#if defined(__x86_64__) && defined(__GNUC__)
    if (__builtin_cpu_supports("avx2")) return true;
#endif
    if (automatic) return false;
    throw std::runtime_error("AVX2 hashing explicitly requested but unsupported on this CPU");
}

void rank_four(const Blake2b& base,const int64_t* nodes,std::array<unsigned char,16>* output) {
#if defined(__x86_64__) && defined(__GNUC__)
    if (base.used<=107) {
#ifdef MSTC_TEST_ROTATE_SHUFFLE
        // At most 20 signed decimal bytes: <=27+20 bytes occupy <=6 words.
        // Remaining message words are provably zero, not omitted hash rounds.
        if (base.used<=27) ranks4_avx2<6>(base,nodes,output);
        else ranks4_avx2<16>(base,nodes,output);
#else
        ranks4_avx2(base,nodes,output);
#endif
        return;
    }
#endif
    for (size_t i=0;i<4;++i) output[i]=base.rank(nodes[i]);
}
