// Exact RCD candidate filtering, BLAKE2b-128 and bounded Top-K.
// CPython public API only; no Torch/CUDA/OpenSSL/pybind11 dependency.
//
// Two exact entry points exist:
//   * ``select``: stateless filtering over caller-provided Python buckets. The
//     original reference-compatible path, unchanged.
//   * ``catalogue_*``: stateful mirror of the Python candidate catalogue whose
//     only purpose is to remove Python object traffic from the per-candidate
//     loop. It stores, per (pool, activity bucket), nodes with their
//     first-visible timestamps so filtering and ranking run on native
//     sequential memory. Mutations inside an open transaction can be rolled
//     back exactly; the transaction boundary matches ``prepare_batch``.
//
// Parallel ranking is a deterministic reduction: fixed shards, one bounded
// heap per shard under the exact ``(digest, node)`` total order, then the same
// comparator merges the shards. The selected set and its order therefore do
// not depend on thread count or scheduling; only the unobservable enumeration
// order of rejected candidates differs.
#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <algorithm>
#include <array>
#include <atomic>
#include <charconv>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <memory>
#include <mutex>
#include <new>
#include <thread>
#include <stdexcept>
#include <unordered_map>
#include <vector>
#ifdef __linux__
#include <sched.h>
#endif

namespace {
constexpr uint64_t IV[8] = {
    0x6a09e667f3bcc908ULL, 0xbb67ae8584caa73bULL,
    0x3c6ef372fe94f82bULL, 0xa54ff53a5f1d36f1ULL,
    0x510e527fade682d1ULL, 0x9b05688c2b3e6c1fULL,
    0x1f83d9abfb41bd6bULL, 0x5be0cd19137e2179ULL};
constexpr unsigned char SIGMA[12][16] = {
    {0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15},
    {14,10,4,8,9,15,13,6,1,12,0,2,11,7,5,3},
    {11,8,12,0,5,2,15,13,10,14,3,6,7,1,9,4},
    {7,9,3,1,13,12,11,14,2,6,5,10,4,0,15,8},
    {9,0,5,7,2,4,10,15,14,1,11,12,6,8,3,13},
    {2,12,6,10,0,11,8,3,4,13,7,5,15,14,1,9},
    {12,5,1,15,14,13,4,10,0,7,6,3,9,2,8,11},
    {13,11,7,14,12,1,3,9,5,0,15,4,8,6,2,10},
    {6,15,14,9,11,3,0,8,12,2,13,7,1,4,10,5},
    {10,2,8,4,7,6,1,5,15,11,9,14,3,12,13,0},
    {0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15},
    {14,10,4,8,9,15,13,6,1,12,0,2,11,7,5,3}};
uint64_t load64(const unsigned char* p) {
    uint64_t x = 0;
    for (unsigned i = 0; i < 8; ++i) x |= uint64_t(p[i]) << (8*i);
    return x;
}
uint64_t rotr(uint64_t x, unsigned n) { return (x >> n) | (x << (64-n)); }
void mix(uint64_t& a, uint64_t& b, uint64_t& c, uint64_t& d, uint64_t x, uint64_t y) {
    a = a+b+x; d = rotr(d^a,32); c += d; b = rotr(b^c,24);
    a = a+b+y; d = rotr(d^a,16); c += d; b = rotr(b^c,63);
}
struct Blake2b {
    uint64_t h[8], count = 0;
    unsigned char buffer[128] = {};
    size_t used = 0;
    Blake2b() { std::copy(IV, IV+8, h); h[0] ^= 0x01010010; } // fanout/depth=1, digest=16
    void compress(bool last) {
        uint64_t m[16], v[16];
        for (unsigned i = 0; i < 16; ++i) m[i] = load64(buffer+8*i);
        std::copy(h,h+8,v); std::copy(IV,IV+8,v+8);
        v[12] ^= count;
        if (last) v[14] = ~v[14];
        for (unsigned r = 0; r < 12; ++r) {
            const auto* s = SIGMA[r];
            mix(v[0],v[4],v[8],v[12],m[s[0]],m[s[1]]);
            mix(v[1],v[5],v[9],v[13],m[s[2]],m[s[3]]);
            mix(v[2],v[6],v[10],v[14],m[s[4]],m[s[5]]);
            mix(v[3],v[7],v[11],v[15],m[s[6]],m[s[7]]);
            mix(v[0],v[5],v[10],v[15],m[s[8]],m[s[9]]);
            mix(v[1],v[6],v[11],v[12],m[s[10]],m[s[11]]);
            mix(v[2],v[7],v[8],v[13],m[s[12]],m[s[13]]);
            mix(v[3],v[4],v[9],v[14],m[s[14]],m[s[15]]);
        }
        for (unsigned i = 0; i < 8; ++i) h[i] ^= v[i]^v[i+8];
    }
    void update(const char* p, size_t n) {
        while (n) {
            if (used == 128) { count += 128; compress(false); used = 0; }
            size_t take = std::min(n,128-used);
            std::memcpy(buffer+used,p,take); used += take; p += take; n -= take;
        }
    }
    std::array<unsigned char,16> rank(int64_t node) const {
        auto state = *this;
        char decimal[21];
        auto end = std::to_chars(decimal,decimal+sizeof(decimal),node).ptr;
        state.update(decimal,static_cast<size_t>(end-decimal));
        std::memset(state.buffer+state.used,0,128-state.used);
        state.count += state.used; state.compress(true);
        std::array<unsigned char,16> digest;
        for (unsigned i = 0; i < 16; ++i) digest[i] = state.h[i/8] >> (8*(i%8));
        return digest;
    }
};
#include "rcd_blake2b4.h"
std::atomic<uint64_t> vector_groups_total{0};

struct Candidate {
    std::array<unsigned char,16> digest;
    int64_t node;
    bool operator<(const Candidate& b) const {
        return digest < b.digest || (digest == b.digest && node < b.node);
    }
};
// At most K native records, no per-candidate Python tuple/bytes allocation.
void retain(std::vector<Candidate>& heap, const Candidate& c, size_t k) {
    if (heap.size() < k) { heap.push_back(c); std::push_heap(heap.begin(),heap.end()); }
    else if (c < heap.front()) {
        std::pop_heap(heap.begin(),heap.end()); heap.back() = c;
        std::push_heap(heap.begin(),heap.end());
    }
}
PyObject* as_python(const Candidate& c) {
    return Py_BuildValue("(y#L)", c.digest.data(), Py_ssize_t(16), static_cast<long long>(c.node));
}
PyObject* result(std::vector<Candidate>& heap) {
    std::sort(heap.begin(),heap.end());
    PyObject* list = PyList_New(heap.size());
    if (!list) return nullptr;
    for (size_t i = 0; i < heap.size(); ++i) {
        PyObject* item = as_python(heap[i]);
        if (!item) { Py_DECREF(list); return nullptr; }
        PyList_SET_ITEM(list,i,item);
    }
    return list;
}
struct Ref {
    PyObject* p;
    explicit Ref(PyObject* p):p(p) {}
    ~Ref() { Py_XDECREF(p); }
};
PyObject* select_impl(PyObject*, PyObject* args) {
    const char* prefix; Py_ssize_t length, k;
    PyObject *pools, *nodes, *excluded, *timestamp, *audit = Py_None;
    long long target, opposite;
    if (!PyArg_ParseTuple(args,"y#OOOOLLn|O",&prefix,&length,&pools,&nodes,&excluded,
                          &timestamp,&target,&opposite,&k,&audit)) return nullptr;
    if (!PyTuple_Check(pools) || !PyDict_Check(nodes) || !PySet_Check(excluded) || k < 1 ||
        (audit != Py_None && !PyCallable_Check(audit))) {
        PyErr_SetString(PyExc_ValueError,"invalid exact sampler inputs"); return nullptr;
    }
    Blake2b base; base.update(prefix,length);
    std::vector<Candidate> heap;
    // GIL remains held: borrowed catalogue entries and set iteration are stable.
    Ref first_key(PyUnicode_InternFromString("first_t"));
    if (!first_key.p) return nullptr;
    for (Py_ssize_t b = 0; b < PyTuple_GET_SIZE(pools); ++b) {
        Ref iterator(PyObject_GetIter(PyTuple_GET_ITEM(pools,b)));
        if (!iterator.p) return nullptr;
        while (true) {
            Ref item(PyIter_Next(iterator.p));
            if (!item.p) { if (PyErr_Occurred()) return nullptr; break; }
            int64_t node = PyLong_AsLongLong(item.p);
            if (node == -1 && PyErr_Occurred()) return nullptr;
            if (node == target || node == opposite) continue;
            int skip = PySet_Contains(excluded,item.p);
            if (skip < 0) return nullptr;
            if (skip) continue;
            PyObject* entry = PyDict_GetItemWithError(nodes,item.p);
            if (!entry) { if (!PyErr_Occurred()) PyErr_SetObject(PyExc_KeyError,item.p); return nullptr; }
            if (!PyDict_Check(entry)) { PyErr_SetString(PyExc_TypeError,"catalogue entry must be dict"); return nullptr; }
            PyObject* first = PyDict_GetItemWithError(entry,first_key.p);
            if (!first) { if (!PyErr_Occurred()) PyErr_SetObject(PyExc_KeyError,first_key.p); return nullptr; }
            // Preserve Python timestamp comparisons; never cast nanoseconds to double.
            skip = PyObject_RichCompareBool(first,timestamp,Py_GE);
            if (skip < 0) return nullptr;
            if (skip) continue;
            Candidate c{base.rank(node),node};
            if (audit != Py_None) {
                Ref rank(PyBytes_FromStringAndSize(reinterpret_cast<const char*>(c.digest.data()),16));
                if (!rank.p) return nullptr;
                Ref checked(PyObject_CallFunctionObjArgs(audit,item.p,rank.p,nullptr));
                if (!checked.p) return nullptr;
            }
            retain(heap,c,static_cast<size_t>(k));
        }
    }
    return result(heap);
}
PyObject* rank_many_impl(PyObject*, PyObject* args) {
    const char* prefix; Py_ssize_t length; PyObject* nodes;
    if (!PyArg_ParseTuple(args,"y#O",&prefix,&length,&nodes)) return nullptr;
    Ref seq(PySequence_Fast(nodes,"node sequence required"));
    if (!seq.p) return nullptr;
    Ref list(PyList_New(PySequence_Fast_GET_SIZE(seq.p)));
    if (!list.p) return nullptr;
    Blake2b base; base.update(prefix,length);
    const bool simd=use_avx2_hash();
    const Py_ssize_t count=PySequence_Fast_GET_SIZE(seq.p);
    Py_ssize_t i=0;
    if (simd) for (;i+4<=count;i+=4) {
        int64_t ids[4];std::array<unsigned char,16> digests[4];
        for (size_t lane=0;lane<4;++lane) {
            ids[lane]=PyLong_AsLongLong(PySequence_Fast_GET_ITEM(seq.p,i+lane));
            if (ids[lane]==-1 && PyErr_Occurred()) return nullptr;
        }
        rank_four(base,ids,digests);
        for (size_t lane=0;lane<4;++lane) {
            PyObject* bytes=PyBytes_FromStringAndSize(reinterpret_cast<const char*>(digests[lane].data()),16);
            if (!bytes) return nullptr;
            PyList_SET_ITEM(list.p,i+lane,bytes);
        }
    }
    for (;i<count;++i) {
        int64_t n=PyLong_AsLongLong(PySequence_Fast_GET_ITEM(seq.p,i));
        if (n == -1 && PyErr_Occurred()) return nullptr;
        auto d=base.rank(n);
        PyObject* bytes=PyBytes_FromStringAndSize(reinterpret_cast<const char*>(d.data()),16);
        if (!bytes) return nullptr;
        PyList_SET_ITEM(list.p,i,bytes);
    }
    return Py_NewRef(list.p);
}
PyObject* topk_impl(PyObject*, PyObject* args) {
    PyObject* values; Py_ssize_t k;
    if (!PyArg_ParseTuple(args,"On",&values,&k)) return nullptr;
    if (k < 1) { PyErr_SetString(PyExc_ValueError,"positive K required"); return nullptr; }
    Ref seq(PySequence_Fast(values,"rank sequence required"));
    if (!seq.p) return nullptr;
    std::vector<Candidate> heap;
    for (Py_ssize_t i=0;i<PySequence_Fast_GET_SIZE(seq.p);++i) {
        const char* digest; Py_ssize_t size; long long node;
        if (!PyArg_ParseTuple(PySequence_Fast_GET_ITEM(seq.p,i),"y#L",&digest,&size,&node)) return nullptr;
        if (size != 16) { PyErr_SetString(PyExc_ValueError,"16 byte digest required"); return nullptr; }
        Candidate c; std::memcpy(c.digest.data(),digest,16); c.node=node;
        retain(heap,c,static_cast<size_t>(k));
    }
    return result(heap);
}

// ---------------------------------------------------------------------------
// Worker threads for the released-GIL parallel reduction.
// OpenMP is used when the compiler supports it (a well-tested thread pool with
// per-region teams); otherwise the reduction runs serially.  Determinism does
// not depend on the schedule: each thread keeps its own bounded heap under the
// exact comparator and the heaps are merged with the same comparator.
// ---------------------------------------------------------------------------
#ifdef _OPENMP
#include <omp.h>
#endif

// Default worker count: explicit environment override, else affinity-bounded.
size_t default_threads() {
    static size_t cached = 0;
    if (cached) return cached;
    size_t available = std::thread::hardware_concurrency();
#ifdef __linux__
    cpu_set_t set;
    CPU_ZERO(&set);
    if (sched_getaffinity(0, sizeof(set), &set) == 0) {
        size_t count = static_cast<size_t>(CPU_COUNT(&set));
        if (count) available = count;
    }
#endif
    if (available == 0) available = 1;
    size_t value = std::min<size_t>(available, 16);
    const char* env = std::getenv("MSTC_RCD_SAMPLER_THREADS");
    if (env && *env) {
        char* end = nullptr;
        long parsed = std::strtol(env, &end, 10);
        if (end && *end == '\0' && parsed >= 1 && parsed <= 64) {
            value = static_cast<size_t>(parsed);
        }
    }
    if (value < 1) value = 1;
    cached = value;
    return cached;
}

// ---------------------------------------------------------------------------
// Stateful exact catalogue mirror.
// ---------------------------------------------------------------------------
constexpr int32_t CAT_BUCKETS = 64;
struct CatItem {
    int64_t node;
    int64_t first_t;
};
struct CatBucket {
    std::vector<CatItem> items;
    std::unordered_map<int64_t, uint32_t> position;
};
struct CatUndo {
    int8_t operation;  // 0 = added, 1 = removed
    int32_t pool;
    int32_t bucket;
    int64_t node;
    int64_t first_t;
};
struct Catalogue {
    std::unordered_map<int32_t, std::array<std::unique_ptr<CatBucket>, CAT_BUCKETS>> pools;
    bool transaction = false;
    std::vector<CatUndo> undo;

    CatBucket* find(int32_t pool, int32_t bucket) const {
        auto pool_it = pools.find(pool);
        if (pool_it == pools.end()) return nullptr;
        if (bucket < 0 || bucket >= CAT_BUCKETS) return nullptr;
        return pool_it->second[static_cast<size_t>(bucket)].get();
    }
    void add(int32_t pool, int32_t bucket, int64_t node, int64_t first_t) {
        auto& slot = pools[pool][static_cast<size_t>(bucket)];
        if (!slot) slot = std::make_unique<CatBucket>();
        if (slot->position.find(node) != slot->position.end()) return;  // idempotent
        slot->position.emplace(node, static_cast<uint32_t>(slot->items.size()));
        slot->items.push_back(CatItem{node, first_t});
        if (transaction) undo.push_back(CatUndo{0, pool, bucket, node, first_t});
    }
    void remove(int32_t pool, int32_t bucket, int64_t node) {
        CatBucket* target = find(pool, bucket);
        if (!target) return;
        auto it = target->position.find(node);
        if (it == target->position.end()) return;
        const uint32_t index = it->second;
        const int64_t first_t = target->items[index].first_t;
        const uint32_t last = static_cast<uint32_t>(target->items.size() - 1);
        if (index != last) {
            target->items[index] = target->items[last];
            target->position[target->items[index].node] = index;
        }
        target->items.pop_back();
        target->position.erase(it);
        if (transaction) undo.push_back(CatUndo{1, pool, bucket, node, first_t});
    }
    void rollback() {
        const bool saved = transaction;
        transaction = false;
        for (auto it = undo.rbegin(); it != undo.rend(); ++it) {
            if (it->operation == 0) remove(it->pool, it->bucket, it->node);
            else add(it->pool, it->bucket, it->node, it->first_t);
        }
        undo.clear();
        transaction = saved;
    }
    void commit() { undo.clear(); transaction = false; }
    void reset() { pools.clear(); undo.clear(); transaction = false; }
};

void catalogue_destructor(PyObject* capsule) {
    void* pointer = PyCapsule_GetPointer(capsule, "mstc.rcd_catalogue");
    delete static_cast<Catalogue*>(pointer);
}
Catalogue* catalogue_of(PyObject* capsule) {
    if (!PyCapsule_CheckExact(capsule)) {
        PyErr_SetString(PyExc_TypeError, "catalogue capsule required");
        return nullptr;
    }
    return static_cast<Catalogue*>(PyCapsule_GetPointer(capsule, "mstc.rcd_catalogue"));
}
PyObject* catalogue_new_impl(PyObject*, PyObject*) {
    auto* catalogue = new Catalogue();
    PyObject* capsule = PyCapsule_New(catalogue, "mstc.rcd_catalogue", catalogue_destructor);
    if (!capsule) { delete catalogue; return nullptr; }
    return capsule;
}
PyObject* catalogue_reset_impl(PyObject*, PyObject* args) {
    PyObject* capsule;
    if (!PyArg_ParseTuple(args, "O", &capsule)) return nullptr;
    Catalogue* catalogue = catalogue_of(capsule);
    if (!catalogue) return nullptr;
    catalogue->reset();
    Py_RETURN_NONE;
}
PyObject* catalogue_add_impl(PyObject*, PyObject* args) {
    PyObject* capsule; int pool; int bucket; long long node; long long first_t;
    if (!PyArg_ParseTuple(args, "OiiLL", &capsule, &pool, &bucket, &node, &first_t)) return nullptr;
    Catalogue* catalogue = catalogue_of(capsule);
    if (!catalogue) return nullptr;
    if (bucket < 0 || bucket >= CAT_BUCKETS) {
        PyErr_SetString(PyExc_ValueError, "activity bucket out of range");
        return nullptr;
    }
    try { catalogue->add(pool, bucket, node, first_t); }
    catch (const std::bad_alloc&) { return PyErr_NoMemory(); }
    Py_RETURN_NONE;
}
PyObject* catalogue_remove_impl(PyObject*, PyObject* args) {
    PyObject* capsule; int pool; int bucket; long long node;
    if (!PyArg_ParseTuple(args, "OiiL", &capsule, &pool, &bucket, &node)) return nullptr;
    Catalogue* catalogue = catalogue_of(capsule);
    if (!catalogue) return nullptr;
    try { catalogue->remove(pool, bucket, node); }
    catch (const std::bad_alloc&) { return PyErr_NoMemory(); }
    Py_RETURN_NONE;
}
PyObject* catalogue_txn_begin_impl(PyObject*, PyObject* args) {
    PyObject* capsule;
    if (!PyArg_ParseTuple(args, "O", &capsule)) return nullptr;
    Catalogue* catalogue = catalogue_of(capsule);
    if (!catalogue) return nullptr;
    catalogue->transaction = true;
    catalogue->undo.clear();
    Py_RETURN_NONE;
}
PyObject* catalogue_txn_commit_impl(PyObject*, PyObject* args) {
    PyObject* capsule;
    if (!PyArg_ParseTuple(args, "O", &capsule)) return nullptr;
    Catalogue* catalogue = catalogue_of(capsule);
    if (!catalogue) return nullptr;
    catalogue->commit();
    Py_RETURN_NONE;
}
PyObject* catalogue_txn_rollback_impl(PyObject*, PyObject* args) {
    PyObject* capsule;
    if (!PyArg_ParseTuple(args, "O", &capsule)) return nullptr;
    Catalogue* catalogue = catalogue_of(capsule);
    if (!catalogue) return nullptr;
    try { catalogue->rollback(); }
    catch (const std::bad_alloc&) { return PyErr_NoMemory(); }
    Py_RETURN_NONE;
}
PyObject* catalogue_txn_open_impl(PyObject*, PyObject* args) {
    PyObject* capsule;
    if (!PyArg_ParseTuple(args, "O", &capsule)) return nullptr;
    Catalogue* catalogue = catalogue_of(capsule);
    if (!catalogue) return nullptr;
    return PyBool_FromLong(catalogue->transaction ? 1 : 0);
}
PyObject* catalogue_nodes_impl(PyObject*, PyObject* args) {
    PyObject* capsule; int pool; int bucket;
    if (!PyArg_ParseTuple(args, "Oii", &capsule, &pool, &bucket)) return nullptr;
    Catalogue* catalogue = catalogue_of(capsule);
    if (!catalogue) return nullptr;
    CatBucket* target = catalogue->find(pool, bucket);
    const size_t count = target ? target->items.size() : 0;
    PyObject* list = PyList_New(static_cast<Py_ssize_t>(count));
    if (!list) return nullptr;
    for (size_t i = 0; i < count; ++i) {
        PyObject* item = PyLong_FromLongLong(static_cast<long long>(target->items[i].node));
        if (!item) { Py_DECREF(list); return nullptr; }
        PyList_SET_ITEM(list, static_cast<Py_ssize_t>(i), item);
    }
    return list;
}
PyObject* catalogue_stats_impl(PyObject*, PyObject* args) {
    PyObject* capsule;
    if (!PyArg_ParseTuple(args, "O", &capsule)) return nullptr;
    Catalogue* catalogue = catalogue_of(capsule);
    if (!catalogue) return nullptr;
    long long entries = 0, buckets = 0;
    for (const auto& pool : catalogue->pools) {
        for (const auto& slot : pool.second) {
            if (slot && !slot->items.empty()) {
                ++buckets;
                entries += static_cast<long long>(slot->items.size());
            }
        }
    }
    return Py_BuildValue("{s:l,s:l,s:l}", "pools",
                         static_cast<long>(catalogue->pools.size()), "nonempty_buckets",
                         static_cast<long>(buckets), "entries", entries);
}

struct RankedItem {
    std::array<unsigned char,16> digest;
    int64_t node;
    int32_t distance;
    bool operator<(const RankedItem& other) const {
        return digest < other.digest || (digest == other.digest && node < other.node);
    }
};
inline void offer(std::vector<RankedItem>& heap, const RankedItem& item, size_t k) {
    if (heap.size() < k) {
        heap.push_back(item);
        std::push_heap(heap.begin(), heap.end());
    } else if (item < heap.front()) {
        std::pop_heap(heap.begin(), heap.end());
        heap.back() = item;
        std::push_heap(heap.begin(), heap.end());
    }
}

// catalogue_select(cat, prefix, pool, target_bucket, k, timestamp, target,
//                  opposite, excluded, threads=0)
// Returns [(digest, node, distance)] sorted by (digest, node): the exact
// per-distance-layer Top-K of the frozen algorithm, including its early stop.
PyObject* catalogue_select_impl(PyObject*, PyObject* args) {
    PyObject* capsule; const char* prefix; Py_ssize_t prefix_length;
    int pool; int target_bucket; Py_ssize_t k;
    long long timestamp, target, opposite;
    PyObject* excluded; int threads = 0; PyObject* audit = Py_None;
    if (!PyArg_ParseTuple(args, "Oy#iinLLLO|iO", &capsule, &prefix, &prefix_length,
                          &pool, &target_bucket, &k, &timestamp, &target,
                          &opposite, &excluded, &threads, &audit)) return nullptr;
    Catalogue* catalogue = catalogue_of(capsule);
    if (!catalogue) return nullptr;
    if (audit != Py_None && !PyCallable_Check(audit)) {
        PyErr_SetString(PyExc_ValueError, "audit must be callable");
        return nullptr;
    }
    if (k < 1) {
        PyErr_SetString(PyExc_ValueError, "positive K required");
        return nullptr;
    }
    if (target_bucket < 0 || target_bucket >= CAT_BUCKETS) {
        PyErr_SetString(PyExc_ValueError, "target bucket out of range");
        return nullptr;
    }
    Ref excluded_seq(PySequence_Fast(excluded, "excluded sequence required"));
    if (!excluded_seq.p) return nullptr;
    std::vector<int64_t> excluded_nodes;
    const Py_ssize_t excluded_count = PySequence_Fast_GET_SIZE(excluded_seq.p);
    excluded_nodes.reserve(static_cast<size_t>(excluded_count));
    for (Py_ssize_t i = 0; i < excluded_count; ++i) {
        long long value = PyLong_AsLongLong(PySequence_Fast_GET_ITEM(excluded_seq.p, i));
        if (value == -1 && PyErr_Occurred()) return nullptr;
        excluded_nodes.push_back(value);
    }
    std::sort(excluded_nodes.begin(), excluded_nodes.end());
    excluded_nodes.erase(std::unique(excluded_nodes.begin(), excluded_nodes.end()),
                         excluded_nodes.end());

    auto pool_it = catalogue->pools.find(pool);
    if (pool_it == catalogue->pools.end()) {
        return PyList_New(0);
    }
    // Non-empty activity buckets of this pool and their exact distance layers.
    std::array<const CatBucket*, CAT_BUCKETS> present{};
    std::array<bool, CAT_BUCKETS> distances{};
    for (int32_t bucket = 0; bucket < CAT_BUCKETS; ++bucket) {
        const CatBucket* slot = pool_it->second[static_cast<size_t>(bucket)].get();
        if (slot && !slot->items.empty()) {
            present[static_cast<size_t>(bucket)] = slot;
            distances[static_cast<size_t>(std::abs(bucket - target_bucket))] = true;
        }
    }

    size_t requested = threads > 0 ? static_cast<size_t>(threads) : default_threads();
    if (requested < 1) requested = 1;
    if (requested > 64) requested = 64;

    Blake2b base;
    base.update(prefix, prefix_length);
    const size_t limit = static_cast<size_t>(k);
    // ``collected`` keeps the frozen algorithm's ordering: distance layers in
    // ascending order, and inside one layer the exact (digest, node) Top-K.
    // The bound applies per layer, so a farther layer can never displace a
    // nearer candidate (that is what the frozen reference does).
    std::vector<RankedItem> collected;
    collected.reserve(limit);
    const int64_t target_node = target;
    const int64_t opposite_node = opposite;
    const bool simd_hash=use_avx2_hash();
    const size_t excluded_size = excluded_nodes.size();
    const int64_t* excluded_data = excluded_nodes.data();

    std::vector<RankedItem> layer_heap;
    for (int32_t distance = 0; distance < CAT_BUCKETS && collected.size() < limit; ++distance) {
        if (!distances[static_cast<size_t>(distance)]) continue;
        const size_t remaining = limit - collected.size();
        int32_t bucket_ids[2];
        size_t bucket_count = 0;
        const int32_t low = target_bucket - distance;
        const int32_t high = target_bucket + distance;
        if (low >= 0 && low < CAT_BUCKETS) bucket_ids[bucket_count++] = low;
        if (high >= 0 && high < CAT_BUCKETS && high != low) bucket_ids[bucket_count++] = high;
        std::sort(bucket_ids, bucket_ids + bucket_count);
        const CatBucket* spans[2];
        size_t span_count = 0;
        size_t total = 0;
        for (size_t i = 0; i < bucket_count; ++i) {
            const CatBucket* slot = present[static_cast<size_t>(bucket_ids[i])];
            if (!slot) continue;
            spans[span_count++] = slot;
            total += slot->items.size();
        }
        if (total == 0) continue;

        // Per-candidate work is pure C++ over sequential memory, so the shards
        // run with the GIL released.  An audit callback forces a single shard
        // so the observed enumeration stream stays ordered and GIL-safe.
        const bool auditing = audit != Py_None;
        size_t worker_count = std::min<size_t>(
            requested, std::max<size_t>(1, (total + (1u << 13) - 1) >> 13));
#ifdef MSTC_TEST_FIXED_TEAM
        // Experimental integer-only runtime policy: keep a stable OpenMP
        // team across large queries instead of resizing it with each bucket.
        // Each shard still enumerates every eligible node and merges using
        // the identical total (digest,node) comparator.
        if (worker_count > 1) worker_count = requested;
#endif
        if (auditing) worker_count = 1;
        layer_heap.clear();
        std::atomic<bool> audit_failed{false};
        auto shard_work = [&](size_t shard, size_t shards, std::vector<RankedItem>& local) {
            local.reserve(remaining + 1);
            int64_t grouped_nodes[4];size_t grouped_count=0;uint64_t vector_groups=0;
            auto flush_group = [&]() {
                std::array<unsigned char,16> digests[4];
                if (grouped_count==4) {rank_four(base,grouped_nodes,digests);if(base.used<=107)++vector_groups;}
                else for (size_t lane=0;lane<grouped_count;++lane) digests[lane]=base.rank(grouped_nodes[lane]);
                for (size_t lane=0;lane<grouped_count;++lane)
                    offer(local,RankedItem{digests[lane],grouped_nodes[lane],distance},remaining);
                grouped_count=0;
            };
            size_t index = total * shard / shards;
            const size_t end = total * (shard + 1) / shards;
            size_t offset = 0;
            size_t span_index = 0;
            while (span_index < span_count && offset + spans[span_index]->items.size() <= index) {
                offset += spans[span_index]->items.size();
                ++span_index;
            }
            while (index < end && span_index < span_count && (!auditing || !audit_failed)) {
                const CatBucket* span = spans[span_index];
                const size_t span_end = offset + span->items.size();
                const size_t stop = std::min(end, span_end);
                for (; index < stop && (!auditing || !audit_failed); ++index) {
                    const CatItem& item = span->items[index - offset];
                    const int64_t node = item.node;
                    if (node == target_node || node == opposite_node) continue;
                    if (excluded_size) {
                        if (excluded_size <= 8) {
                            bool blocked = false;
                            for (size_t e = 0; e < excluded_size; ++e) {
                                if (excluded_data[e] == node) { blocked = true; break; }
                            }
                            if (blocked) continue;
                        } else if (std::binary_search(excluded_data, excluded_data + excluded_size, node)) {
                            continue;
                        }
                    }
                    if (item.first_t >= timestamp) continue;
                    if (simd_hash && !auditing) {
                        grouped_nodes[grouped_count++]=node;
                        if (grouped_count==4) flush_group();
                        continue;
                    }
                    RankedItem ranked{base.rank(node), node, distance};
                    if (auditing) {
                        PyObject* digest = PyBytes_FromStringAndSize(
                            reinterpret_cast<const char*>(ranked.digest.data()), 16);
                        if (!digest) { audit_failed = true; break; }
                        PyObject* node_object = PyLong_FromLongLong(static_cast<long long>(node));
                        if (!node_object) { Py_DECREF(digest); audit_failed = true; break; }
                        PyObject* outcome = PyObject_CallFunctionObjArgs(audit, node_object, digest, nullptr);
                        Py_DECREF(node_object);
                        Py_DECREF(digest);
                        if (!outcome) { audit_failed = true; break; }
                        Py_DECREF(outcome);
                    }
                    offer(local, ranked, remaining);
                }
                offset = span_end;
                ++span_index;
            }
            if (grouped_count) flush_group();
            if (vector_groups)vector_groups_total.fetch_add(vector_groups,std::memory_order_relaxed);
        };
#ifdef _OPENMP
        if (worker_count > 1) {
            std::vector<std::vector<RankedItem>> shard_heaps(worker_count);
            Py_BEGIN_ALLOW_THREADS
#pragma omp parallel num_threads(static_cast<int>(worker_count))
            {
                const auto team = static_cast<size_t>(omp_get_num_threads());
                const auto thread = static_cast<size_t>(omp_get_thread_num());
                shard_work(thread, team, shard_heaps[thread]);
            }
            Py_END_ALLOW_THREADS
            layer_heap.reserve(remaining);
            for (const auto& local : shard_heaps) {
                for (const auto& item : local) offer(layer_heap, item, remaining);
            }
        } else
#else
        (void) worker_count;
#endif
        {
            shard_work(0, 1, layer_heap);
        }
        if (audit_failed.load()) return nullptr;
        std::sort(layer_heap.begin(), layer_heap.end());
        collected.insert(collected.end(), layer_heap.begin(), layer_heap.end());
    }
    PyObject* list = PyList_New(static_cast<Py_ssize_t>(collected.size()));
    if (!list) return nullptr;
    for (size_t i = 0; i < collected.size(); ++i) {
        PyObject* item = Py_BuildValue("(y#Li)", collected[i].digest.data(), Py_ssize_t(16),
                                       static_cast<long long>(collected[i].node),
                                       static_cast<int>(collected[i].distance));
        if (!item) { Py_DECREF(list); return nullptr; }
        PyList_SET_ITEM(list, static_cast<Py_ssize_t>(i), item);
    }
    return list;
}

// CPU history merge. Processing old slots before new equal-key rows, then
// all outgoing rows before incoming rows, matches the stable Torch merge.
struct HistoryBuffer {
    Py_buffer view{};
    ~HistoryBuffer() { if (view.obj) PyBuffer_Release(&view); }

    bool read(PyObject* object, int bytes, bool writable = false) {
        if (PyObject_GetBuffer(object, &view,
                               PyBUF_C_CONTIGUOUS | PyBUF_FORMAT | (writable ? PyBUF_WRITABLE : 0)) < 0)
            return false;
        if (view.itemsize == bytes && view.len % bytes == 0 &&
            ((bytes == 8 && (strcmp(view.format, "l") == 0 || strcmp(view.format, "q") == 0)) ||
             (bytes == 4 && strcmp(view.format, "i") == 0) ||
             (bytes == 1 && strcmp(view.format, "b") == 0)))
            return true;
        PyErr_SetString(PyExc_ValueError, "history buffer dtype mismatch");
        return false;
    }

    template<class T> T* data() const { return static_cast<T*>(view.buf); }
    size_t size() const { return static_cast<size_t>(view.len / view.itemsize); }
};

PyObject* history_insert_impl(PyObject*, PyObject* args) {
    PyObject* source[5];
    PyObject* target[5];
    Py_ssize_t capacity;
    if (!PyArg_ParseTuple(args, "OOOOOOOOOOn", &source[0], &source[1], &source[2],
                          &source[3], &source[4], &target[0], &target[1],
                          &target[2], &target[3], &target[4], &capacity)) return nullptr;
    HistoryBuffer input[5], output[5];
    const bool with_direction = target[4] != Py_None;
    for (size_t i = 0; i < 4; ++i) {
        if (!input[i].read(source[i], 8) || !output[i].read(target[i], i == 3 ? 4 : 8, true))
            return nullptr;
    }
    if (with_direction && (!output[4].read(target[4], 1, true) ||
                          (source[4] != Py_None && !input[4].read(source[4], 1))))
        return nullptr;
    const auto rows = output[3].size();
    const auto events = input[0].size();
    const auto slots = output[0].size();
    if (capacity <= 0 || capacity > INT32_MAX ||
        slots / static_cast<size_t>(capacity) != rows || slots % capacity ||
        output[1].size() != slots || output[2].size() != slots ||
        input[1].size() != events || input[2].size() != events || input[3].size() != events ||
        (with_direction && (output[4].size() != slots || (source[4] != Py_None && input[4].size() != events)))) {
        PyErr_SetString(PyExc_ValueError, "history buffer length mismatch");
        return nullptr;
    }
    const auto* ids = input[2].data<int64_t>();
    const auto* times = input[3].data<int64_t>();
    const auto* directions = with_direction && source[4] != Py_None ? input[4].data<int8_t>() : nullptr;
    auto* counts = output[3].data<int32_t>();
    auto* neighbor_rows = output[0].data<int64_t>();
    auto* event_rows = output[1].data<int64_t>();
    auto* time_rows = output[2].data<int64_t>();
    auto* direction_rows = with_direction ? output[4].data<int8_t>() : nullptr;
    for (int side = 0; side < 2; ++side) {
        const auto* nodes = input[side].data<int64_t>();
        const auto* neighbors = input[1 - side].data<int64_t>();
        for (size_t i = 0; i < events; ++i) {
            const auto node = static_cast<size_t>(nodes[i]);
            if (node >= rows) continue;
            const size_t offset = node * static_cast<size_t>(capacity);
            auto* event_row = event_rows + offset;
            auto* time_row = time_rows + offset;
            auto* neighbor_row = neighbor_rows + offset;
            const int32_t count = counts[node];
            if (count < 0 || count > capacity) {
                PyErr_SetString(PyExc_ValueError, "invalid history count");
                return nullptr;
            }
            int32_t position = 0;
            while (position < count &&
                   (time_row[position] > times[i] ||
                    (time_row[position] == times[i] && event_row[position] >= ids[i])))
                ++position;
            if (position == capacity) continue;
            const int32_t kept = std::min(count, static_cast<int32_t>(capacity) - 1);
            const size_t tail = static_cast<size_t>(kept - position);
            std::memmove(event_row + position + 1, event_row + position, tail * sizeof(*event_row));
            std::memmove(time_row + position + 1, time_row + position, tail * sizeof(*time_row));
            std::memmove(neighbor_row + position + 1, neighbor_row + position, tail * sizeof(*neighbor_row));
            event_row[position] = ids[i];
            time_row[position] = times[i];
            neighbor_row[position] = neighbors[i];
            if (direction_rows) {
                auto* row = direction_rows + offset;
                std::memmove(row + position + 1, row + position, tail);
                const int8_t direction = directions ? directions[i] : 0;
                row[position] = side == 0 ? direction : 1 - direction;
            }
            counts[node] = kept + 1;
        }
    }
    Py_RETURN_NONE;
}

PyObject* hash_groups_impl(PyObject*,PyObject*) {return PyLong_FromUnsignedLongLong(vector_groups_total.load());}
PyObject* hash_backend_impl(PyObject*,PyObject*) {
    return PyUnicode_FromString(use_avx2_hash()?"avx2":"scalar");
}
PyObject* sampler_threads_impl(PyObject*, PyObject*) {
    return PyLong_FromSize_t(default_threads());
}
// Translate C++ allocation failures at every public boundary.
template<PyObject* (*Fn)(PyObject*,PyObject*)>
PyObject* checked(PyObject* self, PyObject* args) {
    try { return Fn(self,args); }
    catch (const std::bad_alloc&) { return PyErr_NoMemory(); }
    catch (const std::exception& error) { PyErr_SetString(PyExc_RuntimeError,error.what()); return nullptr; }
    catch (...) { PyErr_SetString(PyExc_RuntimeError,"native sampler failure"); return nullptr; }
}
PyMethodDef methods[] = {
    {"select",checked<select_impl>,METH_VARARGS,"Exact filtering and BLAKE2b Top-K over ordered activity buckets."},
    {"history_insert",checked<history_insert_impl>,METH_VARARGS,"Merge a batch into CPU history rows."},
    {"hash_vector_groups",checked<hash_groups_impl>,METH_NOARGS,"Actual four-way catalogue digest groups executed."},
    {"hash_backend",checked<hash_backend_impl>,METH_NOARGS,"Report exact scalar or AVX2 digest backend."},
    {"rank_many",checked<rank_many_impl>,METH_VARARGS,"Audit BLAKE2b payloads for signed 64-bit IDs."},
    {"topk",checked<topk_impl>,METH_VARARGS,"Audit exact digest/node comparator."},
    {"catalogue_new",checked<catalogue_new_impl>,METH_NOARGS,"Create an empty exact candidate catalogue."},
    {"catalogue_reset",checked<catalogue_reset_impl>,METH_VARARGS,"Clear a candidate catalogue."},
    {"catalogue_add",checked<catalogue_add_impl>,METH_VARARGS,"Register a node in a (pool, bucket) list."},
    {"catalogue_remove",checked<catalogue_remove_impl>,METH_VARARGS,"Unregister a node from a (pool, bucket) list."},
    {"catalogue_txn_begin",checked<catalogue_txn_begin_impl>,METH_VARARGS,"Begin a reversible catalogue transaction."},
    {"catalogue_txn_commit",checked<catalogue_txn_commit_impl>,METH_VARARGS,"Commit the open catalogue transaction."},
    {"catalogue_txn_rollback",checked<catalogue_txn_rollback_impl>,METH_VARARGS,"Undo every mutation of the open transaction."},
    {"catalogue_txn_open",checked<catalogue_txn_open_impl>,METH_VARARGS,"Whether a catalogue transaction is open."},
    {"catalogue_nodes",checked<catalogue_nodes_impl>,METH_VARARGS,"Node IDs of one (pool, bucket) for verification."},
    {"catalogue_stats",checked<catalogue_stats_impl>,METH_VARARGS,"Catalogue size counters for verification."},
    {"catalogue_select",checked<catalogue_select_impl>,METH_VARARGS,"Exact distance-layered Top-K over the native catalogue."},
    {"sampler_threads",checked<sampler_threads_impl>,METH_NOARGS,"Default worker count for parallel ranking."},
    {nullptr,nullptr,0,nullptr}};
PyModuleDef module = {PyModuleDef_HEAD_INIT,"_rcd_native",nullptr,-1,methods};
}
PyMODINIT_FUNC PyInit__rcd_native() { return PyModule_Create(&module); }
