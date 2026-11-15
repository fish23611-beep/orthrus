// Exact RCD candidate filtering, BLAKE2b-128 and bounded Top-K.
// CPython public API only; no Torch/CUDA/OpenSSL/pybind11 dependency.
#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <algorithm>
#include <array>
#include <charconv>
#include <cstdint>
#include <cstring>
#include <new>
#include <vector>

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
    for (Py_ssize_t i=0;i<PySequence_Fast_GET_SIZE(seq.p);++i) {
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
// Translate C++ allocation failures at every public boundary.
template<PyObject* (*Fn)(PyObject*,PyObject*)>
PyObject* checked(PyObject* self, PyObject* args) {
    try { return Fn(self,args); }
    catch (const std::bad_alloc&) { return PyErr_NoMemory(); }
    catch (...) { PyErr_SetString(PyExc_RuntimeError,"native sampler failure"); return nullptr; }
}
PyMethodDef methods[] = {
    {"select",checked<select_impl>,METH_VARARGS,"Exact filtering and BLAKE2b Top-K over ordered activity buckets."},
    {"rank_many",checked<rank_many_impl>,METH_VARARGS,"Audit BLAKE2b payloads for signed 64-bit IDs."},
    {"topk",checked<topk_impl>,METH_VARARGS,"Audit exact digest/node comparator."},
    {nullptr,nullptr,0,nullptr}};
PyModuleDef module = {PyModuleDef_HEAD_INIT,"_rcd_native",nullptr,-1,methods};
}
PyMODINIT_FUNC PyInit__rcd_native() { return PyModule_Create(&module); }
