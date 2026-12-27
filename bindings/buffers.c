// CPython buffer-protocol adapter. All image and overlap operations are in Blood.
// The stable buffer ABI starts at CPython 3.11.
#define PY_SSIZE_T_CLEAN
#define Py_LIMITED_API 0x030B0000
#include <Python.h>
#include "../maskstride.h"

static int aligned_words(const Py_buffer *v) {
    return v->len % 8 == 0 && (uintptr_t)v->buf % 8 == 0;
}

static PyObject *threshold(PyObject *self, PyObject *args) {
    Py_buffer src, dst;
    int cut, high, mode, status;
    if (!PyArg_ParseTuple(args, "y*iiiw*", &src, &cut, &high, &mode, &dst)) return NULL;
    Py_BEGIN_ALLOW_THREADS
    status = ms_threshold(src.buf, src.len, cut, high, mode, dst.buf, dst.len);
    Py_END_ALLOW_THREADS
    PyBuffer_Release(&src);
    PyBuffer_Release(&dst);
    return PyLong_FromLong(status);
}

static PyObject *measure(PyObject *self, PyObject *args) {
    Py_buffer src;
    int h, w, status;
    uint64_t out[5] = {0};
    if (!PyArg_ParseTuple(args, "y*ii", &src, &h, &w)) return NULL;
    Py_BEGIN_ALLOW_THREADS
    status = ms_measure(src.buf, src.len, h, w, out, 5);
    Py_END_ALLOW_THREADS
    PyBuffer_Release(&src);
    if (status != 1) {
        PyErr_SetString(PyExc_ValueError, "Invalid image buffer or native measurement failure");
        return NULL;
    }
    return Py_BuildValue("(i(iiii))", (int)out[0], (int)out[1], (int)out[2],
                         (int)out[3], (int)out[4]);
}

static PyObject *pack(PyObject *self, PyObject *args) {
    Py_buffer src, dst;
    int h, w, status = -1;
    if (!PyArg_ParseTuple(args, "y*iiw*", &src, &h, &w, &dst)) return NULL;
    if (aligned_words(&dst)) {
        Py_BEGIN_ALLOW_THREADS
        status = ms_pack(src.buf, src.len, h, w, dst.buf, dst.len/8);
        Py_END_ALLOW_THREADS
    }
    PyBuffer_Release(&src);
    PyBuffer_Release(&dst);
    return PyLong_FromLong(status);
}

static PyObject *score(PyObject *self, PyObject *args) {
    Py_buffer a,b,out;
    int h,w,mode,status = -1;
    if (!PyArg_ParseTuple(args, "y*y*iiiw*", &a, &b, &h, &w, &mode, &out)) return NULL;
    if (aligned_words(&out) && aligned_words(&a) && aligned_words(&b)) {
        Py_BEGIN_ALLOW_THREADS
        status = ms_pairwise(a.buf, a.len/8, b.buf, b.len/8, h, w, mode, out.buf, out.len/8);
        Py_END_ALLOW_THREADS
    }
    PyBuffer_Release(&a);
    PyBuffer_Release(&b);
    PyBuffer_Release(&out);
    return PyLong_FromLong(status);
}

static PyMethodDef methods[] = {
    {"threshold", threshold, METH_VARARGS, NULL}, {"measure", measure, METH_VARARGS, NULL},
    {"pack", pack, METH_VARARGS, NULL}, {"score", score, METH_VARARGS, NULL},
    {NULL, NULL, 0, NULL}
};
static struct PyModuleDef mod = {
    PyModuleDef_HEAD_INIT, "_msbuffers", NULL, -1, methods
};
PyMODINIT_FUNC PyInit__msbuffers(void) { return PyModule_Create(&mod); }
