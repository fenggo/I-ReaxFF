# cython: language_level=3
"""C-level declarations for _ad_core (cpdef => no Python call overhead)."""
cimport numpy as cnp

cdef class Tape:
    cdef public list ops, pool
    cpdef Var variable(self, value)
    cpdef backward(self)

cdef class Var:
    cdef public cnp.ndarray value, grad
    cdef public Tape tape
    cdef public bint is_const
    cdef public int vid

cpdef add(a, b)
cpdef sub(a, b)
cpdef mul(a, b)
cpdef div(a, b)
cpdef power(a, b)
cpdef exp(x)
cpdef log(x)
cpdef sqrt(x)
cpdef abs_(x)
cpdef square(x)
cpdef sin(x)
cpdef cos(x)
cpdef tanh(x)
cpdef acos(x)
cpdef ceil(x)
cpdef sigmoid(x)
cpdef relu(x)
cpdef clip(x, low, high)
cpdef where(cond, x, y)
cpdef sum_(x, axis=?, keepdims=?)
cpdef prod(x, axis=?, keepdims=?)
cpdef expand(x, axis)
cpdef squeeze(x, axis=?)
cpdef inv(x)
cpdef transpose(x, axes=?)
cpdef matmul(a, b)
cpdef stack(values, axis=?)
cpdef scatter(x, idx, n)
cpdef pgather(x, idx)
