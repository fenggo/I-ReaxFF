# cython: language_level=3
"""Cython reverse-mode automatic differentiation core.

Drop-in replacement for the pure-python ``_ad_py`` module.  The public API
(``Tape``, ``Var`` and the elementary ops) is identical, so the energy
expression in ``irff.irff`` is unchanged.

The tape stores one small ``_Op`` record per elementary operation instead of a
Python closure, and the reverse sweep is a C-level loop dispatching on integer
opcodes.  Gradients are accumulated in place with ``np.add(..., out=...)`` to
avoid allocating a fresh adjoint array at every step.
"""

import numpy as np
cimport numpy as cnp
cimport cython

cnp.import_array()

cdef enum:
    OP_ADD = 1
    OP_SUB = 2
    OP_MUL = 3
    OP_DIV = 4
    OP_POW = 5
    OP_EXP = 6
    OP_LOG = 7
    OP_SQRT = 8
    OP_ABS = 9
    OP_SQUARE = 10
    OP_SIN = 11
    OP_COS = 12
    OP_TANH = 13
    OP_ACOS = 14
    OP_CEIL = 15
    OP_RELU = 16
    OP_CLIP = 17
    OP_WHERE = 18
    OP_SUM = 19
    OP_PROD = 20
    OP_EXPAND = 21
    OP_SQUEEZE = 22
    OP_INV = 23
    OP_TRANSPOSE = 24
    OP_MATMUL = 25
    OP_INDEX = 26
    OP_STACK = 27
    OP_SCATTER = 28
    OP_PGATHER = 29


cdef class _Op:
    """One recorded elementary operation."""
    cdef int code
    cdef int out
    cdef int a
    cdef int b
    cdef bint a_const
    cdef bint b_const
    cdef object data


cdef class Tape:
    """A record of operations for one forward evaluation."""
    cdef public list ops
    cdef public list pool      # all Vars created on this tape, indexed by vid

    def __init__(self):
        self.ops = []
        self.pool = []

    def reset(self):
        self.ops = []
        self.pool = []

    cpdef Var variable(self, value):
        """Create a non-constant variable belonging to this tape."""
        return _new_var(value, self)

    cpdef backward(self):
        """Run the reverse sweep (C-level dispatch loop)."""
        cdef Py_ssize_t i
        cdef _Op op
        for i in range(len(self.ops) - 1, -1, -1):
            op = <_Op>self.ops[i]
            _apply(self, op)


cdef class Var:
    """A value on a :class:`Tape` that can accumulate a gradient."""
    cdef public cnp.ndarray value
    cdef public cnp.ndarray grad
    cdef public Tape tape
    cdef public bint is_const
    cdef public int vid
    # Make numpy delegate reflected operators (ndarray * Var) to us instead of
    # coercing Var through __array__ and silently dropping the gradient tape.
    __array_priority__ = 1000

    def __init__(self, value, tape=None):
        self.value = np.asarray(value, dtype=np.float64)
        self.grad = np.zeros_like(self.value, dtype=np.float64)
        self.tape = tape
        self.is_const = tape is None
        self.vid = -1

    # -- gradient bookkeeping ------------------------------------------------
    def zero_grad(self):
        self.grad = np.zeros_like(self.value, dtype=np.float64)

    def backward(self, seed=None):
        """Run the reverse sweep from this (normally scalar) variable."""
        if self.tape is None:
            return
        self.zero_grad()
        if seed is None:
            seed = np.ones_like(self.value)
        np.add(self.grad, np.asarray(seed, dtype=np.float64), out=self.grad)
        self.tape.backward()

    # -- helpers -------------------------------------------------------------
    @staticmethod
    def _tape_of(*args):
        for arg in args:
            if isinstance(arg, Var) and (<Var>arg).tape is not None:
                return (<Var>arg).tape
        return None

    # -- operators -----------------------------------------------------------
    def __add__(self, other):
        return add(self, other)

    def __radd__(self, other):
        return add(self, other)

    def __sub__(self, other):
        return sub(self, other)

    def __rsub__(self, other):
        return sub(other, self)

    def __mul__(self, other):
        return mul(self, other)

    def __rmul__(self, other):
        return mul(self, other)

    def __truediv__(self, other):
        return div(self, other)

    def __rtruediv__(self, other):
        return div(other, self)

    def __pow__(self, other, modulo):
        return power(self, other)

    def __rpow__(self, other):
        return power(other, self)

    def __neg__(self):
        return mul(-1.0, self)

    def __abs__(self):
        return abs_(self)

    # -- reduction / conversion ---------------------------------------------
    def sum(self, axis=None, keepdims=False):
        return sum_(self, axis=axis, keepdims=keepdims)

    def __matmul__(self, other):
        return matmul(self, other)

    def __getitem__(self, key):
        """Indexing with a backward scatter (handles repeated indices)."""
        cdef Var out
        if self.tape is None:
            return Var(self.value[key])
        out = _new_var(self.value[key], self.tape)
        _record(self.tape, OP_INDEX, out, self, None, False, True, key)
        return out

    @property
    def T(self):
        return transpose(self)

    def transpose(self, axes=None):
        return transpose(self, axes)

    def __len__(self):
        return len(self.value)

    def __float__(self):
        return float(self.value)

    def __array__(self, dtype=None):
        return np.asarray(self.value, dtype=dtype)

    def __repr__(self):
        return "Var(shape={}, value={})".format((<object>self.value).shape, self.value)


# ---------------------------------------------------------------------------
# tape helpers
# ---------------------------------------------------------------------------
cdef Var _new_var(object value, Tape tape):
    cdef Var v = Var(value, tape)
    if tape is not None:
        v.vid = len(tape.pool)
        tape.pool.append(v)
    return v


cdef void _ensure_pool(Tape tape, Var v):
    """Constants created outside the tape still need a slot when recorded."""
    if v is not None and v.vid < 0:
        v.vid = len(tape.pool)
        tape.pool.append(v)


cdef Tape _tape_of(object a, object b=None):
    if isinstance(a, Var) and (<Var>a).tape is not None:
        return (<Var>a).tape
    if isinstance(b, Var) and (<Var>b).tape is not None:
        return (<Var>b).tape
    return None


cdef Var _as_var(object value, Tape tape):
    if isinstance(value, Var):
        return <Var>value
    return _new_var(value, tape)


cdef void _record(Tape tape, int code, Var out, Var a, Var b,
                  bint a_const, bint b_const, object data):
    cdef _Op op = _Op.__new__(_Op)
    _ensure_pool(tape, out)
    _ensure_pool(tape, a)
    _ensure_pool(tape, b)
    op.code = code
    op.out = out.vid
    op.a = a.vid if a is not None else -1
    op.b = b.vid if b is not None else -1
    op.a_const = a_const
    op.b_const = b_const
    op.data = data
    tape.ops.append(op)


cdef object _unbroadcast(object grad, tuple shape):
    """Sum a gradient back to ``shape`` after numpy broadcasting."""
    cdef object g = np.asarray(grad)
    cdef int axis, size
    if (<object>g).shape == shape:
        return g
    while g.ndim > len(shape):
        g = g.sum(axis=0)
    for axis, size in enumerate(shape):
        if size == 1 and g.shape[axis] != 1:
            g = g.sum(axis=axis, keepdims=True)
    return g


cdef void _accum(Var v, object delta) except *:
    """In-place adjoint accumulation with broadcasting-safe shape."""
    np.add(v.grad, _unbroadcast(delta, (<object>v.value).shape), out=v.grad)


cdef object _fwd_binary(int code, object a, object b):
    if code == OP_ADD:
        return a + b
    elif code == OP_SUB:
        return a - b
    elif code == OP_MUL:
        return a * b
    elif code == OP_DIV:
        return a / b
    elif code == OP_POW:
        return a ** b
    return a + b


cdef object _fwd_unary(int code, object x, object data):
    if code == OP_EXP:
        return np.exp(x)
    elif code == OP_LOG:
        return np.log(x)
    elif code == OP_SQRT:
        return np.sqrt(x)
    elif code == OP_ABS:
        return np.abs(x)
    elif code == OP_SQUARE:
        return np.square(x)
    elif code == OP_SIN:
        return np.sin(x)
    elif code == OP_COS:
        return np.cos(x)
    elif code == OP_TANH:
        return np.tanh(x)
    elif code == OP_ACOS:
        return np.arccos(data)
    elif code == OP_CEIL:
        return np.ceil(x)
    elif code == OP_RELU:
        return np.maximum(x, 0.0)
    elif code == OP_CLIP:
        return np.clip(x, data[0], data[1])
    return np.exp(x)


cdef Var _bin(object a, object b, int code):
    cdef Tape tape = _tape_of(a, b)
    cdef Var av = _as_var(a, tape), bv = _as_var(b, tape)
    cdef Var out
    cdef bint a_const, b_const
    if tape is None:
        return Var(_fwd_binary(code, av.value, bv.value))
    out = _new_var(_fwd_binary(code, av.value, bv.value), tape)
    a_const = not isinstance(a, Var) or (<Var>a).is_const
    b_const = not isinstance(b, Var) or (<Var>b).is_const
    _record(tape, code, out, av, bv, a_const, b_const, None)
    return out


def add(a, b):
    return _bin(a, b, OP_ADD)


def sub(a, b):
    return _bin(a, b, OP_SUB)


def mul(a, b):
    return _bin(a, b, OP_MUL)


def div(a, b):
    return _bin(a, b, OP_DIV)


def power(a, b):
    return _bin(a, b, OP_POW)


cdef Var _un(object x, int code, object data=None):
    cdef Tape tape = x.tape if isinstance(x, Var) else None
    cdef Var xv = _as_var(x, tape)
    cdef Var out
    if tape is None or (isinstance(x, Var) and (<Var>x).is_const):
        return Var(_fwd_unary(code, xv.value, data))
    out = _new_var(_fwd_unary(code, xv.value, data), tape)
    _record(tape, code, out, xv, None, False, True, data)
    return out


def exp(x):
    return _un(x, OP_EXP)


def log(x):
    return _un(x, OP_LOG)


def sqrt(x):
    return _un(x, OP_SQRT)


def abs_(x):
    return _un(x, OP_ABS)


abs = abs_


def square(x):
    return _un(x, OP_SQUARE)


def sin(x):
    return _un(x, OP_SIN)


def cos(x):
    return _un(x, OP_COS)


def tanh(x):
    return _un(x, OP_TANH)


def acos(x):
    """arccos with a clamped argument to avoid NaN from round-off."""
    cdef object clipped = np.clip(_as_var(x, None).value, -1.0, 1.0)
    return _un(x, OP_ACOS, clipped)


def ceil(x):
    """Piecewise-constant ceiling; gradient is zero almost everywhere."""
    return _un(x, OP_CEIL)


def sigmoid(x):
    return 1.0 / (1.0 + exp(-x))


def relu(x):
    return _un(x, OP_RELU)


def clip(x, low, high):
    return _un(x, OP_CLIP, (low, high))


def where(cond, x, y):
    """Element-wise select; ``cond`` is a plain boolean array."""
    cdef Tape tape = _tape_of(x, y)
    cdef cnp.ndarray c = np.asarray(cond, dtype=bool)
    cdef Var xv = _as_var(x, tape), yv = _as_var(y, tape)
    cdef Var out
    cdef bint x_const, y_const
    if tape is None:
        return Var(np.where(c, xv.value, yv.value))
    out = _new_var(np.where(c, xv.value, yv.value), tape)
    x_const = not isinstance(x, Var) or (<Var>x).is_const
    y_const = not isinstance(y, Var) or (<Var>y).is_const
    _record(tape, OP_WHERE, out, xv, yv, x_const, y_const, c)
    return out


cdef object _axis_data(object axis, bint keepdims):
    return (axis, keepdims)


def sum_(x, axis=None, keepdims=False):
    cdef Tape tape = x.tape if isinstance(x, Var) else None
    cdef Var xv = _as_var(x, tape)
    cdef Var out
    if tape is None or (isinstance(x, Var) and (<Var>x).is_const):
        return Var(np.sum(xv.value, axis=axis, keepdims=keepdims))
    out = _new_var(np.sum(xv.value, axis=axis, keepdims=keepdims), tape)
    _record(tape, OP_SUM, out, xv, None, False, True,
            _axis_data(axis, keepdims))
    return out


def prod(x, axis=None, keepdims=False):
    cdef Tape tape = x.tape if isinstance(x, Var) else None
    cdef Var xv = _as_var(x, tape)
    cdef Var out
    if tape is None or (isinstance(x, Var) and (<Var>x).is_const):
        return Var(np.prod(xv.value, axis=axis, keepdims=keepdims))
    out = _new_var(np.prod(xv.value, axis=axis, keepdims=keepdims), tape)
    _record(tape, OP_PROD, out, xv, None, False, True,
            _axis_data(axis, keepdims))
    return out


cdef object _reduce_grad(Var xv, Var out, object data):
    """Broadcast the adjoint of a reduction back to the input shape."""
    cdef object axis = data[0]
    cdef bint keepdims = data[1]
    if axis is None:
        return np.full((<object>xv.value).shape, out.grad)
    if keepdims:
        return np.expand_dims(out.grad, axis=axis)
    return np.broadcast_to(np.expand_dims(out.grad, axis=axis),
                           (<object>xv.value).shape)


def expand(x, axis):
    """Insert a length-1 axis; backward squeezes the adjoint."""
    cdef Tape tape = x.tape if isinstance(x, Var) else None
    cdef Var xv = _as_var(x, tape)
    cdef Var out
    if tape is None or (isinstance(x, Var) and (<Var>x).is_const):
        return Var(np.expand_dims(xv.value, axis=axis))
    out = _new_var(np.expand_dims(xv.value, axis=axis), tape)
    _record(tape, OP_EXPAND, out, xv, None, False, True, axis)
    return out


def squeeze(x, axis=None):
    """Remove length-1 axes; backward restores them."""
    cdef Tape tape = x.tape if isinstance(x, Var) else None
    cdef Var xv = _as_var(x, tape)
    cdef Var out
    cdef tuple shape = (<object>xv.value).shape
    if tape is None or (isinstance(x, Var) and (<Var>x).is_const):
        return Var(np.squeeze(xv.value, axis=axis))
    out = _new_var(np.squeeze(xv.value, axis=axis), tape)
    _record(tape, OP_SQUEEZE, out, xv, None, False, True, shape)
    return out


def inv(x):
    """Matrix inverse with analytic backward: dA = -A^-T g A^-T."""
    cdef Tape tape = x.tape if isinstance(x, Var) else None
    cdef Var xv = _as_var(x, tape)
    cdef Var out
    if tape is None or (isinstance(x, Var) and (<Var>x).is_const):
        return Var(np.linalg.inv(xv.value))
    out = _new_var(np.linalg.inv(xv.value), tape)
    _record(tape, OP_INV, out, xv, None, False, True, None)
    return out


def transpose(x, axes=None):
    cdef Tape tape = x.tape if isinstance(x, Var) else None
    cdef Var xv = _as_var(x, tape)
    cdef Var out
    cdef object perm = np.arange(xv.value.ndim)[::-1] if axes is None else np.asarray(axes)
    if tape is None or (isinstance(x, Var) and (<Var>x).is_const):
        return Var(np.transpose(xv.value, axes=axes))
    out = _new_var(np.transpose(xv.value, axes=axes), tape)
    _record(tape, OP_TRANSPOSE, out, xv, None, False, True, np.argsort(perm))
    return out


def matmul(a, b):
    cdef Tape tape = _tape_of(a, b)
    cdef Var av = _as_var(a, tape), bv = _as_var(b, tape)
    cdef Var out
    cdef bint a_const, b_const
    if tape is None:
        return Var(np.matmul(av.value, bv.value))
    out = _new_var(np.matmul(av.value, bv.value), tape)
    a_const = not isinstance(a, Var) or (<Var>a).is_const
    b_const = not isinstance(b, Var) or (<Var>b).is_const
    _record(tape, OP_MATMUL, out, av, bv, a_const, b_const, None)
    return out


def stack(values, axis=0):
    """Stack Vars into a new Var (used by the NN message-passing path)."""
    cdef Tape tape
    cdef list vars_ = []
    cdef list ids = []
    cdef list consts = []
    cdef Var v
    cdef Var out
    for val in values:
        if isinstance(val, Var) and (<Var>val).tape is not None:
            tape = (<Var>val).tape
            break
    else:
        tape = None
    for val in values:
        v = _as_var(val, tape)
        vars_.append(v)
        consts.append(not isinstance(val, Var) or (<Var>val).is_const)
    if tape is None:
        return Var(np.stack([v.value for v in vars_], axis=axis))
    out = _new_var(np.stack([v.value for v in vars_], axis=axis), tape)
    for v in vars_:
        _ensure_pool(tape, v)
        ids.append(v.vid)
    _record(tape, OP_STACK, out, None, None, True, True,
            (axis, tuple(ids), tuple(consts)))
    return out


# ---------------------------------------------------------------------------
# reverse sweep
# ---------------------------------------------------------------------------
cdef void _apply(Tape t, _Op op) except *:
    cdef Var o = <Var>t.pool[op.out]
    cdef Var va, vb, vi
    cdef cnp.ndarray g = o.grad
    cdef cnp.ndarray a_val, b_val
    cdef object data = op.data
    cdef object axis, tmp, prod_val
    cdef Py_ssize_t i, k

    if op.code <= OP_POW:
        va = <Var>t.pool[op.a]
        vb = <Var>t.pool[op.b]
        a_val = va.value
        b_val = vb.value
        if op.code == OP_ADD:
            if not op.a_const: _accum(va, g)
            if not op.b_const: _accum(vb, g)
        elif op.code == OP_SUB:
            if not op.a_const: _accum(va, g)
            if not op.b_const: _accum(vb, -g)
        elif op.code == OP_MUL:
            if not op.a_const: _accum(va, g * b_val)
            if not op.b_const: _accum(vb, g * a_val)
        elif op.code == OP_DIV:
            if not op.a_const: _accum(va, g / b_val)
            if not op.b_const: _accum(vb, -g * a_val / (b_val * b_val))
        elif op.code == OP_POW:
            if not op.a_const:
                _accum(va, _pow_grad_a(g, a_val, b_val))
            if not op.b_const:
                _accum(vb, g * np.power(a_val, b_val) *
                       np.log(np.where(a_val > 0, a_val, 1.0)))
        return

    if op.code <= OP_CLIP:
        va = <Var>t.pool[op.a]
        a_val = va.value
        if op.code == OP_EXP:
            _accum(va, g * o.value)
        elif op.code == OP_LOG:
            _accum(va, g / np.where(a_val != 0, a_val, 1.0))
        elif op.code == OP_SQRT:
            _accum(va, g / (2.0 * np.where(o.value != 0, o.value, 1.0)))
        elif op.code == OP_ABS:
            _accum(va, g * np.sign(a_val))
        elif op.code == OP_SQUARE:
            _accum(va, g * 2.0 * a_val)
        elif op.code == OP_SIN:
            _accum(va, g * np.cos(a_val))
        elif op.code == OP_COS:
            _accum(va, -g * np.sin(a_val))
        elif op.code == OP_TANH:
            _accum(va, g * (1.0 - o.value * o.value))
        elif op.code == OP_ACOS:
            _accum(va, -g / np.sqrt(np.maximum(1.0 - data * data, 1e-12)))
        elif op.code == OP_CEIL:
            pass  # d(ceil)/dx = 0 away from integer boundaries
        elif op.code == OP_RELU:
            _accum(va, g * (a_val > 0.0))
        elif op.code == OP_CLIP:
            _accum(va, g * ((a_val >= data[0]) & (a_val <= data[1])))
        return

    if op.code == OP_WHERE:
        va = <Var>t.pool[op.a]
        vb = <Var>t.pool[op.b]
        if not op.a_const: _accum(va, g * data)
        if not op.b_const: _accum(vb, g * (~data))
        return

    if op.code == OP_SUM or op.code == OP_PROD:
        va = <Var>t.pool[op.a]
        tmp = _reduce_grad(va, o, data)
        if op.code == OP_PROD:
            # Product rule: d(prod_j x_j)/dx_i = prod / x_i.  The reduced
            # value must be broadcast along the *reduction* axis; numpy
            # otherwise aligns a (K,) result with the last axis and scales
            # the wrong slice (e.g. columns instead of rows for axis=1).
            axis = data[0]
            if axis is not None and not data[1]:  # keepdims=False
                prod_val = np.expand_dims(o.value, axis=axis)
            else:
                prod_val = o.value
            tmp = tmp * prod_val / np.where(va.value != 0, va.value, 1.0)
        _accum(va, tmp)
        return

    if op.code == OP_EXPAND:
        va = <Var>t.pool[op.a]
        _accum(va, np.squeeze(g, axis=data))
        return

    if op.code == OP_SQUEEZE:
        va = <Var>t.pool[op.a]
        _accum(va, np.reshape(g, data))
        return

    if op.code == OP_INV:
        va = <Var>t.pool[op.a]
        _accum(va, -np.matmul(o.value.T, np.matmul(g, o.value.T)))
        return

    if op.code == OP_TRANSPOSE:
        va = <Var>t.pool[op.a]
        _accum(va, np.transpose(g, axes=data))
        return

    if op.code == OP_MATMUL:
        va = <Var>t.pool[op.a]
        vb = <Var>t.pool[op.b]
        a_val = va.value
        b_val = vb.value
        if not op.a_const:
            _accum(va, np.matmul(g, b_val.swapaxes(-1, -2)))
        if not op.b_const:
            if b_val.ndim == 2 and a_val.ndim > 2:
                # batched A @ single B: sum contributions over batch dims
                k = (<object>a_val).shape[-2]
                tmp = np.einsum('bmk,bmn->kn',
                                a_val.reshape(-1, k, (<object>a_val).shape[-1]),
                                g.reshape(-1, k, (<object>g).shape[-1]))
            else:
                tmp = np.matmul(a_val.swapaxes(-1, -2), g)
            _accum(vb, tmp)
        return

    if op.code == OP_INDEX:
        va = <Var>t.pool[op.a]
        np.add.at(va.grad, data, g)
        return

    if op.code == OP_STACK:
        axis = data[0]
        ids = data[1]
        consts = data[2]
        for i in range(len(ids)):
            if consts[i]:
                continue
            vi = <Var>t.pool[ids[i]]
            idx = [slice(None)] * g.ndim
            idx[axis] = i
            _accum(vi, g[tuple(idx)])
        return

    if op.code == OP_SCATTER:
        # forward: np.add.at(out, idx, x); backward: x.grad += out.grad[idx]
        va = <Var>t.pool[op.a]
        np.add(va.grad, g[data], out=va.grad)
        return

    if op.code == OP_PGATHER:
        # forward: gather with -1 sentinel -> 0; backward: scatter of valid
        va = <Var>t.pool[op.a]
        idx, ok = data[0], data[1]
        np.add.at(va.grad, idx[ok], g[ok])
        return


cdef object _pow_grad_a(cnp.ndarray g, cnp.ndarray a, object b):
    """d/da of a**b, guarding non-positive bases and b == 0."""
    if np.all(np.asarray(b) == 0):
        return np.zeros_like(a, dtype=np.float64)
    b_is_int = np.equal(b, np.round(b))
    valid = (a > 0) | b_is_int
    safe = np.where(valid, a, 1.0)
    ga = g * b * np.power(safe, b - 1.0)
    return np.where(valid, ga, 0.0)


def scatter(x, idx, n):
    """Scatter edge values onto atoms: ``out[a] = sum(x[e] for idx[e]==a)``."""
    cdef Tape tape = x.tape if isinstance(x, Var) else None
    cdef Var xv = _as_var(x, tape)
    cdef object idxv = np.asarray(idx, dtype=np.intp)
    cdef Var out
    cdef object val = np.zeros((n,) + tuple((<object>xv.value).shape[1:]),
                               dtype=np.float64)
    np.add.at(val, idxv, xv.value)
    if tape is None or (isinstance(x, Var) and (<Var>x).is_const):
        return Var(val)
    out = _new_var(val, tape)
    _record(tape, OP_SCATTER, out, xv, None, False, True, idxv)
    return out


def pgather(x, idx):
    """Gather edges by index, returning 0 where ``idx == -1``."""
    cdef Tape tape = x.tape if isinstance(x, Var) else None
    cdef Var xv = _as_var(x, tape)
    cdef object idxv = np.asarray(idx, dtype=np.intp)
    cdef object ok = idxv >= 0
    cdef object val = np.where(ok, xv.value[np.maximum(idxv, 0)], 0.0)
    cdef Var out
    if tape is None or (isinstance(x, Var) and (<Var>x).is_const):
        return Var(val)
    out = _new_var(val, tape)
    _record(tape, OP_PGATHER, out, xv, None, False, True, (idxv, ok))
    return out


# friendly aliases
sum = sum_
