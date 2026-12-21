"""Minimal reverse-mode automatic differentiation for numpy arrays.

This module provides the analytic-gradient engine used by :mod:`irff.irff`.
It is deliberately small and dependency-free (only numpy): every elementary
operation records its inputs and a backward closure on a :class:`Tape`, and a
single reverse sweep accumulates adjoints with machine precision.

The design mirrors the chain rule used by GULP's ``reaxffmd.F90``: quantities
that GULP holds fixed while differentiating (e.g. the QEQ charges) are simply
plain numpy arrays wrapped as constant :class:`Var` objects, so they never
receive an adjoint.
"""

import numpy as np


class Tape:
    """A record of operations for one forward evaluation."""

    __slots__ = ("ops",)

    def __init__(self):
        self.ops = []

    def reset(self):
        self.ops.clear()

    def record(self, inputs, backward):
        """Record ``backward`` which distributes the output adjoint to inputs."""
        self.ops.append((inputs, backward))

    def variable(self, value):
        """Create a non-constant variable belonging to this tape."""
        return Var(value, tape=self)

    def backward(self):
        for _inputs, backward in reversed(self.ops):
            backward()


def _unbroadcast(grad, shape):
    """Sum a gradient back to ``shape`` after numpy broadcasting."""
    grad = np.asarray(grad)
    if grad.shape == shape:
        return grad
    while grad.ndim > len(shape):
        grad = grad.sum(axis=0)
    for axis, size in enumerate(shape):
        if size == 1 and grad.shape[axis] != 1:
            grad = grad.sum(axis=axis, keepdims=True)
    return grad


def _as_var(value, tape):
    if isinstance(value, Var):
        return value
    return Var(value, tape=tape)


class Var:
    """A value on a :class:`Tape` that can accumulate a gradient."""

    __slots__ = ("value", "tape", "grad", "is_const")
    # Make numpy delegate reflected operators (ndarray * Var) to us instead of
    # coercing Var through __array__ and silently dropping the gradient tape.
    __array_priority__ = 1000

    def __init__(self, value, tape=None):
        self.value = np.asarray(value, dtype=np.float64)
        self.tape = tape
        self.grad = np.zeros_like(self.value, dtype=np.float64)
        self.is_const = tape is None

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
        self.grad = self.grad + np.asarray(seed, dtype=np.float64)
        self.tape.backward()

    # -- helpers -------------------------------------------------------------
    @staticmethod
    def _tape_of(*args):
        for arg in args:
            if isinstance(arg, Var) and arg.tape is not None:
                return arg.tape
        return None

    # -- operators -----------------------------------------------------------
    def __add__(self, other):
        return add(self, other)

    __radd__ = __add__

    def __sub__(self, other):
        return sub(self, other)

    def __rsub__(self, other):
        return sub(other, self)

    def __mul__(self, other):
        return mul(self, other)

    __rmul__ = __mul__

    def __truediv__(self, other):
        return div(self, other)

    def __rtruediv__(self, other):
        return div(other, self)

    def __pow__(self, other):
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
        if self.tape is None:
            return Var(self.value[key])
        out = Var(self.value[key], tape=self.tape)

        def bwd():
            np.add.at(self.grad, key, out.grad)

        self.tape.record((self,), bwd)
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
        return "Var(shape={}, value={})".format(self.value.shape, self.value)


def _binary(name, forward, backward_a, backward_b):
    """Build a binary op with broadcasting-aware backward."""

    def fn(a, b):
        tape = Var._tape_of(a, b)
        av, bv = _as_var(a, tape), _as_var(b, tape)
        if tape is None:
            return Var(forward(av.value, bv.value))
        out = Var(forward(av.value, bv.value), tape=tape)
        a_const, b_const = not isinstance(a, Var) or a.is_const, not isinstance(b, Var) or b.is_const

        def bwd():
            g = out.grad
            if not a_const:
                av.grad = av.grad + _unbroadcast(backward_a(g, av.value, bv.value), av.value.shape)
            if not b_const:
                bv.grad = bv.grad + _unbroadcast(backward_b(g, av.value, bv.value), bv.value.shape)

        tape.record((av, bv), bwd)
        return out

    fn.__name__ = name
    return fn


add = _binary("add", lambda a, b: a + b,
              lambda g, a, b: g, lambda g, a, b: g)
sub = _binary("sub", lambda a, b: a - b,
              lambda g, a, b: g, lambda g, a, b: -g)
mul = _binary("mul", lambda a, b: a * b,
              lambda g, a, b: g * b, lambda g, a, b: g * a)
div = _binary("div", lambda a, b: a / b,
              lambda g, a, b: g / b, lambda g, a, b: -g * a / (b * b))
def _power_grad_a(g, a, b):
    if np.all(np.asarray(b) == 0):
        return np.zeros_like(np.asarray(a), dtype=np.float64)
    b_is_int = np.equal(b, np.round(b))
    valid = (a > 0) | b_is_int
    safe = np.where(valid, a, 1.0)
    ga = g * b * np.power(safe, b - 1.0)
    return np.where(valid, ga, 0.0)


power = _binary("power", lambda a, b: a ** b,
                _power_grad_a,
                lambda g, a, b: g * np.power(a, b) * np.log(np.where(a > 0, a, 1.0)))


def _unary(name, forward, backward):
    def fn(x):
        tape = x.tape if isinstance(x, Var) else None
        xv = _as_var(x, tape)
        if tape is None or (isinstance(x, Var) and x.is_const):
            return Var(forward(xv.value))
        out = Var(forward(xv.value), tape=tape)

        def bwd():
            xv.grad = xv.grad + backward(out.grad, xv.value, out.value)

        tape.record((xv,), bwd)
        return out

    fn.__name__ = name
    return fn


exp = _unary("exp", np.exp, lambda g, x, y: g * y)
log = _unary("log", np.log, lambda g, x, y: g / np.where(x != 0, x, 1.0))
sqrt = _unary("sqrt", np.sqrt, lambda g, x, y: g / (2.0 * np.where(y != 0, y, 1.0)))
abs_ = _unary("abs", np.abs, lambda g, x, y: g * np.sign(x))
abs = abs_
square = _unary("square", np.square, lambda g, x, y: g * 2.0 * x)
sin = _unary("sin", np.sin, lambda g, x, y: g * np.cos(x))
cos = _unary("cos", np.cos, lambda g, x, y: -g * np.sin(x))
tanh = _unary("tanh", np.tanh, lambda g, x, y: g * (1.0 - y * y))


def acos(x):
    """arccos with a clamped argument to avoid NaN from round-off."""
    tape = x.tape if isinstance(x, Var) else None
    xv = _as_var(x, tape)
    clipped = np.clip(xv.value, -1.0, 1.0)
    if tape is None or (isinstance(x, Var) and x.is_const):
        return Var(np.arccos(clipped))
    out = Var(np.arccos(clipped), tape=tape)

    def bwd():
        denom = np.sqrt(np.maximum(1.0 - clipped * clipped, 1e-12))
        xv.grad = xv.grad - out.grad / denom

    tape.record((xv,), bwd)
    return out


def ceil(x):
    """Piecewise-constant ceiling; gradient is zero almost everywhere."""
    tape = x.tape if isinstance(x, Var) else None
    xv = _as_var(x, tape)
    if tape is None or (isinstance(x, Var) and x.is_const):
        return Var(np.ceil(xv.value))
    out = Var(np.ceil(xv.value), tape=tape)

    def bwd():
        pass  # d(ceil)/dx = 0 away from integer boundaries

    tape.record((xv,), bwd)
    return out


def sigmoid(x):
    return 1.0 / (1.0 + exp(-x))


def relu(x):
    tape = x.tape if isinstance(x, Var) else None
    xv = _as_var(x, tape)
    if tape is None or (isinstance(x, Var) and x.is_const):
        return Var(np.maximum(xv.value, 0.0))
    out = Var(np.maximum(xv.value, 0.0), tape=tape)

    def bwd():
        xv.grad = xv.grad + out.grad * (xv.value > 0.0)

    tape.record((xv,), bwd)
    return out


def clip(x, low, high):
    tape = x.tape if isinstance(x, Var) else None
    xv = _as_var(x, tape)
    if tape is None or (isinstance(x, Var) and x.is_const):
        return Var(np.clip(xv.value, low, high))
    out = Var(np.clip(xv.value, low, high), tape=tape)

    def bwd():
        mask = (xv.value >= low) & (xv.value <= high)
        xv.grad = xv.grad + out.grad * mask

    tape.record((xv,), bwd)
    return out


def where(cond, x, y):
    """Element-wise select; ``cond`` is a plain boolean array."""
    cond = np.asarray(cond, dtype=bool)
    tape = Var._tape_of(x, y)
    xv, yv = _as_var(x, tape), _as_var(y, tape)
    if tape is None:
        return Var(np.where(cond, xv.value, yv.value))
    out = Var(np.where(cond, xv.value, yv.value), tape=tape)
    x_const = not isinstance(x, Var) or x.is_const
    y_const = not isinstance(y, Var) or y.is_const

    def bwd():
        g = out.grad
        if not x_const:
            xv.grad = xv.grad + _unbroadcast(g * cond, xv.value.shape)
        if not y_const:
            yv.grad = yv.grad + _unbroadcast(g * (~cond), yv.value.shape)

    tape.record((xv, yv), bwd)
    return out


def sum_(x, axis=None, keepdims=False):
    tape = x.tape if isinstance(x, Var) else None
    xv = _as_var(x, tape)
    if tape is None or (isinstance(x, Var) and x.is_const):
        return Var(np.sum(xv.value, axis=axis, keepdims=keepdims))
    out = Var(np.sum(xv.value, axis=axis, keepdims=keepdims), tape=tape)

    def bwd():
        if axis is None:
            g = np.full(xv.value.shape, out.grad)
        else:
            g = np.expand_dims(out.grad, axis=axis) if keepdims else np.broadcast_to(
                np.expand_dims(out.grad, axis=axis), xv.value.shape)
        xv.grad = xv.grad + g

    tape.record((xv,), bwd)
    return out


def expand(x, axis):
    """Insert a length-1 axis; backward squeezes the adjoint."""
    tape = x.tape if isinstance(x, Var) else None
    xv = _as_var(x, tape)
    if tape is None or (isinstance(x, Var) and x.is_const):
        return Var(np.expand_dims(xv.value, axis=axis))
    out = Var(np.expand_dims(xv.value, axis=axis), tape=tape)

    def bwd():
        xv.grad = xv.grad + np.squeeze(out.grad, axis=axis)

    tape.record((xv,), bwd)
    return out


def squeeze(x, axis=None):
    """Remove length-1 axes; backward restores them."""
    tape = x.tape if isinstance(x, Var) else None
    xv = _as_var(x, tape)
    if tape is None or (isinstance(x, Var) and x.is_const):
        return Var(np.squeeze(xv.value, axis=axis))
    shape = xv.value.shape
    out = Var(np.squeeze(xv.value, axis=axis), tape=tape)

    def bwd():
        xv.grad = xv.grad + np.reshape(out.grad, shape)

    tape.record((xv,), bwd)
    return out


def prod(x, axis=None, keepdims=False):
    """Product reduction; backward via the product rule."""
    tape = x.tape if isinstance(x, Var) else None
    xv = _as_var(x, tape)
    if tape is None or (isinstance(x, Var) and x.is_const):
        return Var(np.prod(xv.value, axis=axis, keepdims=keepdims))
    out = Var(np.prod(xv.value, axis=axis, keepdims=keepdims), tape=tape)

    def bwd():
        if axis is None:
            g = np.full(xv.value.shape, out.grad)
            prod_val = out.value
        else:
            g = np.expand_dims(out.grad, axis=axis) if keepdims else np.broadcast_to(
                np.expand_dims(out.grad, axis=axis), xv.value.shape)
            # Broadcast the reduced product along the reduction axis so the
            # product rule d(prod_j x_j)/dx_i = prod/x_i scales the right slice.
            prod_val = out.value if keepdims else np.expand_dims(out.value, axis=axis)
        xv.grad = xv.grad + g * prod_val / np.where(xv.value != 0, xv.value, 1.0)

    tape.record((xv,), bwd)
    return out


def inv(x):
    """Matrix inverse with analytic backward: dA = -A^-T g A^-T."""
    tape = x.tape if isinstance(x, Var) else None
    xv = _as_var(x, tape)
    if tape is None or (isinstance(x, Var) and x.is_const):
        return Var(np.linalg.inv(xv.value))
    out = Var(np.linalg.inv(xv.value), tape=tape)

    def bwd():
        xv.grad = xv.grad - np.matmul(out.value.T,
                                      np.matmul(out.grad, out.value.T))

    tape.record((xv,), bwd)
    return out


def transpose(x, axes=None):
    tape = x.tape if isinstance(x, Var) else None
    xv = _as_var(x, tape)
    if tape is None or (isinstance(x, Var) and x.is_const):
        return Var(np.transpose(xv.value, axes=axes))
    perm = np.arange(xv.value.ndim)[::-1] if axes is None else np.asarray(axes)
    out = Var(np.transpose(xv.value, axes=axes), tape=tape)

    def bwd():
        xv.grad = xv.grad + np.transpose(out.grad, axes=np.argsort(perm))

    tape.record((xv,), bwd)
    return out


def matmul(a, b):
    tape = Var._tape_of(a, b)
    av, bv = _as_var(a, tape), _as_var(b, tape)
    if tape is None:
        return Var(np.matmul(av.value, bv.value))
    out = Var(np.matmul(av.value, bv.value), tape=tape)
    a_const = not isinstance(a, Var) or a.is_const
    b_const = not isinstance(b, Var) or b.is_const

    def bwd():
        g = out.grad
        if not a_const:
            da = np.matmul(g, bv.value.swapaxes(-1, -2))
            av.grad = av.grad + _unbroadcast(da, av.value.shape)
        if not b_const:
            if bv.value.ndim == 2 and av.value.ndim > 2:
                # batched A @ single B: sum contributions over all batch dims
                k = av.value.shape[-2]
                av2 = av.value.reshape(-1, k, av.value.shape[-1])
                g2 = g.reshape(-1, k, g.shape[-1])
                db = np.einsum('bmk,bmn->kn', av2, g2)
            else:
                db = np.matmul(av.value.swapaxes(-1, -2), g)
            bv.grad = bv.grad + _unbroadcast(db, bv.value.shape)

    tape.record((av, bv), bwd)
    return out


def stack(values, axis=0):
    """Stack Vars into a new Var (used by the NN message-passing path)."""
    tape = Var._tape_of(*values)
    vars_ = [_as_var(v, tape) for v in values]
    if tape is None:
        return Var(np.stack([v.value for v in vars_], axis=axis))
    out = Var(np.stack([v.value for v in vars_], axis=axis), tape=tape)
    const = [not isinstance(v, Var) or v.is_const for v in values]

    def bwd():
        g = np.asarray(out.grad)
        for i, v in enumerate(vars_):
            if not const[i]:
                idx = [slice(None)] * g.ndim
                idx[axis] = i
                v.grad = v.grad + g[tuple(idx)]

    tape.record(tuple(vars_), bwd)
    return out

# friendly aliases
sum = sum_


def scatter(x, idx, n):
    """Scatter edge values onto atoms: ``out[a] = sum(x[e] for idx[e]==a)``."""
    tape = x.tape if isinstance(x, Var) else None
    xv = _as_var(x, tape)
    idxv = np.asarray(idx, dtype=np.intp)
    val = np.zeros((n,) + xv.value.shape[1:], dtype=np.float64)
    np.add.at(val, idxv, xv.value)
    if tape is None or (isinstance(x, Var) and x.is_const):
        return Var(val)
    out = Var(val, tape=tape)

    def bwd():
        xv.grad = xv.grad + out.grad[idxv]

    tape.record((xv,), bwd)
    return out


def pgather(x, idx):
    """Gather edges by index, returning 0 where ``idx == -1``."""
    tape = x.tape if isinstance(x, Var) else None
    xv = _as_var(x, tape)
    idxv = np.asarray(idx, dtype=np.intp)
    ok = idxv >= 0
    val = np.where(ok, xv.value[np.maximum(idxv, 0)], 0.0)
    if tape is None or (isinstance(x, Var) and x.is_const):
        return Var(val)
    out = Var(val, tape=tape)

    def bwd():
        np.add.at(xv.grad, idxv[ok], out.grad[ok])

    tape.record((xv,), bwd)
    return out
