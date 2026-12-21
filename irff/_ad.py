"""Reverse-mode automatic differentiation engine for :mod:`irff.irff`.

The core is implemented in Cython (``irff._ad_core``): one typed ``_Op``
record per elementary operation and a C-level reverse sweep.  The pure-python
``irff._ad_py`` implementation is kept as a fallback for installs where the
extension was not built.  Both expose the same ``Tape`` / ``Var`` / op API.
"""

try:
    from ._ad_core import (Tape, Var, add, sub, mul, div, power, exp, log,
                           sqrt, abs_, abs, square, sin, cos, tanh, acos,
                           ceil, sigmoid, relu, clip, where, sum_, sum, prod,
                           expand, squeeze, inv, transpose, matmul, stack,
                           scatter, pgather)
except ImportError:  # pragma: no cover - numpy-only fallback
    from ._ad_py import (Tape, Var, add, sub, mul, div, power, exp, log,
                         sqrt, abs_, abs, square, sin, cos, tanh, acos,
                         ceil, sigmoid, relu, clip, where, sum_, sum, prod,
                         expand, squeeze, inv, transpose, matmul, stack,
                         scatter, pgather)
