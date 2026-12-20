"""Structure optimisation with the direct IRFF ASE calculator, gpevo-style.

This mirrors how gpevo relaxes a structure with irff:

* ``gpevo.uspexkit.core.irff_opt`` (the ``calcdata(c='irff')`` path)
* ``gpevo.FunctionFolder.AbinitCode.Write_IRFF.run_irff_relax``
  (``abinitioCode 1``, in-process relaxation)

Both attach ``IRFF(libfile, nn, CalStress=True)`` to an ``Atoms`` copy, wrap it
in ``ExpCellFilter(atoms, scalar_pressure=pressure * GPa)`` and run an ASE
optimiser chosen from bfgs / lbfgs / fire with ``eps`` (fmax), ``max_step`` and
``max_move``.  The gpevo knobs map as follows::

    irffLibfile   -> libfile      irffOptimizer -> optimizer
    irffNN        -> nn           irffEps       -> eps
    irffMaxStep   -> max_step     irffMaxMove   -> max_move
    ExternalPressure -> pressure  (GPa, code-1 path only)

Run with a python that has ase installed, e.g.
    /home/feng/.local/anaconda/bin/python examples/example_ase/optimize.py
"""

import os
import sys

# Prefer the local checkout over any installed irff package.
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

import numpy as np
from ase.filters import ExpCellFilter
from ase.io import read
from ase.optimize import BFGS, FIRE, LBFGS
from ase.units import GPa

from irff.irff import IRFF

FFIELD = os.path.join(ROOT, 'ffield', 'ffield.json')
TRAJ = os.path.join(ROOT, 'test', 'md.traj')

_OPTIMIZERS = {"bfgs": BFGS, "lbfgs": LBFGS, "fire": FIRE}


def irff_opt(atoms, libfile=FFIELD, nn=True, optimizer="bfgs", eps=0.05,
             max_step=500, max_move=0.1, pressure=0.0,
             logfile="aserelax.log", trajectory=None):
    """Relax one Atoms with ReaxFF-nn; same shape as gpevo's ``irff_opt``.

    Returns a *copy* at the relaxed geometry with the calculator detached,
    like ``mace_opt`` / ``irff_opt`` in gpevo: feature extraction is left to
    the caller so no extra relaxation happens later.
    """
    name = str(optimizer).lower()
    if name not in _OPTIMIZERS:
        name = "bfgs"
    opt_cls = _OPTIMIZERS[name]

    atoms = atoms.copy()
    # CalStress=True is required: ExpCellFilter needs the analytic stress.
    atoms.calc = IRFF(libfile=libfile, nn=nn, CalStress=True)
    if nn and not getattr(atoms.calc, "nn", True):
        print("  Warning: ReaxFF-nn block unavailable; using plain ReaxFF")

    ucf = ExpCellFilter(atoms, scalar_pressure=float(pressure) * GPa)
    kwargs = {"logfile": logfile}
    if trajectory is not None:
        kwargs["trajectory"] = trajectory
    if opt_cls is not FIRE:
        kwargs["maxstep"] = float(max_move)
    opt_cls(ucf, **kwargs).run(fmax=float(eps), steps=int(max_step))

    atoms.calc = None
    return atoms


def report(tag, atoms):
    """Energy/force readout; attaches a fresh single-point calculator."""
    a = atoms.copy()
    a.calc = IRFF(libfile=FFIELD, nn=True, CalStress=True)
    print('{:10s}: E = {:14.6f} eV,  max|F| = {:8.4f} eV/Ang,  V = {:8.3f} Ang^3'
          .format(tag, a.get_potential_energy(),
                  np.max(np.abs(a.get_forces())), a.get_volume()))


# ---------------------------------------------------------------------------
# 1. Initial structure: a small periodic carbon system, slightly rattled so
#    the optimiser has something to do.  Replace with your own Atoms; gpevo
#    builds it from a USPEX individual via Write_MACE._atoms().
# ---------------------------------------------------------------------------
atoms = read(TRAJ)[:8]
atoms.rattle(0.2, seed=0)
print('atoms   :', atoms.get_chemical_symbols())
report('initial', atoms)

# ---------------------------------------------------------------------------
# 2. Relax positions AND cell, exactly like gpevo's code-1 / calcdata('irff')
#    path.  optimizer/eps/max_step/max_move correspond to irffOptimizer /
#    irffEps / irffMaxStep / irffMaxMove in INPUT.txt (or --irff-* CLI flags).
# ---------------------------------------------------------------------------
relaxed = irff_opt(atoms, libfile=FFIELD, nn=True,
                   optimizer="fire", eps=0.02, max_step=100,
                   max_move=0.1, pressure=0.0,
                   logfile="aserelax.log", trajectory="calc.traj")
report('relaxed', relaxed)
assert relaxed is not atoms
assert relaxed.calc is None
print('max move: {:8.4f} Ang'.format(
    np.max(np.abs(relaxed.get_positions() - atoms.get_positions()))))
print('volume  : {:8.3f} -> {:8.3f} Ang^3'.format(
    atoms.get_volume(), relaxed.get_volume()))

# ---------------------------------------------------------------------------
# 3. Non-zero external pressure: gpevo's code-1 path passes
#    ExternalPressure * GPa as scalar_pressure.  calcdata's irff_opt defaults
#    to 0.0; here we show the equivalent of "ExternalPressure : 1.0" with only
#    a few steps (a real run uses irffMaxStep=500 and compresses far further).
# ---------------------------------------------------------------------------
compressed = irff_opt(relaxed, optimizer="bfgs", eps=0.05, max_step=5,
                      max_move=0.01, pressure=1.0, logfile="aserelax_p.log")
report('1 GPa', compressed)

# ---------------------------------------------------------------------------
# 4. The lightweight gpevo ``opt()`` hook shipped in irff.irff: same call
#    signature as gpevo's GULP opt hook (step/l/t/n/lib), but forces come from
#    the attached ASE calculator.  Positions only, no cell filter.
# ---------------------------------------------------------------------------
from irff.irff import opt as gpevo_style_opt
light = gpevo_style_opt(
    relaxed, calc=IRFF(libfile=FFIELD, nn=True, CalStress=False),
    step=10, l=1, t=1e-6, n=1, lib='reaxff_nn')
print('gpevo opt: E = {:14.6f} eV'.format(
    light.get_potential_energy()))

print('\nWrote aserelax.log / calc.traj / aserelax_p.log')
