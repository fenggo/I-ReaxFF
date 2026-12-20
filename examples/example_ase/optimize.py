"""Structure optimisation via ASE using the direct IRFF calculator.

IRFF behaves like a MACE-style calculator: attach it to an ``ase.Atoms``
object and use any ASE optimiser.  Since it provides analytic forces and
stress, both atomic positions and the cell can be relaxed.

Run with a python that has ase installed, e.g.
    /home/feng/.local/anaconda/bin/python examples/example_ase/optimize.py
"""

import os
import sys

# Prefer the local checkout over any installed irff package.
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

import numpy as np
from ase.filters import FrechetCellFilter
from ase.io import read
from ase.optimize import FIRE

from irff.irff import IRFF

FFIELD = os.path.join(ROOT, 'ffield', 'ffield.json')
TRAJ = os.path.join(ROOT, 'test', 'md.traj')


def report(tag, atoms):
    print('{:10s}: E = {:14.6f} eV,  max|F| = {:8.4f} eV/Ang'.format(
        tag, atoms.get_potential_energy(),
        np.max(np.abs(atoms.get_forces()))))


# ---------------------------------------------------------------------------
# 1. Initial structure: a small periodic carbon system, slightly rattled so
#    the optimiser has something to do.  Replace this with your own Atoms.
# ---------------------------------------------------------------------------
atoms = read(TRAJ)[:8]
atoms.rattle(0.2, seed=0)
print('atoms   :', atoms.get_chemical_symbols())
print('cell    :', np.round(np.asarray(atoms.cell), 3).tolist())

# The only IRFF-specific line: attach the calculator.
#   nn=True          -> ReaxFF-nn potential shipped in ffield.json
#   CalStress=False  -> skip stress while relaxing positions only (faster)
atoms.calc = IRFF(libfile=FFIELD, nn=True, CalStress=False)
e0 = atoms.get_potential_energy()
report('initial', atoms)

# ---------------------------------------------------------------------------
# 2. Relax atomic positions.  BFGS also works; FIRE is more robust for ReaxFF
#    because its bond-order / neighbour cutoffs make the surface non-smooth.
# ---------------------------------------------------------------------------
dyn = FIRE(atoms, logfile='opt.log', trajectory='opt.traj')
dyn.run(fmax=0.02, steps=100)
report('relaxed', atoms)
print('dE      : {:14.6f} eV  ({} steps)'.format(
    atoms.get_potential_energy() - e0, dyn.nsteps))

# ---------------------------------------------------------------------------
# 3. Optional: relax the cell too.  This needs the stress, so enable it and
#    wrap atoms in FrechetCellFilter (ASE >= 3.23); use StrainFilter on older ASE.
# ---------------------------------------------------------------------------
atoms.calc = IRFF(libfile=FFIELD, nn=True, CalStress=True)
cell_atoms = FrechetCellFilter(atoms)
FIRE(cell_atoms, logfile='opt_cell.log').run(fmax=0.05, steps=10)
print('cell opt: E = {:14.6f} eV,  volume = {:8.3f} Ang^3'.format(
    atoms.get_potential_energy(), atoms.get_volume()))
print('stress  :', np.round(atoms.get_stress(), 5))

print('\nWrote opt.log / opt.traj / opt_cell.log')
