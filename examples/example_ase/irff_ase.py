"""Direct ASE usage of the ReaxFF calculator (MACE-style).

For a gpevo-style structure relaxation (ExpCellFilter + irff_opt knobs) see
``examples/example_ase/optimize.py``.

Run with the anaconda python that has ase installed, e.g.
    /home/feng/.local/anaconda/bin/python examples/example_ase/irff_ase.py
"""

import os
import sys

# Prefer the local checkout over any installed irff package.
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

import numpy as np
from ase.io import read
from ase.optimize import BFGS
from ase.md.verlet import VelocityVerlet
from ase import units

from irff.irff import IRFF, opt

atoms = read(ROOT + '/test/md.traj')

# 1. Single point: energy, analytic forces and stress
atoms.calc = IRFF(libfile=ROOT + '/ffield/ffield.json', nn=True)
print('energy  :', atoms.get_potential_energy())
print('forces  :', atoms.get_forces()[0])
print('stress  :', atoms.get_stress())

# 2. Geometry optimisation with ASE
atoms.calc = IRFF(libfile=ROOT + '/ffield/ffield.json', nn=False,
                  CalStress=False)
BFGS(atoms, logfile=None).run(fmax=0.1, steps=20)
print('opt energy:', atoms.get_potential_energy())

# 3. Short molecular-dynamics run
atoms.set_masses(np.full(len(atoms), 12.0))
dyn = VelocityVerlet(atoms, 0.5 * units.fs, logfile=None)
dyn.run(steps=10)

# 4. gpevo-style relaxation (same signature as gpevo's opt() hook)
relaxed = opt(atoms, calc=IRFF(libfile=ROOT + '/ffield/ffield.json',
                               nn=False, CalStress=False),
              steps=10, fmax=0.1)
print('gpevo-style energy:', relaxed.get_potential_energy())
