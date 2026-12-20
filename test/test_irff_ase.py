"""Tests for the direct ASE calculator in irff/irff.py."""

import os

import numpy as np
import pytest
from ase.io import read
from ase.optimize import BFGS

from irff.irff import IRFF, opt
from irff.irff_np import IRFF_NP

HERE = os.path.dirname(os.path.abspath(__file__))
FFIELD = os.path.join(os.path.dirname(HERE), 'ffield', 'ffield.json')
TRAJ = os.path.join(HERE, 'md.traj')


@pytest.fixture
def atoms():
    return read(TRAJ)


@pytest.mark.parametrize('nn', [False, True])
def test_energy_matches_irff_np(atoms, nn):
    """Total energy (including the atomic reference offset) agrees with IRFF_NP."""
    calc = IRFF(libfile=FFIELD, nn=nn, CalStress=False)
    a = atoms.copy()
    a.calc = calc
    energy = a.get_potential_energy()

    ref = IRFF_NP(atoms=a, libfile=FFIELD, nn=nn)
    ref.calculate(atoms=a)
    assert abs(energy - ref.E) < 1e-3


@pytest.mark.parametrize('nn', [False, True])
def test_analytic_forces(atoms, nn):
    """Analytic forces agree with central finite differences."""
    a = atoms.copy()
    a.calc = IRFF(libfile=FFIELD, nn=nn, CalStress=False)
    forces = a.get_forces()

    d = 1e-5
    for atom in (0, 4, len(a) - 1):
        for axis in range(3):
            plus = a.copy()
            plus.calc = None
            plus.positions[atom, axis] += d
            minus = a.copy()
            minus.calc = None
            minus.positions[atom, axis] -= d
            plus.calc = IRFF(libfile=FFIELD, nn=nn, CalStress=False)
            minus.calc = IRFF(libfile=FFIELD, nn=nn, CalStress=False)
            fd = -(plus.get_potential_energy() -
                   minus.get_potential_energy()) / (2 * d)
            assert abs(fd - forces[atom, axis]) < 1e-3


def test_stress(atoms):
    a = atoms.copy()
    a.calc = IRFF(libfile=FFIELD, nn=False, CalStress=True)
    stress = a.get_stress()
    assert stress.shape == (6,)
    assert np.all(np.isfinite(stress))


def test_ase_optimization(atoms):
    """ASE BFGS lowers the energy using the analytic forces."""
    a = atoms.copy()
    a.calc = IRFF(libfile=FFIELD, nn=False, CalStress=False)
    e0 = a.get_potential_energy()
    dyn = BFGS(a, logfile=None)
    dyn.run(fmax=0.2, steps=8)
    assert a.get_potential_energy() <= e0 + 1e-6


def test_short_md(atoms):
    """A short constant-volume MD run stays finite."""
    from ase.md.verlet import VelocityVerlet
    from ase import units

    a = atoms.copy()
    a.calc = IRFF(libfile=FFIELD, nn=False, CalStress=False)
    a.set_masses(np.ones(len(a)) * 12.0)
    dyn = VelocityVerlet(a, 0.1 * units.fs, logfile=None)
    dyn.run(steps=2)
    assert np.all(np.isfinite(a.get_positions()))


def test_gpevo_style_opt(atoms):
    """The gpevo-friendly helper relaxes and returns an Atoms with a calc."""
    a = atoms.copy()
    out = opt(a, calc=IRFF(libfile=FFIELD, nn=False, CalStress=False),
              steps=4, fmax=0.2)
    assert out.calc is not None
    assert np.isfinite(out.get_potential_energy())


def test_gulp_lib_energy_terms(atoms):
    """reaxff_nn.lib with nn=True aligns term by term with a GULP run."""
    import shutil
    import subprocess
    import tempfile
    from irff import _ad as A
    from irff.md.gulp import (write_gulp_in, get_reax_energy,
                              get_gulp_force_from_drv)

    if shutil.which('gulp') is None:
        pytest.skip('gulp executable not available')
    lib = os.path.join(os.path.dirname(HERE), 'examples', 'example_phonon',
                       'reaxff_nn.lib')
    a = atoms.copy()
    ir = IRFF(libfile=lib, nn=True, CalStress=False)
    ir._setup_engine(a)
    prep = ir._prepare(a)
    tape = A.Tape()
    pv = tape.variable(prep['positions'])
    comp = ir._energy(pv, prep, return_components=True)
    mine = {k: float(v.value) if hasattr(v, 'value') else v
            for k, v in comp.items()
            if not hasattr(v, 'value') or np.asarray(v.value).ndim == 0}

    tmp = tempfile.mkdtemp()
    cwd = os.getcwd()
    try:
        os.chdir(tmp)
        write_gulp_in(a, runword='gradient nosymmetry conv qiterative verb',
                      output='drv gulp', restart=100, lib=lib)
        subprocess.call('gulp<inp-gulp>out', shell=True)
        eg = get_reax_energy(fo='out', e_kw='ReaxFF force field')
        fg = get_gulp_force_from_drv('gulp.drv')
    finally:
        os.chdir(cwd)
        shutil.rmtree(tmp)

    gi = dict(ebond=1, elone=2, eover=3, eunder=4, eang=5, epen=6,
              etcon=7, etor=8, efcon=9, evdw=10, ehb=11, ecoul=12,
              eself=13)
    for k, idx in gi.items():
        assert abs(mine[k] - eg[idx]) < 1e-3, (k, mine[k], eg[idx])
    assert abs(sum(mine[k] for k in gi) - eg[0]) < 1e-3

    a.calc = ir
    assert np.max(np.abs(a.get_forces() - fg)) < 1e-4
