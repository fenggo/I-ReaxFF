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


def test_cython_ad_matches_python_fallback():
    """The Cython AD core reproduces the pure-python tape on every op."""
    from irff import _ad_py as P
    from irff import _ad as A

    if A.Tape.__module__ == P.__name__:
        pytest.skip('Cython AD extension not built')

    rng = np.random.default_rng(0)
    x = rng.normal(size=(4, 3)) + 2.0

    def build(M):
        t = M.Tape()
        v = t.variable(x.copy())
        o = (M.exp(v) + M.log(M.abs(v) + 1) + M.sqrt(v * v + 1) +
             M.square(v) + M.sin(v) + M.cos(v) + M.tanh(v) +
             M.acos(M.clip(v / 10, -1, 1)) + M.ceil(v) + M.relu(v))
        o = o + M.where(v.value > 0, v * 2, v / 2)
        o = o + M.power(v * v + 1, 1.5) + M.transpose(v.T)
        o = o + M.expand(M.sum(v, axis=0), 0)
        o = o + M.prod(M.abs(v) + 1, axis=0) * 0
        o = o + M.squeeze(M.expand(v, 0), axis=0)
        o = o + M.stack([v, v, v], axis=0)[0]
        o = o + M.inv(np.eye(3))[0, 0] * v + v[0:2].sum() * 0 + v
        o = o + M.matmul(M.expand(v, 0), np.eye(3)[None, :, :])[:, 0, :]
        E = M.sum(o)
        E.backward()
        return float(E.value), v.grad.copy()

    e_cy, g_cy = build(A)
    e_py, g_py = build(P)
    assert abs(e_cy - e_py) < 1e-12
    assert np.allclose(g_cy, g_py, atol=1e-12)


def test_cython_neighbors_match_python():
    """Optimised Cython neighbour lists reproduce neighbors.get_neighbors."""
    from irff.irff import build_neighbors
    from irff.neighbors import get_neighbors

    a = read(TRAJ)
    ir = IRFF(libfile=FFIELD, nn=True, CalStress=False)
    ir._setup_engine(a)
    prep = ir._prepare(a)
    rc = np.asarray(ir._engine.r_cuta, dtype=np.float64)
    syms = ir._engine.atom_name
    angs, tors, hbs = build_neighbors(syms, rc, prep['r'])
    a_py, t_py, h_py = get_neighbors(len(syms), syms, rc, prep['r'])
    assert np.array_equal(angs, np.asarray(a_py, dtype=np.int32).reshape(-1, 3))
    assert np.array_equal(tors, np.asarray(t_py, dtype=np.int32).reshape(-1, 4))
    assert np.array_equal(hbs, np.asarray(h_py, dtype=np.int32).reshape(-1, 3))


def test_sparse_long_range_pair_list(atoms):
    """Cython pair list agrees with the numpy fallback and the dense mask."""
    import irff.irff as M
    from irff.irff import long_range_pairs

    a = atoms.copy()
    ir = IRFF(libfile=FFIELD, nn=True, CalStress=False)
    ir._setup_engine(a)
    prep = ir._prepare(a)
    pi, pj, pg = prep['pairs']
    n = len(a)

    # triangular double-counting rule
    assert np.all((pi <= pj)[pg < 13])
    assert np.all((pi < pj)[pg >= 13])
    assert np.all((pg >= 0) & (pg < 27))

    # every listed pair is inside the cutoff at its image shift
    img = prep['imgs']
    shift = img[pg] @ prep['cell']
    dv = prep['positions'][pj] - prep['positions'][pi]
    vf = np.dot(dv, prep['rcell'])
    vf = np.where(vf - 0.5 > 0, vf - 1.0, vf)
    vf = np.where(vf + 0.5 < 0, vf + 1.0, vf)
    rr = np.linalg.norm(np.dot(vf, prep['cell']) + shift, axis=1)
    assert np.all(rr > 1e-7)
    assert np.all(rr <= ir.vdwcut + 1e-9)

    # dense enumeration must produce exactly the same pair set
    dp, dj, dg = [], [], []
    for g in range(27):
        mask = np.triu(np.ones((n, n)), 0 if g < 13 else 1) > 0
        s = img[g] @ prep['cell']
        v = prep['positions'][None, :, :] - prep['positions'][:, None, :]
        f = np.dot(v, prep['rcell'])
        f = np.where(f - 0.5 > 0, f - 1.0, f)
        f = np.where(f + 0.5 < 0, f + 1.0, f)
        r = np.linalg.norm(np.dot(f, prep['cell']) + s, axis=2)
        ok = mask & (r > 1e-7) & (r <= ir.vdwcut)
        i_, j_ = np.nonzero(ok)
        dp.append(i_.astype(np.int32))
        dj.append(j_.astype(np.int32))
        dg.append(np.full(len(i_), g, dtype=np.int32))
    assert np.array_equal(pi, np.concatenate(dp))
    assert np.array_equal(pj, np.concatenate(dj))
    assert np.array_equal(pg, np.concatenate(dg))

    if M._HAS_CYTHON:
        ci, cj, cg = M.long_range_pairs(prep['positions'], prep['cell'],
                                        prep['rcell'], img, ir.vdwcut)
        assert np.array_equal(pi, ci) and np.array_equal(pj, cj)
        assert np.array_equal(pg, cg)


def test_hbond_sparse_path():
    """Hydrogen-bond term works on sparse edge arrays (mixed species)."""
    from ase import Atoms

    a = Atoms('H2O', positions=[[0, 0, 0], [0.95, 0, 0], [0, 0.95, 0]],
              cell=[8, 8, 8], pbc=True).repeat((2, 2, 2))
    ir = IRFF(libfile=FFIELD, nn=True, CalStress=True)
    a.calc = ir
    e = a.get_potential_energy()
    f = a.get_forces()
    s = a.get_stress()
    prep = ir._prepare(a)
    assert len(prep['hbs']) > 0
    assert np.isfinite(e)
    assert np.all(np.isfinite(f))
    assert np.all(np.isfinite(s))

    # analytic forces must match finite differences on the full energy
    eps = 1e-5
    fd = np.zeros((4, 3))
    for i in range(4):
        for c in range(3):
            b = a.copy()
            b.calc = ir
            pos = b.get_positions()
            pos[i, c] += eps
            b.set_positions(pos)
            ep = b.get_potential_energy()
            pos[i, c] -= 2 * eps
            b.set_positions(pos)
            em = b.get_potential_energy()
            fd[i, c] = -(ep - em) / (2 * eps)
    assert np.max(np.abs(f[:4] - fd)) < 1e-4


def test_mixed_species_weight_tables():
    """Species-pair NN weight tables are symmetric like set_m's dense ones."""
    from ase import Atoms
    from irff.irff_np import IRFF_NP

    a = Atoms('H2O', positions=[[0, 0, 0], [0.95, 0, 0], [0, 0.95, 0]],
              cell=[8, 8, 8], pbc=True).repeat((2, 2, 2))
    ir = IRFF(libfile=FFIELD, nn=True, CalStress=False)
    ir._setup_engine(a)
    prep = ir._prepare(a)
    bi, bj = prep['bo_pairs'][0], prep['bo_pairs'][1]
    si, sj = ir._spec_idx[bi], ir._spec_idx[bj]
    dense = IRFF_NP(atoms=a, libfile=FFIELD, nn=True, dense_params=True)

    for key in ['fewi', 'febi', 'fewo', 'febo', 'fmwi', 'fmbi', 'fmwo', 'fmbo']:
        mine = np.asarray(ir._m_tab[key])
        mine = mine[si] if key.startswith('fm') else mine[si, sj]
        theirs = np.asarray(dense.m[key])[bi, bj]
        assert np.max(np.abs(mine - theirs)) < 1e-6, key
    for key in ['few', 'feb', 'fmw', 'fmb']:
        mine = np.asarray(ir._m_tab[key])
        mine = mine[si] if key.startswith('fm') else mine[si, sj]
        theirs = np.moveaxis(np.asarray(dense.m[key])[:, bi, bj], 0, 1)
        assert np.max(np.abs(mine - theirs)) < 1e-6, key


def test_cython_energy_matches_python():
    """Cython _energy port matches the Python implementation exactly."""
    from irff import _ad as A
    from irff.irff import _energy_cython, _HAS_CYTHON_ENERGY
    assert _HAS_CYTHON_ENERGY, 'Cython energy extension not built'

    a = read(TRAJ)
    ir = IRFF(libfile=FFIELD, nn=True, CalStress=True)
    ir._setup_engine(a)
    prep = ir._prepare(a)
    tape = A.Tape()
    pv = tape.variable(prep['positions'])
    cv = A.Tape().variable(np.asarray(a.get_cell()))
    # get both results via the dispatcher and the explicit Python reference
    cy = _energy_cython(ir, pv, prep, return_components=True, cell_var=cv)
    # build a second tape for the Python path (tape state is exhausted only on backward)
    tape2 = A.Tape()
    pv2 = tape2.variable(prep['positions'])
    cv2 = A.Tape().variable(np.asarray(a.get_cell()))
    prev = _HAS_CYTHON_ENERGY
    import irff.irff as mod
    mod._HAS_CYTHON_ENERGY = False
    try:
        py = IRFF._energy(ir, pv2, prep, return_components=True, cell_var=cv2)
    finally:
        mod._HAS_CYTHON_ENERGY = prev
    assert set(cy) == set(py)
    for k in cy:
        x, y = cy[k].value if hasattr(cy[k], 'value') else cy[k], \
               py[k].value if hasattr(py[k], 'value') else py[k]
        assert np.allclose(x, y, rtol=1e-10, atol=1e-10), (k, x, y)


def test_get_bond_energy_compat(atoms):
    """IRMD compatibility hook exposes dense bond-order matrices."""
    a = atoms.copy()
    ir = IRFF(libfile=FFIELD, nn=True, CalStress=False)
    eb = ir.get_bond_energy(atoms=a)
    n = len(a)
    for key in ('re', 'r', 'bo0', 'bop'):
        assert getattr(ir, key).shape == (n, n)
    assert ir.Deltap.shape == (n,)
    assert np.isfinite(eb) and np.isfinite(ir.bo0).all()
    # symmetric bond-order matrices (dense rebuild from sparse edges)
    assert np.allclose(ir.bo0, ir.bo0.T)
    assert np.allclose(ir.bop, ir.bop.T)
    # Ebond matches the energy component from a normal evaluation
    from irff import _ad as A
    ir._setup_engine(a)
    prep = ir._prepare(a)
    tape = A.Tape()
    pv = tape.variable(prep['positions'])
    comp = ir._energy(pv, prep, return_components=True)
    assert abs(eb - float(comp['ebond'].value)) < 1e-10


def test_energy_components_and_hbond_feature_vector():
    """14-component feature order, no zpe, and GULP-style H-bond probes."""
    from ase import Atoms
    from irff.irff import IRFF, get_feature, _hbond_triple

    a = Atoms('CHO', positions=[[0, 0, 0], [1.1, 0, 0], [3.5, 0, 0]],
              cell=[16, 16, 16], pbc=True)
    ir = IRFF(libfile=FFIELD, nn=True, CalStress=False)
    e = ir.energy_components(a)
    assert abs(ir._engine.zpe) > 1.0  # ffield.json carries a large zpe offset
    assert len(e) == 14
    assert abs(e[0] - sum(e[1:])) < 1e-9
    a.calc = ir
    assert abs(e[0] - a.get_potential_energy() + ir._engine.zpe) < 1e-6
    assert e[11] < 0.0  # physical C-H...O hydrogen bond is active

    feats = ir.feature_vector(a)
    assert len(feats) == 4 and all(len(v) == 14 for v in feats)
    e_cho, e_chn, e_chc = feats[1:]
    assert abs(e_cho[11]) > abs(e[11])
    assert abs(e_chn[11]) < 1e-12 and abs(e_chc[11]) < 1e-12
    assert get_feature(a, libfile=FFIELD, hbond_target='cho')[11] == pytest.approx(e_cho[11])
    assert _hbond_triple('cho') == ('C', 'H', 'O')
    assert _hbond_triple('O-H-C') == ('O', 'H', 'C')


def test_gulp_lib_hbond_triple_order(tmp_path):
    """GULP writes 'H core i core k core'; keys must be (i, H, k)."""
    from irff._gulplib import read_gulp_lib

    src = os.path.join(os.path.dirname(HERE), 'examples',
                       'example_phonon', 'reaxff_nn.lib')
    lines = open(src).read().splitlines()
    idx = next(i for i, line in enumerate(lines)
               if line.startswith('reaxff4_torsion'))
    lines.insert(idx,
                 'H core C core O core   2.06016421  -1.18492371  2.72  19.64')
    lib = tmp_path / 'reaxff_nn.lib'
    lib.write_text('\n'.join(lines) + '\n')
    d = read_gulp_lib(str(lib))
    assert 'Dehb_C-H-O' in d['p']
    assert 'Dehb_H-C-O' not in d['p']
    assert d['p']['Dehb_C-H-O'] == pytest.approx(-1.18492371)


