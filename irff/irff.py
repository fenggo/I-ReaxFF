"""Direct ASE calculator for ReaxFF / ReaxFF-nn with analytic gradients.

This module rewrites the former LAMMPS-backed ``irff.py`` (now
``irff_lammps.py``) as a *direct* ASE Calculator, in the same spirit as MACE:

    atoms.calc = IRFF(libfile='ffield.json')
    atoms.get_potential_energy()
    atoms.get_forces()          # analytic, machine precision
    atoms.get_stress()

The energy expression is a port of :mod:`irff.irff_np` (whose energies agree
with GULP's ``reaxffmd.F90``).  Gradients are obtained with the lightweight
reverse-mode automatic不同iator in :mod:`irff._ad`, following GULP's
convention of holding the QEQ charges fixed while differentiating.  The
compute-heavy kernels (QEQ, neighbour lists, minimum-image distances) live in
the Cython extension :mod:`irff._reaxff_core`, with numpy fallbacks.
"""

import numpy as np
from ase import Atoms
from ase.calculators.calculator import Calculator, all_changes
from ase.optimize import BFGS

_KCAL = 4.3364432032e-2      # eV per kcal/mol (matches irff_np.unit)

from . import _ad as A
from .irff_np import IRFF_NP
try:
    from .neighbor import get_pangle, get_ptorsion, get_phb
except ImportError:
    from .neighbors import get_pangle, get_ptorsion, get_phb

try:
    from ._energy_core import energy as _energy_cython
    _HAS_CYTHON_ENERGY = True
except ImportError:
    _HAS_CYTHON_ENERGY = False

try:
    from ._reaxff_core import (pair_vectors, build_neighbors, qeq_charges,
                               qeq_from_pairs, long_range_pairs, bond_order_pairs)
    _HAS_CYTHON = True
except ImportError:  # pragma: no cover - fallback on pure-python installs
    _HAS_CYTHON = False

    def pair_vectors(positions, cell, rcell, safety=1.0e-9):
        vr = positions[None, :, :] - positions[:, None, :]
        vrf = np.dot(vr, rcell)
        vrf = np.where(vrf - 0.5 > 0, vrf - 1.0, vrf)
        vrf = np.where(vrf + 0.5 < 0, vrf + 1.0, vrf)
        vr = np.dot(vrf, cell)
        r = np.sqrt(np.sum(vr * vr, axis=2) + safety)
        return vr, r

    def build_neighbors(symbols, rcuta, r):
        from .neighbors import get_neighbors
        natom = len(symbols)
        angs, tors, hbs = get_neighbors(natom, symbols, rcuta, r)
        return (np.asarray(angs, dtype=np.int32).reshape(-1, 3),
                np.asarray(tors, dtype=np.int32).reshape(-1, 4),
                np.asarray(hbs, dtype=np.int32).reshape(-1, 3))

    def qeq_charges(chi, gamma, mu, positions, cell, rcutoff=10.0,
                    itmax=100, tol=1.0e-8):
        from .qeq import qeq
        n = positions.shape[0]
        atoms = Atoms(symbols=['X'] * n, positions=positions, cell=cell)
        p = {}
        for i in range(n):
            p['chi_X'] = chi[i]
            p['gamma_X'] = gamma[i]
            p['mu_X'] = mu[i]
        qe = qeq(p=p, atoms=atoms, rcutoff=rcutoff, itmax=itmax, tol=tol)
        qe.calc(cell, positions)
        return qe.q[:-1]

    def qeq_from_pairs(chi, gamma, mu, vr, cell, pi, pj, pg, imgs,
                       rcutoff=10.0, itmax=200, tol=1.0e-10):
        """Numpy fallback: QEQ with a D matrix built from the energy pair list."""
        n = len(chi)
        g2 = 1.0 / np.outer(gamma, gamma) ** 3
        shift = imgs[pg] @ cell
        dx = vr[pi, pj] + shift
        rij = np.linalg.norm(dx, axis=1)
        rd = 1.0 / rcutoff ** 7
        x = np.where(rij < rcutoff, rij, 0.0)
        f = np.where(rij < rcutoff, 1.0, 0.0)
        tp = (((20 * rd * x - 70 * rd * rcutoff) * x + 84 * rd * rcutoff ** 2) * x
              - 35 * rd * rcutoff ** 3) * x ** 4 + f
        jij = 14.39975840 * tp / (rij ** 3 + g2[pi, pj]) ** (1.0 / 3.0)
        D = np.zeros((n, n), dtype=np.float64)
        np.add.at(D, (pi, pj), jij)
        np.add.at(D, (pj, pi), jij)
        D[np.diag_indices(n)] += 2.0 * mu
        A = np.zeros((n + 1, n + 1), dtype=np.float64)
        A[:n, :n] = D
        A[:n, n] = 1.0
        A[n, :n] = 1.0
        b = np.concatenate([-chi, [0.0]])
        return np.linalg.solve(A, b)[:n]

    def long_range_pairs(positions, cell, rcell, img, rcutoff, rmin=1.0e-7):
        """Numpy fallback for the sparse vdW/Coulomb pair list."""
        n = len(positions)
        pi, pj, pg = [], [], []
        for g in range(27):
            shift = img[g] @ cell
            dv = positions[None, :, :] - positions[:, None, :]
            vf = np.dot(dv, rcell)
            vf = np.where(vf - 0.5 > 0, vf - 1.0, vf)
            vf = np.where(vf + 0.5 < 0, vf + 1.0, vf)
            v = np.dot(vf, cell) + shift
            r = np.sqrt(np.sum(v * v, axis=2))
            ok = (r > rmin) & (r <= rcutoff)
            if g < 13:
                ok &= np.triu(np.ones((n, n)), 0) > 0
            else:
                ok &= np.triu(np.ones((n, n)), 1) > 0
            i, j = np.nonzero(ok)
            pi.append(i.astype(np.int32))
            pj.append(j.astype(np.int32))
            pg.append(np.full(len(i), g, dtype=np.int32))
        return (np.concatenate(pi), np.concatenate(pj), np.concatenate(pg))

    def bond_order_pairs(positions, cell, rcell, rcbo, rmin=1.0e-4):
        """Numpy fallback for the sparse bond-order pair list."""
        n = len(positions)
        dv = positions[None, :, :] - positions[:, None, :]
        vf = np.dot(dv, rcell)
        vf = np.where(vf - 0.5 > 0, vf - 1.0, vf)
        vf = np.where(vf + 0.5 < 0, vf + 1.0, vf)
        v = np.dot(vf, cell)
        r = np.sqrt(np.sum(v * v, axis=2))
        ok = (r > rmin) & (r <= rcbo)
        np.fill_diagonal(ok, False)
        bi, bj = np.nonzero(ok)
        bi = bi.astype(np.int32)
        bj = bj.astype(np.int32)
        pidx = np.full((n, n), -1, dtype=np.int32)
        pidx[bi, bj] = np.arange(len(bi), dtype=np.int32)
        return bi, bj, pidx[bj, bi], pidx


# ---------------------------------------------------------------------------
# differentiable helper functions (mirror irff_np.py, in AD operations)
# ---------------------------------------------------------------------------
def _taper(r, rmin, rmax):
    """Smooth cutoff used for bond orders and three-body terms."""
    r3 = A.where((r.value > rmax), 1.0, 0.0)
    ok = np.logical_and(r.value <= rmax, r.value > rmin)
    r2 = A.where(ok, r, 0.0)
    r20 = A.where(ok, 1.0, 0.0)
    rterm = 1.0 / ((rmin - rmax) ** 3 + 0.0000001)
    rm = rmin * r20
    rd = rm - r2
    trm1 = rm + 2.0 * r2 - 3.0 * rmax * r20
    return rterm * rd * rd * trm1 + r3


def _pair_geom(pv, cv, rcv, ii, jj, safety):
    """Minimum-image distance and vector for arbitrary atom-pair indices.

    Used by the angle/torsion terms, whose neighbour lists can contain pairs
    that are not in the bond-order pair list (``rcuta`` may exceed ``rcbo``).
    Rebuilding them from gathers is cheap and keeps everything differentiable.
    """
    dv = pv[jj] - pv[ii]
    vf = A.matmul(dv, rcv)
    vf = A.where(vf.value - 0.5 > 0, vf - 1.0, vf)
    vf = A.where(vf.value + 0.5 < 0, vf + 1.0, vf)
    vrp = A.matmul(vf, cv)
    return A.sqrt(A.sum(vrp * vrp, axis=1) + safety), vrp


def _rtaper(r, rmin, rmax):
    """Reverse taper used by the hydrogen-bond term."""
    r3 = A.where((r.value < rmin), 1.0, 0.0)
    ok = np.logical_and(r.value <= rmax, r.value > rmin)
    r2 = A.where(ok, r, 0.0)
    r20 = A.where(ok, 1.0, 0.0)
    rterm = 1.0 / (rmax - rmin) ** 3
    rm = rmax * r20
    rd = rm - r2
    trm1 = rm + 2.0 * r2 - 3.0 * rmin * r20
    return rterm * rd * rd * trm1 + r3


class IRFF(Calculator):
    """ASE calculator for ReaxFF / ReaxFF-nn with analytic forces.

    Parameters
    ----------
    atoms : ase.Atoms, optional
    libfile : str
        ReaxFF parameter file (``.json`` or GULP ``lib`` format).
    nn : bool
        Use the ReaxFF-nn message-passing extension (default ``True``, matching
        the shipped ``ffield.json``).  Set ``False`` for the plain ReaxFF
        potential that corresponds exactly to GULP's ``reaxffmd.F90``.
    vdwcut : float
        van der Waals / Coulomb cutoff (Angstrom).
    hbshort, hblong : float
        Hydrogen-bond distance taper range.
    CalStress : bool
        Compute stress (default ``True``).
    """

    name = 'IRFF'
    implemented_properties = ['energy', 'forces', 'stress']

    def __init__(self, atoms=None, libfile='ffield.json', nn=True,
                 vdwcut=10.0, hbshort=6.75, hblong=7.5, CalStress=True,
                 label='IRFF', **kwargs):
        Calculator.__init__(self, atoms=atoms, label=label, **kwargs)
        self.libfile = libfile
        self.nn = nn
        self.vdwcut = vdwcut
        self.hbshort = hbshort
        self.hblong = hblong
        self.CalStress = CalStress
        self.GPa = 160.21766208
        self.safety = 1.0e-9
        self._engine = None
        self._engine_symbols = None
        self._param_cache = {}
        self._param_bytes = 0
        if atoms is not None:
            self._setup_engine(atoms)

    # -- static parameter setup ---------------------------------------------
    def _setup_engine(self, atoms):
        """Build the static parameter arrays via IRFF_NP (symbols only)."""
        libfile = self.libfile
        if libfile.endswith('.lib'):
            # GULP reaxff_nn.lib -> ffield.json so the same parameters (with
            # kcal -> eV conversion) are used as in a GULP calculation.
            from ._gulplib import gulp_lib_to_json
            import tempfile
            tmp = tempfile.NamedTemporaryFile(suffix='.json', delete=False)
            tmp.close()
            gulp_lib_to_json(libfile, tmp.name)
            libfile = tmp.name
        try:
            engine = IRFF_NP(atoms=atoms, libfile=libfile, nn=self.nn,
                             vdwcut=self.vdwcut, hbshort=self.hbshort,
                             hblong=self.hblong, dense_params=False)
        except (ValueError, KeyError):
            # An incomplete NN block in a GULP lib cannot populate IRFF_NP's
            # per-pair matrices; fall back to the standard ReaxFF path.
            if self.nn:
                engine = IRFF_NP(atoms=atoms, libfile=libfile, nn=False,
                                 vdwcut=self.vdwcut, hbshort=self.hbshort,
                                 hblong=self.hblong, dense_params=False)
                self.nn = False
            else:
                raise
        engine.vdwnn = bool(getattr(engine, 'vdwnn', False))
        self._engine = engine
        self._engine_symbols = tuple(atoms.get_chemical_symbols())
        self._param_cache = {}
        self._param_bytes = 0
        self._build_sparse_params(engine)

        # These (n,n) scratch matrices belong to the old dense engine and are
        # no longer needed by the sparse calculator.
        for attr in ('d1', 'd2', 'eye'):
            if hasattr(engine, attr):
                delattr(engine, attr)

    def _build_sparse_params(self, engine):
        """Build species-level parameter/weight tables instead of (n,n,..).

        ``IRFF_NP.set_p`` normally expands every pairwise parameter and every
        NN weight into an ``(n, n, ...)`` array (O(N^2) memory, ~5 GB at
        N=1728).  Here the same values are stored on the much smaller
        ``(nspec, nspec, ...)`` grid and gathered per neighbour edge at run
        time, which is how GULP indexes its potential tables.
        """
        spec = list(engine.spec)
        nspec = len(spec)
        index = {s: i for i, s in enumerate(spec)}
        self._spec_idx = np.array([index[s] for s in engine.atom_name],
                                  dtype=np.intp)
        p = engine.p
        bonds = engine.bonds
        unit = 4.3364432032e-2
        punit = ['Desi', 'Depi', 'Depp', 'lp2', 'ovun5', 'val1',
                 'coa1', 'V1', 'V2', 'V3', 'cot1', 'pen1', 'Devdw', 'Dehb']
        p_bond = ['Desi', 'Depi', 'Depp', 'bo5', 'bo6', 'ovun1',
                  'be1', 'be2', 'bo3', 'bo4', 'bo1', 'bo2',
                  'Devdw', 'rvdw', 'alfa', 'rosi', 'ropi', 'ropp',
                  'corr13', 'ovcorr']

        pair = {}
        for key in ['boc3', 'boc4', 'boc5', 'gamma', 'gammaw']:
            tab = np.zeros((nspec, nspec), dtype=np.float32)
            for s, sp1 in enumerate(spec):
                for t, sp2 in enumerate(spec):
                    tab[s, t] = np.sqrt(p[key + '_' + sp1] * p[key + '_' + sp2],
                                        dtype=np.float32)
            pair[key] = tab
        for key in p_bond:
            u = unit if key in punit else 1.0
            tab = np.zeros((nspec, nspec), dtype=np.float32)
            for s, sp1 in enumerate(spec):
                for t, sp2 in enumerate(spec):
                    bd = sp1 + '-' + sp2
                    if bd not in bonds:
                        bd = sp2 + '-' + sp1
                    tab[s, t] = p[key + '_' + bd] * u
            pair[key] = tab
        self._pair_tab = pair

        # NN weights: 'fm*' are per-species, everything else per-species-pair.
        # Lookup follows set_m exactly: bd = sp_i-sp_j, falling back to the
        # reversed key when it is not in bonds (so [s,t] and [t,s] resolve to
        # the same raw entry).  Indexing raw keys directly would fill only one
        # triangle and silently zero the other half for mixed-species systems.
        raw = getattr(engine, '_raw_m', None) or {}
        mtab = {}
        for pre in {k.rsplit('_', 1)[0] for k in raw}:
            kind = pre[2:]                      # 'wi','bi','wo','bo','w','b'

            def shaped(val):
                arr = np.asarray(val, dtype=np.float32)
                if kind in ('bi', 'bo'):
                    return np.expand_dims(arr, axis=0)
                if kind == 'b':
                    return np.expand_dims(arr, axis=1)   # (L,1,b)
                return arr

            if pre.startswith('fm'):
                for s, sp in enumerate(spec):
                    key = pre + '_' + sp
                    if key not in raw:
                        continue
                    arr = shaped(raw[key])
                    if pre not in mtab:
                        mtab[pre] = np.zeros((nspec,) + arr.shape, dtype=np.float32)
                    mtab[pre][s] = arr
            else:
                for s, sp1 in enumerate(spec):
                    for t, sp2 in enumerate(spec):
                        bd = sp1 + '-' + sp2
                        if bd not in bonds:
                            bd = sp2 + '-' + sp1
                        key = pre + '_' + bd
                        if key not in raw:
                            continue
                        arr = shaped(raw[key])
                        if pre not in mtab:
                            mtab[pre] = np.zeros((nspec, nspec) + arr.shape,
                                                 dtype=np.float32)
                        mtab[pre][s, t] = arr
        self._m_tab = mtab

    def _prepare(self, atoms):
        """Static geometry-independent quantities (distances, neighbours, q)."""
        engine = self._engine
        cell = np.asarray(atoms.get_cell(), dtype=np.float64)
        rcell = np.linalg.inv(cell)
        positions = np.asarray(atoms.get_positions(), dtype=np.float64)
        xf = np.mod(np.dot(positions, rcell), 1.0)
        positions = np.dot(xf, cell)

        # Cython minimum-image distances and neighbour lists
        vr, r = pair_vectors(positions, cell, rcell, self.safety)
        angs, tors, hbs = build_neighbors(engine.atom_name,
                                          np.asarray(engine.r_cuta, dtype=np.float64),
                                          r)

        # sparse vdW/Coulomb pair list (27 periodic images, cutoff r <= vdwcut)
        imgs = np.array([(i, j, k) for i in range(-1, 2)
                         for j in range(-1, 2) for k in range(-1, 2)],
                        dtype=np.float64)
        pairs = long_range_pairs(positions, cell, rcell, imgs, self.vdwcut)

        # QEQ charges (held fixed in the gradient, as in GULP).  Build the
        # Coulomb matrix from the SAME pair list as the energy's Ecoul term so
        # the QEQ solution is stationary w.r.t. charge for the energy — the
        # fixed-charge gradient then matches the re-solved-QEQ energy.
        p = engine.p
        chi = np.array([p['chi_' + s] for s in engine.atom_name], dtype=np.float64)
        gamma = np.array([p['gamma_' + s] for s in engine.atom_name], dtype=np.float64)
        mu = np.array([p['mu_' + s] for s in engine.atom_name], dtype=np.float64)
        pi, pj, pg = pairs
        q = qeq_from_pairs(chi, gamma, mu, vr, cell, pi, pj, pg, imgs,
                           rcutoff=self.vdwcut, itmax=200, tol=1.0e-10)
        qij = np.outer(q, q) * 14.39975840

        # angle / torsion / hydrogen-bond parameter arrays.  These depend only
        # on the neighbour lists (via string-valued parameter lookups), so
        # cache them per list: a relaxation/MD step usually reuses the same
        # topology, and get_ptorsion otherwise costs ~10 ms of string work.
        P = engine.P
        key = (angs.tobytes(), tors.tobytes(), hbs.tobytes())
        cached = self._param_cache.get(key)
        if cached is None:
            cached = {}
            if len(angs):
                cached.update(get_pangle(p, engine.atom_name, len(engine.p_ang),
                                         engine.p_ang, len(angs), angs.tolist()))
            if len(tors):
                cached.update(get_ptorsion(p, engine.atom_name, len(engine.p_tor),
                                           engine.p_tor, len(tors), tors.tolist()))
            if len(hbs):
                cached.update(get_phb(p, engine.atom_name, len(engine.p_hb),
                                      engine.p_hb, len(hbs), hbs.tolist()))
            size = sum(np.asarray(v).nbytes for v in cached.values())
            # byte-bounded LRU: a torsion table is O(N) and can be large
            self._param_bytes += size
            while self._param_cache and self._param_bytes > 256_000_000:
                self._param_bytes -= sum(
                    np.asarray(v).nbytes
                    for v in self._param_cache.pop(next(iter(self._param_cache))).values())
            self._param_cache[key] = cached
        P.update(cached)

        bo_pairs = bond_order_pairs(positions, cell, rcell,
                                    np.asarray(engine.rcbo, dtype=np.float64))

        return dict(cell=cell, rcell=rcell, positions=positions,
                    vr=vr, r=r, angs=angs, tors=tors, hbs=hbs,
                    q=q, qij=qij, P=P, imgs=imgs, pairs=pairs,
                    bo_pairs=bo_pairs)

    # -- neural-network helpers (ReaxFF-nn extension) -----------------------
    def _f_nn(self, pre, x_list, layer, edge):
        """Differentiable multi-layer perceptron (port of irff_np.f_nn).

        Weights are stored on species (``fm*``) or species-pair grids and
        gathered for the ``edge=(i, j)`` atom indices, so no ``(n,n,..)``
        weight tensors are needed.
        """
        def W(key):
            tab = np.asarray(self._m_tab[pre + key])
            if pre.startswith('fm'):
                return tab[self._spec_idx[edge[0]]]        # (nspec,..) -> (m,..)
            return tab[self._spec_idx[edge[0]], self._spec_idx[edge[1]]]

        X = A.expand(A.stack(x_list, axis=-1), -2)
        o = A.sigmoid(A.matmul(X, W('wi')) + W('bi'))
        for l in range(layer):
            o = A.sigmoid(A.matmul(o, W('w')[:, l]) + W('b')[:, l])
        o = A.sigmoid(A.matmul(o, W('wo')) + W('bo'))
        return A.squeeze(o)

    def _message_passing_sparse(self, bop, bop_si, bop_pi, bop_pp, Deltap,
                                bi, bj, rev, n):
        """Sparse-edge version of ``_message_passing`` (MessageFunction 3).

        The MLP is evaluated on the ``m`` neighbour edges instead of every
        ``(i, j)`` entry; ``rev`` supplies the reverse edge used by
        ``Fj = Fi.T``.  Atom-wise sums become scatters.
        """
        engine = self._engine
        layer = engine.mf_layer[1]
        H = [bop]
        Hsi, Hpi, Hpp = [bop_si], [bop_pi], [bop_pp]
        D = [Deltap]
        for _t in range(1, engine.messages + 1):
            Dbj = D[-1][bi] - H[-1]        # dense Dj - H, Dj[i,j] = D[i]
            Dbi = D[-1][bj] - H[-1]        # dense Di - H, Di[i,j] = D[j]
            Fi = self._f_nn('fm', [Dbj, H[-1], Dbi], layer,
                                  edge=(bi, bj))
            F = Fi * Fi[rev]
            Hsi.append(Hsi[-1] * F[:, 0])
            Hpi.append(Hpi[-1] * F[:, 1])
            Hpp.append(Hpp[-1] * F[:, 2])
            H.append(Hsi[-1] + Hpi[-1] + Hpp[-1])
            D.append(A.scatter(H[-1], bi, n))
        return Hsi[-1], Hpi[-1], Hpp[-1], H[-1]

    def _torsion_chunk(self, tors, start, stop, prep, P, pos_var, cell_var,
                       bo, fbo, bopi, Dang, pidx, atol, return_components=False):
        """Torsion energy for ``tors[start:stop]`` on its own AD tape.

        The torsion expression creates O(m_tor) intermediate arrays (each
        holding value + grad).  Evaluating it on the main tape would retain
        all of them for the whole forward pass.  A per-chunk tape is
        backward-ed and discarded immediately, so peak memory is O(chunk);
        gradients are accumulated into the shared position/cell adjoints and
        into the main-tape Vars the expression depends on.
        """
        sl = tors[start:stop]
        ti, tj, tk, tl = sl[:, 0], sl[:, 1], sl[:, 2], sl[:, 3]
        m_tor = len(tors)

        sub = A.Tape()
        pv = sub.variable(np.asarray(pos_var.value))
        if cell_var is None:
            cv = np.asarray(prep['cell'])
            rcv = prep['rcell']
        else:
            cv = sub.variable(np.asarray(cell_var.value))
            rcv = A.inv(cv)
        # mirrors of the main-tape quantities this expression depends on
        bo_s = sub.variable(np.asarray(bo.value))
        fbo_s = sub.variable(np.asarray(fbo.value))
        bopi_s = sub.variable(np.asarray(bopi.value))
        Dang_s = sub.variable(np.asarray(Dang.value))

        def geom(ii, jj):
            return _pair_geom(pv, cv, rcv, ii, jj, self.safety)

        def pg(x, ii, jj):
            return A.pgather(x, pidx[ii, jj])

        def tp(key):
            v = np.asarray(P[key])
            return v[start:stop] if v.ndim == 1 and v.shape[0] == m_tor else P[key]

        rij, vrij = geom(ti, tj)
        rjk, vrjk = geom(tj, tk)
        rkl, vrkl = geom(tk, tl)
        vrjl = vrjk + vrkl
        rjl = A.sqrt(A.sum(vrjl * vrjl, axis=1))
        vril = vrij + vrjl
        ril = A.sqrt(A.sum(vril * vril, axis=1))
        vrik = vrij + vrjk
        rik = A.sqrt(A.sum(vrik * vrik, axis=1))
        rij2, rjk2, rkl2 = rij ** 2, rjk ** 2, rkl ** 2
        rjl2, ril2, rik2 = rjl ** 2, ril ** 2, rik ** 2
        c_ijk = (rij2 + rjk2 - rik2) / (2.0 * rij * rjk)
        s_ijk = A.sqrt(A.abs(1.0 - c_ijk ** 2))
        c_jkl = (rjk2 + rkl2 - rjl2) / (2.0 * rjk * rkl)
        s_jkl = A.sqrt(A.abs(1.0 - c_jkl ** 2))
        c_kjl = (rjk2 + rjl2 - rkl2) / (2.0 * rjk * rjl)
        s_kjl = A.sqrt(A.abs(1.0 - c_kjl ** 2))
        fz = rij2 + rjl2 - ril2 - 2.0 * rij * rjl * c_ijk * c_kjl
        fm = rij * rjl * s_ijk * s_kjl
        small = np.logical_and(fm.value <= 0.000001, fm.value >= -0.000001)
        fm = A.where(small, 1.0, fm)
        fac = A.where(small, 0.0, 1.0)
        cos_w = 0.5 * fz * fac / fm
        cos_w = A.where(cos_w.value > 0.9999999, 1.0, cos_w)
        cos_w = A.where(cos_w.value < -0.999999, -1.0, cos_w)
        w = A.acos(cos_w)
        cos2w = A.cos(2.0 * w)

        botij, botjk, botkl = (pg(bo_s, ti, tj), pg(bo_s, tj, tk),
                               pg(bo_s, tk, tl))
        fijkl = pg(fbo_s, ti, tj) * pg(fbo_s, tj, tk) * pg(fbo_s, tk, tl)
        Dj, Dk = Dang_s[tj], Dang_s[tk]
        f_10 = ((1.0 - A.exp(-tp('tor2') * botij)) *
                (1.0 - A.exp(-tp('tor2') * botjk)) *
                (1.0 - A.exp(-tp('tor2') * botkl)))
        delt = Dj + Dk
        f11exp3 = A.exp(-tp('tor3') * delt)
        f11exp4 = A.exp(tp('tor4') * delt)
        f_11 = (2.0 + f11exp3) / (1.0 + f11exp3 + f11exp4)
        bopjk = pg(bopi_s, tj, tk)
        expv2 = A.exp(tp('tor1') * (2.0 - bopjk - f_11) ** 2)
        cos3w = A.cos(3.0 * w)
        v1 = 0.5 * tp('V1') * (1.0 + cos_w)
        v2 = 0.5 * tp('V2') * expv2 * (1.0 - cos2w)
        v3 = 0.5 * tp('V3') * (1.0 + cos3w)
        Etor = A.sum(fijkl * f_10 * s_ijk * s_jkl * (v1 + v2 + v3))

        exptol = np.exp(-np.asarray(P['cot2']) * (atol - 1.5) ** 2)
        expij = A.exp(-np.asarray(P['cot2']) * (botij - 1.5) ** 2) - exptol
        expjk = A.exp(-np.asarray(P['cot2']) * (botjk - 1.5) ** 2) - exptol
        expkl = A.exp(-np.asarray(P['cot2']) * (botkl - 1.5) ** 2) - exptol
        f_12 = expij * expjk * expkl
        prod_ = 1.0 + (A.cos(w) ** 2 - 1.0) * s_ijk * s_jkl
        Efcon = A.sum(fijkl * f_12 * tp('cot1') * prod_)

        dbg = {}
        if return_components:
            dbg = dict(w=w, cos_w=cos_w, s_ijk=s_ijk, s_jkl=s_jkl,
                       f_10=f_10, fijkl=fijkl, v1=v1, v2=v2, v3=v3,
                       fz=fz, fm=fm, c_ijk=c_ijk, c_kjl=c_kjl,
                       rij=rij, rjk=rjk, rjl=rjl, ril=ril, rik=rik)

        (Etor + Efcon).backward()
        np.add(pos_var.grad, pv.grad, out=pos_var.grad)
        if cell_var is not None:
            np.add(cell_var.grad, cv.grad, out=cell_var.grad)
        for main, mirror in ((bo, bo_s), (fbo, fbo_s), (bopi, bopi_s),
                             (Dang, Dang_s)):
            np.add(main.grad, mirror.grad, out=main.grad)
        etor, efcon = float(Etor.value), float(Efcon.value)
        sub.pool.clear()
        sub.ops.clear()
        return etor, efcon, dbg

    # -- energy expression --------------------------------------------------
    def _energy(self, pos_var, prep, return_components=False, cell_var=None):
        """Return the total energy as a differentiable ``Var`` scalar.

        When ``cell_var`` is given it is the differentiable cell; the inverse
        cell is obtained by :func:`_ad.inv`.  This makes the energy derivative
        w.r.t. strain analytic, including periodic-image shift contributions.
        """
        if _HAS_CYTHON_ENERGY:
            return _energy_cython(self, pos_var, prep, return_components, cell_var)
        P = prep['P']
        p = self._engine.p
        if cell_var is None:
            cell = prep['cell']
            rcell = prep['rcell']
        else:
            cell = cell_var
            rcell = A.inv(cell_var)
        rcbo = np.asarray(self._engine.rcbo, dtype=np.float64)
        botol = self._engine.botol
        atol = self._engine.atol
        hbtol = self._engine.hbtol
        n = len(pos_var)

        # -- minimum-image distances & bond orders ---------------------------
        # Sparse neighbour-pair form (GULP-style): bond orders live on (m,)
        # edge arrays and atom-wise sums become scatter reductions.  Angle
        # and torsion terms gather from these edges through pidx; pairs
        # outside the bond-order cutoff return zero via pgather's sentinel.
        bi, bj, rev, pidx = prep['bo_pairs']
        rcbo_p = rcbo[bi, bj]

        def bg(key):
            """Per-edge parameter value from the species-pair tables."""
            tab = self._pair_tab.get(key)
            if tab is None:
                return P[key]           # scalar / per-atom parameter
            return tab[self._spec_idx[bi], self._spec_idx[bj]]

        def pg(x, ii, jj):
            """Gather an edge array at atom pairs, 0 when the pair is absent."""
            return A.pgather(x, pidx[ii, jj])

        def geom(ii, jj):
            return _pair_geom(pos_var, cell, rcell, ii, jj, self.safety)

        rp, vrp = geom(bi, bj)
        frc = A.where(np.logical_or(rp.value > rcbo_p, rp.value <= 0.0001),
                      0.0, 1.0)
        bopow1 = A.power(rp / bg('rosi'), bg('bo2'))
        eterm1 = (1.0 + botol) * A.exp(bg('bo1') * bopow1) * frc
        bopow2 = A.power(rp / bg('ropi'), bg('bo4'))
        eterm2 = A.exp(bg('bo3') * bopow2) * frc
        bopow3 = A.power(rp / bg('ropp'), bg('bo6'))
        eterm3 = A.exp(bg('bo5') * bopow3) * frc

        bop_si = _taper(eterm1, botol, 2.0 * botol) * (eterm1 - botol)
        bop_pi = _taper(eterm2, botol, 2.0 * botol) * eterm2
        bop_pp = _taper(eterm3, botol, 2.0 * botol) * eterm3
        bop = bop_si + bop_pi + bop_pp
        Deltap = A.scatter(bop, bi, n)            # sum_j bop[i,j]

        # f1 / f2 / f3: dexpf2/f3 are per-atom, f2/f3/f1 are per-edge
        Dv0 = Deltap - P['val']
        dexpf2 = A.exp(-P['boc1'] * Dv0)
        dexpf3 = A.exp(-P['boc2'] * Dv0)
        f2_p = dexpf2[bj] + dexpf2[bi]
        f3_p = (-1.0 / P['boc2']) * A.log(0.5 * (dexpf3[bj] + dexpf3[bi]))
        val_i, val_j = P['val'][bi], P['val'][bj]
        f_1 = 0.5 * ((val_i + f2_p) / (val_i + f2_p + f3_p) +
                     (val_j + f2_p) / (val_j + f2_p + f3_p))

        # f4 / f5
        D_boc = Deltap - P['valboc']
        boc4_p = bg('boc4')
        df4 = boc4_p * bop * bop - D_boc[bi]
        df5 = boc4_p * bop * bop - D_boc[bj]
        f_4 = 1.0 / (1.0 + A.exp(-bg('boc3') * df4 + bg('boc5')))
        f_5 = 1.0 / (1.0 + A.exp(-bg('boc3') * df5 + bg('boc5')))

        ovcorr_p = bg('ovcorr') >= 0.0001
        corr13_p = bg('corr13') >= 0.0001
        cond13 = np.logical_and(ovcorr_p, corr13_p)
        f11 = A.where(ovcorr_p, f_1, 1.0)
        f12 = A.where(cond13, f_1, 1.0)
        F11 = f11 * f12
        F45_ = f_4 * f_5
        F45 = A.where(corr13_p, F45_, 1.0)
        F = F11 * F45
        bo0 = bop * f11 * F45
        # eye[i,j] = 1 for i != j; all sparse edges have i != j
        bo = A.relu(bo0 - atol)

        if self.nn:
            bosi, bopi, bopp, bo0 = self._message_passing_sparse(
                bop, bop_si, bop_pi, bop_pp, Deltap, bi, bj, rev, n)
            bo = A.relu(bo0 - atol)
            Delta = A.scatter(bo0, bi, n)
            Dv0 = Delta - P['val']
            ef = self._engine.EnergyFunction
            if ef == 1:
                nn_esi = self._f_nn('fe', [bosi, bopi, bopp],
                                    self._engine.be_layer[1],
                                    edge=(bi, bj))
                esi = bg('Desi') * nn_esi * A.where(bo0.value < 1.0e-7, 0.0, 1.0)
            elif ef == 0:
                powb = A.power(bosi + self.safety, bg('be2'))
                expb = A.exp(bg('be1') * (1.0 - powb))
                esi = (bg('Desi') * bosi * expb + bg('Depi') * bopi +
                       bg('Depp') * bopp)
            else:
                raise NotImplementedError('EnergyFunction %d' % ef)
            Ebond = 0.5 * A.sum(-esi)
        else:
            bopi = bop_pi * F
            bopp = bop_pp * F
            bosi = A.relu(bo0 - bopi - bopp)
            Delta = A.scatter(bo0, bi, n)
            powb = A.power(bosi + self.safety, bg('be2'))
            expb = A.exp(bg('be1') * (1.0 - powb))
            esi = (bg('Desi') * bosi * expb + bg('Depi') * bopi +
                   bg('Depp') * bopp)
            Ebond = 0.5 * A.sum(-esi)

        fbo = _taper(bo0, atol, 2.0 * atol)
        fhb = _taper(bo0, hbtol, 2.0 * hbtol)

        # -- lone pair / over- and under-coordination -----------------------
        NLPOPT = 0.5 * (P['vale'] - P['val'])
        Delta_e = 0.5 * (Delta - P['vale'])
        DE = A.relu(-A.ceil(Delta_e))
        nlp = DE + A.exp(-P['lp1'] * 4.0 * A.square(1.0 + Delta_e + DE))
        Delta_lp = NLPOPT - nlp
        Dlp = Delta - P['val'] - Delta_lp
        Dpil = A.scatter((bopi + bopp) * Dlp[bj], bi, n)
        explp = 1.0 + A.exp(-75.0 * Delta_lp)
        Elone = A.sum(P['lp2'] * Delta_lp / explp)

        so = A.scatter(bg('ovun1') * bg('Desi') * bo0, bi, n)
        lpcorr = Delta_lp / (1.0 + P['ovun3'] * A.exp(P['ovun4'] * Dpil))
        Delta_lpcorr = Dv0 - lpcorr
        otrm1 = 1.0 / (Delta_lpcorr + P['val'])
        otrm2 = 1.0 / (1.0 + A.exp(P['ovun2'] * Delta_lpcorr))
        Eover = A.sum(so * otrm1 * Delta_lpcorr * otrm2)

        expeu1 = A.exp(P['ovun6'] * Delta_lpcorr)
        eu1 = A.sigmoid(P['ovun2'] * Delta_lpcorr)
        expeu3 = A.exp(P['ovun8'] * Dpil)
        eu2 = 1.0 / (1.0 + P['ovun7'] * expeu3)
        Eunder = A.sum(-P['ovun5'] * (1.0 - expeu1) * eu1 * eu2)

        # -- three-body (angle) terms ---------------------------------------
        angs = prep['angs']
        Eang = Epen = Etcon = 0.0
        comp_dbg = {}
        if len(angs):
            ai, aj, ak = angs[:, 0], angs[:, 1], angs[:, 2]
            Rij, _ = geom(ai, aj)
            Rjk, _ = geom(aj, ak)
            Rik, _ = geom(ai, ak)
            cos_theta = (Rij * Rij + Rjk * Rjk - Rik * Rik) / (2.0 * Rij * Rjk)
            cos_theta = A.where(cos_theta.value < -0.9999999999, -0.9999999999, cos_theta)
            cos_theta = A.where(cos_theta.value > 0.9999999999, 0.9999999999, cos_theta)
            theta = A.acos(cos_theta)

            Dang = Delta - P['valang']
            boaij, boajk = pg(bo, ai, aj), pg(bo, aj, ak)
            fijk = pg(fbo, ai, aj) * pg(fbo, aj, ak)
            dang = Dang[aj]
            # product over j; absent pairs contribute exp(-(safety)**8) == 1
            PBO = A.exp(A.scatter(-A.power(bo + self.safety, 8), bi, n))
            sbo = A.scatter(bopi + bopp, bi, n)[aj]
            pbo = PBO[aj]
            rnlp = nlp[aj]
            SBO = sbo - (1.0 - pbo) * (dang + P['val8'] * rnlp)
            ok1 = np.logical_and(SBO.value <= 1.0, SBO.value > 0.0)
            S1 = A.where(ok1, SBO, 0.0)
            SBO01 = A.where(ok1, A.power(S1, P['val9']), 0.0)
            ok2 = np.logical_and(SBO.value < 2.0, SBO.value > 1.0)
            F2 = A.where(ok2, 1.0, 0.0)
            S2 = 2.0 * F2 - A.where(ok2, SBO, 0.0)
            SBO12 = A.where(ok2, 2.0 - A.power(S2, P['val9']), 0.0)
            SBO2 = A.where(SBO.value > 2.0, 1.0, 0.0)
            SBO3 = SBO01 + SBO12 + 2.0 * SBO2
            thet0 = (180.0 - P['theta0'] * (1.0 - A.exp(-P['val10'] * (2.0 - SBO3)))) / 57.29577951
            thet = thet0 - theta
            expang = A.exp(-P['val2'] * thet * thet)
            f7 = ((1.0 - A.exp(-P['val3'] * A.power(boaij + self.safety, P['val4']))) *
                  (1.0 - A.exp(-P['val3'] * A.power(boajk + self.safety, P['val4']))))
            exp6 = A.exp(P['val6'] * dang)
            exp7 = A.exp(-P['val7'] * dang)
            f8 = P['val5'] - (P['val5'] - 1.0) * (2.0 + exp6) / (1.0 + exp6 + exp7)
            Eang = A.sum(fijk * f7 * f8 * (P['val1'] - P['val1'] * expang))
            if return_components:
                comp_dbg.update(theta=theta, SBO3=SBO3, thet0=thet0, f7=f7,
                                f8=f8, fijk=fijk, sbo=sbo)

            Dvang = Dv0[aj]
            exp3 = A.exp(-P['pen3'] * Dvang)
            exp4 = A.exp(P['pen4'] * Dvang)
            f9 = (2.0 + exp3) / (1.0 + exp3 + exp4)
            Epen = A.sum(P['pen1'] * f9 *
                         A.exp(-P['pen2'] * (boaij - 2.0) ** 2) *
                         A.exp(-P['pen2'] * (boajk - 2.0) ** 2) * fijk)

            Dcoa = (Delta - P['valboc'])[aj]
            Di, Dk = Delta[ai], Delta[ak]
            texp0 = P['coa1'] / (1.0 + A.exp(P['coa2'] * Dcoa))
            texp1 = A.exp(-P['coa3'] * (Di - boaij) ** 2)
            texp2 = A.exp(-P['coa3'] * (Dk - boajk) ** 2)
            texp3 = A.exp(-P['coa4'] * (boaij - 1.5) ** 2)
            texp4 = A.exp(-P['coa4'] * (boajk - 1.5) ** 2)
            Etcon = A.sum(texp0 * texp1 * texp2 * texp3 * texp4 * fijk)

        # -- four-body (torsion) terms --------------------------------------
        # Each chunk runs on its own tape (see _torsion_chunk) so the O(m_tor)
        # intermediates never accumulate on the main tape.  Energies become
        # constants whose derivatives were already accumulated into the shared
        # position/cell adjoints and the main-tape Vars they depend on.
        tors = prep['tors']
        Etor = Efcon = 0.0
        if len(tors):
            tchunk = 200_000
            for start in range(0, len(tors), tchunk):
                stop = min(start + tchunk, len(tors))
                e1, e2, dbg = self._torsion_chunk(
                    tors, start, stop, prep, P, pos_var, cell_var,
                    bo, fbo, bopi, Dang, pidx, atol,
                    return_components=return_components)
                Etor += e1
                Efcon += e2
                if return_components and dbg:
                    comp_dbg.update(dbg)

        # -- van der Waals and Coulomb --------------------------------------
        # Sparse pair list (GULP-style): only cutoff pairs of the 27 images are
        # evaluated, on (m,) arrays rather than a dense (27, n, n) batch.  The
        # pair list already applies the triangular double-counting rule, so no
        # fv mask is needed.  Each chunk uses its OWN tape, backward-ed and
        # discarded immediately, so peak memory is O(chunk) and the gradients
        # are accumulated into the shared position/cell adjoints.  Energies
        # become constants on the main tape, which already has their derivative.
        qij = prep['qij']
        pi, pj, pimg = prep['pairs']
        imgs = prep['imgs']
        m = len(pi)
        # cap the number of pairs per tape to bound retained intermediates
        chunk = 400_000
        Evdw = Ecoul = 0.0

        for start in range(0, m, chunk):
            stop = min(start + chunk, m)
            ii, jj = pi[start:stop], pj[start:stop]
            coeff = imgs[pimg[start:stop]]
            # per-pair parameter values gathered from species-pair tables
            # (a few global parameters, e.g. vdw1, are plain scalars)
            def gather(key):
                tab = self._pair_tab.get(key)
                if tab is None:
                    return P[key]
                return tab[self._spec_idx[ii], self._spec_idx[jj]]
            vdw1 = gather('vdw1')
            gammaw = gather('gammaw')
            alfa = gather('alfa')
            rvdw = gather('rvdw')
            Devdw = gather('Devdw')
            gm3 = (1.0 / gather('gamma')) ** 3
            qq = qij[ii, jj]

            sub = A.Tape()
            pv = sub.variable(np.asarray(pos_var.value))
            if cell_var is None:
                cv = np.asarray(prep['cell'])
                rcv = prep['rcell']
            else:
                cv = sub.variable(np.asarray(cell_var.value))
                rcv = A.inv(cv)

            # minimum-image pair vectors, built directly from gathers
            dv = pv[jj] - pv[ii]
            vrf = A.matmul(dv, rcv)
            vrf = A.where(vrf.value - 0.5 > 0, vrf - 1.0, vrf)
            vrf = A.where(vrf.value + 0.5 < 0, vrf + 1.0, vrf)
            vrp = A.matmul(vrf, cv)
            # integer image coefficients @ cell, kept differentiable so the
            # periodic-image shifts still contribute to the analytic stress
            vr_ = vrp + A.matmul(coeff, cv)
            rr_ = A.sqrt(A.sum(vr_ * vr_, axis=1) + self.safety)
            fv = A.where(np.logical_and(rr_.value > 0.0000001,
                                        rr_.value <= self.vdwcut), 1.0, 0.0)
            # GULP/irff_np evaluate the vdW tapering at the *shifted* distance
            rr = A.power(rr_, vdw1) + A.power(1.0 / gammaw, vdw1)
            f_13 = A.power(rr, 1.0 / vdw1)
            tpc = (1.0 - 35.0 / self.vdwcut ** 4 * rr_ ** 4 +
                   84.0 / self.vdwcut ** 5 * rr_ ** 5 -
                   70.0 / self.vdwcut ** 6 * rr_ ** 6 +
                   20.0 / self.vdwcut ** 7 * rr_ ** 7)
            if (getattr(self._engine, 'vdwnn', False)
                    and self._engine.VdwFunction == 1):
                tpv = self._f_nn('fv', [rr_], self._engine.vdw_layer[1],
                                 edge=(ii, jj))
            else:
                tpv = tpc
            expvdw1 = A.exp(0.5 * alfa * (1.0 - f_13 / (2.0 * rvdw)))
            expvdw2 = expvdw1 * expvdw1
            evdw = A.sum(fv * tpv * Devdw * (expvdw2 - 2.0 * expvdw1))
            rth = A.power(rr_ ** 3 + gm3, 1.0 / 3.0)
            ecoul = A.sum(fv * tpc * qq / rth)

            (evdw + ecoul).backward()
            np.add(pos_var.grad, pv.grad, out=pos_var.grad)
            if cell_var is not None:
                np.add(cell_var.grad, cv.grad, out=cell_var.grad)
            Evdw += float(evdw.value)
            Ecoul += float(ecoul.value)
            # Tape -> pool -> Var -> Tape is a reference cycle that Cython's
            # cdef classes cannot collect automatically; clear the containers
            # explicitly so the large intermediates are freed right away.
            sub.pool.clear()
            sub.ops.clear()
            del sub, pv, cv, dv, vrf, vrp, vr_, rr_, fv, tpc, evdw, ecoul

        # -- hydrogen bond ---------------------------------------------------
        hbs = prep['hbs']
        Ehb = 0.0
        if len(hbs):
            hi, hj, hk = hbs[:, 0], hbs[:, 1], hbs[:, 2]
            # Sparse form: bo0/fhb are (m,) edge arrays, and pair geometry is
            # rebuilt from gathers (the dense r/vr matrices no longer exist).
            BOhb = pg(bo0, hi, hj)
            fhb_hb = pg(fhb, hi, hj)
            rij, vrij = geom(hi, hj)
            _, vrjk_ = geom(hj, hk)
            exphb1 = 1.0 - A.exp(-P['hb1'] * BOhb)
            for i in range(-1, 2):
                for j in range(-1, 2):
                    for k in range(-1, 2):
                        shift = cell[0] * i + cell[1] * j + cell[2] * k
                        vrjk = vrjk_ + shift
                        rjk2 = A.sum(vrjk * vrjk, axis=1)
                        rjk = A.sqrt(rjk2)
                        vrik = vrij + vrjk
                        rik = A.sqrt(A.sum(vrik * vrik, axis=1))
                        cos_th = (rij * rij + rjk2 - rik * rik) / (2.0 * rij * rjk)
                        hbthe = 0.5 - 0.5 * cos_th
                        frhb = _rtaper(rik, self.hbshort, self.hblong)
                        hbsum = P['rohb'] / rjk + rjk / P['rohb'] - 2.0
                        exphb2 = A.exp(-P['hb2'] * hbsum)
                        Ehb = Ehb + A.sum(fhb_hb * frhb * P['Dehb'] *
                                          exphb1 * exphb2 * hbthe * hbthe)

        # -- self energy (constant w.r.t. positions, GULP convention) --------
        Eself = A.sum(prep['q'] * (P['chi'] + prep['q'] * P['mu']))

        if return_components:
            comp_dbg.update(ebond=Ebond, elone=Elone, eover=Eover, eunder=Eunder,
                        eang=Eang, epen=Epen, etcon=Etcon, etor=Etor,
                        efcon=Efcon, evdw=Evdw, ecoul=Ecoul, ehb=Ehb,
                        eself=Eself, bo0=bo0, bop=bop, Delta=Delta,
                        r=rp)
            return comp_dbg
        total = (Ebond + Elone + Eover + Eunder + Eang + Epen + Etcon +
                 Etor + Efcon + Evdw + Ecoul + Ehb + Eself)
        # zpe = -sum(atomic reference energies) + emol; constant w.r.t. geometry
        return total + getattr(self._engine, 'zpe', 0.0)

    # -- ASE Calculator API --------------------------------------------------
    def calculate(self, atoms=None, properties=None, system_changes=all_changes):
        if properties is None:
            properties = self.implemented_properties
        Calculator.calculate(self, atoms, properties, system_changes)
        atoms = self.atoms

        symbols = tuple(atoms.get_chemical_symbols())
        if self._engine is None or symbols != self._engine_symbols:
            self._setup_engine(atoms)
        prep = self._prepare(atoms)

        tape = A.Tape()
        pos_var = tape.variable(prep['positions'])
        cell_var = tape.variable(prep['cell']) if self.CalStress else None
        energy = self._energy(pos_var, prep, cell_var=cell_var)
        energy.backward()
        grad = pos_var.grad.copy()
        self.results['energy'] = float(energy.value)
        self.results['forces'] = -grad

        if self.CalStress:
            # dE/deps = grad.T @ positions + cell_grad @ cell.T
            # (strain acts as positions -> (I+eps) positions, cell -> (I+eps) cell)
            cell_grad = cell_var.grad
            cell = prep['cell']
            dEde = (grad.T @ prep['positions'] +
                    cell_grad @ cell.T)
            stress = 0.5 * (dEde + dEde.T) / atoms.get_volume()
            self.results['stress'] = stress.flat[[0, 4, 8, 5, 2, 1]]
        return self.results

    # -- feature extraction (GULP get_reax_energy-compatible) --------------
    def _components_from_prep(self, prep, dehb_override=None):
        """Evaluate the 14 energy terms from a prepared geometry."""
        if dehb_override is not None:
            prep = dict(prep)
            P = dict(prep['P'])
            if 'Dehb' in P:
                sym = self._engine.atom_name
                dehb = np.zeros_like(np.asarray(P['Dehb'], dtype=np.float64))
                for t, (hi, hj, hk) in enumerate(prep['hbs']):
                    key = (sym[hi], sym[hj], sym[hk])
                    dehb[t] = dehb_override.get(key, 0.0)
                P['Dehb'] = dehb
            prep['P'] = P
        tape = A.Tape()
        pv = tape.variable(prep['positions'])
        comp = self._energy(pv, prep, return_components=True)
        val = lambda v: float(v.value) if hasattr(v, 'value') else float(v)
        terms = [val(comp[k]) for k in (
            'ebond', 'elone', 'eover', 'eunder', 'eang', 'epen',
            'etcon', 'etor', 'efcon', 'evdw', 'ehb', 'ecoul', 'eself')]
        return (sum(terms),) + tuple(terms)

    def energy_components(self, atoms=None, dehb_override=None):
        """Return GULP's 14 ReaxFF energy components for one geometry (eV).

        The order matches ``irff.md.gulp.get_reax_energy()``::

            (etot, ebond, elone, eover, eunder, eang, epen, tconj,
             etor, fconj, evdw, ehb, ecl, esl)

        ``etot`` is the plain sum of the 13 terms, **without the atomic
        reference offset (zpe)**.  ``dehb_override`` maps hydrogen-bond
        triples ``(sym_i, sym_j, sym_k)`` (j = H, as in ``get_neighbors``)
        to a ``Dehb`` value; when given, every other triple's ``Dehb`` is
        zeroed, reproducing a GULP ``generate_hbond_lib()`` probe without
        writing or reading any force-field files.  No gradients are evaluated
        and the geometry is never relaxed.
        """
        if atoms is None:
            atoms = self.atoms
        symbols = tuple(atoms.get_chemical_symbols())
        if self._engine is None or symbols != self._engine_symbols:
            self._setup_engine(atoms)
        return self._components_from_prep(
            self._prepare(atoms), dehb_override=dehb_override)

    def feature_vector(self, atoms=None,
                       hbond_targets=('cho', 'chn', 'chc'),
                       hbond_energy=-10.0 * _KCAL):
        """Return ``(e, e_cho, e_chn, e_chc)`` for one geometry.

        Each element is a 14-tuple in :meth:`energy_components` order.  The
        three hydrogen-bond probes mirror GULP's ``get_hbond_feature()``: only
        the C-H-X term retains a ``Dehb`` of *hbond_energy* (default
        ``-10 kcal/mol`` in eV, the value used by ``generate_hbond_lib``), all
        other H-bond terms are zeroed.  ``_prepare`` (QEQ, neighbour lists)
        runs once for all four evaluations.
        """
        if atoms is None:
            atoms = self.atoms
        symbols = tuple(atoms.get_chemical_symbols())
        if self._engine is None or symbols != self._engine_symbols:
            self._setup_engine(atoms)
        prep = self._prepare(atoms)
        feats = [self._components_from_prep(prep)]
        for target in hbond_targets:
            key = _hbond_triple(target)
            feats.append(self._components_from_prep(
                prep, dehb_override={key: hbond_energy}))
        return tuple(feats)

    def get_bond_energy(self, atoms=None):
        """Compatibility hook for the active-learning MD driver (IRMD).

        IRMD reads the bond-order intermediates (``re``, ``r``, ``bo0``,
        ``bop``, ``Deltap``, ``Ebond``) from a LAMMPS-style calculator.  The
        ASE calculator normally keeps those on the AD tape only, so this
        method performs one explicit evaluation and exposes them as dense
        ``(n, n)`` matrices.  It is never called on the normal energy/force
        path, so it does not affect the calculator's performance.
        """
        if atoms is None:
            atoms = self.atoms
        symbols = tuple(atoms.get_chemical_symbols())
        if self._engine is None or symbols != self._engine_symbols:
            self._setup_engine(atoms)
        prep = self._prepare(atoms)
        tape = A.Tape()
        pos_var = tape.variable(prep['positions'])
        comp = self._energy(pos_var, prep, return_components=True)

        # -- dense (n, n) matrices expected by IRMD --
        n = len(atoms)
        self.re = np.asarray(self._engine.re, dtype=np.float64)   # cutoff radii
        self.r = np.asarray(prep['r'], dtype=np.float64)           # distances

        def dense(edge_values):
            """Scatter sparse edge array (m,) back to a dense (n, n) matrix."""
            bi, bj = prep['bo_pairs'][0], prep['bo_pairs'][1]
            mat = np.zeros((n, n), dtype=np.float64)
            np.add.at(mat, (bi, bj), np.asarray(edge_values, dtype=np.float64))
            return mat

        self.bo0 = dense(comp['bo0'].value)
        self.bop = dense(comp['bop'].value)
        self.Deltap = np.asarray(comp['Delta'].value, dtype=np.float64)
        self.Ebond = float(comp['ebond'].value)
        return self.Ebond

    @staticmethod
    def analytic_stress(grad, positions, volume, voigt=True):
        """Analytic stress from the energy gradient (GULP strain convention).

        For a homogeneous strain eps, r_i -> (I + eps) r_i, so by the chain
        rule dE/deps = sum_i (dE/dr_i) (r_i)^T = grad.T @ positions.  GULP's
        ``strfin.F90`` reports stress = (1/V) dE/deps (positive in tension),
        which is also the ASE convention.  This is the analytic virial: no
        extra energy evaluations are needed beyond the force calculation.
        """
        stress = grad.T @ positions / volume  # (3, 3), dE/deps / V
        stress = 0.5 * (stress + stress.T)    # remove round-off asymmetry
        if voigt:
            return stress.flat[[0, 4, 8, 5, 2, 1]]
        return stress

    def calculate_numerical_stress(self, atoms, d=1.0e-5, voigt=True):
        """Reference finite-difference stress, kept for verification only."""
        stress = np.zeros((3, 3), dtype=float)
        cell = atoms.cell.copy()
        volume = atoms.get_volume()
        symbols = tuple(atoms.get_chemical_symbols())
        if self._engine is None or symbols != self._engine_symbols:
            self._setup_engine(atoms)

        def energy_of(new_cell):
            tmp = atoms.copy()
            tmp.calc = None
            tmp.set_cell(new_cell, scale_atoms=True)
            prep = self._prepare(tmp)
            tape = A.Tape()
            pv = tape.variable(prep['positions'])
            e = self._energy(pv, prep)
            return float(e.value)

        for i in range(3):
            x = np.eye(3)
            x[i, i] += d
            eplus = energy_of(np.dot(cell, x))
            x[i, i] -= 2.0 * d
            eminus = energy_of(np.dot(cell, x))
            stress[i, i] = (eplus - eminus) / (2.0 * d * volume)
            x[i, i] += d
            j = i - 2
            x[i, j] = d
            x[j, i] = d
            eplus = energy_of(np.dot(cell, x))
            x[i, j] = -d
            x[j, i] = -d
            eminus = energy_of(np.dot(cell, x))
            stress[i, j] = stress[j, i] = (eplus - eminus) / (4.0 * d * volume)

        if voigt:
            return stress.flat[[0, 4, 8, 5, 2, 1]]
        return stress


# ---------------------------------------------------------------------------
# gpevo-friendly helpers
# ---------------------------------------------------------------------------
_HBOND_TRIPLES = {'cho': ('C', 'H', 'O'), 'chn': ('C', 'H', 'N'),
                  'chc': ('C', 'H', 'C')}


def _hbond_triple(target):
    """Resolve 'cho'/'chn'/'chc' or a 3-symbol sequence to a hbs key."""
    if isinstance(target, str):
        key = _HBOND_TRIPLES.get(target.strip().lower())
        if key is not None:
            return key
        parts = target.replace('-', ' ').split()
    else:
        parts = list(target)
    if len(parts) == 3:
        return tuple(str(p).capitalize() for p in parts)
    raise ValueError(f'unknown hydrogen-bond target {target!r}; '
                     'use cho/chn/chc or a 3-symbol triple')


def get_feature(atoms, libfile='ffield.json', nn=True, hbond_target=None,
                hbond_energy=-10.0 * _KCAL):
    """Single-point ReaxFF feature for ``atoms`` in GULP's 14-component form.

    ``hbond_target`` is None for the physical energy components, or one of
    ``'cho'``/``'chn'``/``'chc'`` to reproduce GULP's single-term H-bond
    probe.  This is a convenience wrapper around :class:`IRFF`'s
    :meth:`~IRFF.energy_components`; callers computing all four vectors for
    one geometry should use :meth:`~IRFF.feature_vector` so the QEQ and
    neighbour lists are built only once.
    """
    calc = IRFF(libfile=libfile, nn=nn, CalStress=False)
    override = None
    if hbond_target is not None:
        override = {_hbond_triple(hbond_target): hbond_energy}
    return calc.energy_components(atoms, dehb_override=override)


def opt(atoms, calc=None, steps=1000, fmax=0.05, optimizer=BFGS,
        logfile=None, **kwargs):
    """Relax ``atoms`` with an ASE optimizer using an attached calculator.

    Drop-in compatible with gpevo's ``calcdata()`` ``opt()`` hook: a gpevo
    ``c == 'irff'`` (MACE-style) branch can call this with ``step=``, ``l=``,
    ``t=``, ``n=`` and ``lib=``; only ``step`` is honoured, the GULP-specific
    arguments are ignored because forces come from the attached calculator.
    """
    if 'step' in kwargs:
        steps = kwargs.pop('step')
    atoms = atoms.copy()
    if calc is not None:
        atoms.calc = calc
    if atoms.calc is None:
        raise ValueError('attach a calculator (e.g. IRFF) before optimisation')
    dyn = optimizer(atoms, logfile=logfile)
    dyn.run(fmax=fmax, steps=steps)
    return atoms
