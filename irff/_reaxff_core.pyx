# cython: language_level=3, boundscheck=False, wraparound=False, cdivision=True
"""Cython kernels for the compute-heavy parts of the ReaxFF ASE calculator.

These routines mirror the corresponding numpy implementations in
``irff_np.py`` / ``qeq.py`` / ``neighbor.pyx`` but use typed loops.  Their
results are identical to the numpy versions; they are only faster.
All arrays are float64 (GULP uses double precision).
"""

import numpy as np
cimport numpy as cnp
from libc.math cimport sqrt as c_sqrt, cbrt, ceil as c_ceil

DEF ANGSTOEV = 14.39975840


# ---------------------------------------------------------------------------
# minimum-image pair vectors and distances
# ---------------------------------------------------------------------------
def pair_vectors(double[:, ::1] positions, double[:, ::1] cell,
                 double[:, ::1] rcell, double safety=1.0e-9):
    """Return ``(vr, r)`` with minimum-image displacements.

    ``vr[i, j]`` is the vector from atom *i* to atom *j* (in Angstrom) and
    ``r[i, j]`` is its length.  ``safety`` avoids a zero denominator when
    differentiating the distance.
    """
    cdef int n = positions.shape[0]
    cdef cnp.ndarray[cnp.float64_t, ndim=3] vr = np.empty((n, n, 3), dtype=np.float64)
    cdef cnp.ndarray[cnp.float64_t, ndim=2] r = np.empty((n, n), dtype=np.float64)
    cdef int i, j, a, b
    cdef double f, dx, dy, dz, s
    cdef double frac_a, frac_b, frac_c

    for i in range(n):
        for j in range(n):
            dx = positions[j, 0] - positions[i, 0]
            dy = positions[j, 1] - positions[i, 1]
            dz = positions[j, 2] - positions[i, 2]

            frac_a = dx * rcell[0, 0] + dy * rcell[1, 0] + dz * rcell[2, 0]
            frac_b = dx * rcell[0, 1] + dy * rcell[1, 1] + dz * rcell[2, 1]
            frac_c = dx * rcell[0, 2] + dy * rcell[1, 2] + dz * rcell[2, 2]

            if frac_a - 0.5 > 0.0:
                frac_a -= 1.0
            elif frac_a + 0.5 < 0.0:
                frac_a += 1.0
            if frac_b - 0.5 > 0.0:
                frac_b -= 1.0
            elif frac_b + 0.5 < 0.0:
                frac_b += 1.0
            if frac_c - 0.5 > 0.0:
                frac_c -= 1.0
            elif frac_c + 0.5 < 0.0:
                frac_c += 1.0

            for a in range(3):
                vr[i, j, a] = (frac_a * cell[0, a] + frac_b * cell[1, a]
                               + frac_c * cell[2, a])

            s = (vr[i, j, 0] * vr[i, j, 0] + vr[i, j, 1] * vr[i, j, 1]
                 + vr[i, j, 2] * vr[i, j, 2] + safety)
            r[i, j] = np.sqrt(s)
    return vr, r


# ---------------------------------------------------------------------------
# neighbour lists (angle / torsion / hydrogen-bond triples)
# ---------------------------------------------------------------------------
def build_neighbors(list symbols, double[:, ::1] rcuta, double[:, ::1] r):
    """Return ``(angs, tors, hbs)`` as int32 arrays of shape (m, 3/4/3)."""
    cdef int n = len(symbols)
    cdef int i, j, k, l, a
    cdef list table = []
    cdef list angs = []
    cdef list tors = []
    cdef list hbs = []
    cdef list tab
    cdef object sj
    # C-level sets of encoded index tuples replace the O(n) Python list
    # membership tests in neighbors.get_neighbors (the former hot spot).
    cdef set seen_ang = set()
    cdef set seen_tor = set()
    cdef Py_ssize_t key_rev

    for i in range(n):
        tab = []
        for j in range(n):
            if i != j and r[i, j] < rcuta[i, j]:
                tab.append(j)
        table.append(tab)

    for i in range(n):
        for j in table[i]:
            if symbols[j] != 'H':
                for k in table[j]:
                    if i != k:
                        key_rev = (k * n + j) * n + i
                        if key_rev not in seen_ang:
                            seen_ang.add((i * n + j) * n + k)
                            angs.append([i, j, k])
                        if symbols[k] != 'H':
                            for l in table[k]:
                                if l != j and l != i:
                                    key_rev = ((l * n + k) * n + j) * n + i
                                    if key_rev not in seen_tor:
                                        seen_tor.add(((i * n + j) * n + k) * n + l)
                                        tors.append([i, j, k, l])
    for i in range(n):
        for j in table[i]:
            for k in range(n):
                if (symbols[i] != 'H' and symbols[j] == 'H'
                        and symbols[k] != 'H' and k != i):
                    hbs.append([i, j, k])

    return (np.asarray(angs, dtype=np.int32).reshape(-1, 3),
            np.asarray(tors, dtype=np.int32).reshape(-1, 4),
            np.asarray(hbs, dtype=np.int32).reshape(-1, 3))


# ---------------------------------------------------------------------------
# long-range (vdW / Coulomb) pair list
# ---------------------------------------------------------------------------
def long_range_pairs(double[:, ::1] positions, double[:, ::1] cell,
                     double[:, ::1] rcell, double[:, ::1] img,
                     double rcutoff, double rmin=1.0e-7):
    """Return ``(pi, pj, pg)`` int32 arrays of the vdW/Coulomb pair list.

    This is the sparse equivalent of the dense ``(27, n, n)`` image batch and
    mirrors GULP's spatial-decomposition neighbour walk: only pairs whose
    shifted minimum-image distance lies in ``(rmin, rcutoff]`` are kept.  The
    triangular rule (``i <= j`` for the first 13 images, ``i < j`` for the
    rest) avoids double counting the same physical pair under ``s``/``-s``.

    ``img`` is the (27, 3) array of integer image coefficients.
    """
    cdef int n = positions.shape[0]
    cdef int g, i, j
    cdef double bx, by, bz, dx, dy, dz, fx, fy, fz, vx, vy, vz, r
    cdef list PI = [], PJ = [], PG = []

    for g in range(27):
        bx = img[g, 0] * cell[0, 0] + img[g, 1] * cell[1, 0] + img[g, 2] * cell[2, 0]
        by = img[g, 0] * cell[0, 1] + img[g, 1] * cell[1, 1] + img[g, 2] * cell[2, 1]
        bz = img[g, 0] * cell[0, 2] + img[g, 1] * cell[1, 2] + img[g, 2] * cell[2, 2]
        for i in range(n):
            for j in range(n):
                if g < 13:
                    if j < i:
                        continue
                else:
                    if j <= i:
                        continue
                dx = positions[j, 0] - positions[i, 0]
                dy = positions[j, 1] - positions[i, 1]
                dz = positions[j, 2] - positions[i, 2]
                # fractional coordinates, then minimum-image wrap
                fx = dx * rcell[0, 0] + dy * rcell[1, 0] + dz * rcell[2, 0]
                fy = dx * rcell[0, 1] + dy * rcell[1, 1] + dz * rcell[2, 1]
                fz = dx * rcell[0, 2] + dy * rcell[1, 2] + dz * rcell[2, 2]
                if fx > 0.5:
                    fx -= 1.0
                elif fx < -0.5:
                    fx += 1.0
                if fy > 0.5:
                    fy -= 1.0
                elif fy < -0.5:
                    fy += 1.0
                if fz > 0.5:
                    fz -= 1.0
                elif fz < -0.5:
                    fz += 1.0
                vx = fx * cell[0, 0] + fy * cell[1, 0] + fz * cell[2, 0] + bx
                vy = fx * cell[0, 1] + fy * cell[1, 1] + fz * cell[2, 1] + by
                vz = fx * cell[0, 2] + fy * cell[1, 2] + fz * cell[2, 2] + bz
                r = c_sqrt(vx * vx + vy * vy + vz * vz)
                if r > rmin and r <= rcutoff:
                    PI.append(i)
                    PJ.append(j)
                    PG.append(g)

    return (np.asarray(PI, dtype=np.int32).reshape(-1),
            np.asarray(PJ, dtype=np.int32).reshape(-1),
            np.asarray(PG, dtype=np.int32).reshape(-1))


# ---------------------------------------------------------------------------
# bond-order neighbour pairs
# ---------------------------------------------------------------------------
def bond_order_pairs(double[:, ::1] positions, double[:, ::1] cell,
                     double[:, ::1] rcell, double[:, ::1] rcbo,
                     double rmin=1.0e-4):
    """Return ``(bi, bj, rev, pidx)`` for ordered bond-order neighbour pairs.

    Only minimum-image pairs with ``rmin < r <= rcbo[i, j]`` are kept; both
    directions are emitted because the dense bond-order matrices are
    symmetric and the energy sums over ordered pairs.  ``rev[e]`` is the
    index of the reverse edge ``(bj[e], bi[e])`` and ``pidx`` is a dense
    ``(n, n)`` int32 lookup table (``-1`` where absent) used to gather
    angle/torsion bond orders.  This is the sparse counterpart of GULP's
    neighbour-list bond-order loop.
    """
    cdef int n = positions.shape[0]
    cdef int i, j, e
    cdef double dx, dy, dz, fx, fy, fz, vx, vy, vz, r
    cdef list BI = [], BJ = []
    cdef cnp.ndarray[cnp.int32_t, ndim=2] pidx = np.full((n, n), -1, dtype=np.int32)

    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            dx = positions[j, 0] - positions[i, 0]
            dy = positions[j, 1] - positions[i, 1]
            dz = positions[j, 2] - positions[i, 2]
            fx = dx * rcell[0, 0] + dy * rcell[1, 0] + dz * rcell[2, 0]
            fy = dx * rcell[0, 1] + dy * rcell[1, 1] + dz * rcell[2, 1]
            fz = dx * rcell[0, 2] + dy * rcell[1, 2] + dz * rcell[2, 2]
            if fx > 0.5:
                fx -= 1.0
            elif fx < -0.5:
                fx += 1.0
            if fy > 0.5:
                fy -= 1.0
            elif fy < -0.5:
                fy += 1.0
            if fz > 0.5:
                fz -= 1.0
            elif fz < -0.5:
                fz += 1.0
            vx = fx * cell[0, 0] + fy * cell[1, 0] + fz * cell[2, 0]
            vy = fx * cell[0, 1] + fy * cell[1, 1] + fz * cell[2, 1]
            vz = fx * cell[0, 2] + fy * cell[1, 2] + fz * cell[2, 2]
            r = c_sqrt(vx * vx + vy * vy + vz * vz)
            if r > rmin and r <= rcbo[i, j]:
                pidx[i, j] = len(BI)
                BI.append(i)
                BJ.append(j)

    cdef int m = len(BI)
    cdef cnp.ndarray[cnp.int32_t, ndim=1] rev = np.empty(m, dtype=np.int32)
    for e in range(m):
        rev[e] = pidx[BJ[e], BI[e]]

    return (np.asarray(BI, dtype=np.int32).reshape(-1),
            np.asarray(BJ, dtype=np.int32).reshape(-1),
            rev, pidx)


# ---------------------------------------------------------------------------
# charge equilibration (QEQ)
# ---------------------------------------------------------------------------
cdef inline double _qtap(double r, double rmax) noexcept:
    """Quartic tapering used by ReaxFF's Coulomb matrix."""
    cdef double rd = 1.0 / rmax ** 7.0
    cdef double q8 = 20.0 * rd
    cdef double q7 = -70.0 * rd * rmax
    cdef double q6 = 84.0 * rd * rmax * rmax
    cdef double q5 = -35.0 * rd * rmax * rmax * rmax
    cdef double r_ = r if r < rmax else 0.0
    cdef double fr = 1.0 if r < rmax else 0.0
    return (((q8 * r_ + q7) * r_ + q6) * r_ + q5) * r_ * r_ * r_ * r_ + fr


def qeq_from_pairs(double[::1] chi, double[::1] gamma, double[::1] mu,
                   double[:, :, ::1] vr, double[:, ::1] cell,
                   int[::1] pi, int[::1] pj, int[::1] pg,
                   double[:, ::1] imgs, double rcutoff=10.0,
                   int itmax=100, double tol=1.0e-10):
    """Solve QEQ with a Coulomb matrix built from the *same* pair list the
    energy uses (``long_range_pairs``), guaranteeing that the QEQ solution is
    stationary w.r.t. charge for the energy's Coulomb term.

    ``vr[i,j]`` is the minimum-image displacement i->j; ``pi/pj/pg`` select
    energy pairs and their image index; ``imgs[g]`` is the image shift.  For
    each pair, J is accumulated symmetrically into D (self-pairs receive 2J,
    the correct second derivative of J*q_i^2).
    """
    cdef int n = vr.shape[0]
    cdef cnp.ndarray[cnp.float64_t, ndim=1] z = np.zeros(n + 1, dtype=np.float64)
    cdef cnp.ndarray[cnp.float64_t, ndim=1] q = np.zeros(n + 1, dtype=np.float64)
    cdef cnp.ndarray[cnp.float64_t, ndim=2] D = np.zeros((n, n), dtype=np.float64)
    cdef cnp.ndarray[cnp.float64_t, ndim=1] Deye = np.zeros(n, dtype=np.float64)
    cdef cnp.ndarray[cnp.float64_t, ndim=1] rvec = np.zeros(n + 1, dtype=np.float64)
    cdef cnp.ndarray[cnp.float64_t, ndim=1] rpre = np.zeros(n + 1, dtype=np.float64)
    cdef cnp.ndarray[cnp.float64_t, ndim=1] pk = np.zeros(n + 1, dtype=np.float64)
    cdef cnp.ndarray[cnp.float64_t, ndim=1] pk_pre = np.zeros(n + 1, dtype=np.float64)
    cdef cnp.ndarray[cnp.float64_t, ndim=1] sp = np.zeros(n + 1, dtype=np.float64)
    cdef cnp.ndarray[cnp.float64_t, ndim=1] sp_pre = np.zeros(n + 1, dtype=np.float64)
    cdef cnp.ndarray[cnp.float64_t, ndim=1] Dsp = np.zeros(n + 1, dtype=np.float64)
    cdef cnp.ndarray[cnp.float64_t, ndim=1] Dsp_pre = np.zeros(n + 1, dtype=np.float64)
    cdef double[:, ::1] Dv = D
    cdef double[:, ::1] g2_arr = 1.0 / np.asarray(np.sqrt(np.outer(gamma, gamma))) ** 3
    cdef double bx, by, bz, dx, dy, dz, rij, tp, g2, jij
    cdef int k, i, j, it
    cdef double bk, bk_old, ak, akd, tmp, bnrm, err

    for i in range(n):
        z[i] = -chi[i]

    # D from the energy pair list (identical distances/taper/g2 as Ecoul)
    for k in range(len(pi)):
        i, j = pi[k], pj[k]
        bx = imgs[pg[k], 0] * cell[0, 0] + imgs[pg[k], 1] * cell[1, 0] + imgs[pg[k], 2] * cell[2, 0]
        by = imgs[pg[k], 0] * cell[0, 1] + imgs[pg[k], 1] * cell[1, 1] + imgs[pg[k], 2] * cell[2, 1]
        bz = imgs[pg[k], 0] * cell[0, 2] + imgs[pg[k], 1] * cell[1, 2] + imgs[pg[k], 2] * cell[2, 2]
        dx, dy, dz = vr[i, j, 0] + bx, vr[i, j, 1] + by, vr[i, j, 2] + bz
        rij = c_sqrt(dx * dx + dy * dy + dz * dz)
        if rij < 1e-9:
            continue
        tp = _qtap(rij, rcutoff)
        g2 = g2_arr[i, j]
        jij = tp / cbrt(rij * rij * rij + g2) * ANGSTOEV
        Dv[i, j] += jij
        Dv[j, i] += jij               # self-pairs get 2*jij

    for i in range(n):
        tmp = D[i, i] + 2.0 * mu[i]
        Deye[i] = tmp
        D[i, i] = tmp

    for i in range(n + 1):
        rvec[i] = z[i]
        rpre[i] = z[i]
    for i in range(n):
        pk[i] = rvec[i] / Deye[i]
    pk[n] = rvec[n]
    for i in range(n + 1):
        pk_pre[i] = pk[i]
    bnrm = 0.0
    for i in range(n):
        bnrm += z[i] * z[i]

    bk_old = 0.0
    for it in range(itmax):
        bk = 0.0
        for i in range(n + 1):
            bk += pk[i] * rpre[i]
        if it == 0:
            for i in range(n + 1):
                sp[i] = pk[i]
                sp_pre[i] = pk_pre[i]
        else:
            tmp = bk / bk_old
            for i in range(n + 1):
                sp[i] = tmp * sp[i] + pk[i]
                sp_pre[i] = tmp * sp_pre[i] + pk_pre[i]
        bk_old = bk
        for i in range(n):
            Dsp[i] = sp[n]
            for j in range(n):
                Dsp[i] += D[i, j] * sp[j]
        Dsp[n] = 0.0
        for j in range(n):
            Dsp[n] += sp[j]
        for i in range(n):
            Dsp_pre[i] = sp_pre[n]
            for j in range(n):
                Dsp_pre[i] += D[i, j] * sp_pre[j]
        Dsp_pre[n] = 0.0
        for j in range(n):
            Dsp_pre[n] += sp_pre[j]
        akd = 0.0
        for i in range(n + 1):
            akd += Dsp[i] * sp_pre[i]
        ak = bk / akd
        for i in range(n + 1):
            q[i] += ak * sp[i]
            rvec[i] -= ak * Dsp[i]
            rpre[i] -= ak * Dsp_pre[i]
        for i in range(n):
            pk[i] = rvec[i] / Deye[i]
        pk[n] = rvec[n]
        for i in range(n):
            pk_pre[i] = rpre[i] / Deye[i]
        pk_pre[n] = rpre[n]
        err = 0.0
        for i in range(n + 1):
            err += rvec[i] * rvec[i]
        err = c_sqrt(err) / bnrm if bnrm > 0 else c_sqrt(err)
        if err < tol:
            break

    return np.asarray(q[:n], dtype=np.float64).copy()


def qeq_charges(double[::1] chi, double[::1] gamma, double[::1] mu,
                double[:, ::1] positions, double[:, ::1] cell,
                double rcutoff=10.0, int itmax=100, double tol=1.0e-8):
    """Solve the QEQ linear system; returns charges (length ``n``).

    Port of ``irff/qeq.py``.  The charge solution is later held fixed when
    differentiating the energy, matching GULP's ``reaxffmd.F90``.
    """
    cdef int n = positions.shape[0]
    cdef cnp.ndarray[cnp.float64_t, ndim=1] z = np.zeros(n + 1, dtype=np.float64)
    cdef cnp.ndarray[cnp.float64_t, ndim=1] q = np.zeros(n + 1, dtype=np.float64)
    cdef cnp.ndarray[cnp.float64_t, ndim=2] D = np.zeros((n, n), dtype=np.float64)
    cdef cnp.ndarray[cnp.float64_t, ndim=1] Deye = np.zeros(n, dtype=np.float64)
    cdef cnp.ndarray[cnp.float64_t, ndim=1] rvec = np.zeros(n + 1, dtype=np.float64)
    cdef cnp.ndarray[cnp.float64_t, ndim=1] rpre = np.zeros(n + 1, dtype=np.float64)
    cdef cnp.ndarray[cnp.float64_t, ndim=1] pk = np.zeros(n + 1, dtype=np.float64)
    cdef cnp.ndarray[cnp.float64_t, ndim=1] pk_pre = np.zeros(n + 1, dtype=np.float64)
    cdef cnp.ndarray[cnp.float64_t, ndim=1] sp = np.zeros(n + 1, dtype=np.float64)
    cdef cnp.ndarray[cnp.float64_t, ndim=1] sp_pre = np.zeros(n + 1, dtype=np.float64)
    cdef double gam_i, gam_j, g2, gamij, tp, rij, tp_gam, bnrm, err
    cdef double dx, dy, dz, sx, sy, sz, bx, by, bz
    cdef double bk, bk_old, ak, akd, tmp, ak2
    cdef int i, j, a, b, c, ia, ib, ic, na, nb, nc, it
    cdef double[:, ::1] gamij_arr = np.sqrt(np.outer(gamma, gamma))
    cdef double[:, ::1] g2_arr = 1.0 / np.asarray(gamij_arr) ** 3
    cdef double[:, ::1] Dv = D
    cdef bint home

    for i in range(n):
        z[i] = -chi[i]

    na = <int>c_ceil(rcutoff / cell[0, 0])
    nb = <int>c_ceil(rcutoff / cell[1, 1])
    nc = <int>c_ceil(rcutoff / cell[2, 2])

    # Pure-C build of the Coulomb matrix.  GULP does this with a neighbour
    # (spatial-decomposition) loop; here all pairs are cheap enough that the
    # dense NxN form avoids building an extra sparse structure.
    for ia in range(-na, na + 1):
        for ib in range(-nb, nb + 1):
            for ic in range(-nc, nc + 1):
                bx = cell[0, 0] * ia + cell[1, 0] * ib + cell[2, 0] * ic
                by = cell[0, 1] * ia + cell[1, 1] * ib + cell[2, 1] * ic
                bz = cell[0, 2] * ia + cell[1, 2] * ib + cell[2, 2] * ic
                home = (ia == 0 and ib == 0 and ic == 0)
                for i in range(n):
                    for j in range(n):
                        dx = positions[j, 0] - positions[i, 0] + bx
                        dy = positions[j, 1] - positions[i, 1] + by
                        dz = positions[j, 2] - positions[i, 2] + bz
                        rij = c_sqrt(dx * dx + dy * dy + dz * dz)
                        tp = _qtap(rij, rcutoff)
                        g2 = g2_arr[i, j]
                        tp_gam = tp / cbrt(rij * rij * rij + g2)
                        if home and i == j:
                            tp_gam = 0.0
                        Dv[i, j] += tp_gam * ANGSTOEV

    # diagonal of D and preconditioner (mirrors qeq.py:103-108)
    # D[i, i] is the self-Coulomb term; it is folded into the matrix diagonal
    # together with 2*mu[i] and reused as the CG preconditioner.
    for i in range(n):
        tmp = D[i, i] + 2.0 * mu[i]
        Deye[i] = tmp
        D[i, i] = tmp

    # D @ q (q is zero at start) -> residual r = z
    for i in range(n + 1):
        rvec[i] = z[i]
        rpre[i] = z[i]

    # preconditioned residual
    for i in range(n):
        pk[i] = rvec[i] / Deye[i]
    pk[n] = rvec[n]
    for i in range(n + 1):
        pk_pre[i] = pk[i]
    bnrm = 0.0
    for i in range(n):
        bnrm += z[i] * z[i]

    # preconditioned conjugate gradient (mirrors qeq.py:124-159)
    cdef cnp.ndarray[cnp.float64_t, ndim=1] Dsp = np.zeros(n + 1, dtype=np.float64)
    cdef cnp.ndarray[cnp.float64_t, ndim=1] Dsp_pre = np.zeros(n + 1, dtype=np.float64)
    bk_old = 0.0

    for it in range(itmax):
        bk = 0.0
        for i in range(n + 1):
            bk += pk[i] * rpre[i]
        if it == 0:
            for i in range(n + 1):
                sp[i] = pk[i]
                sp_pre[i] = pk_pre[i]
        else:
            tmp = bk / bk_old
            for i in range(n + 1):
                sp[i] = tmp * sp[i] + pk[i]
                sp_pre[i] = tmp * sp_pre[i] + pk_pre[i]
        bk_old = bk

        # augmented product: (D @ p[:n]) + p[n], last row = sum(p[:n])
        for i in range(n):
            Dsp[i] = sp[n]
            for j in range(n):
                Dsp[i] += D[i, j] * sp[j]
        Dsp[n] = 0.0
        for j in range(n):
            Dsp[n] += sp[j]
        for i in range(n):
            Dsp_pre[i] = sp_pre[n]
            for j in range(n):
                Dsp_pre[i] += D[i, j] * sp_pre[j]
        Dsp_pre[n] = 0.0
        for j in range(n):
            Dsp_pre[n] += sp_pre[j]

        akd = 0.0
        for i in range(n + 1):
            akd += Dsp[i] * sp_pre[i]
        ak = bk / akd

        for i in range(n + 1):
            q[i] += ak * sp[i]
            rvec[i] -= ak * Dsp[i]
            rpre[i] -= ak * Dsp_pre[i]
        for i in range(n):
            pk[i] = rvec[i] / Deye[i]
        pk[n] = rvec[n]
        for i in range(n):
            pk_pre[i] = rpre[i] / Deye[i]
        pk_pre[n] = rpre[n]

        err = 0.0
        for i in range(n + 1):
            err += rvec[i] * rvec[i]
        err = c_sqrt(err) / bnrm if bnrm > 0 else c_sqrt(err)
        if err < tol:
            break

    return np.asarray(q[:n], dtype=np.float64).copy()
