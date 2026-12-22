#!/usr/bin/env python
# coding: utf-8
"""
gen_bo_clip.py -- derive ReaxFF-nn bo_clip constraint values from a trajectory.

The bo_clip penalty (reax_nn.py / reaxff_torch.py) is defined as

    bo_clip[bd] = [(r, dil, diu, djl, dju, bo_l, bo_u), ...]

For a pair i-j of bond type bd, with
    Dbi = D[t-1]_i - H[t-1]_ij ,   Dbj = D[t-1]_j - H[t-1]_ij
(evaluated at the last message-passing step), the penalty is active only when
Dbi in [dil,diu] and Dbj in [djl,dju]:

    r <= r_cut  ->  push bo >= bo_l
    r >= r_cut  ->  push bo <= bo_u

For the usual 1-message model this reduces to
    Dbi = Deltap_i - bop_ij ,   Dbj = Deltap_j - bop_ij
where Deltap is the sum of the *uncorrected* bond orders and bop is the
uncorrected bond order of the pair.  This is exactly what IRFF_NP exposes,
so -- like deb_bo.py -- we evaluate the trajectory with IRFF_NP.

Given a "bad" pair (default atoms 16-17, a C-C contact that should not be
bonded), this script prints the physical quantities of that pair and a
ready-to-paste bo_clip tuple:

  * r_cut       : midpoint between the longest real bond and the shortest
                  suspect contact (over-coordinated atoms), floored to 0.1 A.
                  For samples.traj this gives 1.5 A, separating the real
                  C-C bonds (~1.43 A) from the spurious ~1.69-1.86 A contacts.
  * dil/diu,... : a window around the computed Dbi/Dbj of the target pair
                  (tunable with --margin-low / --margin-high).
  * bo_l/bo_u   : lower/upper bond-order bounds (defaults 0.0 / 0.0001).

Usage:
    python gen_bo_clip.py --traj samples.traj --i 16 --j 17
    python gen_bo_clip.py --traj samples.traj --i 16 --j 17 --all
    python gen_bo_clip.py --traj samples.traj --pairs 16-17,13-14 --r 1.5
"""
import argparse
import sys
import numpy as np
from ase.io.trajectory import Trajectory
from irff.irff_np import IRFF_NP

# Fallback r_cut (A) when no real / suspect bonds of that type are found.
FALLBACK_RCUT = {('C', 'C'): 1.5, ('C', 'H'): 1.3, ('H', 'O'): 1.1,
                 ('O', 'O'): 1.5, ('C', 'O'): 1.4, ('H', 'H'): 1.0,
                 ('N', 'N'): 1.5, ('C', 'N'): 1.5, ('H', 'N'): 1.1}


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--traj', default='samples.traj', help='trajectory file')
    p.add_argument('--libfile', default='ffield.json', help='ReaxFF force field (json)')
    p.add_argument('--i', type=int, default=16, help='index of atom i (0-based)')
    p.add_argument('--j', type=int, default=17, help='index of atom j (0-based)')
    p.add_argument('--pairs', default=None,
                   help='multiple pairs, e.g. 16-17,13-14 (overrides --i/--j)')
    p.add_argument('--all', action='store_true',
                   help='print every pair of the same element type')
    p.add_argument('--r', type=float, default=None,
                   help='explicit r_cut; if omitted it is inferred from the trajectory')
    p.add_argument('--margin-low', type=float, default=0.9,
                   help='lower margin applied to min(Dbi,Dbj) (default 0.9)')
    p.add_argument('--margin-high', type=float, default=4.3,
                   help='upper margin applied to max(Dbi,Dbj) (default 4.3)')
    p.add_argument('--bo-l', type=float, default=0.0, help='lower bond-order bound')
    p.add_argument('--bo-u', type=float, default=0.0001, help='upper bond-order bound')
    p.add_argument('--real-bo', type=float, default=0.5,
                   help='bo0 above this is treated as a real bond (for r_cut)')
    return p.parse_args(sys.argv[1:])


def bond_type(si, sj):
    """Return 'C-C' style bond label, with the lexicographically smaller element first."""
    a, b = sorted([si, sj])
    return '%s-%s' % (a, b)


def pair_data(traj, libfile):
    """Evaluate every frame with IRFF_NP and return per-frame raw arrays."""
    frames = []
    for atoms in traj:
        ir = IRFF_NP(atoms=atoms, libfile=libfile, nn=True)
        ir.calculate_Delta(atoms)          # populates r, bop, bo0, Deltap, D, H
        frames.append({
            'sym': [a.symbol for a in atoms],
            'r': np.array(ir.r),
            'bop': np.array(ir.bop),
            'bo0': np.array(ir.bo0),
            'Deltap': np.array(ir.Deltap),
            'D': [np.array(d) for d in ir.D],
            'H': [np.array(h) for h in ir.H],
            'val': np.array(ir.P['val']),
        })
    return frames


def selector_values(f, i, j):
    """Dbi / Dbj used by the bo_clip penalty (last message-passing step)."""
    dbi = f['D'][-2][i] - f['H'][-2][i, j]
    dbj = f['D'][-2][j] - f['H'][-2][i, j]
    return float(dbi), float(dbj)


def infer_r_cut(frames, si, sj, real_bo, fallback):
    """r_cut = floor((longest real bond + shortest suspect contact)/2, 0.1 A)."""
    real, suspect = [], []
    for f in frames:
        sym = f['sym']
        idx = [k for k, s in enumerate(sym) if s in (si, sj)]
        dp = np.array([f['Deltap'][k] for k in idx])
        # over-coordinated atoms: Deltap well above the bulk (median + 2 sigma)
        thresh = np.median(dp) + 2.0 * np.std(dp)
        over = set(k for k in idx if f['Deltap'][k] > thresh)
        for a in range(len(idx)):
            for b in range(a + 1, len(idx)):
                i, j = idx[a], idx[b]
                if sym[i] not in (si, sj) or sym[j] not in (si, sj):
                    continue
                r = float(f['r'][i, j])
                if f['bo0'][i, j] > real_bo:
                    real.append(r)
                elif i in over or j in over:
                    suspect.append(r)
    if real and suspect:
        return float(round(np.floor((max(real) + min(suspect)) / 2.0 * 10.0) / 10.0, 1))
    return float(fallback)


def main():
    args = parse_args()
    traj = Trajectory(args.traj)
    frames = pair_data(traj, args.libfile)
    f0 = frames[0]
    nframe = len(frames)

    if args.pairs:
        pairs = [tuple(int(x) for x in p.split('-')) for p in args.pairs.split(',')]
    else:
        pairs = [(args.i, args.j)]

    print('=' * 78)
    print(' Trajectory : %s   frames: %d   atoms: %d' %
          (args.traj, nframe, len(f0['sym'])))
    print(' Force field: %s' % args.libfile)
    print('=' * 78)

    # ---- optional overview of all bonds of the same element type -------------
    if args.all:
        si, sj = f0['sym'][pairs[0][0]], f0['sym'][pairs[0][1]]
        bt = bond_type(si, sj)
        print('\n All %s pairs in frame 0 (r < 3.0 A or bop > 0.05):' % bt)
        print('   %-7s %8s %8s %8s %10s %10s %9s %9s' %
              ('pair', 'r', 'bop', 'bo0', 'Deltap_i', 'Deltap_j', 'Dbi', 'Dbj'))
        for i in range(len(f0['sym'])):
            for j in range(i + 1, len(f0['sym'])):
                if bond_type(f0['sym'][i], f0['sym'][j]) != bt:
                    continue
                if f0['r'][i, j] >= 3.0 and f0['bop'][i, j] <= 0.05:
                    continue
                dbi, dbj = selector_values(f0, i, j)
                print('   %-7s %8.4f %8.4f %8.4f %10.4f %10.4f %9.4f %9.4f' %
                      ('%d-%d' % (i, j), f0['r'][i, j], f0['bop'][i, j],
                       f0['bo0'][i, j], f0['Deltap'][i], f0['Deltap'][j], dbi, dbj))

    # ---- derive one bo_clip tuple per requested pair -------------------------
    entries = {}
    for i, j in pairs:
        si, sj = f0['sym'][i], f0['sym'][j]
        bt = bond_type(si, sj)

        r_cut = args.r if args.r is not None else infer_r_cut(
            frames, si, sj, args.real_bo, FALLBACK_RCUT.get((si, sj), 1.5))

        print('\n' + '-' * 78)
        print(' Pair %d(%s) - %d(%s)   bond type: %s   frames: %d' %
              (i, si, j, sj, bt, nframe))
        print('   %-7s %8s %8s %8s %10s %10s %9s %9s' %
              ('frame', 'r', 'bop', 'bo0', 'Deltap_i', 'Deltap_j', 'Dbi', 'Dbj'))
        dbi_vals, dbj_vals = [], []
        for k, f in enumerate(frames):
            dbi, dbj = selector_values(f, i, j)
            dbi_vals.append(dbi)
            dbj_vals.append(dbj)
            print('   %-7d %8.4f %8.4f %8.4f %10.4f %10.4f %9.4f %9.4f' %
                  (k, f['r'][i, j], f['bop'][i, j], f['bo0'][i, j],
                   f['Deltap'][i], f['Deltap'][j], dbi, dbj))

        dil = round(min(dbi_vals) - args.margin_low, 1)
        dju = round(max(dbj_vals) + args.margin_high, 1)
        djl = round(min(dbj_vals) - args.margin_low, 1)
        diu = round(max(dbi_vals) + args.margin_high, 1)
        tup = (r_cut, dil, diu, djl, dju, args.bo_l, args.bo_u)
        entries.setdefault(bt, []).append(tup)

        print('\n Computed selector values : Dbi in [%.4f, %.4f], Dbj in [%.4f, %.4f]'
              % (min(dbi_vals), max(dbi_vals), min(dbj_vals), max(dbj_vals)))
        print(' r_cut (inferred)          : %.4f A' % r_cut)
        print(' Suggested constraint     : bo <= %.4f for r >= %.2f A '
              '(bo >= %.1f for r <= %.2f A),'
              % (args.bo_u, r_cut, args.bo_l, r_cut))
        print('                            Dbi in [%.1f, %.1f], Dbj in [%.1f, %.1f]'
              % (dil, diu, djl, dju))

    print('\n' + '=' * 78)
    print(' bo_clip entry for train.py (paste into the bo_clip dict):')
    print('=' * 78)
    for bt, tups in entries.items():
        body = ', '.join(str(t) for t in tups)
        print("   '%s': [%s]," % (bt, body))
    print()


if __name__ == '__main__':
    main()
