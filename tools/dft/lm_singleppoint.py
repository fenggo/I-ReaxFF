#!/usr/bin/env python3
"""
lm_sp.py -- DFT single-point energies for samples.traj, without PyTorch.

Stand-alone replacement for the ``lm.py ... maxiter=0`` workflow:

  * read samples.traj
  * create the next aimd_bt22/bt22-N directory (or a given --index)
  * run SIESTA single-point calculations on the selected frames
  * write bt22.traj / SinglePointEnergies.log / siesta-<i>.out / in.fdf there

Only NumPy, ASE and the torch-free SIESTA helpers from irff are imported.
Run from /home/feng/btf (or point --root at it).
"""
import argparse
import glob
import os
import shutil
import subprocess
import sys
from os.path import abspath, basename, dirname, exists, isdir, isfile, join

ROOT = dirname(abspath(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)


def _bootstrap():
    """Re-exec with a conda python that has numpy when launched by a bare python."""
    try:
        import numpy  # noqa: F401
        return
    except ImportError:
        pass
    home = os.path.expanduser('~')
    for base in (join(home, '.local', 'anaconda', 'bin'), join(home, 'anaconda', 'bin')):
        cands = [join(base, 'python3'), join(base, 'python')]
        cands += [p for p in glob.glob(join(base, 'python3.*')) if 'config' not in p]
        for cand in cands:
            if os.access(cand, os.X_OK):
                os.execv(cand, [cand, abspath(__file__)] + sys.argv[1:])
    sys.exit('-  numpy not found in %s; run with a python that has numpy/ase.' % sys.executable)


_bootstrap()

# conda python's bin dir usually holds mpirun; siesta often lives in ~/.local/bin
os.environ['PATH'] = os.pathsep.join([
    dirname(sys.executable),
    join(os.path.expanduser('~'), '.local', 'bin'),
    join(os.path.expanduser('~'), 'bin'),
    os.environ.get('PATH', ''),
])

import numpy as np
from ase.io import read
from ase.io.trajectory import TrajectoryWriter
from ase.calculators.singlepoint import SinglePointCalculator
from irff.dft.siesta import write_siesta_in, get_siesta_info

VAL = {'C': 4.0, 'H': 1.0, 'O': 6.0, 'N': 5.0, 'F': 7.0, 'Al': 3.0}


def _cast(v):
    if v.lower() in ('true', 'false'):
        return v.lower() == 'true'
    if ',' in v:
        try:
            return [float(x) for x in v.split(',')]
        except ValueError:
            return v
    try:
        return int(v)
    except ValueError:
        pass
    try:
        return float(v)
    except ValueError:
        return v


def next_index(aidir, label):
    idx = []
    if exists(aidir):
        for d in os.listdir(aidir):
            if d.startswith(label + '-') and isdir(join(aidir, d)):
                try:
                    idx.append(int(d[len(label) + 1:]))
                except ValueError:
                    pass
    return max(idx) + 1 if idx else 0


def single_point(atoms, index, ncpu, xcf, xca, basistype, fdf_args):
    for f in glob.glob('siesta.*') + ['0_NORMAL_EXIT']:
        if isfile(f):
            os.remove(f)
    write_siesta_in(atoms, coord='cart', md=True, opt='SinglePoint',
                    xcf=xcf, xca=xca, basistype=basistype, us=False, **fdf_args)
    for b in ('mpirun', 'siesta'):
        if shutil.which(b) is None:
            raise SystemExit('-  %s not found on PATH' % b)
    cmd = 'mpirun -n %d siesta < in.fdf > siesta.out' % ncpu
    print('  $ ' + cmd, flush=True)
    ret = subprocess.call(cmd, shell=True)
    if not isfile('0_NORMAL_EXIT'):        # lm.py ignores mpirun's code; use SIESTA's own marker
        raise RuntimeError('-  SIESTA failed on frame %d (mpirun=%d, see siesta.out)' % (index, ret))
    natm = len(atoms)
    symbols = atoms.get_chemical_symbols()
    spec = list(dict.fromkeys(symbols))
    e, forces, stress, _ = get_siesta_info(natm, spec, symbols, val=VAL, label='siesta')
    shutil.copyfile('siesta.out', 'siesta-%d.out' % index)
    for f in glob.glob('siesta.*'):
        os.remove(f)                       # keep only siesta-<i>.out, like lm.py
    f = forces[-1] if len(forces) else np.zeros((natm, 3))
    p = stress[-1] if len(stress) else np.zeros((3, 3))
    atoms.calc = SinglePointCalculator(atoms, energy=e, forces=f, stress=p)
    return atoms


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('traj', nargs='?', default='samples.traj',
                    help='input trajectory (default ./samples.traj)')
    ap.add_argument('-o', '--index', type=int,
                    help='bt22 index to write (default: next free)')
    ap.add_argument('--root', default='.',
                    help='project root holding aimd_bt22/, pseudo/ and ffield.json')
    ap.add_argument('--label', default='bt22', help='system label (default bt22)')
    ap.add_argument('--ncpu', type=int, default=16, help='MPI ranks (default 16, same as lm.py)')
    ap.add_argument('--frame', type=int, default=10, help='max frames to select (default 10)')
    ap.add_argument('--colmin', type=int, default=1, help='frame stride when traj <= --frame')
    ap.add_argument('--xcf', default='GGA')
    ap.add_argument('--xca', default='PBE')
    ap.add_argument('--basistype', default='split')
    ap.add_argument('--engtole', type=float, default=0.01,
                    help='energy diff above which a frame is kept in bt22.traj')
    ap.add_argument('--force', action='store_true',
                    help='delete and recompute an existing bt22-N directory')
    ap.add_argument('--fdf', nargs='*', default=[], metavar='KEY=VALUE',
                    help='extra SIESTA fdf parameters, e.g. MeshCutoff=300 MonkhorstPack=2,2,2,0')
    args = ap.parse_args()

    root = abspath(args.root)
    label = args.label
    aidir = join(root, 'aimd_' + label)
    src = abspath(args.traj)
    if not isfile(src) and args.traj == 'samples.traj':
        src = join(root, 'samples.traj')
    if not isfile(src):
        raise SystemExit('-  input trajectory not found: %s' % src)

    index = args.index if args.index is not None else next_index(aidir, label)
    rundir = join(aidir, '%s-%d' % (label, index))
    if exists(rundir) and not args.force:
        raise SystemExit('-  %s already exists; use --force to reuse it' % rundir)
    if exists(rundir):
        shutil.rmtree(rundir)
    os.makedirs(rundir)

    for psf in glob.glob(join(root, 'pseudo', '*.psf')):
        shutil.copyfile(psf, join(rundir, basename(psf)))
    ff = join(root, 'ffield.json')
    if isfile(ff):
        shutil.copyfile(ff, join(rundir, 'ffield.json'))
    shutil.copyfile(src, join(rundir, 'samples.traj'))

    fdf_args = {}
    for item in args.fdf:
        if '=' not in item:
            raise SystemExit('-  bad --fdf item: %s' % item)
        k, v = item.split('=', 1)
        fdf_args[k] = _cast(v)

    cwd = os.getcwd()
    os.chdir(rundir)
    try:
        images = read('samples.traj', index=':')
        tframe = len(images)
        if not tframe:
            raise SystemExit('-  samples.traj is empty')
        ml_e = []
        for a in images:
            try:
                ml_e.append(a.get_potential_energy())
            except Exception:
                ml_e.append(0.0)          # no ML energy -> keep every frame
        dE = [0.0] * tframe
        d2E = [0.0] * tframe
        for i in range(1, tframe):
            dl = ml_e[i] - ml_e[i - 1]
            dE[i] = abs(dl)
            if i < tframe - 1:
                d2E[i] = abs((ml_e[i + 1] - ml_e[i]) - dl)
            else:
                d2E[i] = d2E[i - 1]       # lm.py keeps the previous d2E on the last frame

        if tframe > args.frame:
            ind_ = (np.linspace(0, tframe - 1, num=args.frame, dtype=np.int32).tolist()
                    if args.frame > 1 else [tframe - 1])
        else:
            ind_ = list(range(0, tframe, args.colmin))
        for j in (int(np.argmax(dE)), int(np.argmax(d2E))):
            if j not in ind_ and j - 1 not in ind_ and j + 1 not in ind_:
                ind_.append(j)
        ind_ = sorted(set(ind_))

        print('- %d frames in traj, SIESTA single points for frames %s' % (tframe, ind_),
              flush=True)
        his = TrajectoryWriter(label + '.traj', mode='w')
        with open('SinglePointEnergies.log', 'w') as log:
            for i in ind_:
                print('-  frame %d ...' % i, flush=True)
                atoms_ = single_point(images[i], i, args.ncpu, args.xcf, args.xca,
                                      args.basistype, fdf_args)
                e = atoms_.get_potential_energy()
                diff = abs(e - ml_e[i])
                line = '%d MLP: %9.5f DFT: %9.5f Diff: %6.6f dE: %5.4f d2E: %5.4f\n' % (
                    i, ml_e[i], e, diff, dE[i], d2E[i])
                print('   ' + line.strip(), flush=True)
                log.write(line)
                log.flush()
                if diff > args.engtole:
                    his.write(atoms_)
        his.close()
    finally:
        os.chdir(cwd)

    print('-  done: %s' % rundir)


if __name__ == '__main__':
    main()
