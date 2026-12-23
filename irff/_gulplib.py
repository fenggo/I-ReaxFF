"""Reader for GULP ``reaxff_nn.lib`` force-field files.

Converts a GULP ReaxFF library into the flat parameter dictionary used by
:mod:`irff.irff_np` / :mod:`irff.irff`, applying the ``kcal`` -> eV conversion
that GULP applies internally.  This lets the ASE calculator use exactly the
same parameters as a GULP run, so energies can be compared term by term.
"""

import json as js

KCAL = 4.3364432032e-2  # eV per kcal/mol (same as irff_np.unit)


def _sections(lines):
    """Split a lib file into sections: {keyword: (unit_kcal, [data lines])}."""
    sections = {}
    current = None
    kcal = False
    for raw in lines:
        line = raw.strip()
        if not line or line.startswith('#'):
            continue
        parts = line.split()
        key = parts[0]
        if (key.startswith('reax') or key in ('mflayer', 'belayer', 'vdwlayer')):
            current = key
            rest = parts[1:]
            nn_comp = None
            if (key in ('reaxff1_fnn', 'reaxff2_enn') and rest and
                    rest[0].lower() in ('wi', 'bi', 'wo', 'bo', 'wh', 'bh')):
                nn_comp = rest[0].lower()
                current = key + ' ' + nn_comp
                rest = rest[1:]
            kcal = 'kcal' in [q.lower() for q in rest]
            sections.setdefault(current, (kcal, []))
            # values written on the header line (e.g. reaxff0_bond, reaxFFtol)
            vals = [q for q in rest if q.lower() not in
                    ('kcal', 'core', 'over', 'bo13')]
            if vals:
                sections[current][1].append(vals)
        elif current is not None:
            sections[current][1].append(
                [p for p in parts if p.lower() != 'core'])
    return sections


def _sym(spec):
    return spec.split()[0] if spec else ''


def _bond(parts):
    # "C core C core" with 'core' stripped -> ['C', 'C', ...]
    return '%s-%s' % (parts[0], parts[1])


def read_gulp_lib(libfile):
    """Return a dict in ``ffield.json`` format built from a GULP lib file."""
    sections = _sections(open(libfile).readlines())
    p = {}
    spec, bonds, offd, angs, tors, hbs = [], [], [], [], [], []
    m = {}
    mf_layer = be_layer = vdw_layer = None
    messages = 1
    EnergyFunction = MessageFunction = BOFunction = VdwFunction = 0

    def data(key):
        return sections.get(key, (False, []))[1]

    def kcal(key):
        return sections.get(key, (False, []))[0]

    # global scalars
    tol = data('reaxFFtol')[0]
    p['cutoff'] = float(tol[0]) * 100.0
    p['acut'] = float(tol[1]) if len(tol) > 1 else 1.0e-3
    p['hbtol'] = float(tol[2]) if len(tol) > 2 else 1.0e-2
    g0 = data('reaxff0_bond')[0]
    p['boc1'], p['boc2'] = float(g0[0]), float(g0[1])
    g0 = data('reaxff0_over')[0]
    for k, v in zip(['ovun3', 'ovun4', 'ovun6', 'ovun7', 'ovun8'], g0[:5]):
        p[k] = float(v)
    g0 = data('reaxff0_valence')[0]
    for k, v in zip(['val6', 'val8', 'val9', 'val10'], g0[:4]):
        p[k] = float(v)
    g0 = data('reaxff0_penalty')[0]
    for k, v in zip(['pen2', 'pen3', 'pen4'], g0[:3]):
        p[k] = float(v)
    g0 = data('reaxff0_torsion')[0]
    for k, v in zip(['tor2', 'tor3', 'tor4', 'cot2'], g0[:4]):
        p[k] = float(v)
    p['vdw1'] = float(data('reaxff0_vdw')[0][0])
    p['lp1'] = float(data('reaxff0_lonepair')[0][0])

    # species
    for line in data('reaxff1_radii'):
        sp = _sym(line[0])
        spec.append(sp)
        for i, nm in enumerate(['rosi', 'ropi', 'ropp']):
            if i + 1 < len(line):
                p[nm + '_' + sp] = float(line[i + 1])
    for key, names in [
        ('reaxff1_valence', ['val', 'valboc', 'vale', 'valang']),
        ('reaxff1_over', ['boc3', 'boc4', 'boc5', 'ovun2']),
        ('reaxff1_under', ['ovun5']),
        ('reaxff1_angle', ['val3', 'val5']),
        ('reaxff_chi', ['chi']), ('reaxff_mu', ['mu']), ('reaxff_gamma', ['gamma']),
    ]:
        unit = 1.0
        for line in data(key):
            sp = _sym(line[0])
            for i, nm in enumerate(names):
                if i + 1 < len(line):
                    p[nm + '_' + sp] = float(line[i + 1]) * unit
    # lone pair section: (vale-val)/2, lp2
    for line in data('reaxff1_lonepair'):
        sp = _sym(line[0])
        p['lp2_' + sp] = float(line[2])
    # morse (per species): alfa, Devdw, rvdw, gammaw
    for line in data('reaxff1_morse'):
        sp = _sym(line[0])
        unit = 1.0
        p['alfa_' + sp] = float(line[1])
        p['Devdw_' + sp] = float(line[2]) * unit
        p['rvdw_' + sp] = float(line[3])
        p['gammaw_' + sp] = float(line[4])

    # bonds from reaxff2_bo, off-diagonal from reaxff2_morse
    for line in data('reaxff2_bo'):
        bd = _bond(line)
        if '-' not in bd or len(line) < 8:
            continue
        if bd not in bonds:
            bonds.append(bd)
        for i, nm in enumerate(['bo1', 'bo2', 'bo3', 'bo4', 'bo5', 'bo6']):
            p[nm + '_' + bd] = float(line[2 + i])
    unit = 1.0
    for line in data('reaxff2_bond'):
        bd = _bond(line)
        if len(line) < 7:
            continue
        for i, nm in enumerate(['Desi', 'Depi', 'Depp']):
            p[nm + '_' + bd] = float(line[2 + i]) * unit
        p['be1_' + bd] = float(line[5])
        p['be2_' + bd] = float(line[6])
    for line in data('reaxff2_over'):
        bd = _bond(line)
        if len(line) > 2:
            p['ovun1_' + bd] = float(line[2])
    # GULP reads the option words on the "reaxff2_bo" header line:
    #   "over" -> overcoordination (f_1) correction, "bo13" -> 1-3 correction
    bo_opts = []
    for raw in open(libfile):
        w = raw.split()
        if w and w[0] == 'reaxff2_bo':
            bo_opts = [q.lower() for q in w[1:]]
            break
    corr13 = 'bo13' in bo_opts
    over = 'over' in bo_opts
    for bd in bonds:
        p['corr13_' + bd] = 1.0 if corr13 else 0.0
        p['ovcorr_' + bd] = 1.0 if over else 0.0
    for line in data('reaxff2_morse'):
        bd = _bond(line)
        if len(line) < 8:
            continue
        if bd not in offd:
            offd.append(bd)
        unit = 1.0
        for i, nm in enumerate(['Devdw', 'alfa', 'rvdw', 'rosi', 'ropi', 'ropp']):
            p[nm + '_' + bd] = float(line[2 + i]) * 1.0
    # GULP uses species radii when a bond has no explicit off-diagonal Morse
    for bd in bonds:
        a, b = bd.split('-')
        for nm in ['rosi', 'ropi', 'ropp', 'Devdw', 'alfa', 'rvdw']:
            key = nm + '_' + bd
            if key not in p and nm + '_' + a in p:
                p[key] = p[nm + '_' + a]

    # angles: theta0, val1, val2, val4, val7 (kcal)
    unit = 1.0
    for line in data('reaxff3_angle'):
        ag = '%s-%s-%s' % (line[0], line[1], line[2])
        angs.append(ag)
        for i, nm in enumerate(['theta0', 'val1', 'val2', 'val4', 'val7']):
            p[nm + '_' + ag] = float(line[3 + i]) * unit
    for line in data('reaxff3_penalty'):
        ag = '%s-%s-%s' % (line[0], line[1], line[2])
        if len(line) > 3:
            p['pen1_' + ag] = float(line[3]) * 1.0
    for line in data('reaxff3_conjugation'):
        ag = '%s-%s-%s' % (line[0], line[1], line[2])
        if len(line) > 3:
            p['coa1_' + ag] = float(line[3]) * 1.0
            if len(line) > 6:
                p['coa2'] = float(line[4])
                p['coa3'] = float(line[5])
                p['coa4'] = float(line[6])
    for line in data('reaxff3_hbond'):
        # GULP writes "H core i core k core" (see reaxfflib.py), while the
        # neighbour list / get_phb use the physical order (i, H, k).
        hb = '%s-%s-%s' % (line[1], line[0], line[2])
        hbs.append(hb)
        unit = 1.0
        for i, nm in enumerate(['rohb', 'Dehb', 'hb1', 'hb2']):
            p[nm + '_' + hb] = float(line[3 + i]) * 1.0
    unit = 1.0
    for line in data('reaxff4_torsion'):
        to = '%s-%s-%s-%s' % (line[0], line[1], line[2], line[3])
        tors.append(to)
        for i, nm in enumerate(['V1', 'V2', 'V3', 'tor1', 'cot1']):
            p[nm + '_' + to] = float(line[4 + i]) * 1.0

    # neural-network layers
    if 'mflayer' in sections:
        mf_layer = [int(x) for x in data('mflayer')[0]]
        MessageFunction = 3
    if 'belayer' in sections:
        be_layer = [int(x) for x in data('belayer')[0]]
        EnergyFunction = 1

    # NN weights: flatten all numeric tokens of a section in file order.
    # Data lines may start with 1 or 2 species labels; continuation lines have
    # none, so pick out float-parseable tokens instead of fixed offsets.
    def nn_stream(key):
        out = []
        for parts in data(key):
            for tok in parts:
                try:
                    out.append(float(tok))
                except ValueError:
                    pass
        return out

    def nn_matrix(key, nrow, ncol, nlabels=1):
        vals = nn_stream(key, nlabels)
        if len(vals) < nrow * ncol:
            return None
        return [vals[i * ncol:(i + 1) * ncol] for i in range(nrow)]

    if mf_layer:
        # Message-passing NN: reaxff1_fnn wi/bi/wo/bo/wh/bh, keyed by species.
        nin, nh, nl = 3, mf_layer[0], mf_layer[1]
        nout = 3  # fmwo has 3 output channels (sigma/pi/pi-pi)
        for sp in spec:
            w = nn_stream('reaxff1_fnn wi')
            b = nn_stream('reaxff1_fnn bi')
            wo = nn_stream('reaxff1_fnn wo')
            bo = nn_stream('reaxff1_fnn bo')
            wh = nn_stream('reaxff1_fnn wh')
            bh = nn_stream('reaxff1_fnn bh')
            if w and len(w) >= nin * nh:
                m['fmwi_' + sp] = [w[i * nh:(i + 1) * nh] for i in range(nin)]
                m['fmbi_' + sp] = b[:nh]
                m['fmwo_' + sp] = [wo[i * nout:(i + 1) * nout] for i in range(nh)]
                m['fmbo_' + sp] = bo[:nout]
                if nl > 0 and len(wh) >= nl * nh * nh:
                    m['fmw_' + sp] = [
                        [wh[(l * nh + i) * nh:(l * nh + i + 1) * nh]
                         for i in range(nh)] for l in range(nl)]
                    m['fmb_' + sp] = [bh[l * nh:(l + 1) * nh] for l in range(nl)]
    if be_layer:
        # Bond-energy NN: reaxff2_enn wi/bi/wo/bo/wh/bh, keyed by bond.
        nin, nh, nl = 3, be_layer[0], be_layer[1]
        nout = 1
        for bd in bonds:
            w = nn_stream('reaxff2_enn wi')
            b = nn_stream('reaxff2_enn bi')
            wo = nn_stream('reaxff2_enn wo')
            bo = nn_stream('reaxff2_enn bo')
            wh = nn_stream('reaxff2_enn wh')
            bh = nn_stream('reaxff2_enn bh')
            if w and len(w) >= nin * nh:
                m['fewi_' + bd] = [w[i * nh:(i + 1) * nh] for i in range(nin)]
                m['febi_' + bd] = b[:nh]
                m['fewo_' + bd] = [[wo[i]] for i in range(nh)]
                m['febo_' + bd] = bo[:nout]
                if nl > 0 and len(wh) >= nl * nh * nh:
                    m['few_' + bd] = [
                        [wh[(l * nh + i) * nh:(l * nh + i + 1) * nh]
                         for i in range(nh)] for l in range(nl)]
                    m['feb_' + bd] = [bh[l * nh:(l + 1) * nh] for l in range(nl)]

    # GULP lib files carry no atomic reference energies (zpe offset) or masses
    from ase.data import atomic_masses, atomic_numbers
    for sp in spec:
        p.setdefault('atomic_' + sp, 0.0)
        if sp in atomic_numbers:
            p.setdefault('mass_' + sp, atomic_masses[atomic_numbers[sp]])
    # per-angle / per-torsion / per-hbond defaults for empty lib sections
    for ag in angs:
        for key in ('theta0', 'val1', 'val2', 'val3', 'val4', 'val5', 'val7',
                    'pen1', 'coa1'):
            p.setdefault(key + '_' + ag, 0.0)
    for to in tors:
        for key in ('V1', 'V2', 'V3', 'tor1', 'cot1'):
            p.setdefault(key + '_' + to, 0.0)
    for hb in hbs:
        for key in ('rohb', 'Dehb', 'hb1', 'hb2'):
            p.setdefault(key + '_' + hb, 0.0)

    # defaults required by IRFF_NP when reading a JSON dict
    p.setdefault('lp3', 75.0)
    p.setdefault('gammaw', 1.0)
    p.setdefault('cutoff', 10.0)
    for key in ('coa2', 'coa3', 'coa4', 'ovun3', 'ovun4', 'ovun6', 'ovun7',
                'ovun8', 'val6', 'val8', 'val9', 'val10', 'pen2', 'pen3',
                'pen4', 'tor2', 'tor3', 'tor4', 'cot2', 'vdw1', 'lp1',
                'boc1', 'boc2'):
        p.setdefault(key, 0.0)
    return dict(p=p, m=m if m else None, spec=spec, bonds=bonds, offd=offd,
                angs=angs, tors=tors, hbs=hbs,
                messages=messages, EnergyFunction=EnergyFunction,
                MessageFunction=MessageFunction, BOFunction=BOFunction,
                VdwFunction=VdwFunction,
                bo_layer=None, mf_layer=mf_layer, be_layer=be_layer,
                vdw_layer=None, MolEnergy=0.0,
                # GULP derives the bond-order cutoff from reaxFFtol and the
                # bo parameters (reaxff_funcs.F90:2874).  set_p caps rcbo by
                # this rcut, so use a large cap to keep GULP's own value.
                rcut={'others': 1.0e6},
                rcutBond=None, rEquilibrium=None)


def gulp_lib_to_json(libfile, outfile):
    """Convert a GULP lib to a ffield.json-style file (for IRFF_NP)."""
    d = read_gulp_lib(libfile)
    with open(outfile, 'w') as f:
        js.dump({k: d[k] for k in ('p', 'm', 'messages', 'EnergyFunction',
                                   'MessageFunction', 'BOFunction',
                                   'VdwFunction', 'bo_layer', 'mf_layer',
                                   'be_layer', 'vdw_layer', 'MolEnergy',
                                   'rcut', 'rcutBond', 'rEquilibrium')}, f)
    return outfile
