# cython: language_level=3
"""Cython port of IRFF._energy (line-by-line from irff/irff.py).

AD ops are cimported from _ad_core and called as C-level cpdef functions.
"""
import numpy as np
cimport numpy as cnp
from ._ad_core cimport (Var, Tape, add, sub, mul, div, power, exp, log, sqrt,
                        abs_, square, sin, cos, tanh, acos, ceil, sigmoid,
                        relu, clip, where, sum_, prod, expand, squeeze, inv,
                        transpose, matmul, stack, scatter, pgather)


cdef object _taper(object r, double rmin, double rmax):
    cdef object r3 = where(r.value > rmax, 1.0, 0.0)
    cdef object ok = np.logical_and(r.value <= rmax, r.value > rmin)
    cdef object r2 = where(ok, r, 0.0)
    cdef object r20 = where(ok, 1.0, 0.0)
    cdef double rterm = 1.0 / ((rmin - rmax) ** 3 + 1.0e-7)
    rm = rmin * r20
    rd = rm - r2
    trm1 = rm + 2.0 * r2 - 3.0 * rmax * r20
    return rterm * rd * rd * trm1 + r3


cdef object _rtaper(object r, double rmin, double rmax):
    cdef object r3 = where(r.value < rmin, 1.0, 0.0)
    cdef object ok = np.logical_and(r.value <= rmax, r.value > rmin)
    cdef object r2 = where(ok, r, 0.0)
    cdef object r20 = where(ok, 1.0, 0.0)
    cdef double rterm = 1.0 / (rmax - rmin) ** 3
    rm = rmax * r20
    rd = rm - r2
    trm1 = rm + 2.0 * r2 - 3.0 * rmin * r20
    return rterm * rd * rd * trm1 + r3


cdef object _pair_geom(object pv, object cv, object rcv,
                       object ii, object jj, double safety):
    cdef object dv = pv[jj] - pv[ii]
    cdef object vf = matmul(dv, rcv)
    vf = where(vf.value - 0.5 > 0, vf - 1.0, vf)
    vf = where(vf.value + 0.5 < 0, vf + 1.0, vf)
    cdef object vrp = matmul(vf, cv)
    return sqrt(sum_(vrp * vrp, axis=1) + safety), vrp


def energy(ctx, pos_var, prep, bint return_components=False, cell_var=None):
    """Line-by-line port of IRFF._energy.  ctx = IRFF calculator instance."""
    # ---- all local declarations (Cython requires them before statements) ----
    cdef dict P = prep['P']
    cdef object engine = ctx._engine
    cdef dict pair_tab = ctx._pair_tab
    cdef object spec_idx = ctx._spec_idx
    cdef double safety = ctx.safety, vdwcut = ctx.vdwcut
    cdef double hbshort = ctx.hbshort, hblong = ctx.hblong
    cdef double botol = engine.botol, atol = engine.atol, hbtol = engine.hbtol
    cdef bint is_nn = ctx.nn
    cdef object zpe = getattr(engine, 'zpe', 0.0)
    cdef object cell, rcell
    cdef int n = len(pos_var)
    cdef object bi, bj, rev, pidx, rcbo, rcbo_p
    cdef object bgv, pgv
    cdef object rp, vrp, frc, bodiv, bopow, eterm1, eterm2, eterm3
    cdef object bop_si, bop_pi, bop_pp, bop, Deltap
    cdef object Dv0, dexpf2, dexpf3, f2_p, f3_p, val_i, val_j, f_1
    cdef object D_boc, boc4_p, df4, df5, f_4, f_5
    cdef object ovcorr_p, corr13_p, f11, f12, F11, F45_, F45, F, bo0, bo
    cdef object bosi, bopi, bopp, Delta, esi, Ebond, powb, nn_esi
    cdef int ef
    cdef object fbo, fhb, NLPOPT, Delta_e, DE, nlp, Delta_lp, Dlp, Dpil
    cdef object Elone, so, lpcorr, Delta_lpcorr, otrm1, otrm2, Eover
    cdef object expeu1, eu1, expeu3, eu2, Eunder
    cdef object angs, ai, aj, ak, Rij, Rjk, Rik, cos_theta, theta
    cdef object Dang, boaij, boajk, fijk, dang, PBO, sbo, pbo, rnlp, SBO
    cdef object ok1, S1, SBO01, ok2, F2, S2, SBO12, SBO2, SBO3
    cdef object thet0, thet, expang, f7, exp6, exp7, f8, Eang
    cdef object Dvang, exp3, exp4, f9, Epen, Dcoa, Di, Dk, texp0
    cdef object texp1, texp2, texp3, texp4, Etcon
    cdef object tors, Etor, Efcon, start, stop, tchunk, e1, e2, td
    cdef object qij, pi, pj, pimg, imgs, m, chunk, ii, jj, coeff
    cdef object vdw1, gammaw, alfa, rvdw, Devdw, gm3, qq
    cdef object sub, pv, cv, rcv, dv, vrf, vrp2, vr_, rr_, fv
    cdef object rr, f_13, tpc, expvdw1, expvdw2, evdw, ecoul, rth
    cdef object Evdw, Ecoul, hbs, hi, hj, hk, BOhb, fhb_hb, rij, vrij
    cdef object vrjk_, shift, vrjk, rjk2, rjk, vrik, rik, cos_th
    cdef object frhb, hbsum, exphb1, exphb2, Ehb, Eself
    cdef dict dbg = {}
    cdef int ii_, jj_

    if cell_var is None:
        cell = prep['cell']
        rcell = prep['rcell']
    else:
        cell = cell_var
        rcell = inv(cell_var)
    bi, bj, rev, pidx = prep['bo_pairs']
    rcbo = np.asarray(engine.rcbo, dtype=np.float64)
    rcbo_p = rcbo[bi, bj]

    def bg(key):
        tab = pair_tab.get(key)
        if tab is None:
            return P[key]
        return tab[spec_idx[bi], spec_idx[bj]]

    def pg(x, ii, jj):
        return pgather(x, pidx[ii, jj])

    def geom(ii, jj):
        return _pair_geom(pos_var, cell, rcell, ii, jj, safety)

    # ---- bond orders ----
    rp, vrp = geom(bi, bj)
    frc = where(np.logical_or(rp.value > rcbo_p, rp.value <= 0.0001), 0.0, 1.0)
    bodiv = rp / bg('rosi')
    bopow = power(bodiv, bg('bo2'))
    eterm1 = (1.0 + botol) * exp(bg('bo1') * bopow) * frc
    bodiv = rp / bg('ropi')
    bopow = power(bodiv, bg('bo4'))
    eterm2 = exp(bg('bo3') * bopow) * frc
    bodiv = rp / bg('ropp')
    bopow = power(bodiv, bg('bo6'))
    eterm3 = exp(bg('bo5') * bopow) * frc
    bop_si = _taper(eterm1, botol, 2.0 * botol) * (eterm1 - botol)
    bop_pi = _taper(eterm2, botol, 2.0 * botol) * eterm2
    bop_pp = _taper(eterm3, botol, 2.0 * botol) * eterm3
    bop = bop_si + bop_pi + bop_pp
    Deltap = scatter(bop, bi, n)

    Dv0 = Deltap - P['val']
    dexpf2 = exp(-P['boc1'] * Dv0)
    dexpf3 = exp(-P['boc2'] * Dv0)
    f2_p = dexpf2[bj] + dexpf2[bi]
    f3_p = (-1.0 / P['boc2']) * log(0.5 * (dexpf3[bj] + dexpf3[bi]))
    val_i = P['val'][bi]
    val_j = P['val'][bj]
    f_1 = 0.5 * ((val_i + f2_p) / (val_i + f2_p + f3_p) +
                 (val_j + f2_p) / (val_j + f2_p + f3_p))
    D_boc = Deltap - P['valboc']
    boc4_p = bg('boc4')
    df4 = boc4_p * bop * bop - D_boc[bi]
    df5 = boc4_p * bop * bop - D_boc[bj]
    f_4 = 1.0 / (1.0 + exp(-bg('boc3') * df4 + bg('boc5')))
    f_5 = 1.0 / (1.0 + exp(-bg('boc3') * df5 + bg('boc5')))
    ovcorr_p = bg('ovcorr') >= 0.0001
    corr13_p = bg('corr13') >= 0.0001
    cond13 = np.logical_and(ovcorr_p, corr13_p)
    f11 = where(ovcorr_p, f_1, 1.0)
    f12 = where(cond13, f_1, 1.0)
    F11 = f11 * f12
    F45_ = f_4 * f_5
    F45 = where(corr13_p, F45_, 1.0)
    F = F11 * F45
    bo0 = bop * f11 * F45
    bo = relu(bo0 - atol)

    if is_nn:
        bosi, bopi, bopp, bo0 = ctx._message_passing_sparse(
            bop, bop_si, bop_pi, bop_pp, Deltap, bi, bj, rev, n)
        bo = relu(bo0 - atol)
        Delta = scatter(bo0, bi, n)
        Dv0 = Delta - P['val']
        ef = engine.EnergyFunction
        if ef == 1:
            nn_esi = ctx._f_nn('fe', [bosi, bopi, bopp],
                               engine.be_layer[1], edge=(bi, bj))
            esi = bg('Desi') * nn_esi * where(bo0.value < 1.0e-7, 0.0, 1.0)
        elif ef == 0:
            powb = power(bosi + safety, bg('be2'))
            esi = (bg('Desi') * bosi * exp(bg('be1') * (1.0 - powb)) +
                   bg('Depi') * bopi + bg('Depp') * bopp)
        else:
            raise NotImplementedError('EnergyFunction %d' % ef)
        Ebond = 0.5 * sum_(-esi)
    else:
        bopi = bop_pi * F
        bopp = bop_pp * F
        bosi = relu(bo0 - bopi - bopp)
        Delta = scatter(bo0, bi, n)
        powb = power(bosi + safety, bg('be2'))
        esi = (bg('Desi') * bosi * exp(bg('be1') * (1.0 - powb)) +
               bg('Depi') * bopi + bg('Depp') * bopp)
        Ebond = 0.5 * sum_(-esi)

    fbo = _taper(bo0, atol, 2.0 * atol)
    fhb = _taper(bo0, hbtol, 2.0 * hbtol)

    # ---- lone pair / over / under ----
    NLPOPT = 0.5 * (P['vale'] - P['val'])
    Delta_e = 0.5 * (Delta - P['vale'])
    DE = relu(-ceil(Delta_e))
    nlp = DE + exp(-P['lp1'] * 4.0 * square(1.0 + Delta_e + DE))
    Delta_lp = NLPOPT - nlp
    Dlp = Delta - P['val'] - Delta_lp
    Dpil = scatter((bopi + bopp) * Dlp[bj], bi, n)
    explp = 1.0 + exp(-75.0 * Delta_lp)
    Elone = sum_(P['lp2'] * Delta_lp / explp)
    so = scatter(bg('ovun1') * bg('Desi') * bo0, bi, n)
    lpcorr = Delta_lp / (1.0 + P['ovun3'] * exp(P['ovun4'] * Dpil))
    Delta_lpcorr = Dv0 - lpcorr
    otrm1 = 1.0 / (Delta_lpcorr + P['val'])
    otrm2 = 1.0 / (1.0 + exp(P['ovun2'] * Delta_lpcorr))
    Eover = sum_(so * otrm1 * Delta_lpcorr * otrm2)
    expeu1 = exp(P['ovun6'] * Delta_lpcorr)
    eu1 = sigmoid(P['ovun2'] * Delta_lpcorr)
    expeu3 = exp(P['ovun8'] * Dpil)
    eu2 = 1.0 / (1.0 + P['ovun7'] * expeu3)
    Eunder = sum_(-P['ovun5'] * (1.0 - expeu1) * eu1 * eu2)

    # ---- angle terms ----
    angs = prep['angs']
    Eang = Epen = Etcon = 0.0
    if len(angs):
        ai, aj, ak = angs[:, 0], angs[:, 1], angs[:, 2]
        Rij = geom(ai, aj)[0]
        Rjk = geom(aj, ak)[0]
        Rik = geom(ai, ak)[0]
        cos_theta = (Rij * Rij + Rjk * Rjk - Rik * Rik) / (2.0 * Rij * Rjk)
        cos_theta = where(cos_theta.value < -0.9999999999, -0.9999999999, cos_theta)
        cos_theta = where(cos_theta.value > 0.9999999999, 0.9999999999, cos_theta)
        theta = acos(cos_theta)
        Dang = Delta - P['valang']
        boaij = pg(bo, ai, aj)
        boajk = pg(bo, aj, ak)
        fijk = pg(fbo, ai, aj) * pg(fbo, aj, ak)
        dang = Dang[aj]
        PBO = exp(scatter(-power(bo + safety, 8), bi, n))
        sbo = scatter(bopi + bopp, bi, n)[aj]
        pbo = PBO[aj]
        rnlp = nlp[aj]
        SBO = sbo - (1.0 - pbo) * (dang + P['val8'] * rnlp)
        ok1 = np.logical_and(SBO.value <= 1.0, SBO.value > 0.0)
        S1 = where(ok1, SBO, 0.0)
        SBO01 = where(ok1, power(S1, P['val9']), 0.0)
        ok2 = np.logical_and(SBO.value < 2.0, SBO.value > 1.0)
        F2 = where(ok2, 1.0, 0.0)
        S2 = 2.0 * F2 - where(ok2, SBO, 0.0)
        SBO12 = where(ok2, 2.0 - power(S2, P['val9']), 0.0)
        SBO2 = where(SBO.value > 2.0, 1.0, 0.0)
        SBO3 = SBO01 + SBO12 + 2.0 * SBO2
        thet0 = (180.0 - P['theta0'] * (1.0 - exp(-P['val10'] * (2.0 - SBO3)))) / 57.29577951
        thet = thet0 - theta
        expang = exp(-P['val2'] * thet * thet)
        f7 = ((1.0 - exp(-P['val3'] * power(boaij + safety, P['val4']))) *
              (1.0 - exp(-P['val3'] * power(boajk + safety, P['val4']))))
        exp6 = exp(P['val6'] * dang)
        exp7 = exp(-P['val7'] * dang)
        f8 = P['val5'] - (P['val5'] - 1.0) * (2.0 + exp6) / (1.0 + exp6 + exp7)
        Eang = sum_(fijk * f7 * f8 * (P['val1'] - P['val1'] * expang))
        if return_components:
            dbg.update(theta=theta, SBO3=SBO3, thet0=thet0, f7=f7,
                       f8=f8, fijk=fijk, sbo=sbo)
        Dvang = Dv0[aj]
        exp3 = exp(-P['pen3'] * Dvang)
        exp4 = exp(P['pen4'] * Dvang)
        f9 = (2.0 + exp3) / (1.0 + exp3 + exp4)
        Epen = sum_(P['pen1'] * f9 * exp(-P['pen2'] * (boaij - 2.0) ** 2) *
                    exp(-P['pen2'] * (boajk - 2.0) ** 2) * fijk)
        Dcoa = (Delta - P['valboc'])[aj]
        Di = Delta[ai]
        Dk = Delta[ak]
        texp0 = P['coa1'] / (1.0 + exp(P['coa2'] * Dcoa))
        texp1 = exp(-P['coa3'] * (Di - boaij) ** 2)
        texp2 = exp(-P['coa3'] * (Dk - boajk) ** 2)
        texp3 = exp(-P['coa4'] * (boaij - 1.5) ** 2)
        texp4 = exp(-P['coa4'] * (boajk - 1.5) ** 2)
        Etcon = sum_(texp0 * texp1 * texp2 * texp3 * texp4 * fijk)

    # ---- torsion (delegated to ctx) ----
    tors = prep['tors']
    Etor = Efcon = 0.0
    if len(tors):
        tchunk = 200000
        for start in range(0, len(tors), tchunk):
            stop = min(start + tchunk, len(tors))
            e1, e2, td = ctx._torsion_chunk(
                tors, start, stop, prep, P, pos_var, cell_var,
                bo, fbo, bopi, Dang, pidx, atol,
                return_components=return_components)
            Etor += e1
            Efcon += e2
            if return_components and td:
                dbg.update(td)

    # ---- vdW / Coulomb ----
    qij = prep['qij']
    pi, pj, pimg = prep['pairs']
    imgs = prep['imgs']
    m = len(pi)
    chunk = 400000
    Evdw = Ecoul = 0.0
    for start in range(0, m, chunk):
        stop = min(start + chunk, m)
        ii = pi[start:stop]
        jj = pj[start:stop]
        coeff = imgs[pimg[start:stop]]
        def gather2(key):
            tab = pair_tab.get(key)
            if tab is None:
                return P[key]
            return tab[spec_idx[ii], spec_idx[jj]]
        vdw1 = gather2('vdw1')
        gammaw = gather2('gammaw')
        alfa = gather2('alfa')
        rvdw = gather2('rvdw')
        Devdw = gather2('Devdw')
        gm3 = (1.0 / gather2('gamma')) ** 3
        qq = qij[ii, jj]
        sub = Tape()
        pv = sub.variable(np.asarray(pos_var.value))
        if cell_var is None:
            cv = np.asarray(prep['cell'])
            rcv = prep['rcell']
        else:
            cv = sub.variable(np.asarray(cell_var.value))
            rcv = inv(cv)
        dv = pv[jj] - pv[ii]
        vrf = matmul(dv, rcv)
        vrf = where(vrf.value - 0.5 > 0, vrf - 1.0, vrf)
        vrf = where(vrf.value + 0.5 < 0, vrf + 1.0, vrf)
        vrp2 = matmul(vrf, cv)
        vr_ = vrp2 + matmul(coeff, cv)
        rr_ = sqrt(sum_(vr_ * vr_, axis=1) + safety)
        fv = where(np.logical_and(rr_.value > 1.0e-7, rr_.value <= vdwcut), 1.0, 0.0)
        rr = power(rr_, vdw1) + power(1.0 / gammaw, vdw1)
        f_13 = power(rr, 1.0 / vdw1)
        tpc = (1.0 - 35.0 / vdwcut ** 4 * rr_ ** 4 + 84.0 / vdwcut ** 5 * rr_ ** 5 -
               70.0 / vdwcut ** 6 * rr_ ** 6 + 20.0 / vdwcut ** 7 * rr_ ** 7)
        if getattr(engine, 'vdwnn', False) and engine.VdwFunction == 1:
            tpv = ctx._f_nn('fv', [rr_], engine.vdw_layer[1], edge=(ii, jj))
        else:
            tpv = tpc
        expvdw1 = exp(0.5 * alfa * (1.0 - f_13 / (2.0 * rvdw)))
        expvdw2 = expvdw1 * expvdw1
        evdw = sum_(fv * tpv * Devdw * (expvdw2 - 2.0 * expvdw1))
        rth = power(rr_ ** 3 + gm3, 1.0 / 3.0)
        ecoul = sum_(fv * tpc * qq / rth)
        (evdw + ecoul).backward()
        np.add(pos_var.grad, pv.grad, out=pos_var.grad)
        if cell_var is not None:
            np.add(cell_var.grad, cv.grad, out=cell_var.grad)
        Evdw += float(evdw.value)
        Ecoul += float(ecoul.value)
        sub.pool.clear()
        sub.ops.clear()
        del sub, pv, cv

    # ---- hydrogen bond ----
    hbs = prep['hbs']
    Ehb = 0.0
    if len(hbs):
        hi, hj, hk = hbs[:, 0], hbs[:, 1], hbs[:, 2]
        BOhb = pg(bo0, hi, hj)
        fhb_hb = pg(fhb, hi, hj)
        rij, vrij = geom(hi, hj)
        _, vrjk_ = geom(hj, hk)
        exphb1 = 1.0 - exp(-P['hb1'] * BOhb)
        for i in range(-1, 2):
            for j in range(-1, 2):
                for k in range(-1, 2):
                    shift = cell[0] * i + cell[1] * j + cell[2] * k
                    vrjk = vrjk_ + shift
                    rjk2 = sum_(vrjk * vrjk, axis=1)
                    rjk = sqrt(rjk2)
                    vrik = vrij + vrjk
                    rik = sqrt(sum_(vrik * vrik, axis=1))
                    cos_th = (rij * rij + rjk2 - rik * rik) / (2.0 * rij * rjk)
                    hbthe = 0.5 - 0.5 * cos_th
                    frhb = _rtaper(rik, hbshort, hblong)
                    hbsum = P['rohb'] / rjk + rjk / P['rohb'] - 2.0
                    exphb2 = exp(-P['hb2'] * hbsum)
                    Ehb = Ehb + sum_(fhb_hb * frhb * P['Dehb'] * exphb1 *
                                     exphb2 * hbthe * hbthe)

    Eself = sum_(prep['q'] * (P['chi'] + prep['q'] * P['mu']))
    if return_components:
        dbg.update(ebond=Ebond, elone=Elone, eover=Eover, eunder=Eunder,
                   eang=Eang, epen=Epen, etcon=Etcon, etor=Etor,
                   efcon=Efcon, evdw=Evdw, ecoul=Ecoul, ehb=Ehb,
                   eself=Eself, bo0=bo0, bop=bop, Delta=Delta, r=rp)
        return dbg
    return (Ebond + Elone + Eover + Eunder + Eang + Epen + Etcon +
            Etor + Efcon + Evdw + Ecoul + Ehb + Eself) + zpe
