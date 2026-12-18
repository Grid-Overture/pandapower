# -*- coding: utf-8 -*-

# Copyright (c) 2016-2026 by University of Kassel and Fraunhofer Institute for Energy Economics
# and Energy System Technology (IEE), Kassel. All rights reserved.


import copy
import networkx as nx
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import factorized

from pandapower.pypower.idx_brch import F_BUS, T_BUS, BR_R, BR_X, BR_G, BR_B, BR_G_ASYM, BR_B_ASYM, BR_STATUS, TAP
from pandapower.pypower.idx_brch_sc import SERIES_CAPACITOR
from pandapower.pypower.idx_bus import BUS_I, GS, BS, BASE_KV

from pandapower.pypower.idx_bus_sc import KAPPA, KAPPA_NOTE, R_EQUIV, X_EQUIV, GS_P, BS_P, GS_C, BS_C
from pandapower.build_bus import _admittance_at_fc, _is_low_voltage
from pandapower.shortcircuit.impedance import _calc_ybus, _calc_zbus, _calc_rx

# KAPPA_NOTE: why kappa is not computed at a faulted bus, or how series capacitors are in it (results.KAPPA_NOTES)
BYPASSED_AT_FC = 1  # method C: the series capacitors bypassed in the network at fc
KEPT_IN_RX = 2  # method B, or topology "radial": the series capacitors in Rk / Xk
RESONANT = 3  # a series capacitor at or above the reactance it sees from its terminals: not computed
NEGATIVE_RX = 4  # the equivalent impedance for kappa has R < 0 or X <= 0: not computed
NOT_FINITE = 5  # the series capacitors' check is not finite: not computed

# a direction of the series capacitors' voltages where W is at most this share of their admittance is an open port:
# it leads to a part without a source or the fault, and no capacitor in it is in the fault's network
OPEN_PORT = 1e-8
# R / X between -RX_ROUNDING and 0 is the rounding of a network without resistance
RX_ROUNDING = 1e-12
# the faults whose series capacitors are checked at once hold at most this many entries of their matrices
CHECK_ENTRIES = 1e6


def _add_kappa_to_ppc(net, ppc, bus_idx):
    """
    kappa (IEC 60909-0:2016, 8.1) of the faults at bus_idx, and KAPPA_NOTE: not computed (NaN) where the equivalent
    impedance for kappa has R < 0 or X <= 0, nor where an included series capacitor is at or above the reactance it
    sees from its terminals (_series_capacitor_cases), for which the standard gives no rule; where one is below it,
    method C bypasses the series capacitors in its network at fc, and method B and topology "radial" keep them in
    Rk / Xk as method b) reads it ("the short-circuit impedance Zk ... of the initial short-circuit calculation").
    A kappa given before (an sgen's, ppc_conversion) is kept.
    """
    if not net._options["kappa"]:
        return
    topology = net._options["topology"]
    kappa_method = net._options["kappa_method"]
    bus_idx = np.asarray(bus_idx, dtype=np.int64)
    r, x = ppc["bus"][bus_idx, R_EQUIV], ppc["bus"][bus_idx, X_EQUIV]
    if topology == "radial":
        kappa, negative, in_play_note = _kappa(_rx(r, x)), _negative(r, x), KEPT_IN_RX
    elif kappa_method in ["C", "c"]:
        (kappa, negative), in_play_note = _kappa_method_c(net, ppc, bus_idx), BYPASSED_AT_FC
    elif kappa_method in ["B", "b"]:
        kappa, negative, in_play_note = _kappa_method_b(net, ppc, bus_idx), _negative(r, x), KEPT_IN_RX
    else:
        raise ValueError("Unknown kappa method %s - specify B or C"%kappa_method)
    in_play, resonant, not_finite = _series_capacitor_cases(net, ppc, bus_idx)
    note = np.where(in_play, in_play_note, np.nan)
    for not_computed, code in ((negative, NEGATIVE_RX), (not_finite, NOT_FINITE), (resonant, RESONANT)):
        kappa[not_computed] = np.nan
        note[not_computed] = code
    # where Ik'' is not computed, kappa is not either: no note
    note[~np.isfinite(r + 1j * x)] = np.nan
    given = ~np.isnan(ppc["bus"][bus_idx, KAPPA])
    ppc["bus"][bus_idx[~given], KAPPA] = kappa[~given]
    ppc["bus"][bus_idx[~given], KAPPA_NOTE] = note[~given]


def _kappa(rx):
    return 1.02 + .98 * np.exp(-3 * rx)


def _rx(r, x):
    with np.errstate(divide="ignore", invalid="ignore"):
        return r / x


def _negative(r, x):
    """Whether R + jX has R < 0 or X <= 0, for which kappa is not computed; R / X down to -RX_ROUNDING is 0."""
    with np.errstate(invalid="ignore"):
        return (x <= 0) | (r < -RX_ROUNDING * x)


def _kappa_method_c(net, ppc, bus_idx):
    """
    kappa of method C (8.1.2 c) at bus_idx, and whether Rc + jXc there has Rc < 0 or Xc <= 0: Zc of the network at
    fc, every reactance taken to fc and the generators' with R_Gf, the series capacitors bypassed (_bypass).
    """
    if net.f_hz == 50:
        fc = 20
    elif net.f_hz == 60:
        fc = 24
    else:
        raise ValueError("Frequency has to be 50 Hz or 60 Hz according to the standard")

    ppc_c = copy.deepcopy(ppc)
    ppc_c["branch"][:, BR_X] *= fc / net.f_hz

    # every element of a bus is in Z_c, only the generators' own part with the fictitious resistance R_Gf
    y_gen = np.nan_to_num(ppc["bus"][:, GS_P]) + 1j * np.nan_to_num(ppc["bus"][:, BS_P])
    y_shunt = ppc["bus"][:, GS_C] + 1j * ppc["bus"][:, BS_C] + _admittance_at_fc(y_gen)
    ppc_c["bus"][:, GS] = y_shunt.real
    ppc_c["bus"][:, BS] = y_shunt.imag
    node = np.arange(ppc["bus"].shape[0])
    capacitors = _series_capacitor_rows(ppc)
    if len(capacitors):
        node = _bypass(ppc_c, capacitors)
    _calc_ybus(ppc_c)

    if net["_options"]["inverse_y"]:
        _calc_zbus(net, ppc_c)
    else:
        # Factorization Ybus once
        ppc_c["internal"]["ybus_fact"] = factorized(ppc_c["internal"]["Ybus"])

    _calc_rx(net, ppc_c, np.arange(ppc_c["bus"].shape[0]))
    r_c, x_c = ppc_c["bus"][node[bus_idx], R_EQUIV], ppc_c["bus"][node[bus_idx], X_EQUIV]
    return _kappa(_rx(r_c, x_c) * fc / net.f_hz), _negative(r_c, x_c)


def _series_capacitor_rows(ppc):
    """The branch rows of the series capacitors included in the calculation, in service."""
    branch = ppc["branch"]
    return np.flatnonzero((branch[:, SERIES_CAPACITOR].real == 1) & (branch[:, BR_STATUS].real > 0))


def _bypass(ppc, capacitors):
    """
    Shorts the branch rows capacitors of ppc, in place: the buses they join become one, which takes the data of the
    first of them and the admittances to earth of all and of the capacitors; the other buses leave ppc["bus"], and
    the branches are renumbered. Returns the new bus of each bus.
    """
    bus, branch, base = ppc["bus"], ppc["branch"], ppc["baseMVA"]
    n = bus.shape[0]
    f = branch[capacitors, F_BUS].real.astype(np.int64)
    t = branch[capacitors, T_BUS].real.astype(np.int64)
    # makeYbus: Yff = (Ys + Bcf / 2) / tap^2 and Ytt = Ys + Bct / 2, Ysh = (GS + j BS) / baseMVA
    tap = np.where(branch[capacitors, TAP].real != 0, branch[capacitors, TAP].real, 1.)
    bcf = branch[capacitors, BR_G].real + 1j * branch[capacitors, BR_B].real
    bct = bcf + branch[capacitors, BR_G_ASYM].real + 1j * branch[capacitors, BR_B_ASYM].real
    shunt = bus[:, GS] + 1j * bus[:, BS]
    np.add.at(shunt, f, bcf / 2 / tap ** 2 * base)
    np.add.at(shunt, t, bct / 2 * base)
    _, node = connected_components(csr_matrix((np.ones(len(f)), (f, t)), shape=(n, n)), directed=False)
    first = np.unique(node, return_index=True)[1]
    ppc["bus"] = bus[first].copy()
    ppc["bus"][:, BUS_I] = np.arange(len(first))
    ppc["bus"][:, GS] = np.bincount(node, shunt.real, minlength=len(first))
    ppc["bus"][:, BS] = np.bincount(node, shunt.imag, minlength=len(first))
    branch[capacitors, BR_STATUS] = 0
    branch[:, F_BUS] = node[branch[:, F_BUS].real.astype(np.int64)]
    branch[:, T_BUS] = node[branch[:, T_BUS].real.astype(np.int64)]
    return node


def _series_capacitor_cases(net, ppc, bus_idx):
    """
    For each fault at bus_idx: whether an included series capacitor is in its network (in_play), whether one is at
    or above the reactance it sees from its terminals (resonant), and whether that check is not finite.

    The network is the one at f of the calculation, its sources as their admittances to earth, with the faulted
    bus earthed through the fault impedance: the Kron reduction of Zbus by R_EQUIV + j X_EQUIV. With the m
    capacitors between the buses T, A their incidence at T, Q an orthonormal basis of the capacitors' voltages that
    A does not take to zero (a loop of capacitors alone has none), B = A Q and Y_C = Q^T diag(1 / Z_C) Q:

        W = Y_C - Y_C B^T Z_TT B Y_C = (Z_C' + Z_p)^-1

    with Z_p the port impedance matrix of the network without the capacitors and Z_C' theirs. Every capacitor's
    reactance is below the one it sees (with several, every natural frequency of the network is below f) where
    Im(Z_C' + Z_p) is positive definite, which is -Im(W) positive definite: Im(W^-1) = -W^-1 Im(W) conj(W^-1), a
    congruence. A direction where W vanishes is an open port (OPEN_PORT), a capacitor leading to a part without a
    source or the fault: it holds no mode, and a fault with only such directions has no capacitor in play.
    """
    n_faults = len(bus_idx)
    in_play, resonant, not_finite = (np.zeros(n_faults, dtype=bool) for _ in range(3))
    capacitors = _series_capacitor_rows(ppc)
    if not len(capacitors) or not n_faults:
        return in_play, resonant, not_finite
    branch = ppc["branch"]
    m = len(capacitors)
    ends = np.r_[branch[capacitors, F_BUS].real, branch[capacitors, T_BUS].real].astype(np.int64)
    terminals, at = np.unique(ends, return_inverse=True)
    a = np.zeros((len(terminals), m))
    a[at[:m], np.arange(m)] += 1.
    a[at[m:], np.arange(m)] -= 1.
    _, s, qt = np.linalg.svd(a, full_matrices=False)
    q = qt[:np.sum(s > 1e-9 * s.max(initial=0.))].T
    if not q.shape[1]:
        # each capacitor between the ends of a closed bus-bus switch
        return in_play, resonant, not_finite
    b = a @ q
    z_c = branch[capacitors, BR_R].real + 1j * branch[capacitors, BR_X].real
    y_c = q.T @ (q / z_c[:, None])
    scale = np.abs(np.diag(y_c)).max()
    columns, rows = _bus_impedances(net, ppc, terminals)
    z_tt = rows[:, terminals]
    z_kk = ppc["bus"][bus_idx, R_EQUIV] + 1j * ppc["bus"][bus_idx, X_EQUIV]
    size = max(1, int(CHECK_ENTRIES // len(terminals) ** 2))
    for start in range(0, n_faults, size):
        faults = np.arange(start, min(start + size, n_faults))
        k = bus_idx[faults]
        with np.errstate(all="ignore"):
            z_k = z_tt[None] - rows[:, k].T[:, :, None] * columns[k][:, None, :] / z_kk[faults, None, None]
            w = y_c - y_c @ (b.T @ z_k @ b) @ y_c
        w = (w + np.swapaxes(w, 1, 2)) / 2
        finite = np.isfinite(w).all(axis=(1, 2))
        not_finite[faults[~finite]] = True
        w = w[finite]
        lam, vec = np.linalg.eigh(-w.imag)
        open_port = np.linalg.norm(w @ vec, axis=1) <= OPEN_PORT * scale
        in_play[faults[finite]] = ~open_port.all(axis=1)
        resonant[faults[finite]] = ((lam <= 0) & ~open_port).any(axis=1)
    return in_play, resonant, not_finite


def _bus_impedances(net, ppc, buses):
    """The columns Z[:, buses] and the rows Z[buses, :] of the bus impedance matrix at f."""
    if net._options["inverse_y"]:
        zbus = ppc["internal"]["Zbus"]
        return zbus[:, buses], zbus[buses, :]
    ybus = ppc["internal"]["Ybus"]
    unit = np.zeros((ybus.shape[0], len(buses)), dtype=np.complex128)
    unit[buses, np.arange(len(buses))] = 1.
    solve = ppc["internal"]["ybus_fact"]
    columns = np.column_stack([solve(unit[:, i]) for i in range(len(buses))])
    if not abs(ybus - ybus.T).max():
        return columns, columns.T
    solve = factorized(ybus.T.tocsc())
    return columns, np.column_stack([solve(unit[:, i]) for i in range(len(buses))]).T


def _kappa_method_b(net, ppc, bus_idx):
    topology = net._options["topology"]
    kappa_max = np.full(ppc["bus"].shape[0], 2.)
    lv_buses = np.nonzero(_is_low_voltage(ppc["bus"][:, BASE_KV]))
    if len(lv_buses) > 0:
        kappa_max[lv_buses] = 1.8

    if topology == "meshed":
        kappa_korr = np.full(ppc["bus"].shape[0], 1.15)
    else:
        kappa_korr = np.full(ppc["bus"].shape[0], 1.)
    if topology == "auto":
        kappa_korr = np.full(ppc["bus"].shape[0], 1.)
        mg = nxgraph_from_ppc(net, ppc)
        for bidx in ppc["bus"][bus_idx, BUS_I].astype(np.int64):
            paths = list(nx.all_simple_paths(mg, bidx, "earth"))
            if len(paths) > 1:
                kappa_korr[bidx] = 1.15
                for path in paths:
                    r = sum([mg[b1][b2][0]["r"] for b1, b2 in zip(path, path[1:])])
                    x = sum([mg[b1][b2][0]["x"] for b1, b2 in zip(path, path[1:])])
                    if r / x < .3:
                        kappa_korr[bidx] = 1.
                        break
    rx_equiv = _rx(ppc["bus"][bus_idx, R_EQUIV], ppc["bus"][bus_idx, X_EQUIV])
    return np.clip(kappa_korr[bus_idx] * _kappa(rx_equiv), 1, kappa_max[bus_idx])


def nxgraph_from_ppc(net, ppc):
    bus_lookup = net._pd2ppc_lookups["bus"]
    mg = nx.MultiGraph()
    mg.add_nodes_from(ppc["bus"][:, BUS_I].astype(np.int64))
    mg.add_edges_from((int(branch[T_BUS]), int(branch[F_BUS]),
                       {"r": branch[BR_R], "x": branch[BR_X]}) for branch in ppc["branch"].real)
    mg.add_node("earth")
    vs_buses_pp = list(set(net["ext_grid"][net._is_elements["ext_grid"]].bus.values) |
                       set(net["gen"][net._is_elements["gen"]].bus))
    vs_buses = bus_lookup[vs_buses_pp]
    # GS_P marks the generator buses; K_G is NaN where a generator's data do not give it
    gen_vs_buses = vs_buses[~np.isnan(ppc["bus"][vs_buses, GS_P])]
    non_gen_vs_buses = vs_buses[np.isnan(ppc["bus"][vs_buses, GS_P])]
    if np.size(gen_vs_buses):
        z = 1 / (ppc["bus"][gen_vs_buses, GS_P] + ppc["bus"][gen_vs_buses, BS_P] * 1j)
        mg.add_edges_from(("earth", int(bus), {"r": z.real, "x": z.imag})
                            for bus, z in zip(gen_vs_buses, z))

    if np.size(non_gen_vs_buses):
        z = 1 / (ppc["bus"][non_gen_vs_buses, GS] + ppc["bus"][non_gen_vs_buses, BS] * 1j)
        mg.add_edges_from(("earth", int(bus), {"r": z.real, "x": z.imag})
                            for bus, z in zip(non_gen_vs_buses, z))
    return mg
