# -*- coding: utf-8 -*-

# Copyright (c) 2016-2026 by University of Kassel and Fraunhofer Institute for Energy Economics
# and Energy System Technology (IEE), Kassel. All rights reserved.


import copy
import networkx as nx
import numpy as np
from scipy.sparse.linalg import factorized

from pandapower.pypower.idx_brch import F_BUS, T_BUS, BR_R, BR_X, BR_STATUS
from pandapower.pypower.idx_brch_sc import SERIES_CAPACITOR
from pandapower.pypower.idx_bus import BUS_I, GS, BS, BASE_KV

from pandapower.pypower.idx_bus_sc import KAPPA, RX_KAPPA, X_KAPPA, R_EQUIV, X_EQUIV, GS_P, BS_P, GS_C, BS_C
from pandapower.build_bus import _admittance_at_fc, _is_low_voltage
from pandapower.shortcircuit.impedance import _calc_ybus, _calc_zbus, _calc_rx


def _add_kappa_to_ppc(net, ppc, bus_idx):
    """
    kappa (IEC 60909-0:2016, 8.1) of the faults at bus_idx, by formula (57) on whatever R/X results (_kappa), and in
    RX_KAPPA and X_KAPPA the R/X and the X it comes from. A kappa given before (an sgen's, ppc_conversion) is kept.
    """
    if not net._options["kappa"]:
        return
    topology = net._options["topology"]
    kappa_method = net._options["kappa_method"]
    bus_idx = np.asarray(bus_idx, dtype=np.int64)
    x = ppc["bus"][bus_idx, X_EQUIV]
    if topology == "radial":
        rx = _rx(ppc["bus"][bus_idx, R_EQUIV], x)
        kappa = _kappa(rx)
    elif kappa_method in ["C", "c"]:
        kappa, rx, x = _kappa_method_c(net, ppc, bus_idx)
    elif kappa_method in ["B", "b"]:
        rx = _rx(ppc["bus"][bus_idx, R_EQUIV], x)
        kappa = _kappa_method_b(net, ppc, bus_idx, rx)
    else:
        raise ValueError("Unknown kappa method %s - specify B or C"%kappa_method)
    # if kappa is already defined in a previous step (e.g. for sgen DFIG kappa is provided by the manufacturer)
    computed = np.isnan(ppc["bus"][bus_idx, KAPPA])
    ppc["bus"][bus_idx[computed], KAPPA] = kappa[computed]
    ppc["bus"][bus_idx[computed], RX_KAPPA] = rx[computed]
    ppc["bus"][bus_idx[computed], X_KAPPA] = x[computed]


def _kappa(rx):
    """
    Formula (57), kappa = 1.02 + 0.98 e^(-3 R/X), on any R/X: above 2 where R/X < 0, inf where its value is beyond
    float64 (R/X below about -236), NaN where R/X is (X = 0, _rx).
    """
    with np.errstate(over="ignore"):
        return 1.02 + .98 * np.exp(-3 * rx)


def _rx(r, x):
    """R / X, NaN where X = 0: the ratio has no value there (formula (57) tends to 1.02 from X > 0, inf from X < 0)."""
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(x == 0, np.nan, r / x)


def _kappa_method_c(net, ppc, bus_idx):
    """
    kappa of method C (8.1.2 c) at bus_idx, with the R/X of formula (62), Rc/Xc * fc/f, and Xc it comes from: Zc of
    the network at fc, every reactance taken to fc and the generators' with R_Gf. A series capacitor's reactance
    -1/(2 pi f C) is -XC f/fc at fc, not an inductance's -XC fc/f.
    """
    if net.f_hz == 50:
        fc = 20
    elif net.f_hz == 60:
        fc = 24
    else:
        raise ValueError("Frequency has to be 50 Hz or 60 Hz according to the standard")

    ppc_c = copy.deepcopy(ppc)
    ppc_c["branch"][:, BR_X] *= fc / net.f_hz
    capacitors = _series_capacitor_rows(ppc)
    ppc_c["branch"][capacitors, BR_X] = ppc["branch"][capacitors, BR_X] * net.f_hz / fc

    # every element of a bus is in Z_c, only the generators' own part with the fictitious resistance R_Gf
    y_gen = np.nan_to_num(ppc["bus"][:, GS_P]) + 1j * np.nan_to_num(ppc["bus"][:, BS_P])
    y_shunt = ppc["bus"][:, GS_C] + 1j * ppc["bus"][:, BS_C] + _admittance_at_fc(y_gen)
    ppc_c["bus"][:, GS] = y_shunt.real
    ppc_c["bus"][:, BS] = y_shunt.imag
    _calc_ybus(ppc_c)

    if net["_options"]["inverse_y"]:
        _calc_zbus(net, ppc_c)
    else:
        # Factorization Ybus once
        ppc_c["internal"]["ybus_fact"] = factorized(ppc_c["internal"]["Ybus"])

    _calc_rx(net, ppc_c, bus_idx)
    x_c = ppc_c["bus"][bus_idx, X_EQUIV]
    rx = _rx(ppc_c["bus"][bus_idx, R_EQUIV], x_c) * fc / net.f_hz
    return _kappa(rx), rx, x_c


def _series_capacitor_rows(ppc):
    """The branch rows of the series capacitors included in the calculation, in service."""
    branch = ppc["branch"]
    return np.flatnonzero((branch[:, SERIES_CAPACITOR].real == 1) & (branch[:, BR_STATUS].real > 0))


def _kappa_method_b(net, ppc, bus_idx, rx):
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
    return np.clip(kappa_korr[bus_idx] * _kappa(rx), 1, kappa_max[bus_idx])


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
