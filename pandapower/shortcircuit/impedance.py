# -*- coding: utf-8 -*-

# Copyright (c) 2016-2026 by University of Kassel and Fraunhofer Institute for Energy Economics
# and Energy System Technology (IEE), Kassel. All rights reserved.


import warnings

from collections import deque

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import inv as inv_sparse
from scipy.linalg import inv

from pandapower.pypower.idx_bus_sc import R_EQUIV, X_EQUIV, EARTH_PATH
from pandapower.pypower.idx_bus import BASE_KV, GS, BS
from pandapower.pypower.idx_brch import F_BUS, T_BUS, BR_R, BR_X, BR_G, BR_B, BR_G_ASYM, BR_B_ASYM, BR_STATUS, TAP
from pandapower.auxiliary import _clean_up

# pandapower writes a zero-sequence branch with no path (a delta or an unearthed star winding) as an
# impedance of 1e20 x baseMVA: one of OPEN_BRANCH x baseMVA or more is open
OPEN_BRANCH = 1e19
# a connected part of the zero-sequence network whose admittance to earth is at most this share of
# its largest admittance has no path to earth: its own rounding
UNEARTHED_SHARE = 1e-9
# the ratios of a loop's transformers agree within this, relative: the rounding of their rated voltages. Such a
# loop's admittance to earth is about its own times the square of this, below UNEARTHED_SHARE
RATIOS_AGREE = 1e-5
# EARTH_PATH: what earths a connected part of the zero-sequence network (results.EARTH_PATHS)
EQUIPMENT = 1  # an admittance to earth other than the lines' capacitance
LINE_CAPACITANCE = 2  # the lines' capacitance (c0_nf_per_km) alone

try:
    from pandapower.pf.makeYbus_numba import makeYbus
except ImportError:
    from pandapower.pypower.makeYbus import makeYbus


def _calc_rx(net, ppci, bus_idx):
    # Vectorized for multiple bus
    r_fault = net["_options"]["r_fault_ohm"]
    x_fault = net["_options"]["x_fault_ohm"]
    if r_fault > 0 or x_fault > 0:
        base_r = np.square(ppci["bus"][bus_idx, BASE_KV]) / ppci["baseMVA"]
        fault_impedance = (r_fault + x_fault * 1j) / base_r
    else:
        fault_impedance = 0 + 0j
    net._options["fault_impedance"] = fault_impedance

    if net["_options"]["inverse_y"]:
        Zbus = ppci["internal"]["Zbus"]
        z_equiv = np.diag(Zbus)[bus_idx] + fault_impedance
    else:
        z_equiv = _calc_zbus_diag(net, ppci, bus_idx) + fault_impedance
    unearthed = ppci["internal"].get("unearthed")
    if unearthed is not None:
        # a zero-sequence part with no path to earth: Z(0) infinite (_calc_ybus_zero)
        z_equiv = np.where(unearthed[bus_idx], np.inf, z_equiv)
    earth_path = ppci["internal"].get("earth_path")
    if earth_path is not None:
        ppci["bus"][bus_idx, EARTH_PATH] = earth_path[bus_idx]
    ppci["bus"][bus_idx, R_EQUIV] = z_equiv.real
    ppci["bus"][bus_idx, X_EQUIV] = z_equiv.imag


def _calc_ybus(ppci):
    Ybus, Yf, Yt = makeYbus(ppci["baseMVA"], ppci["bus"], ppci["branch"])
    if np.isnan(Ybus.data).any():
        raise ValueError("nan value detected in Ybus matrix - check calculation parameters for nan values")
    ppci["internal"]["Yf"] = Yf
    ppci["internal"]["Yt"] = Yt
    ppci["internal"]["Ybus"] = Ybus


def _calc_ybus_zero(net, ppci):
    """
    The zero-sequence admittance matrices. Yf and Yt are those of the network as built, for the
    branch currents. Ybus, the one solved, leaves out the branches pandapower writes as open (an
    impedance of OPEN_BRANCH x baseMVA or more: a delta or an unearthed star winding, open at its
    terminal in the zero sequence), each one's admittances to earth kept at its buses:
    as links of 1e-20, they would join a part of the network behind a delta winding to an earthed
    part, and leave its matrix singular in floating point. A connected part with no admittance to
    earth then has no zero-sequence path to earth (Z(0) infinite, internal "unearthed"); an
    admittance to earth of 1 pu at its buses keeps Ybus solvable for the other parts, and no result
    reads it: the voltage of a fault there is the one that leaves the branches of the part without
    current (internal "unearthed_voltage", _voltage_without_current).

    With sequence_results, internal "earth_path" tells whether the part of each bus keeps an admittance
    to earth without the lines' capacitance.
    """
    _calc_ybus(ppci)
    bus, branch, base = ppci["bus"].copy(), ppci["branch"].copy(), ppci["baseMVA"]
    stat = branch[:, BR_STATUS].real > 0
    opened = stat & (np.abs(branch[:, BR_R].real + 1j * branch[:, BR_X].real) >= OPEN_BRANCH * base)
    # makeYbus: Yff = (Ys + Bcf / 2) / tap^2 and Ytt = Ys + Bct / 2, Ysh = (GS + j BS) / baseMVA
    tap = np.where(branch[:, TAP].real != 0, branch[:, TAP].real, 1.)
    bcf = branch[:, BR_G].real + 1j * branch[:, BR_B].real
    bct = bcf + branch[:, BR_G_ASYM].real + 1j * branch[:, BR_B_ASYM].real
    for end, shunt in ((F_BUS, bcf / 2 / tap ** 2), (T_BUS, bct / 2)):
        at = branch[opened, end].real.astype(np.int64)
        np.add.at(bus[:, GS], at, shunt[opened].real * base)
        np.add.at(bus[:, BS], at, shunt[opened].imag * base)
    branch[opened, BR_STATUS] = 0
    Ybus, _, _ = makeYbus(base, bus, branch)

    unearthed = _unearthed(Ybus, bus, branch, base)
    if net["_options"]["sequence_results"]:
        # the network as built: the open branches' admittances to earth still on them
        without = ppci["branch"].copy()
        without[_line_rows(net, ppci), BR_B] = 0
        ppci["internal"]["earth_path"] = np.where(_unearthed(Ybus, ppci["bus"], without, base),
                                                  LINE_CAPACITANCE, EQUIPMENT)
    if np.any(unearthed):
        bus[unearthed, GS] += base
        Ybus, _, _ = makeYbus(base, bus, branch)
    ppci["internal"]["Ybus"] = Ybus
    ppci["internal"]["unearthed"] = unearthed
    if net["_options"]["fault"] == "2ph-e" and net["_options"]["branch_results"]:
        ppci["internal"]["unearthed_voltage"] = _voltage_without_current(branch, unearthed)


def _voltage_without_current(branch, unearthed):
    """
    (part, v) of every internal bus of a zero-sequence network: the number of its unearthed part (-1 in the others)
    and the voltage there, per unit and up to a factor per part, that leaves every branch of the part without
    current. With no admittance to earth, makeYbus's currents Ys (Vf / tap^2 - Vt / tap) and Ys (Vt - Vf / tap) are
    none where Vt = Vf / tap, whatever the branch's impedance: the same per unit voltage across a line, and the
    voltages of a transformer's windings at its rated ratio.

    Where the ratios disagree around a loop by more than RATIOS_AGREE (transformers in parallel of different rated
    ratio, both windings earthed), no voltage leaves its branches without current: v is NaN in the part.
    """
    n = len(unearthed)
    part, v = np.full(n, -1), np.full(n, np.nan)
    f, t = branch[:, F_BUS].real.astype(np.int64), branch[:, T_BUS].real.astype(np.int64)
    inside = (branch[:, BR_STATUS].real > 0) & unearthed[f]
    f, t, tap = f[inside], t[inside], branch[inside, TAP].real
    tap = np.where(tap != 0, tap, 1.)
    links = [[] for _ in range(n)]
    for at_f, at_t, ratio in zip(f, t, tap):
        links[at_f].append((at_t, 1. / ratio))
        links[at_t].append((at_f, ratio))
    for root in np.flatnonzero(unearthed):
        if part[root] >= 0:
            continue
        part[root], v[root] = root, 1.
        waiting = deque([root])
        while waiting:
            at = waiting.popleft()
            for other, ratio in links[at]:
                if part[other] < 0:
                    part[other], v[other] = root, v[at] * ratio
                    waiting.append(other)
    disagree = np.abs(v[t] * tap - v[f]) > RATIOS_AGREE * np.abs(v[f])
    v[np.isin(part, part[f[disagree]])] = np.nan
    return part, v


def _line_rows(net, ppci):
    """Which internal branch rows are lines."""
    branch_is = np.asarray(ppci["internal"]["branch_is"], dtype=bool)
    lines = np.zeros(len(branch_is), dtype=bool)
    f, t = net._pd2ppc_lookups["branch"].get("line", (0, 0))
    lines[f:t] = True
    return lines[branch_is]


def _unearthed(Ybus, bus, branch, base):
    """
    The buses of the connected parts of a zero-sequence network with no admittance to earth: the
    shunts at their buses and the branches' charging at both ends, at most UNEARTHED_SHARE of the
    largest admittance of the part.
    """
    n = bus.shape[0]
    pattern = csr_matrix((np.ones(Ybus.nnz), Ybus.indices, Ybus.indptr), shape=Ybus.shape)
    _, part = connected_components(pattern, directed=False)
    stat = branch[:, BR_STATUS].real
    tap = np.where(branch[:, TAP].real != 0, branch[:, TAP].real, 1.)
    bcf = stat * (branch[:, BR_G].real + 1j * branch[:, BR_B].real)
    bct = bcf + stat * (branch[:, BR_G_ASYM].real + 1j * branch[:, BR_B_ASYM].real)
    to_earth = (bus[:, GS] + 1j * bus[:, BS]) / base
    to_earth = to_earth.astype(np.complex128)
    np.add.at(to_earth, branch[:, F_BUS].real.astype(np.int64), bcf / 2 / tap ** 2)
    np.add.at(to_earth, branch[:, T_BUS].real.astype(np.int64), bct / 2)
    earthed, largest = np.zeros(part.max(initial=-1) + 1), np.zeros(part.max(initial=-1) + 1)
    np.maximum.at(earthed, part, np.abs(to_earth))
    np.maximum.at(largest, part, np.abs(Ybus).max(axis=1).toarray().ravel() if n else np.zeros(0))
    return earthed[part] <= UNEARTHED_SHARE * largest[part]


def _calc_zbus(net, ppci):
    try:
        ppci["internal"]["Zbus"] = _inverse(ppci["internal"]["Ybus"])
    except Exception as e:
        _clean_up(net, res=False)
        raise (e)


def _inverse(Ybus):
    sparsity = Ybus.nnz / Ybus.shape[0]**2
    if sparsity < 0.002:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return inv_sparse(Ybus).toarray()
    return inv(Ybus.toarray())


def _calc_zbus_diag(net, ppci, bus_idx=None):
    ybus_fact = ppci["internal"]["ybus_fact"]
    n_ppci_bus = ppci["bus"].shape[0]

    if bus_idx is None:
        diagZ = np.zeros(n_ppci_bus, dtype=np.complex128)
        for i in range(n_ppci_bus):
            b = np.zeros(n_ppci_bus, dtype=np.complex128)
            b[i] = 1 + 0j
            diagZ[i] = ybus_fact(b)[i]
        ppci["internal"]["diagZ"] = diagZ
        return diagZ
    else:
        diagZ = np.zeros(bus_idx.shape[0], dtype=np.complex128)
        for ix, b in enumerate(bus_idx):
            rhs = np.zeros(n_ppci_bus, dtype=np.complex128)
            rhs[b] = 1 + 0j
            diagZ[ix] = ybus_fact(rhs)[b]
        return diagZ
