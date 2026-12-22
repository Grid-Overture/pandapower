# -*- coding: utf-8 -*-

# Copyright (c) 2016-2026 by University of Kassel and Fraunhofer Institute for Energy Economics
# and Energy System Technology (IEE), Kassel. All rights reserved.


import copy
from itertools import combinations

import networkx as nx
import numpy as np
from scipy.sparse.linalg import factorized

from pandapower.pypower.idx_brch import F_BUS, T_BUS, BR_R, BR_X, BR_STATUS
from pandapower.pypower.idx_brch_sc import SERIES_CAPACITOR
from pandapower.pypower.idx_bus import BUS_I, GS, BS, BASE_KV

from pandapower.pypower.idx_bus_sc import KAPPA, RX_KAPPA, X_KAPPA, R_EQUIV, X_EQUIV, GS_P, BS_P, GS_C, BS_C, \
    K_SG, GS_GEN, BS_GEN, GS_IN, BS_IN, GS_P_IN, BS_P_IN, GS_L, BS_L, GS_WD, BS_WD, KAPPA_WD
from pandapower.build_bus import _admittance_at_fc, _is_low_voltage
from pandapower.shortcircuit.impedance import _calc_ybus, _calc_zbus, _calc_rx


def _add_kappa_to_ppc(net, ppc, bus_idx):
    """
    kappa (IEC 60909-0:2016, 8.1) of the faults at bus_idx, by formula (57) on whatever R/X results (_kappa), and in
    RX_KAPPA and X_KAPPA the R/X and the X it comes from. Where doubly fed asynchronous sgens alone feed the fault
    (_fed_by_doubly_fed_units_alone) it is their manufacturers' instead, with no R/X (NaN).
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
    given = _fed_by_doubly_fed_units_alone(ppc, bus_idx)
    ppc["bus"][bus_idx, KAPPA] = np.where(given, ppc["bus"][bus_idx, KAPPA_WD], kappa)
    ppc["bus"][bus_idx, RX_KAPPA] = np.where(given, np.nan, rx)
    ppc["bus"][bus_idx, X_KAPPA] = np.where(given, np.nan, x)


def _fed_by_doubly_fed_units_alone(ppc, bus_idx):
    """
    Whether nothing but the doubly fed asynchronous sgens of the bus is in Zk (R_EQUIV, X_EQUIV) of the faults at
    bus_idx, to 1e-9: Zk is their own Z_WD.

    kappa_WD is a datum of formula (28), the Z_WD of the unit: "is the factor for the calculation of the peak
    short-circuit current, given by the manufacturer and referred to the high-voltage side" (IEC 60909-0:2016, 6.8.3).
    In a multiple-fed fault "The factor κ shall be calculated by Formula (57) with one of the following methods a), b),
    or c) for determination of the ratio R/X." (8.1.2), also at the unit's own bus, as IEC TR 60909-4:2021, 8.5 does.

    Interpretation: 8.1.1 gives no formula for the fault fed by one such unit (Figure 8e). There the peak current is
    the one of the manufacturer's kappa_WD.
    """
    y = np.nan_to_num(ppc["bus"][bus_idx, GS_WD]) + 1j * np.nan_to_num(ppc["bus"][bus_idx, BS_WD])
    z = ppc["bus"][bus_idx, R_EQUIV] + 1j * ppc["bus"][bus_idx, X_EQUIV]
    return np.abs(z * y / ppc["baseMVA"] - 1) < 1e-9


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
    """
    kappa of method B (8.1.2 b) at bus_idx: formula (57) on Rk/Xk, "multiplied by a factor 1,15" where _factor_b asks
    for it. "It is also not necessary for the product 1,15⋅κ to exceed 1,8 in low-voltage networks or to exceed 2,0 in
    high-voltage networks."

    Interpretation: the limit is of the product alone, a kappa without the factor is formula (57)'s.
    """
    kappa = _kappa(rx)
    kappa_max = np.where(_is_low_voltage(ppc["bus"][bus_idx, BASE_KV]), 1.8, 2.)
    return np.where(_factor_b(net, ppc, bus_idx), np.minimum(1.15 * kappa, kappa_max), kappa)


def _factor_b(net, ppc, bus_idx):
    """
    Whether method B takes the factor 1.15 at bus_idx: everywhere with topology "meshed"; with "auto", at a fault fed
    over more than one branch where one of them has R/X >= 0.3. "As long as R/X remains smaller than 0,3 in all
    branches which carry a short-circuit current, it is not necessary to use the factor 1,15." (8.1.2 b)

    Interpretations: the branches are those of _fault_branches, and 0.3 is taken as written, without a tolerance.
    """
    if net._options["topology"] != "auto":
        return np.full(len(bus_idx), net._options["topology"] == "meshed")
    mg = nxgraph_from_ppc(net, ppc)
    graph = nx.Graph(mg)
    stars = _star_points(net)
    factor = np.zeros(len(bus_idx), dtype=bool)
    for i, bus in enumerate(ppc["bus"][bus_idx, BUS_I].astype(np.int64).tolist()):
        z = _fault_branches(mg, graph, bus, stars)
        factor[i] = len(z) > 1 and any(_is_resistive(z_branch) for z_branch in z)
    return factor


def _is_resistive(z):
    """Whether R/X >= 0.3: True for a resistance alone (X = 0), False for a capacitive branch (R/X < 0)."""
    return z.real > 0 if z.imag == 0 else z.real / z.imag >= .3


def _fault_branches(mg, graph, bus, stars):
    """
    The impedances (pu) of the branches which carry the current of a fault at bus, in the network mg of
    nxgraph_from_ppc, whose simple graph is graph: the edges on some path from the fault to earth. Empty without one.

    Interpretations:

    - "Any branch may be a series combination of several impedances." (IEC 60909-0:2016, 8.1.2 a): a branch is what
      lies in series between two nodes where the current divides, the fault being one, not the whole path to a source.
      IEC TR 60909-4:2021, Table 22, note b: "the cable L6 is connected in series with the asynchronous motors and
      forms a common branch [...] In the case of a short circuit in 7, L6 represents a branch and the factor 1,15
      shall be used."
    - The sources of a bus (nxgraph_from_ppc) are one impedance to earth, as the motors at the end of L6 are.
    - The star point of a trafo3w is no node of the network: where its three legs carry current, the branches through
      it are its windings by pairs, and not each leg, whose R/X is no equipment's (its X can be 0 or negative).
    """
    # an edge fault - earth closes every path into a cycle: they are the biconnected component of that edge
    closed = graph.has_edge(bus, "earth")
    if not closed:
        graph.add_edge(bus, "earth")
    nodes = next(nodes for nodes in nx.biconnected_components(graph) if bus in nodes and "earth" in nodes)
    if not closed:
        graph.remove_edge(bus, "earth")

    branches = nx.MultiGraph()
    branches.add_edges_from(mg.subgraph(nodes).edges(data=True))
    for node in list(branches):
        if node not in (bus, "earth") and branches.degree(node) == 2:
            (_, a, first), (_, b, second) = branches.edges(node, data=True)
            branches.remove_node(node)
            branches.add_edge(a, b, z=first["z"] + second["z"])

    z = [z for a, b, z in branches.edges(data="z") if a not in stars and b not in stars]
    for star in stars.intersection(branches):
        legs = [leg for _, _, leg in branches.edges(star, data="z")]
        z += [first + second for first, second in combinations(legs, 2)]
    return z


def _star_points(net):
    """The buses of the ppc that are the star point of a trafo3w."""
    aux = net._pd2ppc_lookups["aux"].get("trafo3w", [])
    return set(net._pd2ppc_lookups["bus"][np.asarray(aux, dtype=np.int64)].tolist())


def nxgraph_from_ppc(net, ppc):
    """
    The network of the ppc as a multigraph, with the impedance z of each edge in pu: its branches in service, each
    parallel one an edge, and from each bus with sources one to the node "earth" with their sum: generators, with the
    fictitious resistance R_Gf (IEC 60909-0:2016, 8.1.1), external grids, motors, asynchronous sgens, and the wards and
    xwards, the network equivalents they are. The power before the fault of the loads and sgens
    (use_pre_fault_voltage) feeds no fault: it is in Zk, but it is no branch to earth.
    """
    bus, branch = ppc["bus"], ppc["branch"]
    mg = nx.MultiGraph()
    mg.add_nodes_from(bus[:, BUS_I].astype(np.int64).tolist())
    mg.add_node("earth")
    in_service = (branch[:, BR_STATUS].real > 0) & (branch[:, F_BUS] != branch[:, T_BUS])
    ends = branch[in_service][:, [F_BUS, T_BUS]].real.astype(np.int64).tolist()
    z_branch = branch[in_service, BR_R].real + 1j * branch[in_service, BR_X].real
    mg.add_edges_from((f, t, {"z": z}) for (f, t), z in zip(ends, z_branch.tolist()))

    y = bus[:, GS] - bus[:, GS_L] + 1j * (bus[:, BS] - bus[:, BS_L])
    # GS_P marks the generator buses; K_G is NaN where a generator's data do not give it
    gen = np.flatnonzero(~np.isnan(bus[:, GS_P]))
    y[gen] += bus[gen, GS_P] + 1j * bus[gen, BS_P] - _generator_admittance(bus[gen])
    to_earth = np.flatnonzero(y)
    z_earth = ppc["baseMVA"] / y[to_earth]
    mg.add_edges_from((b, "earth", {"z": z}) for b, z in zip(to_earth.tolist(), z_earth.tolist()))
    return mg


def _generator_admittance(bus, columns=(GS_GEN, BS_GEN, GS_IN, BS_IN)):
    """
    The part of GS + jBS that generators add at their buses (rows of ppc["bus"]): in a power station unit with the
    unit's factor, or, in the ppc of a fault at the unit's own generator bus, with their own
    (ppc_conversion._create_k_updated_ppci, which writes GS_P there from GS_P_IN). With the columns GS_GEN2, BS_GEN2,
    GS_IN2 and BS_IN2, what they add in the negative sequence.
    """
    gs, bs, gs_in, bs_in = columns
    unit = ~np.isnan(bus[:, K_SG])
    inside = unit & (bus[:, GS_P] == bus[:, GS_P_IN]) & (bus[:, BS_P] == bus[:, BS_P_IN])
    y = (bus[:, gs] + 1j * bus[:, bs]) / np.where(unit, bus[:, K_SG], 1.)
    return np.where(inside, bus[:, gs_in] + 1j * bus[:, bs_in], y)
