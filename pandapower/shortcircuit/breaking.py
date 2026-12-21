# -*- coding: utf-8 -*-

# Copyright (c) 2016-2026 by University of Kassel and Fraunhofer Institute for Energy Economics
# and Energy System Technology (IEE), Kassel. All rights reserved.

"""
The symmetrical short-circuit breaking current Ib (IEC 60909-0:2016, clause 9) and the steady-state short-circuit
current Ik (clause 11) of the three-phase short circuit, and the factor n of the thermal equivalent short-circuit
current (annex A) from them.

Each source of the short circuit is an admittance to earth at its bus, as the equivalent voltage source method builds
it (build_bus._keep_sc_admittance): its contribution to a fault is its admittance times the change of its bus's
voltage, I = -Y dV, dV = -Z I''k. The sources are the synchronous generators (net.gen, those of a power station unit
together), the asynchronous motors (net.motor), the wind power station units with asynchronous generator (net.sgen of
generator_type "async") and the network feeders (net.ext_grid, net.ward and net.xward, the network equivalents they
are). The doubly fed and the full size converter units (the other sgen) are not held yet: Ib and Ik are not computed
in the parts of the network that hold one.
"""

import logging

import numpy as np
import pandas as pd
from scipy.sparse.linalg import factorized

from pandapower.build_bus import _is_low_voltage
from pandapower.pypower.idx_brch import F_BUS, T_BUS, BR_STATUS, TAP
from pandapower.pypower.idx_bus import BASE_KV, BUS_TYPE, NONE, GS, BS
from pandapower.pypower.idx_bus_sc import C_MAX, C_MIN, R_EQUIV, X_EQUIV, K_SG, V_G, PS_TRAFO_IX, IB, IK
from pandapower.shortcircuit.impedance import _calc_ybus, _inverse
from pandapower.shortcircuit.ppc_conversion import NAMED_ELEMENTS

logger = logging.getLogger(__name__)

# IEC 60909-0:2016, Formula (67), mu = a + b e^(-c I''kG / IrG), and Formula (69), q = a + b ln(PrM / p), at the minimum
# time delays tmin of their curves; "for tmin >= 0,25 s" the last
TMIN_S = np.array([0.02, 0.05, 0.10, 0.25])
MU_CURVES = np.array([[0.84, 0.26, 0.26], [0.71, 0.51, 0.30], [0.62, 0.72, 0.32], [0.56, 0.94, 0.38]])
Q_CURVES = np.array([[1.03, 0.12], [0.79, 0.12], [0.57, 0.12], [0.26, 0.10]])
# "The calculation of low-voltage breaking currents after a time delay tmin greater than 0,1 s is not included in this
# standard" (9.1.1)
LOW_VOLTAGE_TMIN_S = 0.1
# gen.rotor_type: CGMES's ShortCircuitRotorKind (turboSeries1, turboSeries2, salientPole1, salientPole2), and the
# highest possible excitation voltage u_fmax of the lambda_max-curves of each (IEC TR 60909-1:2002, 2.6.2.2)
ROTOR_TYPES = ("turbo_series1", "turbo_series2", "salient_pole1", "salient_pole2")
U_FMAX = np.array([1.3, 1.6, 1.6, 2.0])
# the saturated synchronous reactance of the single lambda_min-curve of Figures 15 (cylindrical rotor) and 16 (salient
# pole), inferred by matching the figures (_lambda_min)
XDSAT_LAMBDA_MIN = np.array([2.0, 2.0, 1.0, 1.0])
# the kinds of source
GEN, MOTOR, WIND, FEEDER = 0, 1, 2, 3
# the tables of each kind, and the key their builders keep their admittances under (build_bus._keep_sc_admittance)
SOURCE_TABLES = (("gen", GEN), ("motor", MOTOR), ("sgen", WIND), ("ext_grid", FEEDER), ("ward", FEEDER),
                 ("xward", FEEDER))
# the per-element arrays of _breaking_sources
PART_KEYS = ("table", "index", "kind", "bus", "y", "y_in", "i_r_ka", "low_voltage", "static", "m_mw", "xdsat_pu",
             "xdss_pu", "sin_phi", "rotor", "z_p", "missing_lambda")
ELEMENT_KEYS = PART_KEYS + ("in_unit", "source")


def _mu(ratio, tmin_s):
    """
    The factor mu of the decay to the symmetrical short-circuit breaking current, IEC 60909-0:2016, Formula (67), of the
    ratio I''kG / IrG (I''kM / IrM of a motor): "If I''kG / IrG is not greater than 2, apply µ = 1 for all values of the
    minimum time delay tmin. [...] For other values of minimum time delay, linear interpolation between curves is
    acceptable." (9.1.1); the curve "for tmin ≥ 0,25 s" above 0.25 s. NaN where the ratio is NaN.
    """
    ratio = np.asarray(ratio, dtype=np.float64)
    with np.errstate(invalid="ignore", over="ignore"):
        curves = MU_CURVES[:, 0, None] + MU_CURVES[:, 1, None] * np.exp(-MU_CURVES[:, 2, None] * ratio.ravel())
        mu = _between_curves(curves, tmin_s).reshape(ratio.shape)
        return np.where(ratio > 2, mu, np.where(np.isnan(ratio), np.nan, 1.))


def _q(power_per_pole_pair_mw, tmin_s):
    """
    The factor q of asynchronous machines, IEC 60909-0:2016, Formula (69), of m = PrM / p in MW: "If the calculation in
    Formula (69) provides larger values than 1 for q, assume that q = 1." (9.1.2). Between the minimum time delays of
    its curves, interpolated linearly as mu is (the standard says nothing of it). NaN where m is NaN.
    """
    m = np.asarray(power_per_pole_pair_mw, dtype=np.float64)
    with np.errstate(invalid="ignore", divide="ignore"):
        curves = np.minimum(Q_CURVES[:, 0, None] + Q_CURVES[:, 1, None] * np.log(m.ravel()), 1.)
    return _between_curves(curves, tmin_s).reshape(m.shape)


def _between_curves(curves, tmin_s):
    """The rows of curves (at TMIN_S) at tmin_s, linearly between them, the last one from 0.25 s on."""
    if tmin_s >= TMIN_S[-1]:
        return curves[-1]
    at = min(np.searchsorted(TMIN_S, tmin_s, side="right") - 1, len(TMIN_S) - 2)
    share = (tmin_s - TMIN_S[at]) / (TMIN_S[at + 1] - TMIN_S[at])
    return (1 - share) * curves[at] + share * curves[at + 1]


def _lambda_max(ratio, xdsat_pu, xdss_pu, sin_phi, u_fmax):
    """
    lambda_max of IEC 60909-0:2016, Formula (83), Ikmax = lambda_max IrG. Its 11.2.1.2: "NOTE The calculation of the
    lambda_max-curves is possible with Formula (87) from IEC TR 60909-1:2002, taking into account that lambda_max =
    I''kG / IrG is valid for ratios I''kG / IrG ≤ 2. This occurs in the case of a far-from-generator short circuit."
    IEC TR 60909-1:2002, 2.6.2.2, gives it as its Formula (88):

        lambda_max = u_fmax sqrt(1 + xdsat^2 + 2 xdsat sin phi_rG) / (xdsat - x''d + (1 + x''d sin phi_rG) IrG / I''kG)

    with u_fmax of the rotor type and series (ROTOR_TYPES), and x''d, xdsat, phi_rG the generator's own: at its
    terminals it gives the generator's Formula (87), Ik = u_fmax Er / Xdsat. The curves of Figures 15 and 16 leave the
    line lambda = I''kG / IrG where Formula (88) falls below it, and follow the line below that: lambda_max is the
    lesser of the two, and Ikmax is never above I''kG.
    """
    with np.errstate(divide="ignore", invalid="ignore"):
        formula = u_fmax * np.sqrt(1 + xdsat_pu ** 2 + 2 * xdsat_pu * sin_phi) / \
            (xdsat_pu - xdss_pu + (1 + xdss_pu * sin_phi) / ratio)
    return np.minimum(formula, ratio)


def _lambda_min(ratio, xdss_pu, sin_phi, xdsat_pu):
    """
    lambda_min of IEC 60909-0:2016, Formula (84), Ikmin = lambda_min IrG. The standard prints no formula for it, only
    the single lambda_min-curve of Figures 15 (cylindrical rotor) and 16 (salient pole), and says: "constant no-load
    excitation (voltage regulator not being effective) of the synchronous machine is assumed" (11.2.1.3). Formula (88)
    of IEC TR 60909-1:2002 (_lambda_max) with the no-load excitation, u_fmax Er = UrG / sqrt(3), gives

        lambda_min = 1 / (xdsat - x''d + (1 + x''d sin phi_rG) IrG / I''kG)

    This is derived, not printed. The figures draw one lambda_min-curve per rotor type, not one per xdsat as for
    lambda_max, and the formula gives those curves (with their x''d = 0.2 and cos phi_rG = 0.85, IEC TR 60909-1:2002,
    2.6.2.2) with xdsat = 2.0 for cylindrical rotor generators and 1.0 for salient-pole generators
    (XDSAT_LAMBDA_MIN): those values are inferred by matching the figures, not printed. xdsat_pu is that value of the
    generator's rotor type, whatever its own xdsat; its x''d and cos phi_rG are its own.
    """
    with np.errstate(divide="ignore", invalid="ignore"):
        return 1 / (xdsat_pu - xdss_pu + (1 + xdss_pu * sin_phi) / ratio)


def _n_factor(ratio, tk_s):
    """
    The factor n of the heat effect of the AC component, IEC 60909-0:2016, annex A, of the ratio I''k / Ik and the
    duration Tk. Annex A gives "n = 1" for I''k / Ik = 1, and for I''k / Ik >= 1.25

        n = 1 / (I''k / Ik)^2 [1 + T'd / (20 Tk) (1 - e^(-20 Tk / T'd)) (I''k / Ik - I'k / Ik)^2
                               + T'd / (2 Tk) (1 - e^(-2 Tk / T'd)) (I'k / Ik - 1)^2
                               + T'd / (5 Tk) (1 - e^(-10 Tk / T'd)) (I''k / Ik - I'k / Ik)
                               + 2 T'd / Tk (1 - e^(-Tk / T'd)) (I'k / Ik - 1)
                               + T'd / (5.5 Tk) (1 - e^(-11 Tk / T'd)) (I''k / Ik - I'k / Ik) (I'k / Ik - 1)]

    with I'k / Ik = (I''k / Ik) / (0.88 + 0.17 I''k / Ik) and T'd = 3.1 s / (I'k / Ik). The fourth term is that of
    IEC 60909-0:2001 and of IEC 60909-0:2026 (B.2); the 2016 print squares its (I'k / Ik - 1), and with the square
    the bracket does not tend to (I''k / Ik)^2 as Tk tends to 0, so n would not tend to 1 there, nor follow the
    2016 edition's own Figure 19. Between 1 and 1.25, IEC 60909-0:2026 (B.5): "For 1 ≤ I''k/Ik ≤ 1,25, the factor n is
    given by n = 1". 1 also below 1, and NaN where the ratio is NaN.
    """
    ratio = np.asarray(ratio, dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        transient = ratio / (0.88 + 0.17 * ratio)  # I'k / Ik
        td = 3.1 / transient  # T'd
        bracket = 1 + td / (20 * tk_s) * (1 - np.exp(-20 * tk_s / td)) * (ratio - transient) ** 2 \
            + td / (2 * tk_s) * (1 - np.exp(-2 * tk_s / td)) * (transient - 1) ** 2 \
            + td / (5 * tk_s) * (1 - np.exp(-10 * tk_s / td)) * (ratio - transient) \
            + 2 * td / tk_s * (1 - np.exp(-tk_s / td)) * (transient - 1) \
            + td / (5.5 * tk_s) * (1 - np.exp(-11 * tk_s / td)) * (ratio - transient) * (transient - 1)
        n = bracket / ratio ** 2
    return np.where(ratio <= 1.25, 1., n)


def _breaking_sources(net, ppc):
    """
    The sources of the short circuit of the case, one row per element in service at an energized bus, as a dict of
    arrays:

        table, index: the element's table and index, to name it
        kind: GEN, MOTOR, WIND or FEEDER
        bus: its ppc bus (a generator of a power station unit: its generator bus)
        y, y_in: its admittance to earth, per unit; y_in that of a generator of a power station unit in a fault at its
            generator bus, with its own K_G,S or K_G,SO (y elsewhere, with K_S or K_SO of the unit)
        source: the source it is part of, 1, 2, ...: the generators outside units at one bus, a power station unit,
            the motors at one bus, the wind units at one bus, the feeders at one bus
        i_r_ka: its rated current
        low_voltage: whether a generator is a low-voltage one
        static: a generator's terminal-fed static exciter, 1 or 0, NaN where not given
        m_mw: a motor's PrM / p, NaN without pole_pairs
        xdsat_pu, xdss_pu, sin_phi, rotor: a generator's data of lambda; rotor its position in ROTOR_TYPES, -1 where not
            given
        z_p: a generator's impedance R_G + j X_dP with compound excitation (11.2.1.3, Formula (86)), per unit at its
            bus; NaN without ikp_ka
        missing_lambda: what a generator's lambda lacks, "" where nothing

    and not_held: the ppc buses of the sgen whose Ib and Ik are not held (doubly fed and full size converter units).
    """
    case = net._options["case"]
    base = ppc["baseMVA"]
    kept = ppc.get("sc_admittance", {})
    energized = ppc["bus"][:, BUS_TYPE] != NONE
    lookup = net._pd2ppc_lookups["bus"]
    parts = []
    for table, kind in SOURCE_TABLES:
        if table not in kept:
            continue
        index, y = kept[table]
        element = net[table].loc[index]
        bus = lookup[element.bus.values]
        here = energized[bus]
        element, bus, y = element[here], bus[here], y[here] / base
        n = len(element)
        part = {"table": np.full(n, table, dtype=object), "index": element.index.values, "kind": np.full(n, kind),
                "bus": bus, "y": y, "y_in": y.copy(), "i_r_ka": np.full(n, np.nan), "low_voltage": np.zeros(n, bool),
                "static": np.full(n, np.nan), "m_mw": np.full(n, np.nan), "xdsat_pu": np.full(n, np.nan),
                "xdss_pu": np.full(n, np.nan), "sin_phi": np.full(n, np.nan), "rotor": np.full(n, -1),
                "z_p": np.full(n, np.nan, dtype=np.complex128), "missing_lambda": np.full(n, "", dtype=object)}
        if kind == GEN:
            _generator_data(net, ppc, element, part, kept)
        elif kind == MOTOR:
            s_mva = element.pn_mech_mw.values / (element.efficiency_n_percent.values / 100 *
                                                 element.cos_phi_n.values)
            part["i_r_ka"] = s_mva / (np.sqrt(3) * element.vn_kv.values)
            pole_pairs = _column(element, "pole_pairs")
            with np.errstate(divide="ignore", invalid="ignore"):
                part["m_mw"] = element.pn_mech_mw.values / pole_pairs
        elif kind == WIND:
            part["i_r_ka"] = element.sn_mva.values / (np.sqrt(3) * net.bus.vn_kv.loc[element.bus].values)
        parts.append(part)
    sources = {key: np.concatenate([part[key] for part in parts]) if parts else np.zeros(0)
               for key in PART_KEYS}
    for key in ("kind", "bus", "rotor"):
        sources[key] = sources[key].astype(np.int64)
    sources["low_voltage"] = sources["low_voltage"].astype(bool)
    # a power station unit's generators (K_SG marks their bus, and only they stand there) are one source; the others
    # are one per kind and bus
    in_unit = (sources["kind"] == GEN) & ~np.isnan(ppc["bus"][sources["bus"], K_SG])
    sources["in_unit"] = in_unit
    sources["source"] = np.zeros(len(in_unit), dtype=np.int64)
    if len(in_unit):
        keys = pd.MultiIndex.from_arrays([np.where(in_unit, -1, sources["kind"]), sources["bus"]])
        sources["source"] = pd.factorize(keys, sort=True)[0] + 1
    sources["not_held"], sources["not_held_index"] = _not_held_buses(net, lookup, energized) if case == "max" else \
        (np.zeros(0, np.int64), np.zeros(0, np.int64))
    return sources


def _column(df, name, dtype=np.float64):
    """A column of df as an array, NaN where absent."""
    if name not in df.columns:
        return np.full(len(df), np.nan)
    return pd.to_numeric(df[name], errors="coerce").to_numpy(dtype=dtype, na_value=np.nan)


def _generator_data(net, ppc, gen, part, kept):
    """The generators' rows of _breaking_sources."""
    lookup = net._pd2ppc_lookups["bus"]
    index, y_outside = kept["gen_outside_unit"]
    part["y"] = y_outside[pd.Index(index).get_indexer(gen.index)] / ppc["baseMVA"]
    vn_kv, sn_mva = gen.vn_kv.values.astype(float), gen.sn_mva.values.astype(float)
    part["i_r_ka"] = sn_mva / (np.sqrt(3) * vn_kv)
    part["low_voltage"] = _is_low_voltage(vn_kv)
    if "static_exciter" in gen.columns:
        static = gen.static_exciter.values
        part["static"] = np.array([np.nan if pd.isna(s) else float(bool(s)) for s in static])
    part["xdsat_pu"] = _column(gen, "xdsat_pu")
    part["xdss_pu"] = gen.xdss_pu.values.astype(float)
    part["sin_phi"] = np.sqrt(np.clip(1 - _column(gen, "cos_phi") ** 2, 0, None))
    rotor = gen.rotor_type.values if "rotor_type" in gen.columns else np.full(len(gen), None)
    unknown = [str(r) for r in rotor if not pd.isna(r) and r not in ROTOR_TYPES]
    if unknown:
        raise ValueError("gen.rotor_type is one of %s, not %s" % (", ".join(ROTOR_TYPES), ", ".join(unknown)))
    part["rotor"] = np.array([ROTOR_TYPES.index(r) if not pd.isna(r) else -1 for r in rotor], dtype=np.int64)
    missing = [[name for name, absent in (("xdsat_pu", np.isnan(part["xdsat_pu"][k])),
                                          ("rotor_type", part["rotor"][k] < 0),
                                          ("cos_phi", np.isnan(part["sin_phi"][k]))) if absent]
               for k in range(len(gen))]
    part["missing_lambda"] = np.array([", ".join(m) for m in missing], dtype=object)
    ikp_ka = _column(gen, "ikp_ka")
    base_z = net.bus.vn_kv.loc[gen.bus].values ** 2 / ppc["baseMVA"]
    with np.errstate(divide="ignore", invalid="ignore"):
        x_p = vn_kv / (np.sqrt(3) * ikp_ka)  # Formula (86)
    part["z_p"] = (gen.rdss_ohm.values.astype(float) + 1j * x_p) / base_z


def _not_held_buses(net, lookup, energized):
    """The ppc buses of the sgen in service whose Ib and Ik are not held: current sources and doubly fed units."""
    sgen = net.sgen
    if not len(sgen):
        return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64)
    current_source = sgen.current_source.values.astype(bool) if "current_source" in sgen.columns else \
        np.ones(len(sgen), dtype=bool)
    generator_type = sgen.generator_type.values if "generator_type" in sgen.columns else np.full(len(sgen), None)
    not_held = sgen.in_service.values.astype(bool) & (current_source | (generator_type == "async_doubly_fed"))
    bus = lookup[sgen.bus.values[not_held]]
    return bus[energized[bus]], sgen.index.values[not_held][energized[bus]]


class _Topology:
    """
    The parts the network falls into without a faulted bus, from one depth-first search of the graph of the internal
    buses (vertices) and branches in service (edges), as Tarjan's articulation points: the subtree of each child c of
    the faulted bus k whose lowest reachable preorder (low) is not below k's is a part of its own, and everything else
    of k's island but k is one more part. Each bus belongs to one island (root).
    """

    def __init__(self, ppci):
        n = ppci["bus"].shape[0]
        branch = ppci["branch"]
        on = branch[:, BR_STATUS].real > 0
        f = branch[on, F_BUS].real.astype(np.int64)
        t = branch[on, T_BUS].real.astype(np.int64)
        apart = f != t
        f, t = f[apart], t[apart]
        ends = np.r_[f, t]
        others = np.r_[t, f]
        order = np.argsort(ends, kind="stable")
        neighbours = others[order]
        start = np.searchsorted(ends[order], np.arange(n + 1))
        disc = np.full(n, -1, dtype=np.int64)
        low = np.zeros(n, dtype=np.int64)
        parent = np.full(n, -1, dtype=np.int64)
        size = np.ones(n, dtype=np.int64)
        preorder = []
        for root in range(n):
            if disc[root] >= 0:
                continue
            disc[root] = low[root] = len(preorder)
            preorder.append(root)
            stack = [[root, start[root]]]
            while stack:
                v, at = stack[-1]
                if at < start[v + 1]:
                    stack[-1][1] += 1
                    w = neighbours[at]
                    if disc[w] < 0:
                        parent[w] = v
                        disc[w] = low[w] = len(preorder)
                        preorder.append(w)
                        stack.append([w, start[w]])
                    elif w != parent[v]:
                        low[v] = min(low[v], disc[w])
                else:
                    stack.pop()
                    if stack:
                        p = stack[-1][0]
                        low[p] = min(low[p], low[v])
                        size[p] += size[v]
        self.preorder = np.array(preorder, dtype=np.int64)
        self.disc, self.low, self.parent, self.size = disc, low, parent, size
        root = np.arange(n)
        for v in self.preorder:
            if parent[v] >= 0:
                root[v] = root[parent[v]]
        self.root = root
        children = np.flatnonzero(parent >= 0)
        children = children[np.argsort(disc[children], kind="stable")]
        self.children = {k: [] for k in range(n)}
        for c in children:
            self.children[parent[c]].append(c)
        self.branch_rows = np.flatnonzero(on)[apart]
        self.f, self.t = f, t
        # the branches (positions in f and t) at each bus: incident[incident_start[k]:incident_start[k + 1]]
        self.incident = np.r_[np.arange(len(f)), np.arange(len(t))][order]
        self.incident_start = start

    def parts(self, k):
        """The parts of k's island without k: (the first preorder of each separated subtree, their sizes)."""
        separated = [c for c in self.children[k] if self.low[c] >= self.disc[k]]
        return np.array([self.disc[c] for c in separated], dtype=np.int64), \
            np.array([self.size[c] for c in separated], dtype=np.int64)

    def sums(self, per_bus):
        """Prefix sums of a per-bus quantity in preorder, for the sum over a subtree or an island."""
        return np.r_[0, np.cumsum(per_bus[self.preorder])]

    def island_sum(self, prefix, k):
        root = self.root[k]
        return prefix[self.disc[root] + self.size[root]] - prefix[self.disc[root]]


def _source_counts(topology, sources):
    """
    Per bus, the number of sources located there and the sum of their numbers, and both as prefix sums in preorder.
    """
    n = len(topology.disc)
    count = np.zeros(n, dtype=np.int64)
    numbers = np.zeros(n, dtype=np.int64)
    if len(sources["source"]):
        source, at = np.unique(np.c_[sources["source"], sources["bus"]], axis=0).T
        np.add.at(count, at, 1)
        np.add.at(numbers, at, source)
    return count, numbers, topology.sums(count), topology.sums(numbers)


def _classify(topology, group, counts):
    """
    For each faulted bus of group: whether it is single-fed or multiple single-fed, every part of the network without
    it holding one source at most (_calc_ib_ik), and its parts as (start, stop) preorder ranges with the number of
    their one source (0 for none, -1 for several), the rest of its island as range (-1, -1).
    """
    count, number, count_sum, number_sum = counts
    single = np.zeros(len(group), dtype=bool)
    parts = []
    for j, k in enumerate(group):
        starts, sizes = topology.parts(k)
        in_parts = count_sum[starts + sizes] - count_sum[starts]
        id_parts = number_sum[starts + sizes] - number_sum[starts]
        rest = topology.island_sum(count_sum, k) - count[k] - in_parts.sum()
        id_rest = topology.island_sum(number_sum, k) - number[k] - id_parts.sum()
        single[j] = rest <= 1 and np.all(in_parts <= 1)
        source = np.where(in_parts == 1, id_parts, np.where(in_parts == 0, 0, -1))
        parts.append((starts, starts + sizes, source, id_rest if rest == 1 else (0 if rest == 0 else -1)))
    return single, parts


def _calc_ib_ik(net, ppci, group, sources, topology, notes):
    """
    Ib (IB) and Ik (IK) of the three-phase faults at the buses of group, in kA, as the options ask for them.

    Single-fed and multiple single-fed faults (IEC 60909-0:2016, 9.1.1 to 9.1.6 and 11.2.1 to 11.2.6): those where
    every part of the network without the faulted bus holds one source at most (_breaking_sources: the generators
    outside units at one bus, a power station unit, the motors at one bus, the wind units at one bus, the feeders at
    one bus); the sources at the faulted bus count apart. Each part feeds the fault with the current of its branches
    into the faulted bus, and

        Ib = |sum over parts and sources at the bus of mu q I''k,part|      (74), (75)
        Ik = |sum over parts and sources at the bus of (Ik,s / I''k,s) I''k,part|      (88), (89)

    with mu q of the part's source: mu (67) of a synchronous generator (66), of a power station unit's generators (the
    partial current at its high-voltage side "transferred by the rated transformation ratio to the terminal of the
    generator before calculating µ", 9.1.1), of a wind unit with asynchronous generator (9.1.2); mu q (68) of a motor;
    1 of a feeder (73); and Ik,s / I''k,s: lambda / (I''kG / IrG) of a generator (83), (84), 0 at its terminals with a
    terminal-fed static exciter (11.2.1.1), compound excitation (85) in the minimum case; 0 of an asynchronous machine
    (11.2.2); 1 of a feeder (87). The interpretation: the standard adds the parts' currents as magnitudes ((74),
    (88)); the fork's I''k is that of the network, the phasor sum of the same parts (Kirchhoff), and so are Ib and Ik
    here: where every factor is 1 (a far-from-generator fault), Ib = Ik = I''k, and where every factor is 0, 0. A
    part without a source counts 0.

    Multiple-fed faults (9.1.7, 11.2.7): Ib by Formula (77) as printed in 2016, with phasors and the complex
    impedances, "related to the voltage level Un, where the short-circuit current is calculated":

        Ib = |I''k - sum over the machines of (Z I''k,s / (c Un / sqrt(3))) (1 - mu q) I''k,s|

    Z I''k,s is the voltage change at the source's bus: at a synchronous machine's or a motor's bus, and for a power
    station unit Z_SK I''kS at its high-voltage side ("the corrected short-circuit impedance of the kth power station
    unit"), its generators' currents taken there by the unit transformer's ratio. In a fault at its generator bus,
    a unit's generators are synchronous machines there, with their own K_G,S or K_G,SO. The product is the same at
    every voltage level. "If µj = 1, then take 1 – µj⋅qj = 0, independent of the value qj." The interpretation: the
    2001 edition's Formula (75) took the units through their generators and the voltage changes by reactances only
    (jX''dK I''kG), and IEC TR 60909-4:2021's Table 22 prints its results; the 2016 text, kept in 2026, is followed.
    Ikmax = IbM0, Formula (90), Ib "according to 9.1 without the influence of asynchronous motors/generators" (the
    network solved again without them, and its faults classified again), and Ikmin = I''kmin, Formula (91). The
    interpretation: IEC TR 60909-4:2021, Table 22, note e, prints Ik = I''kM0 under the 2016 clause, the 2001 edition's
    rule; the 2016 text, kept in 2026, is followed.

    NaN where a source whose factor counts lacks its data (notes collects them), and in the islands that hold an sgen
    not held (sources["not_held"]).
    """
    options = net._options
    case = options["case"]
    bus = ppci["bus"]
    group = np.asarray(group, dtype=np.int64)
    c = bus[group, C_MAX if case == "max" else C_MIN]
    base_i = bus[:, BASE_KV] * np.sqrt(3) / ppci["baseMVA"]  # per unit of 1 kA
    k_sg = bus[group, K_SG]
    scale = np.where(np.isnan(k_sg), 1., bus[group, V_G] / bus[group, BASE_KV])
    to_ka = scale / base_i[group]
    i_k = c / (bus[group, R_EQUIV] + 1j * bus[group, X_EQUIV])
    dv = ppci["internal"]["V_ikss"]
    if ppci["internal"]["valid_V"]:
        dv = dv - c[None, :]
    held = ~np.isin(topology.root[group], topology.root[sources["not_held"]])
    elements = _element_currents(ppci, group, sources, dv, scale)
    single, parts = _classify(topology, group, _source_counts(topology, sources))
    asynchronous = np.isin(sources["kind"], (MOTOR, WIND))

    ib = None
    if options["ib"] or (options["ik"] and case == "max" and not asynchronous.any()):
        ib = _breaking_current(ppci, topology, group, i_k, dv, c, sources, elements, single, parts,
                               options["tmin_s"], notes, held)
    if options["ib"]:
        bus[group, IB] = np.where(held, np.abs(ib) * to_ka, np.nan)
    if options["ik"]:
        factor, why = _steady_state_factors(sources, elements["ratio"], group, c, dv, elements["current"], case)
        ik = _single_fed(topology, group, dv, sources, elements["current"], factor, parts, single,
                         ppci["internal"]["Yf"], ppci["internal"]["Yt"])
        _note_missing(notes, sources, elements["current"], factor, why, np.isnan(ik) & held & single)
        multiple = ~single & held
        if case == "min":
            # Formula (91)
            ik = np.where(single, ik, i_k)
        elif multiple.any():
            # Formula (90): IbM0, in this network where it has no asynchronous machine
            ik[multiple] = ib[multiple] if not asynchronous.any() else \
                _ib_without_asynchronous(net, ppci, group[multiple], sources, topology, notes)
        bus[group, IK] = np.where(held, np.abs(ik) * to_ka, np.nan)
    if not held.all():
        notes.setdefault("not_held", set()).update(
            "sgen %s" % name for name in _not_held_names(sources, topology, group[~held]))


def _breaking_current(ppci, topology, group, i_k, dv, c, sources, elements, single, parts, tmin_s, notes, held):
    """Ib of the faults at group, per unit (_calc_ib_ik): (74) where single, else (77)."""
    factor, why = _breaking_factors(sources, elements["ratio"], tmin_s)
    ib = _multiple_fed(dv, c, i_k, elements, factor)
    ib[single] = _single_fed(topology, group, dv, sources, elements["current"], factor, parts, single,
                             ppci["internal"]["Yf"], ppci["internal"]["Yt"])[single]
    _note_missing(notes, sources, elements["current"], factor, why, np.isnan(ib) & held)
    return ib


def _element_currents(ppci, group, sources, dv, scale):
    """
    Each source element's current into the network (rows) in each fault (columns), per unit at its bus; its ratio
    I''k,s / Ir, the current in kA at its own terminals (scaled as I''k is in a fault at the generator bus of a power
    station unit); and where Formula (77) takes its voltage change and its current: the voltage change at its bus,
    or for a generator of a power station unit outside a fault at its generator bus, at the unit's high-voltage bus
    with its current divided by the unit transformer's ratio (TAP, of the rated ratios against the nominal voltages).
    """
    at = sources["bus"]
    own = (sources["in_unit"][:, None]) & (at[:, None] == group[None, :])
    y = np.where(own, sources["y_in"][:, None], sources["y"][:, None])
    current = -y * dv[at, :]
    base_i = ppci["bus"][at, BASE_KV] * np.sqrt(3) / ppci["baseMVA"]
    ratio = np.abs(current) * scale[None, :] / base_i[:, None] / sources["i_r_ka"][:, None]
    drop_bus = np.repeat(at[:, None], len(group), axis=1)
    tap = np.ones(current.shape)
    unit = sources["in_unit"]
    if unit.any():
        branch = ppci["branch"]
        trafo = ppci["bus"][at[unit], PS_TRAFO_IX].astype(np.int64)
        hv = branch[trafo, F_BUS].real.astype(np.int64)
        tap_ratio = branch[trafo, TAP].real
        tap_ratio = np.where(tap_ratio != 0, tap_ratio, 1.)
        outside = ~own[unit]
        drop_bus[unit] = np.where(outside, hv[:, None], drop_bus[unit])
        tap[unit] = np.where(outside, tap_ratio[:, None], 1.)
    return {"current": current, "ratio": ratio, "drop": -dv[drop_bus, np.arange(len(group))[None, :]],
            "transferred": current / tap}


def _breaking_factors(sources, ratio, tmin_s):
    """
    mu q of each source element in each fault (_calc_ib_ik), and why it is NaN where it is. mu of the synchronous
    generators applies "if synchronous machines are excited by rotating exciters or by static converter exciters
    (provided, for static exciters, the minimum time delay tmin is less than 0,25 s and the maximum excitation voltage
    is less than 1,6 times the rated load excitation-voltage). For all other cases take µ = 1, if the exact value is
    unknown." (9.1.1).

    Interpretation: the maximum excitation voltage is no datum of a generator, so it is taken from the series of its
    lambda-curves (rotor_type), which IEC 60909-0:2016, 11.2.1.2 defines by the same ratio: "λmax-curves of series 1
    are based on the highest possible excitation voltage according to either 1,3 times the rated excitation at rated
    apparent power and power factor for cylindrical rotor generators (Figure 15a) or 1,6 times the rated excitation
    voltage for salient-pole generators (Figure 16a). λmax-curves of series 2 are based on the highest possible
    excitation-voltage according to either 1,6 times the rated excitation at rated apparent power and power factor for
    cylindrical rotor generators (Figure 15b), or 2,0 times the rated excitation voltage for salient-pole generators
    (Figure 16b)." The series' "rated excitation" is taken as the same quantity as 9.1.1's "rated load
    excitation-voltage". Then only "turbo_series1", with 1.3, is below 1.6: a static exciter takes mu by Formula (67)
    if tmin_s is below 0.25 s and its rotor_type is "turbo_series1", and mu = 1 otherwise, also without rotor_type. A
    rotating exciter takes mu by Formula (67). Without static_exciter, mu is NaN only where the two answers differ:
    where its I''kG / IrG is above 2 (mu < 1) and it is not "turbo_series1" with tmin_s below 0.25 s. Low-voltage
    generators have no mu after 0.1 s (LOW_VOLTAGE_TMIN_S).
    """
    kind = sources["kind"]
    mu = _mu(ratio, tmin_s)
    factor = np.ones(ratio.shape)
    why = np.full(len(kind), "", dtype=object)
    gen = kind == GEN
    if gen.any():
        mu_gen = mu[gen]
        static = sources["static"][gen][:, None]
        # where a static exciter takes mu by Formula (67): a ceiling of 1.3 times the rated excitation, below 0.25 s
        static_mu = (tmin_s < TMIN_S[-1]) & (sources["rotor"][gen] == ROTOR_TYPES.index("turbo_series1"))[:, None]
        undecided = np.isnan(static) & ~static_mu & (mu_gen < 1)
        mu_gen = np.where((static == 1) & ~static_mu, 1., np.where(undecided, np.nan, mu_gen))
        _add_why(why, np.flatnonzero(gen)[undecided.any(axis=1)],
                 "static_exciter for Ib where I''kG / IrG > 2 unless rotor_type is turbo_series1 and tmin_s is below "
                 "%s s" % TMIN_S[-1])
        low = sources["low_voltage"][gen]
        if tmin_s > LOW_VOLTAGE_TMIN_S and low.any():
            mu_gen[low] = np.where(mu_gen[low] < 1, np.nan, mu_gen[low])
            _add_why(why, np.flatnonzero(gen)[low],
                     "a low-voltage generator's mu for tmin_s above %s s" % LOW_VOLTAGE_TMIN_S)
        factor[gen] = mu_gen
    wind = kind == WIND
    factor[wind] = mu[wind]
    motor = kind == MOTOR
    if motor.any():
        q = _q(sources["m_mw"][motor], tmin_s)[:, None]
        # "If µj = 1, then take 1 – µj⋅qj = 0, independent of the value qj."
        factor[motor] = np.where(mu[motor] == 1, 1., mu[motor] * q)
        _add_why(why, np.flatnonzero(motor)[np.isnan(sources["m_mw"][motor])], "pole_pairs")
    return factor, why


def _add_why(why, rows, text):
    """Adds text to what the source elements at rows lack."""
    why[rows] = [", ".join(filter(None, (said, text))) for said in why[rows]]


def _steady_state_factors(sources, ratio, group, c, dv, current, case):
    """
    Ik,s / I''k,s of each source element in each fault (_calc_ib_ik), and why it is NaN where it is: lambda / (I''kG /
    IrG) of a generator, lambda_max (_lambda_max) or lambda_min (_lambda_min) with its I''kG / IrG in the fault; 0 at
    the terminals of a generator with a terminal-fed static exciter: "Synchronous machines [...] with terminal-fed static
    exciters do not contribute to Ik in the case of a short circuit at the terminals of the machine, but they
    contribute to Ik if there is an impedance between the terminals and the short-circuit location. A contribution is
    also given if, in case of a power station unit, the short circuit occurs on the high-voltage side of the unit
    transformer" (11.2.1.1); the interpretation: 11.2.1.2 says "take λmax = λmin in this case", and IEC 60909-0:2001,
    4.6.1.1, printed "take λmax = λmin = 0": no contribution, in both cases. Without static_exciter, not known at its
    terminals. In the minimum case a generator with ikp_ka (compound excitation) takes Formula (85), Ikmin = cmin Un /
    (sqrt(3) Zk), Zk with the generator's R_G + j X_dP (86): Ik,s / I''k,s = |Z_G + Z_N| / |Z_P + Z_N|, Z_N the
    impedance from its bus to the fault, (c + dV) / I''k,s. 0 of the asynchronous machines (11.2.2), 1 of the feeders
    (11.2.5).
    """
    kind = sources["kind"]
    factor = np.where((kind == MOTOR) | (kind == WIND), 0., 1.)[:, None] * np.ones(ratio.shape)
    why = np.full(len(kind), "", dtype=object)
    gen = np.flatnonzero(kind == GEN)
    if not len(gen):
        return factor, why
    r = ratio[gen]
    rotor = sources["rotor"][gen]
    known = rotor >= 0
    xdss, sin_phi = sources["xdss_pu"][gen][:, None], sources["sin_phi"][gen][:, None]
    if case == "max":
        u_fmax = np.where(known, U_FMAX[np.where(known, rotor, 0)], np.nan)[:, None]
        lam = _lambda_max(r, sources["xdsat_pu"][gen][:, None], xdss, sin_phi, u_fmax)
        why[gen] = sources["missing_lambda"][gen]
    else:
        xdsat = np.where(known, XDSAT_LAMBDA_MIN[np.where(known, rotor, 0)], np.nan)[:, None]
        lam = _lambda_min(r, xdss, sin_phi, xdsat)
        why[gen] = [", ".join(name for name in text.split(", ") if name != "xdsat_pu")
                    for text in sources["missing_lambda"][gen]]
    with np.errstate(divide="ignore", invalid="ignore"):
        kappa = lam / r
    if case == "min":
        z_p = sources["z_p"][gen]
        compound = np.isfinite(z_p)
        if compound.any():
            at = sources["bus"][gen[compound]]
            i = current[gen[compound]]
            with np.errstate(divide="ignore", invalid="ignore"):
                kappa[compound] = np.abs(c)[None, :] / np.abs(z_p[compound][:, None] * i + c[None, :] + dv[at, :])
            why[gen[compound]] = ""
    terminals = sources["bus"][gen][:, None] == group[None, :]
    static = sources["static"][gen][:, None]
    kappa = np.where(terminals & (static == 1), 0., np.where(terminals & np.isnan(static), np.nan, kappa))
    no_static = np.isnan(sources["static"][gen]) & terminals.any(axis=1)
    _add_why(why, gen[no_static], "static_exciter for Ik at its terminals")
    factor[gen] = kappa
    return factor, why


def _single_fed(topology, group, dv, sources, current, factor, parts, single, yf, yt):
    """
    The sum of factor times the current of each part of the network without the faulted bus and of each source at it,
    per unit (_calc_ib_ik), at the faults that are single; NaN at the others. By Kirchhoff these currents add up to
    I''k: every element that feeds the short circuit is a source element, and a shunt at the faulted bus carries none
    (its voltage is 0). Summed so, a fault whose factors are all 0 gives 0, not a rounding remainder of I''k.
    """
    # a source element without current (another island) does not count, whatever its factor
    factor = np.where(current == 0, 1., factor)
    n_sources = int(sources["source"].max(initial=0))
    weighted = np.zeros((n_sources + 1, len(group)), dtype=np.complex128)
    total = np.zeros((n_sources + 1, len(group)), dtype=np.complex128)
    np.add.at(weighted, sources["source"], factor * current)
    np.add.at(total, sources["source"], current)
    with np.errstate(divide="ignore", invalid="ignore"):
        source_factor = np.where(total != 0, weighted / total, 1.)
    rows, f, t = topology.branch_rows, topology.f, topology.t
    yff, yft = np.asarray(yf[rows, f]).ravel(), np.asarray(yf[rows, t]).ravel()
    ytf, ytt = np.asarray(yt[rows, f]).ravel(), np.asarray(yt[rows, t]).ravel()
    result = np.full(len(group), np.nan, dtype=np.complex128)
    for j in np.flatnonzero(single):
        k = group[j]
        starts, stops, source, rest_source = parts[j]
        here = sources["bus"] == k
        total_j = np.sum(factor[here, j] * current[here, j])
        branches = topology.incident[topology.incident_start[k]:topology.incident_start[k + 1]]
        if len(branches):
            from_k = f[branches] == k
            other = np.where(from_k, t[branches], f[branches])
            # the current into k from each branch: minus the current into the branch at k's end
            into_k = -np.where(from_k, yff[branches] * dv[k, j] + yft[branches] * dv[other, j],
                               ytf[branches] * dv[other, j] + ytt[branches] * dv[k, j])
            position = topology.disc[other]
            part = np.searchsorted(starts, position, side="right") - 1
            inside = (part >= 0) & (position < stops[np.maximum(part, 0)]) if len(starts) else \
                np.zeros(len(other), dtype=bool)
            part_source = np.where(inside, source[np.maximum(part, 0)] if len(starts) else 0, rest_source)
            # a part without a source carries no current (its voltages are 0), only a remainder of rounding
            part_factor = np.where(part_source > 0, source_factor[np.maximum(part_source, 0), j], 0.)
            total_j += np.sum(part_factor * into_k)
        result[j] = total_j
    return result


def _multiple_fed(dv, c, i_k, elements, factor):
    """Formula (77) of IEC 60909-0:2016 (_calc_ib_ik), per unit."""
    current = elements["current"]
    keep = (current == 0) | (factor == 1)
    with np.errstate(invalid="ignore"):
        term = np.where(keep, 0., elements["drop"] / c[None, :] * (1 - factor) * elements["transferred"])
    return i_k - term.sum(axis=0)


def _ib_without_asynchronous(net, ppci, group, sources, topology, notes):
    """
    IbM0 of the faults at group (Formula (90)): Ib "according to 9.1 without the influence of asynchronous
    motors/generators according to 7.1.2", on the network without the motors and the wind units with asynchronous
    generator, per unit. A fault in an island left without a source gives 0.
    """
    options = net._options
    asynchronous = np.isin(sources["kind"], (MOTOR, WIND))
    without = dict(sources)
    without.update({key: sources[key][~asynchronous] for key in ELEMENT_KEYS})
    ppci0 = {"bus": ppci["bus"].copy(), "branch": ppci["branch"], "baseMVA": ppci["baseMVA"], "internal": {}}
    y = sources["y"][asynchronous] * ppci["baseMVA"]
    np.add.at(ppci0["bus"][:, GS], sources["bus"][asynchronous], -y.real)
    np.add.at(ppci0["bus"][:, BS], sources["bus"][asynchronous], -y.imag)
    roots = np.unique(topology.root)
    roots = roots[~np.isin(roots, topology.root[without["bus"]])]
    # an island left without a source: an admittance to earth keeps the matrix solvable, and no result reads it
    ppci0["bus"][roots, GS] += ppci["baseMVA"]
    _calc_ybus(ppci0)
    c = ppci["bus"][group, C_MAX]
    z_fault = (options["r_fault_ohm"] + 1j * options["x_fault_ohm"]) / \
        (ppci["bus"][group, BASE_KV] ** 2 / ppci["baseMVA"])
    n_bus = ppci0["bus"].shape[0]
    if options["inverse_y"]:
        zbus = _inverse(ppci0["internal"]["Ybus"])
        i_k = c / (zbus[group, group] + z_fault)
        dv = -zbus[:, group] * i_k[None, :]
    else:
        solve = factorized(ppci0["internal"]["Ybus"].tocsc())
        dv = np.zeros((n_bus, len(group)), dtype=np.complex128)
        i_k = np.zeros(len(group), dtype=np.complex128)
        for j, k in enumerate(group):
            rhs = np.zeros(n_bus, dtype=np.complex128)
            rhs[k] = 1.
            column = solve(rhs)
            i_k[j] = c[j] / (column[k] + z_fault[j])
            dv[:, j] = -column * i_k[j]
    k_sg = ppci["bus"][group, K_SG]
    scale = np.where(np.isnan(k_sg), 1., ppci["bus"][group, V_G] / ppci["bus"][group, BASE_KV])
    elements = _element_currents(ppci0, group, without, dv, scale)
    single, parts = _classify(topology, group, _source_counts(topology, without))
    ib = _breaking_current(ppci0, topology, group, i_k, dv, c, without, elements, single, parts, options["tmin_s"],
                           notes, np.ones(len(group), dtype=bool))
    return np.where(np.isin(topology.root[group], roots), 0., ib)


def _note_missing(notes, sources, current, factor, why, nan):
    """
    Adds to notes the source elements whose factor is NaN in a fault whose result is NaN, with what they lack: the
    reasons of Ib and of Ik, each once.
    """
    lacking = np.isnan(factor) & (current != 0) & nan[None, :]
    for e in np.flatnonzero(lacking.any(axis=1)):
        said = notes.setdefault("missing", {}).setdefault("%s %s" % (sources["table"][e], sources["index"][e]), [])
        said.extend(text for text in why[e].split(", ") if text and text not in said)


def _not_held_names(sources, topology, faulted):
    """The sgen not held in the islands of the faulted buses."""
    inside = np.isin(topology.root[sources["not_held"]], topology.root[faulted])
    return [str(name) for name in sources["not_held_index"][inside]]


def _warn_ib_ik(notes):
    """One warning per calculation naming the sources whose missing data left Ib or Ik NaN, and one for the sgen."""
    missing = notes.get("missing", {})
    if missing:
        said = ["%s (%s)" % (name, ", ".join(texts)) if texts else name for name, texts in sorted(missing.items())]
        more = len(said) - NAMED_ELEMENTS
        logger.warning("Ib or Ik not computed where they need data that are missing: %s%s" % (
            "; ".join(said[:NAMED_ELEMENTS]), " and %d more" % more if more > 0 else ""))
    not_held = sorted(notes.get("not_held", ()))
    if not_held:
        more = len(not_held) - NAMED_ELEMENTS
        logger.warning("Ib and Ik not computed in the parts of the network with %s%s: the breaking and steady-state "
                       "currents of doubly fed and full size converter units are not held yet" % (
                           ", ".join(not_held[:NAMED_ELEMENTS]), " and %d more" % more if more > 0 else ""))
