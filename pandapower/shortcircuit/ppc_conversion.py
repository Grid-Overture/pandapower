# -*- coding: utf-8 -*-

# Copyright (c) 2016-2026 by University of Kassel and Fraunhofer Institute for Energy Economics
# and Energy System Technology (IEE), Kassel. All rights reserved.

from copy import deepcopy
import numpy as np
import pandas as pd

from pandapower.pd2ppc import _pd2ppc, _ppc2ppci
from pandapower.pd2ppc_zero import _earthed, _earthed_star_share, _neutral_per_winding, _ohm, _trafo3w_windings, \
    EARTHED_STAR, DELTA, ZIGZAG
from pandapower.auxiliary import _add_auxiliary_elements, _sum_by_group
from pandapower.build_branch import get_trafo_values, _transformer_correction_factor, _generator_correction_factor, \
    _power_station_units, _calculate_sc_voltages_of_equivalent_transformers_zero_sequence, ZERO_SEQUENCE_COLUMNS
from pandapower.build_bus import _add_admittance_at_fc, _is_low_voltage, _keep_sc_admittance
from pandapower.pypower.idx_bus import GS, BS, BASE_KV, BUS_TYPE, NONE
from pandapower.pypower.idx_brch import BR_X, BR_R, T_BUS, F_BUS, BR_STATUS
from pandapower.pypower.idx_bus_sc import C_MAX, K_G, K_SG, V_G, \
    PS_TRAFO_IX, GS_P, BS_P, GS_GEN, BS_GEN, GS_IN, BS_IN, GS_P_IN, BS_P_IN, GS_GEN2, BS_GEN2, GS_IN2, BS_IN2, \
    GS_WD, BS_WD, KAPPA_WD, GS_SGEN2, BS_SGEN2
from pandapower.pypower.idx_brch_sc import K_T, K_ST

import logging

logger = logging.getLogger(__name__)


def _get_is_ppci_bus(net, bus):
    is_bus = bus[np.isin(bus, net._is_elements_final["bus_is_idx"])]
    ppci_bus = np.unique(net._pd2ppc_lookups["bus"][is_bus])
    return ppci_bus


def _init_ppc(net):
    _check_sc_data_integrity(net)
    _add_auxiliary_elements(net)
    gen_left_out, gen_left_out_notes = _left_out(net, "gen")
    sgen_left_out, sgen_left_out_notes = _left_out(net, "sgen")
    net._options["left_out"] = {"gen": gen_left_out, "sgen": sgen_left_out}
    ppc, _ = _pd2ppc(net)

    # Init the required columns to nan
    ppc["bus"][:, [K_G, K_SG, V_G, PS_TRAFO_IX, GS_P, BS_P, GS_GEN, BS_GEN,
                   GS_IN, BS_IN, GS_P_IN, BS_P_IN]] = np.nan
    ppc["branch"][:, [K_T, K_ST]] = np.nan

    # Add parameter K into ppc
    _add_kt(net, ppc)
    _add_gen_sc_z_kg_ks(net, ppc)
    ppc["gen_notes"] = np.where(gen_left_out, gen_left_out_notes, ppc.get("gen_notes", ""))
    sgen_missing = _missing_sgen_data(net)
    z1_sgen = _add_sgen_sc_z(net, ppc, sgen_missing)
    ppc["sgen_notes"] = np.where(sgen_left_out, sgen_left_out_notes,
                                 _add_sgen_negative_sequence(net, ppc, sgen_missing, z1_sgen))
    _add_ward_sc_z(net, ppc)

    ppci = _ppc2ppci(ppc, net)
    ppci["internal"]["sgen_missing"] = sgen_missing

    return ppc, ppci

def _left_out(net, table):
    """
    Whether each row of net.gen or net.sgen (table) is left out of the calculation, as if out of service, for a negative
    r2_ohm or x2_ohm, and a text naming the values, "" where there are none. A warning names the elements in service
    left out.
    """
    element = net[table]
    said = [["%s %g" % (c, v) for c, v in zip(("r2_ohm", "x2_ohm"), values) if v < 0]
            for values in zip(_column(element, "r2_ohm"), _column(element, "x2_ohm"))]
    if net._options["fault"] == "3ph" or (table == "sgen" and net._options["case"] == "min"):
        said = [[]] * len(element)  # Z(2) takes no part in it
    left_out = np.array([bool(s) for s in said], dtype=bool)
    text = "left out of the calculation, negative %s"
    notes = np.array([text % ", ".join(s) if s else "" for s in said], dtype=object)
    warned = ["%s %s: %s" % (table, element.index[k], notes[k])
              for k in np.flatnonzero(left_out & element.in_service.values.astype(bool))]
    if warned:
        more = len(warned) - NAMED_ELEMENTS
        logger.warning(" | ".join(warned[:NAMED_ELEMENTS]) + (" and %d more" % more if more > 0 else ""))
    return left_out, notes


def _check_sc_data_integrity(net):
    if not net.gen.empty:
        for col in ("power_station_trafo", "pg_percent", "cos_phi"):
            if col not in net.gen.columns:
                net.gen[col] = np.nan

    if not net.trafo.empty:
        for col in ("power_station_unit", "pt_percent",):
            if col not in net.trafo.columns:
                net.trafo[col] = np.nan

        for col in ("oltc", ):
            if col not in net.trafo.columns:
                net.trafo[col] = False


def _column(df, name, dtype=np.float64):
    """A column of df as an array, NaN where absent."""
    if name not in df.columns:
        return np.full(len(df), np.nan)
    return pd.to_numeric(df[name], errors="coerce").to_numpy(dtype=dtype, na_value=np.nan)


# the admittance (MW at 1 pu) of a generator whose Z(2) is zero: every other one at its bus is lost in its rounding
SHORTED = 1e20
# the elements named in full by _missing_zero_sequence_data; the others are counted
NAMED_ELEMENTS = 10
# trafo vector groups without a zero-sequence path, which need no zero-sequence data
OPEN_VECTOR_GROUPS = ("yy", "yd", "dy", "dd")


def _missing_zero_sequence_data(net, ppc):
    """
    The elements in service at an energized bus (a trafo3w: with its star point energized, from any
    side; a line, impedance or trafo: a branch of the calculation, see _energized_branches) whose
    zero-sequence data, needed for the faults to earth, are missing (a column absent or NaN) or give a
    zero-sequence impedance of zero, as a text "line 3 (r0_ohm_per_km, x0_ohm_per_km: zero); ext_grid 0
    (x0x_max: missing)"; "" where there are none. The zero-sequence admittance matrix cannot hold a
    branch or an admittance to earth of no impedance, nor a NaN. The data of an element that carries
    nothing are not needed.
    """
    case = net._options["case"]
    energized = net._is_elements_final["bus_is_idx"]
    found = []

    def check(table, at, columns, rows=None, zero=None, zero_columns=None):
        # at: the column of the bus that has to be energized, None where rows says it
        # columns: the columns every row needs, or a function of the row giving them
        df = net[table]
        if not len(df):
            return
        selected = df.in_service.values.astype(bool)
        if at is not None:
            selected = selected & np.isin(df[at].values, energized)
        if rows is not None:
            selected &= rows
        for k in np.flatnonzero(selected):
            needed = columns(k) if callable(columns) else columns
            absent = [c for c in needed if c not in df.columns or pd.isna(df[c].values[k])]
            if absent:
                found.append("%s %s (%s: missing)" % (table, df.index[k], ", ".join(absent)))
            elif zero is not None and zero(k):
                found.append("%s %s (%s: zero)" % (table, df.index[k], ", ".join(zero_columns(k))))

    def column(table, name, default=np.nan):
        df = net[table]
        return df[name].values.astype(float) if name in df.columns else np.full(len(df), default)

    def vector_groups(table):
        df = net[table]
        groups = df.vector_group.values if "vector_group" in df.columns else np.full(len(df), np.nan)
        return np.array([g.lower() if isinstance(g, str) else "" for g in groups])

    line_r0, line_x0 = column("line", "r0_ohm_per_km"), column("line", "x0_ohm_per_km")
    check("line", None, ZERO_SEQUENCE_COLUMNS["line"], rows=_energized_branches(net, ppc, "line"),
          zero=lambda k: line_r0[k] == 0 and line_x0[k] == 0,
          zero_columns=lambda k: ["r0_ohm_per_km", "x0_ohm_per_km"])

    impedance = {c: column("impedance", c) for c in ("rft0_pu", "xft0_pu", "rtf0_pu", "xtf0_pu")}
    check("impedance", None, ZERO_SEQUENCE_COLUMNS["impedance"], rows=_energized_branches(net, ppc, "impedance"),
          zero=lambda k: (impedance["rft0_pu"][k] == 0 and impedance["xft0_pu"][k] == 0) or
          (impedance["rtf0_pu"][k] == 0 and impedance["xtf0_pu"][k] == 0),
          zero_columns=lambda k: ["rft0_pu", "xft0_pu"] if impedance["rft0_pu"][k] == impedance["xft0_pu"][k] == 0
          else ["rtf0_pu", "xtf0_pu"])

    groups = vector_groups("trafo")
    trafo_limits = _trafo_zero_limits(net, groups)
    check("trafo", None, lambda k: ["vector_group"] if groups[k] in ("", *OPEN_VECTOR_GROUPS) else
          ZERO_SEQUENCE_COLUMNS["trafo"], rows=_energized_branches(net, ppc, "trafo"),
          zero=lambda k: k in trafo_limits, zero_columns=lambda k: trafo_limits[k])

    # a trafo3w with an earthed winding needs its zero-sequence pairs, and a star leg of zero impedance on an
    # earthed or delta winding is refused; one with a zigzag winding is not held (_zero_sequence_not_held)
    groups3w = vector_groups("trafo3w")
    windings3w = [_trafo3w_windings(g) for g in groups3w]
    zigzag3w = np.array([w is not None and ZIGZAG in w for w in windings3w], dtype=bool)
    earthed3w = [w is not None and EARTHED_STAR in w for w in windings3w]
    pairs3w = ["vk%s0_%s_percent" % (r, s) for r in ("", "r") for s in ("hv", "mv", "lv")]
    zero_legs3w = _trafo3w_zero_legs(net) if any(earthed3w) else None

    def zero_windings3w(k):
        return [side for w, side in enumerate(("hv", "mv", "lv"))
                if windings3w[k][w] in (EARTHED_STAR, DELTA) and zero_legs3w[w, k]]

    check("trafo3w", None, lambda k: ["vector_group"] + pairs3w if earthed3w[k] or (
        windings3w[k] is None and not set(groups3w[k]) <= set("dy")) else ["vector_group"],
          rows=_energized_stars(net, ppc) & ~zigzag3w, zero=lambda k: earthed3w[k] and bool(zero_windings3w(k)),
          zero_columns=lambda k: ["vk0 and vkr0 of the %s winding" % " and ".join(zero_windings3w(k))])

    x0x = column("ext_grid", "x0x_%s" % case)
    check("ext_grid", "bus", ["x0x_%s" % case, "r0x0_%s" % case], zero=lambda k: x0x[k] == 0,
          zero_columns=lambda k: ["x0x_%s" % case])

    if len(net.gen) and "earthed" in net.gen.columns:
        r0, x0 = column("gen", "r0_ohm"), column("gen", "x0_ohm")
        rn, xn = np.nan_to_num(column("gen", "rn_ohm")), np.nan_to_num(column("gen", "xn_ohm"))
        check("gen", "bus", ["r0_ohm", "x0_ohm"], rows=_earthed(net.gen) & ~net._options["left_out"]["gen"],
              zero=lambda k: r0[k] == 0 and x0[k] == 0 and rn[k] == 0 and xn[k] == 0,
              zero_columns=lambda k: ["r0_ohm", "x0_ohm", "rn_ohm", "xn_ohm"])

    rn, xn = column("shunt", "rn_ohm"), column("shunt", "xn_ohm")
    check("shunt", "bus", [], rows=~(np.isnan(rn) & np.isnan(xn)),
          zero=lambda k: np.nan_to_num(rn[k]) == 0 and np.nan_to_num(xn[k]) == 0,
          zero_columns=lambda k: ["rn_ohm", "xn_ohm"])

    more = len(found) - NAMED_ELEMENTS
    return "; ".join(found[:NAMED_ELEMENTS]) + (" and %d more" % more if more > 0 else "")


def _missing_sgen_data(net):
    """
    For each row of net.sgen the short-circuit data it lacks, as a text "sgen 3 (rx: missing; lrc_pu: zero)", "" where
    nothing: a column absent or NaN, or 0 where that gives no impedance. They are the data the case reads, of the sgen
    in service at an energized bus:

        generator_type "async", case "max": sn_mva, lrc_pu, rx
        generator_type "async_doubly_fed", case "max": max_ik_ka, kappa, rx
        current_source, case "max" or use_pre_fault_voltage: sn_mva, k (in an unbalanced fault k_2ph or k_1ph
            instead, where given: _source_current_factor), with use_pre_fault_voltage kappa, and
            current_angle_degree where the column exists; 0 is a value of each

    With use_pre_fault_voltage a k of NaN is no missing one: the current is the limit kappa.

    An sgen named here is left out of the network, so that the parts of it nothing joins to the sgen can be solved;
    the faults of its own island need its data, and are not computed (calc_sc._faults_to_solve).
    """
    sgen = net.sgen
    found = np.full(len(sgen), "", dtype=object)
    type_c = net._options["use_pre_fault_voltage"]
    maximum = net._options["case"] == "max"
    energized = net._is_elements_final["sgen"]
    if not (maximum or type_c) or not np.any(energized):
        return found
    needed, not_zero = {}, {}  # column -> the rows that need it, and those that need it other than 0

    def need(rows, columns, columns_not_zero=()):
        for column in (*columns, *columns_not_zero):
            needed[column] = needed.get(column, False) | rows
        for column in columns_not_zero:
            not_zero[column] = not_zero.get(column, False) | rows

    if maximum and "generator_type" in sgen.columns:
        need(energized & (sgen.generator_type == "async").values, ["rx"], ["sn_mva", "lrc_pu"])
        need(energized & (sgen.generator_type == "async_doubly_fed").values, ["rx"], ["max_ik_ka", "kappa"])
    if "current_source" not in sgen.columns:
        need(energized, ["current_source"])
    else:
        columns = ["sn_mva"]
        if not type_c or "k" not in sgen.columns:
            columns.append("k")
        if type_c:
            columns.append("kappa")
        if _source_angles(net) is not None:
            columns.append("current_angle_degree")
        need(_current_sources(net, energized), columns)

    missing, zero = {}, {}
    for column, rows in needed.items():
        values = _source_current_factor(net)[0] if column == "k" else _column(sgen, column)
        missing[column] = rows & np.isnan(values)
        zero[column] = not_zero.get(column, False) & (values == 0)
    for k in np.flatnonzero(np.any([*missing.values(), *zero.values()], axis=0)):
        said = ["%s: %s" % (", ".join(columns), what) for what, lacking in (("missing", missing), ("zero", zero))
                if (columns := [column for column in lacking if lacking[column][k]])]
        found[k] = "sgen %s (%s)" % (sgen.index[k], "; ".join(said))
    return found


def _current_sources(net, rows):
    """Which of the given rows of net.sgen (a mask) are current sources; all of them where the flags are all NaN."""
    current_source = net.sgen.current_source
    if np.all(current_source.values):
        return rows
    return pd.Series(rows & current_source).fillna(False).to_numpy(dtype=bool)


def _source_current_factor(net):
    """
    For each row of net.sgen its source current over its rated current in the fault, and the column of net.sgen that
    is missing where k, that of the three-phase fault, takes its place ("" elsewhere).

    k_2ph is I(1)sk2PF (IEC 60909-0:2016, 3.26: "in case of a line-to-line short circuit or a line-to-line short
    circuit with earth connection") and k_1ph is I(1)sk1PF (3.27: "in case of a line-to-earth short-circuit"), both of
    the positive-sequence system.

    Interpretation: "The source current depends on the type of short circuit and has to be provided by the
    manufacturer." (6.9) gives nothing to take without it. There it is k, on the high side of a maximum current where k
    is the converter's current limit.
    """
    k = _column(net.sgen, "k")
    column = {"2ph": "k_2ph", "2ph-e": "k_2ph", "1ph": "k_1ph"}.get(net._options["fault"])
    if column is None or net._options["use_pre_fault_voltage"]:
        return k, np.full(len(k), "", dtype=object)
    given = _column(net.sgen, column)
    missing = np.isnan(given)
    return np.where(missing, k, given), np.where(missing, column, "").astype(object)


def _source_angles(net):
    """
    current_angle_degree of each row of net.sgen, the angle of its source current in the positive sequence, referred to
    the equivalent voltage source; None without the column. It counts in every fault.
    """
    return _column(net.sgen, "current_angle_degree") if "current_angle_degree" in net.sgen.columns else None


def _named_sgens(texts):
    """The texts of _missing_sgen_data in one, the first NAMED_ELEMENTS in full."""
    more = len(texts) - NAMED_ELEMENTS
    return "; ".join(texts[:NAMED_ELEMENTS]) + (" and %d more" % more if more > 0 else "")


def _trafo_zero_limits(net, groups):
    """
    {row of net.trafo: the columns to name} of the transformers whose magnetizing data leave an earthed winding with
    no impedance to earth. In the T model of the zero sequence (_add_trafo_sc_impedance_zero) si0_hv_partial of 0 or
    1 gives the hv or the lv leg no leakage, and so no impedance where its winding has no neutral impedance, and
    mag0_percent of 0 the star point's none: each alone is a network like any other, both together earth the winding
    solidly. A zigzag hv winding has its leg alone, and a ZNyn's star the other two. The leakage in the leg of a YNy's
    or a Yyn's star is that of trafo_zero_leakage (_earthed_star_share): with "whole" none is left without, and with
    "bounds" si0_hv_partial has no part in it and is not named.
    """
    trafo = net.trafo
    if "mag0_percent" not in trafo.columns or "si0_hv_partial" not in trafo.columns:
        return {}
    no_mag = trafo.mag0_percent.values.astype(float) == 0
    si0 = trafo.si0_hv_partial.values.astype(float).copy()
    by_option = np.zeros(len(trafo), dtype=bool)
    if net._options["trafo_zero_leakage"] != "split":
        for group in ("yny", "yyn"):
            rows = groups == group
            share = _earthed_star_share(net, group, si0[rows])
            si0[rows] = share if group == "yny" else 1 - share
            by_option |= rows
    at_limit = (si0 == 0) | (no_mag & (si0 == 1))
    for group in np.unique(groups[at_limit]):
        rows = np.flatnonzero(at_limit & (groups == group))
        # not at the limit where the winding whose leg has no leakage has a neutral impedance
        hv, lv = _neutral_per_winding(trafo.iloc[rows], group)
        at_limit[rows] = np.where(si0[rows] == 0, hv, lv) == 0
    found = {}
    for k in np.flatnonzero(at_limit):
        named = ["mag0_percent", "si0_hv_partial"] if si0[k] == 0 and not by_option[k] else ["mag0_percent"]
        if groups[k] in ("znyn", "znd", "zny", "zd"):
            if si0[k] == 0:
                found[k] = ["si0_hv_partial"]
            elif groups[k] == "znyn":
                found[k] = named
        # the star point earthed (mag0_percent 0) leaves a Dyn's, YNd's, Yyn's or YNy's earthed winding its own leg
        # alone, whatever the other winding's: noted where that leg has no impedance, in both trafo_model
        elif no_mag[k] and (groups[k] == "ynyn" or (groups[k] == "yzn" and si0[k] == 1) or
                            (groups[k] in ("ynd", "yny") and si0[k] == 0) or
                            (groups[k] in ("dyn", "yyn") and si0[k] == 1)):
            found[k] = named
    return found


def _energized_branches(net, ppc, table):
    """
    Whether each element of a branch table (line, impedance or trafo) is a branch of the calculation: in
    service and energized at both ends, an end behind an open switch, or a line's at a bus out of service,
    being its auxiliary bus.
    """
    if not len(net[table]):
        return np.zeros(0, dtype=bool)
    f, t = net["_pd2ppc_lookups"]["branch"][table]
    branch = ppc["branch"][f:t].real
    ends = ppc["bus"][branch[:, [F_BUS, T_BUS]].astype(np.int64), BUS_TYPE]
    return (branch[:, BR_STATUS] == 1) & np.all(ends != NONE, axis=1)


def _energized_stars(net, ppc):
    """
    Whether each trafo3w's star point is energized: from any of its sides, whatever its hv bus is (out of
    service, or behind an open switch).
    """
    if not len(net.trafo3w):
        return np.zeros(0, dtype=bool)
    stars = net["_pd2ppc_lookups"]["bus"][net["_pd2ppc_lookups"]["aux"]["trafo3w"]]
    return ppc["bus"][stars, BUS_TYPE] != NONE


def _trafo3w_zero_legs(net):
    """
    Whether each star leg of each trafo3w (rows hv, mv, lv) has a zero-sequence impedance of zero, K_T in, as
    the zero sequence builds them; False where its data are missing.
    """
    legs = {}
    with np.errstate(invalid="ignore"):
        _calculate_sc_voltages_of_equivalent_transformers_zero_sequence(
            net.trafo3w, legs, net._options["case"], _power_station_units(net)[2]["trafo3w"])
    return np.array([legs["vk0_percent"][side] == 0 for side in ("hv", "mv", "lv")])


def _zero_sequence_not_held(net, ppc):
    """
    The energized elements in service whose zero sequence the short circuit does not hold yet, as a text
    "trafo3w 2 (vector_group: a zigzag winding)"; "" where there are none. A trafo3w with a zigzag winding is
    one, where its star point is energized.
    """
    t3 = net.trafo3w
    if not len(t3) or "vector_group" not in t3.columns:
        return ""
    selected = t3.in_service.values.astype(bool) & _energized_stars(net, ppc)
    found = ["trafo3w %s (vector_group: a zigzag winding)" % t3.index[k] for k in np.flatnonzero(selected)
             if ZIGZAG in (_trafo3w_windings(t3.vector_group.values[k]) or ())]
    more = len(found) - NAMED_ELEMENTS
    return "; ".join(found[:NAMED_ELEMENTS]) + (" and %d more" % more if more > 0 else "")


def _add_kt(net, ppc):
    bus_lookup = net["_pd2ppc_lookups"]["bus"]
    branch = ppc["branch"]
    # "trafo/trafo3w" are already corrected in pd2ppc, write parameter kt for trafo
    if not net.trafo.empty:
        f, t = net["_pd2ppc_lookups"]["branch"]["trafo"]
        trafo_df = net["trafo"]
        cmax = ppc["bus"][bus_lookup[get_trafo_values(trafo_df, "lv_bus")], C_MAX]
        case = net._options["case"] if net._options.get("mode", "") == "sc" else None
        without_kt = _power_station_units(net)[2]["trafo"]
        kt = _transformer_correction_factor(without_kt, trafo_df.vk_percent, trafo_df.vkr_percent, trafo_df.sn_mva, cmax, case)
        branch[f:t, K_T] = kt


def _add_ward_sc_z(net, ppc):
    for element in ("ward", "xward"):
        ward = net[element][net._is_elements_final[element]]
        if len(ward) == 0:
            continue

        ward_buses = ward.bus.values
        bus_lookup = net["_pd2ppc_lookups"]["bus"]
        ward_buses_ppc = bus_lookup[ward_buses]

        y_ward_pu = (ward["pz_mw"].values + ward["qz_mvar"].values * 1j)
        # how to calculate r and x in Ohm:
        # z_ward_pu = 1/y_ward_pu
        # vn_net = net.bus.loc[ward_buses, "vn_kv"].values
        # z_base_ohm = (vn_net ** 2)# / base_sn_mva)
        # z_ward_ohm = z_ward_pu * z_base_ohm

        buses, gs, bs = _sum_by_group(ward_buses_ppc, y_ward_pu.real, y_ward_pu.imag)
        ppc["bus"][buses, GS] += gs
        ppc["bus"][buses, BS] += bs
        _keep_sc_admittance(ppc, element, ward.index, y_ward_pu)
        _add_admittance_at_fc(ppc, ward_buses_ppc, y_ward_pu)


def _add_sgen_sc_z(net, ppc, sgen_missing):
    """
    The admittances to earth of the asynchronous sgens. Returns the positive-sequence impedance in ohm of each row of
    net.sgen, infinite where it has none: "The positive-sequence shunt impedance ZPF is assumed to be infinite." (full
    size converters, IEC 60909-0:2016, 6.9).
    """
    z1_ohm = np.full(len(net.sgen), np.inf, dtype=np.complex128)
    # implement wind power station unit
    # implement doubly fed asynchronous generator
    # todo: what is this "_is_elements_final" thing?
    # sgen_wd = net.sgen.loc[net._is_elements_final["sgen"] & (net.sgen.generator_type=="async_doubly_fed")]
    # in the minimum case "Contributions of wind power stations units shall be neglected." (IEC 60909-0:2016, 7.1.2)
    if net._options["case"] == "min" or len(net.sgen) == 0 or "generator_type" not in net.sgen.columns:
        return z1_ohm

    # one whose data are missing (_missing_sgen_data) or not allowed (_left_out) is left out
    complete = (sgen_missing == "") & ~net._options["left_out"]["sgen"]
    doubly_fed = complete & net.sgen.in_service & (net.sgen.generator_type=="async_doubly_fed")
    sgen_wd = net.sgen.loc[doubly_fed]
    if len(sgen_wd) > 0:
        sgen_buses = sgen_wd.bus.values
        sgen_buses_ppc = net["_pd2ppc_lookups"]["bus"][sgen_buses]

        vn_net = net.bus.loc[sgen_buses, "vn_kv"].values
        base_z_ohm = vn_net ** 2 # / net.sn_mva  # by logic it must by divided by sn_mva, but why is it wrong?

        # create_sgen writes these columns only where given: one absent is a column of NaN
        kappa, max_ik_ka, rx = (_column(sgen_wd, column) for column in ("kappa", "max_ik_ka", "rx"))
        z_wd_ohm = np.sqrt(2) * kappa * net.bus.loc[sgen_buses, "vn_kv"].values / (np.sqrt(3) * max_ik_ka)
        z_wd_complex_ohm = (rx + 1j) * z_wd_ohm / (np.sqrt(1+rx**2))
        z1_ohm[doubly_fed.values] = z_wd_complex_ohm
        z_wd_complex_pu = z_wd_complex_ohm / base_z_ohm
        y_wd_pu = 1 / z_wd_complex_pu

        bus_idx, sgen_gs, sgen_bs = _sum_by_group(sgen_buses_ppc, y_wd_pu.real, y_wd_pu.imag)
        ppc['bus'][bus_idx, GS] += sgen_gs
        ppc['bus'][bus_idx, BS] += sgen_bs
        _add_admittance_at_fc(ppc, sgen_buses_ppc, y_wd_pu)

        # kappa of a fault these units alone feed (kappa._fed_by_doubly_fed_units_alone): their peak currents add up
        # (IEC 60909-0:2016, formula (59)), each kappa weighted by its unit's current
        bus_idx, kappa_y, y_abs = _sum_by_group(sgen_buses_ppc, kappa * np.abs(y_wd_pu), np.abs(y_wd_pu))
        ppc['bus'][bus_idx, KAPPA_WD] = kappa_y / y_abs
        ppc['bus'][bus_idx, GS_WD] = sgen_gs
        ppc['bus'][bus_idx, BS_WD] = sgen_bs

    asynchronous = complete & net.sgen.in_service & (net.sgen.generator_type=="async")
    sgen_g = net.sgen.loc[asynchronous]
    if len(sgen_g) > 0:
        sgen_buses = sgen_g.bus.values
        sgen_buses_ppc = net["_pd2ppc_lookups"]["bus"][sgen_buses]

        vn_net = net.bus.loc[sgen_buses, "vn_kv"].values
        base_z_ohm = vn_net ** 2 # / net.sn_mva  # by logic it must by divided by sn_mva, but why is it wrong?

        sn_mva, lrc_pu, rx = (_column(sgen_g, column) for column in ("sn_mva", "lrc_pu", "rx"))
        z_g_ohm = 1 / lrc_pu * np.square(vn_net) / sn_mva
        z_g_complex_ohm = (rx + 1j) * z_g_ohm / (np.sqrt(1 + np.square(rx)))
        z1_ohm[asynchronous.values] = z_g_complex_ohm
        z_g_complex_pu = z_g_complex_ohm / base_z_ohm
        y_g_pu = 1 / z_g_complex_pu

        bus_idx, sgen_gs, sgen_bs = _sum_by_group(sgen_buses_ppc, y_g_pu.real, y_g_pu.imag)
        ppc['bus'][bus_idx, GS] += sgen_gs
        ppc['bus'][bus_idx, BS] += sgen_bs
        _keep_sc_admittance(ppc, "sgen", sgen_g.index, y_g_pu)
        _add_admittance_at_fc(ppc, sgen_buses_ppc, y_g_pu)
    return z1_ohm


def _add_sgen_negative_sequence(net, ppc, sgen_missing, z1_ohm):
    """
    In an unbalanced fault, what the Z(2) of the sgens (r2_ohm + j x2_ohm, in ohm at their bus) changes at each bus, Y(2)
    less the Y(1) of z1_ohm (_add_sgen_sc_z), into GS_SGEN2 and BS_SGEN2; and for each row of net.sgen a text, "" where
    there is nothing to say: which data of the fault are missing and what is taken instead.

    "In case of unbalanced short circuits the negative-sequence impedances Z(2)PF depend on the design and control
    strategies, the values are given by the manufacturer." (full size converters, IEC 60909-0:2016, 6.9); "In case of
    unbalanced short-circuits, Z(2)WD depends on the design and control strategies" (doubly fed units, 6.8.3). Zero and
    infinite values are taken as given; a unit with a negative one is not here (_left_out).

    Of a unit with a Z(1), a value missing is that of the positive sequence: "If Z(2) is not known for the calculation
    of the initial symmetrical short-circuit current, it is allowed to take Z(2) = Z(1)." (7.1.1). For units with
    asynchronous generator that is the standard's own value, "Z(2)WA/ZWA = 1 can be used" (6.8.2), and not noted.

    Interpretations, of a unit without one (a full size converter): with neither value its Z(2) is infinite, as the next
    edition has it: "The positive-sequence shunt impedance ZPC and the negative-sequence impedance Z(2)PC are assumed to
    be infinite." (IEC 60909-0:2026, 6.11.5); with one of them the other is zero, so that the value given counts:
    x2_ohm alone is a pure reactance, r2_ohm alone a pure resistance.
    """
    notes = np.full(len(net.sgen), "", dtype=object)
    ppc["bus"][:, [GS_SGEN2, BS_SGEN2]] = 0.
    complete = net._is_elements_final["sgen"] & (sgen_missing == "")
    if net._options["fault"] == "3ph" or net._options["case"] == "min" or not np.any(complete):
        return notes
    has_z1 = np.isfinite(z1_ohm)
    source = _current_sources(net, complete)
    r2_ohm, x2_ohm = _column(net.sgen, "r2_ohm"), _column(net.sgen, "x2_ohm")
    no_r2, no_x2 = np.isnan(r2_ohm), np.isnan(x2_ohm)

    _, missing_k = _source_current_factor(net)
    asynchronous = np.zeros(len(net.sgen), dtype=bool)
    if "generator_type" in net.sgen.columns:
        asynchronous = net.sgen.generator_type.isin(["async"]).values  # False for pd.NA too
    for k in np.flatnonzero(complete & (source | has_z1)):
        said = []
        if source[k] and missing_k[k]:
            said.append("source current with the three-phase k: %s missing" % missing_k[k])
        missing = ["%s missing" % c for c, no in (("r2_ohm", no_r2[k]), ("x2_ohm", no_x2[k])) if no]
        if missing and not (asynchronous[k] and len(missing) == 2):
            taken = "with the positive-sequence value" if has_z1[k] else "infinite" if len(missing) == 2 else "with zero"
            said.append("Z(2) %s: %s" % (taken, ", ".join(missing)))
        notes[k] = "; ".join(said)

    rows = np.flatnonzero(complete & (source | has_z1) & ~(no_r2 & no_x2))
    if len(rows):
        z1 = z1_ohm[rows]
        r2 = np.where(no_r2[rows], np.where(has_z1[rows], z1.real, 0.), r2_ohm[rows])
        x2 = np.where(no_x2[rows], np.where(has_z1[rows], z1.imag, 0.), x2_ohm[rows])
        base_z_ohm = net.bus.loc[net.sgen.bus.values[rows], "vn_kv"].values ** 2
        y1 = np.zeros(len(rows), dtype=np.complex128)
        y1[has_z1[rows]] = 1 / (z1 / base_z_ohm)[has_z1[rows]]
        change = _negative_sequence_admittance(r2, x2, base_z_ohm, 1.) - y1
        buses, gs, bs = _sum_with_shorted(net["_pd2ppc_lookups"]["bus"][net.sgen.bus.values[rows]], change)
        ppc["bus"][buses, GS_SGEN2] = gs
        ppc["bus"][buses, BS_SGEN2] = bs
    return notes


def _power_station_notes(net, unit, why, no_kg):
    """
    For each row of net.gen a text, "" where there is nothing to say, and a warning with them: the generators of a
    power station unit corrected with the factor of the equivalent generator, those whose marked transformer forms no
    unit with them (why, of _power_station_units) and those without K_G (no_kg).
    """
    notes = why.copy()
    refused = (why != "") & (unit < 0)
    notes[refused] = ["no power station unit, K_G and K_T apart: %s" % text for text in why[refused]]
    if net._options["case"] == "max":
        rows = np.flatnonzero(unit >= 0)
        rows = rows[np.argsort(unit[rows], kind="stable")]
        for of_unit in np.split(rows, np.flatnonzero(np.diff(unit[rows])) + 1):
            if len(of_unit) > 1:
                names = ", ".join(str(name) for name in np.sort(net.gen.index.values[of_unit]))
                notes[of_unit] = ["power station unit of trafo %s: factor of the equivalent generator of gen %s (not a "
                                  "rule of IEC 60909-0)%s" % (net.trafo.index[unit[of_unit[0]]], names,
                                                              "; " + text if text else "") for text in why[of_unit]]
        notes[no_kg] = [(text + "; " if text else "") + "not corrected, its K_G needs cos_phi" for text in notes[no_kg]]
    said = list(dict.fromkeys("gen %s: %s" % (name, text) for name, text in zip(net.gen.index, notes) if text))
    if said:
        more = len(said) - NAMED_ELEMENTS
        logger.warning("correction factors of the generators: %s%s" % (
            " | ".join(said[:NAMED_ELEMENTS]), " and %d more" % more if more > 0 else ""))
    return notes


def _negative_sequence_of_generators(net, gen, r_gen, x_gen):
    """
    R(2)G and X(2)G of the generators in ohm, without correction factor (IEC 60909-0:2016, 6.6.1, formula (19)), and
    for each row of net.gen a text saying which of the two are missing (a column absent or NaN) and took the
    positive-sequence value, R_G (r_gen) or X''d (x_gen), "" where none and in "3ph". Zero and infinite values are taken
    as given (_negative_sequence_admittance); a generator with a negative one is not here (_left_out).

    "If X''q is not known, it is allowed to take X(2)G = X''d." (6.6.1); "If Z(2) is not known for the calculation of
    the initial symmetrical short-circuit current, it is allowed to take Z(2) = Z(1)." (7.1.1)

    Interpretation of the standard: without r2_ohm, R(2)G is R_G also where x2_ohm is given, as IEC TR 60909-4:2021,
    4.4.1, writes the negative-sequence impedance of a power station unit, with R_G + jX(2)G.
    """
    values, said = [], [[] for _ in range(len(gen))]
    for column, positive in (("r2_ohm", r_gen), ("x2_ohm", x_gen)):
        given = _column(gen, column)
        missing = np.isnan(given)
        values.append(np.where(missing, positive, given))
        for k in np.flatnonzero(missing):
            said[k].append("%s missing" % column)
    notes = np.full(len(net.gen), "", dtype=object)
    if net._options["fault"] != "3ph":
        notes[net._is_elements_final["gen"]] = [
            "Z(2) with the positive-sequence value: %s" % ", ".join(s) if s else "" for s in said]
    return *values, notes


def _negative_sequence_admittance(r2_ohm, x2_ohm, base_z_ohm, kg):
    """
    1 / (kg Z(2)) per unit of a generator, or of an sgen with kg 1, and its limits: 0 where R(2) or X(2) is infinite (it
    is open in the negative sequence), SHORTED where both are zero (it holds its bus at no negative-sequence voltage).
    """
    with np.errstate(divide="ignore", invalid="ignore"):
        # as Z(1)G is written: the same impedance gives the same admittance to the last digit
        y2 = 1 / ((r2_ohm + x2_ohm * 1j) / base_z_ohm * kg)
    y2[np.isinf(r2_ohm) | np.isinf(x2_ohm)] = 0.
    y2[(r2_ohm == 0) & (x2_ohm == 0)] = SHORTED
    return y2


def _sum_with_shorted(at, y):
    """
    The buses of at, and the real and the imaginary part of the sum of the admittances y at each. _sum_by_group takes
    differences of a cumulative sum, where a SHORTED one would wipe out those of every later bus: these are added apart.
    """
    shorted = np.abs(y) > SHORTED / 1e3
    others = np.where(shorted, 0., y)
    buses, g, b = _sum_by_group(at, others.real, others.imag)
    if np.any(shorted):
        np.add.at(g, np.searchsorted(buses, at[shorted]), y[shorted].real)
    return buses, g, b


def _add_gen_sc_z_kg_ks(net, ppc):
    """
    The generators' admittances to earth, their correction factors and their notes. K_G, K_S or K_SO, and in a fault at
    the generator bus of a power station unit K_G,S or K_G,SO, correct the negative-sequence impedance as the positive
    one.

    Interpretations of the standard (IEC 60909-0:2016):

    - K_S on Z(2). 6.7.2 states it for K_SO only; 7.1.2 c) for all: "Impedance correction factors shall be introduced in
      the positive-, the negative- and the zero-sequence system with exception of the impedances between neutral point
      and earth.", and IEC TR 60909-4:2021, 4.4.1, writes Z(2)SK with K_S;
    - K_G,S and K_G,SO on Z(2) in a line-to-line fault at the generator bus of a unit: 7.2.2 and 7.2.3 give them for the
      three-phase fault;
    - the factors keep x''d, whatever Z(2)G is: formula (19) takes "KG from Formula (18)".
    """
    gen = net["gen"][net._is_elements_final["gen"]]
    if len(gen) == 0:
        return
    gen_buses = gen.bus.values
    bus_lookup = net["_pd2ppc_lookups"]["bus"]
    gen_buses_ppc = bus_lookup[gen_buses]

    vn_gen = gen.vn_kv.values
    sn_gen = gen.sn_mva.values
    rdss_ohm = gen.rdss_ohm.values
    xdss_pu = gen.xdss_pu.values
    vn_net = net.bus.loc[gen_buses, "vn_kv"].values

    # todo: division by net.sn_mva is correct but why does it cause tests to fail????
    gen_base_z_ohm = vn_net ** 2# / net.sn_mva
    r_gen, x_gen = rdss_ohm, xdss_pu * vn_gen ** 2 / sn_gen
    z_gen = (r_gen + x_gen * 1j)
    z_gen_pu = z_gen / gen_base_z_ohm
    r2_gen, x2_gen, z2_notes = _negative_sequence_of_generators(net, gen, r_gen, x_gen)

    # Calculate K_G
    cmax = ppc["bus"][gen_buses_ppc, C_MAX]
    # if the terminal voltage of the generator is permanently different from the nominal voltage of the generator, it may be
    # reqired to have a correction for U_{rG} as below (compare to equation 18) when calculating maximum SC current:
    kg = _generator_correction_factor(gen, vn_net, cmax, net._options["case"])
    unit, why, _ = _power_station_units(net)
    no_kg = np.zeros(len(net.gen), dtype=bool)
    no_kg[net._is_elements_final["gen"]] = ~np.isfinite(kg)
    ppc["gen_notes"] = np.array(["; ".join(filter(None, texts)) for texts in zip(
        _power_station_notes(net, unit, why, no_kg), z2_notes)], dtype=object)
    unit = unit[net._is_elements_final["gen"]]
    ps_gen_mask = unit >= 0
    # a generator whose K_G cannot be calculated (e.g. cos_phi missing) is not corrected
    kg = np.where(np.isfinite(kg), kg, 1.)
    # K_S or K_SO of each generator's power station unit, 1 outside them; inside a unit kg is the generator's own
    # K_G,S or K_G,SO
    ks = np.ones(len(gen))
    if np.any(ps_gen_mask):
        ks[ps_gen_mask], kg[ps_gen_mask] = _power_station_factors(net, gen[ps_gen_mask], unit[ps_gen_mask],
                                                                  cmax[ps_gen_mask])
        # K_SG and K_ST mark the units, also where they are 1 (the minimum case): a fault at their generator bus is
        # solved on its own (_create_k_updated_ppci). All the generators of a unit have one K_S and one V_G
        ppc["bus"][gen_buses_ppc[ps_gen_mask], K_SG] = ks[ps_gen_mask]
        f, _ = net["_pd2ppc_lookups"]["branch"]["trafo"]
        ppc["branch"][f + unit[ps_gen_mask], K_ST] = ks[ps_gen_mask]
    ppc["bus"][gen_buses_ppc, V_G] = vn_gen
    # nothing is calculated with the K_G of a bus: with several generators there it is one of theirs
    ppc["bus"][gen_buses_ppc, K_G] = kg

    # each generator gets its own K_G (Z_GK = K_G * Z_G, IEC 60909-0:2016 equation 17), also with several generators on
    # one bus; those of a power station unit are corrected later, by K_S or K_SO of the unit
    kg_gen = np.where(ps_gen_mask, 1., kg)
    y_gen_pu = 1 / (z_gen_pu * kg_gen)
    # in a fault at its bus, a generator of a unit has its own K_G,S or K_G,SO, and K_S or K_SO in a fault to earth
    own = ks if net._options["fault"] in ("1ph", "2ph-e") else np.where(ps_gen_mask, kg, 1.)
    _keep_sc_admittance(ppc, "gen", gen.index, y_gen_pu / own)
    y2_gen_pu = _negative_sequence_admittance(r2_gen, x2_gen, gen_base_z_ohm, kg_gen)
    _keep_sc_admittance(ppc, "gen_negative", gen.index, y2_gen_pu / own)
    # and in a fault outside its power station unit, with the unit's K_S or K_SO (the breaking current, breaking.py)
    _keep_sc_admittance(ppc, "gen_outside_unit", gen.index, y_gen_pu / ks)

    # this includes the Z_G from equation 21 by adding g and b to the ppc bus table
    buses, gs, bs = _sum_by_group(gen_buses_ppc, y_gen_pu.real, y_gen_pu.imag)
    ppc["bus"][buses, GS] += gs
    ppc["bus"][buses, BS] += bs

    # we need to keep track of the GS abd BS values that only come from generators
    ppc["bus"][buses, GS_GEN] = gs
    ppc["bus"][buses, BS_GEN] = bs
    # and what they are in the negative sequence (calc_sc._negative_sequence_ppci)
    _, ppc["bus"][buses, GS_GEN2], ppc["bus"][buses, BS_GEN2] = _sum_with_shorted(gen_buses_ppc, y2_gen_pu)

    # Calculate G,B (r,x) on generator for peak current calculation
    r_gen_p = np.full_like(r_gen, fill_value=np.nan)
    lv_gens = _is_low_voltage(vn_gen)
    hv_gens = ~lv_gens
    small_hv_gens = (sn_gen < 100) & hv_gens
    large_hv_gens = (sn_gen >= 100) & hv_gens
    if np.any(lv_gens):
        r_gen_p[lv_gens] = 0.15 * x_gen[lv_gens]
    if np.any(small_hv_gens):
        r_gen_p[small_hv_gens] = 0.07 * x_gen[small_hv_gens]
    if np.any(large_hv_gens):
        r_gen_p[large_hv_gens] = 0.05 * x_gen[large_hv_gens]
    z_gen_p = (r_gen_p + x_gen * 1j)
    z_gen_p_pu = z_gen_p / gen_base_z_ohm
    y_gen_p_pu = 1 / (z_gen_p_pu * kg_gen)

    # GS_P/GS_B will only be updated here
    _, gen_gs_p, gen_bs_p = _sum_by_group(gen_buses_ppc, y_gen_p_pu.real, y_gen_p_pu.imag)
    ppc["bus"][buses, GS_P] = gen_gs_p
    ppc["bus"][buses, BS_P] = gen_bs_p

    # a fault at the generator bus of a power station unit takes each generator with its own factor
    at = gen_buses_ppc[ps_gen_mask]
    for y, columns in ((y_gen_pu, (GS_IN, BS_IN)), (y_gen_p_pu, (GS_P_IN, BS_P_IN)), (y2_gen_pu, (GS_IN2, BS_IN2))):
        y_in = y[ps_gen_mask] / kg[ps_gen_mask]
        buses, gs, bs = _sum_with_shorted(at, y_in)
        ppc["bus"][buses, columns[0]] = gs
        ppc["bus"][buses, columns[1]] = bs


def _power_station_factors(net, gen, unit, cmax):
    """
    The impedance correction factors of generators in power station units (IEC 60909-0:2016, 6.7, 7.2.2 and 7.2.3).

    The standard gives K_S and K_SO for one generator and its transformer, and no rule for several. Several generators
    in parallel take those of the equivalent generator: S_rG the sum of theirs, x''d that of their reactances in
    parallel on it, and sin phi_rG the mean of theirs weighted by S_rG. In a fault at their terminals each takes its
    own factor.

    Parameters:
        gen: the generators, of net.gen
        unit: the row of net.trafo of the unit of each
        cmax: voltage factor of the generators' buses for maximum short-circuit currents

    Returns:
        ks: K_S (22) of the unit of each generator, K_SO (24) without on-load tap changer
        kg: its own K_G,S (36), K_G,SO (41) without on-load tap changer
    """
    if net._options["case"] != "max":
        # "use KS = 1", "use KSO = 1" (IEC 60909-0:2016, 6.7.1 and 6.7.2), and K_G is 1 already
        return np.ones(len(gen)), np.ones(len(gen))

    ps_trafo = net.trafo.iloc[unit]
    oltc = ps_trafo["oltc"].values.astype(bool)
    v_trafo_hv, v_trafo_lv = ps_trafo["vn_hv_kv"].values, ps_trafo["vn_lv_kv"].values
    v_q = net.bus.loc[ps_trafo["hv_bus"].values, "vn_kv"].values
    sn_trafo_mva = ps_trafo["sn_mva"].values
    Z_t = ps_trafo["vk_percent"].values / 100 * np.square(v_trafo_hv) / sn_trafo_mva
    R_t = ps_trafo["vkr_percent"].values / 100 * np.square(v_trafo_hv) / sn_trafo_mva
    X_t = np.sqrt(np.square(Z_t) - np.square(R_t))
    x_t = X_t / (np.square(v_trafo_hv) / sn_trafo_mva)
    p_t = ps_trafo["pt_percent"].values / 100

    if np.any(np.isnan(p_t)):
        # TODO: Check if tap is always on HV side
        p_t[np.isnan(p_t)] =\
             -(ps_trafo["tap_step_percent"].values *
               (ps_trafo["tap_max"].values - ps_trafo["tap_neutral"].values))[np.isnan(p_t)] / 100
        p_t[np.isnan(p_t)] = 0.0

    v_g, sn_gen, x_g = gen.vn_kv.values, gen.sn_mva.values, gen.xdss_pu.values
    p_g = np.nan_to_num(gen.pg_percent.values) / 100
    # Avoid warning by slight zero crossing caused
    sin_phi = np.sqrt(np.clip(1 - gen.cos_phi.values**2, 0, None))

    # the equivalent generator of each unit: its generator's own data where it has one
    _, of_unit, count = np.unique(unit, return_inverse=True, return_counts=True)
    several = count[of_unit] > 1
    sn_eq = np.bincount(of_unit, sn_gen)
    x_eq = np.where(several, (sn_eq / np.bincount(of_unit, sn_gen / x_g))[of_unit], x_g)
    sin_phi_eq = np.where(several, (np.bincount(of_unit, sn_gen * sin_phi) / sn_eq)[of_unit], sin_phi)

    # x_eq is x''_d, related to the generator's rated impedance, and x_t to the transformer's -> ks is correct
    # todo: if the voltage U_G is permanently higher than U_rG, then U_Gmax = U_rG*(1+p_G)
    ks = (v_q**2/v_g**2) * (v_trafo_lv**2/v_trafo_hv**2) * cmax / (1 + np.abs(x_eq - x_t) * sin_phi_eq)
    # (1+-p_t) in the standard
    # (1-p_t) is used if the highest partial short-circuit current of the power station unit at the high-voltage side of the unit transformer is searched for
    # if the unit transformer has no off-load taps or if no such taps are permanently used -> 1-p_t = 1
    kso = (v_q / (v_g * (1 + p_g))) * (v_trafo_lv / v_trafo_hv) * (1 - p_t) * cmax / (1 + x_eq * sin_phi_eq)
    # for a fault inside the unit
    kg_s = cmax / (1 + x_g * sin_phi)
    kg_so = 1 / (1+p_g) * cmax / (1 + x_g * sin_phi)
    return np.where(oltc, ks, kso), np.where(oltc, kg_s, kg_so)


def _create_k_updated_ppci(net, ppci_orig, ppci_bus, zero_sequence=False):
    ppci = deepcopy(ppci_orig)
    base_z_ohm = ppci['bus'][:, BASE_KV] ** 2 / net.sn_mva

    non_ps_gen_bus = ppci_bus[np.isnan(ppci["bus"][ppci_bus, K_SG])]
    ps_gen_bus = ppci_bus[~np.isnan(ppci["bus"][ppci_bus, K_SG])]

    ps_gen_bus_mask = ~np.isnan(ppci["bus"][:, K_SG])
    ps_trafo_mask = ~np.isnan(ppci["branch"][:, K_ST])

    if np.any(ps_trafo_mask):
        ps_trafo_ppci_ix = np.argwhere(ps_trafo_mask)
        ps_trafo_ppci_lv_bus = ppci["branch"][ps_trafo_mask, T_BUS].real.astype(np.int64)
        ps_trafo_ppci_hv_bus = ppci["branch"][ps_trafo_mask, F_BUS].real.astype(np.int64)
        ppci["bus"][np.ix_(ps_trafo_ppci_lv_bus, [PS_TRAFO_IX])] = ps_trafo_ppci_ix
        # if zero_sequence:
        #     ppci["bus"][np.ix_(ps_trafo_ppci_hv_bus, [BS])] += 1/(3 * 22 / (110 ** 2))

    if np.any(ps_gen_bus_mask):
        ppci["bus"][np.ix_(ps_gen_bus_mask, [GS_P, BS_P])] /= ppci["bus"][np.ix_(ps_gen_bus_mask, [K_SG])]
        ppci["bus"][np.ix_(ps_gen_bus_mask, [GS, BS])] += (1 / ppci["bus"][np.ix_(ps_gen_bus_mask, [K_SG])] - 1) * \
                                                          ppci["bus"][np.ix_(ps_gen_bus_mask, [GS_GEN, BS_GEN])]
        # Then, the R and X are multiplied by K_S (named K_ST here)
        ppci["branch"][np.ix_(ps_trafo_mask, [BR_X, BR_R])] *= ppci["branch"][np.ix_(ps_trafo_mask, [K_ST])]

    # the generators outside power station units already carry their own K_G (_add_gen_sc_z_kg_ks)

    bus_ppci = {}
    if ps_gen_bus.size > 0:
        for bus in ps_gen_bus:
            ppci_gen = deepcopy(ppci)
            if not np.isfinite(ppci_gen["bus"][bus, K_SG]):
                raise UserWarning("Parameter error of K SG")
            # Correct ps gen bus: its generators with their own K_G,S or K_G,SO instead of the unit's factor
            ppci_gen["bus"][bus, [GS_P, BS_P]] = ppci_gen["bus"][bus, [GS_P_IN, BS_P_IN]]
            ppci_gen["bus"][bus, [GS, BS]] += ppci_gen["bus"][bus, [GS_IN, BS_IN]] - \
                ppci_gen["bus"][bus, [GS_GEN, BS_GEN]] / ppci_gen["bus"][bus, K_SG]

            # Correct ps transfomer
            trafo_ix = ppci_gen["bus"][bus, PS_TRAFO_IX].astype(np.int64)
            # Calculating SC inside power system unit
            ppci_gen["branch"][trafo_ix, [BR_X, BR_R]] /= ppci_gen["branch"][trafo_ix, K_ST]

            bus_ppci.update({bus: ppci_gen})

    return non_ps_gen_bus, ppci, bus_ppci

# TODO Roman: correction factor for 1ph cases

