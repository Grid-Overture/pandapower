# -*- coding: utf-8 -*-

# Copyright (c) 2016-2026 by University of Kassel and Fraunhofer Institute for Energy Economics
# and Energy System Technology (IEE), Kassel. All rights reserved.

import numpy as np
import pandas as pd

from pandapower.pypower.idx_brch_sc import IKSS_F, IKSS_T, IP_F, IP_T, ITH_F, ITH_T, PKSS_F, QKSS_F, PKSS_T, QKSS_T, \
    VKSS_MAGN_F, VKSS_MAGN_T, VKSS_ANGLE_F, VKSS_ANGLE_T, IKSS_ANGLE_F, IKSS_ANGLE_T
from pandapower.pypower.idx_bus_sc import IKSS1, IP, ITH, IKSS2, R_EQUIV_OHM, X_EQUIV_OHM, SKSS, IKSS_SEQ0, \
    PHI_IKSS_SEQ0_DEGREE, IKSS_SEQ1, PHI_IKSS_SEQ1_DEGREE, IKSS_SEQ2, PHI_IKSS_SEQ2_DEGREE, SC_NOTE, R_EQUIV, \
    X_EQUIV, EARTH_PATH, KAPPA, RX_KAPPA, X_KAPPA, IB, IK, R_EQUIV2, X_EQUIV2, SOURCE_RISE
from pandapower.pypower.idx_bus import BUS_TYPE, BASE_KV, NONE
from pandapower.results_branch import _copy_switch_results_from_branches
from pandapower.results import BRANCH_RESULTS_KEYS
from pandapower.shortcircuit.currents import _phase_currents, NO_EARTH_PATH, SOLVED_AS_2PH, ZERO_UNSOLVED, \
    IMPEDANCES_CANCEL, ZERO_DATA, ZERO_NOT_HELD, SGEN_DATA, NEGATIVE_UNSOLVED, _switch_ends
from pandapower.shortcircuit.impedance import EQUIPMENT, LINE_CAPACITANCE
from pandapower.shortcircuit.kappa import _kappa
from pandapower.shortcircuit.ppc_conversion import NAMED_ELEMENTS, SHORTED

import logging

logger = logging.getLogger(__name__)

# res_bus_sc.note of each SC_NOTE
SC_NOTES = {
    NO_EARTH_PATH: "no zero-sequence path to earth",
    SOLVED_AS_2PH: "no zero-sequence path to earth: solved as a line-to-line fault",
    ZERO_UNSOLVED: "the zero-sequence network could not be solved",
    IMPEDANCES_CANCEL: "the sequence impedances cancel",
    ZERO_DATA: "zero-sequence data missing or zero",
    ZERO_NOT_HELD: "zero sequence not held",
    SGEN_DATA: "sgen data missing or zero",
    NEGATIVE_UNSOLVED: "the negative-sequence network could not be solved",
}
# res_bus_sc.earth_path of each EARTH_PATH; "none" where the note says there is no path to earth
EARTH_PATHS = {EQUIPMENT: "equipment", LINE_CAPACITANCE: "line capacitance"}


def _copy_result_to_ppci_orig(ppci_orig, ppci, ppci_bus, calc_options):
    if ppci_orig is ppci:
        return

    ppci_orig["bus"][ppci_bus, :] = ppci["bus"][ppci_bus, :]
    if calc_options["branch_results"]:
        if calc_options["return_all_currents"]:
            ppci_orig["internal"]["br_res_ks_ppci_bus"] =\
                ppci_bus if "br_res_ks_ppci_bus" not in ppci_orig["internal"]\
                else np.r_[ppci_orig["internal"]["br_res_ks_ppci_bus"], ppci_bus]

            for res_key in BRANCH_RESULTS_KEYS:
                # Skip not required data points
                if res_key not in ppci["internal"]:
                    continue

                if res_key not in ppci_orig["internal"]:
                    ppci_orig["internal"][res_key] = ppci["internal"][res_key]
                else:
                    ppci_orig["internal"][res_key] = np.c_[ppci_orig["internal"][res_key],
                                                           ppci["internal"][res_key]]
        else:
            case = calc_options["case"]
            branch_results_cols = [IKSS_F, IKSS_T, IP_F, IP_T, ITH_F, ITH_T]
            # added new calculation values:
            branch_results_cols_add = [IKSS_ANGLE_F, IKSS_ANGLE_T, PKSS_F, QKSS_F, PKSS_T, QKSS_T,
                                       VKSS_MAGN_F, VKSS_MAGN_T, VKSS_ANGLE_F, VKSS_ANGLE_T]
            # an ip or ith of kappa inf (kappa._kappa) stays inf
            if case == "max":
                ppci_orig["branch"][:, branch_results_cols] =\
                    np.maximum(np.nan_to_num(ppci["branch"][:, branch_results_cols], posinf=np.inf),
                               np.nan_to_num(ppci_orig["branch"][:, branch_results_cols], posinf=np.inf))
                # excluding new values from nan to num
                ppci_orig["branch"][:, branch_results_cols_add] = ppci["branch"][:, branch_results_cols_add]
            else:
                ppci_orig["branch"][:, branch_results_cols] =\
                    np.minimum(np.nan_to_num(ppci["branch"][:, branch_results_cols], nan=1e10, posinf=np.inf),
                               np.nan_to_num(ppci_orig["branch"][:, branch_results_cols], nan=1e10, posinf=np.inf))
                # excluding new values from nan to num
                ppci_orig["branch"][:, branch_results_cols_add] = ppci["branch"][:, branch_results_cols_add]


def _get_bus_ppc_idx_for_br_all_results(net, ppc, bus):
    bus_lookup = net._pd2ppc_lookups["bus"]
    if bus is None:
        bus = net.bus.index

    ppc_index = bus_lookup[bus]
    ppc_index[ppc["bus"][ppc_index, BUS_TYPE] == 4] = -1
    return bus, ppc_index


def _extract_results(net, ppc, ppc_0, bus):
    _get_bus_results(net, ppc, ppc_0, bus)
    if net._options.get("sequence_results", False):
        _get_source_sequence_results(net, ppc, ppc_0, bus)
    if net._options["branch_results"]:
        if net._options['return_all_currents']:
            _get_line_all_results(net, ppc, bus)
            _get_trafo_all_results(net, ppc, bus)
            _get_trafo3w_all_results(net, ppc, bus)
            _get_switch_all_results(net, ppc, bus)
        else:
            _get_line_results(net, ppc)
            _get_trafo_results(net, ppc)
            _get_trafo3w_results(net, ppc)
            _get_switch_results(net, ppc)
        if net._options.get("sequence_results", False):
            _get_branch_sequence_results(net, ppc, bus)


def _get_bus_results(net, ppc, ppc_0, bus):
    bus_lookup = net._pd2ppc_lookups["bus"]
    ppc_index = bus_lookup[net.bus.index]

    if net["_options"]["fault"] in ("1ph", "2ph-e"):
        net.res_bus_sc["ikss_ka"] = ppc_0["bus"][ppc_index, IKSS1] + ppc["bus"][ppc_index, IKSS2]
        net.res_bus_sc["rk0_ohm"] = ppc_0["bus"][ppc_index, R_EQUIV_OHM]
        net.res_bus_sc["xk0_ohm"] = ppc_0["bus"][ppc_index, X_EQUIV_OHM]
        # in trafo3w, we add very high numbers (1e10) as impedances to block current
        # here, we need to replace such high values by np.inf
        baseZ = ppc_0["bus"][ppc_index, BASE_KV] ** 2 / ppc_0["baseMVA"]
        net.res_bus_sc.loc[net.res_bus_sc["xk0_ohm"]/baseZ > 1e9, "xk0_ohm"] = np.inf
        net.res_bus_sc.loc[net.res_bus_sc["rk0_ohm"]/baseZ > 1e9, "rk0_ohm"] = np.inf
        # no zero-sequence path to earth: Z(0) infinite, held as inf + 0j (impedance._calc_rx)
        net.res_bus_sc.loc[np.isinf(net.res_bus_sc["rk0_ohm"]), "xk0_ohm"] = np.inf
    else:
        net.res_bus_sc["ikss_ka"] = ppc["bus"][ppc_index, IKSS1] + ppc["bus"][ppc_index, IKSS2]
        net.res_bus_sc["skss_mw"] = ppc["bus"][ppc_index, SKSS]
    if net._options["ip"]:
        net.res_bus_sc["ip_ka"] = ppc["bus"][ppc_index, IP]
    if net._options["ith"]:
        net.res_bus_sc["ith_ka"] = ppc["bus"][ppc_index, ITH]
    three_phase = net._options["fault"] == "3ph"
    if net._options.get("ib"):
        # the unbalanced faults: Ib = I''k, IEC 60909-0:2016, Formulas (78) to (80)
        net.res_bus_sc["ib_ka"] = ppc["bus"][ppc_index, IB] if three_phase else net.res_bus_sc["ikss_ka"].values
    if net._options.get("ik"):
        # the unbalanced faults: Ik = I''k, Formulas (92) to (95)
        net.res_bus_sc["ik_ka"] = ppc["bus"][ppc_index, IK] if three_phase else net.res_bus_sc["ikss_ka"].values
        if net._options["ith"] and three_phase:
            _warn_without_n(net, ppc, ppc_index, bus)
    if net._options["kappa"] and net._options["fault"] in ("2ph", "3ph"):
        # the faults to earth give no ip nor ith
        _warn_kappa_beyond_formula(net, ppc, ppc_index, bus)

    # Export also equivalent rk, xk on the calculated bus
    net.res_bus_sc["rk_ohm"] = ppc["bus"][ppc_index, R_EQUIV_OHM]
    net.res_bus_sc["xk_ohm"] = ppc["bus"][ppc_index, X_EQUIV_OHM]
    # if for some reason (e.g. contribution of ext_grid set close to 0) we used very high values for rk, xk, we replace them by np.inf
    baseZ = ppc["bus"][ppc_index, BASE_KV] ** 2 / ppc["baseMVA"]
    net.res_bus_sc.loc[net.res_bus_sc["rk_ohm"] / baseZ > 1e9, "rk_ohm"] = np.inf
    net.res_bus_sc.loc[net.res_bus_sc["xk_ohm"] / baseZ > 1e9, "xk_ohm"] = np.inf

    if net._options.get("sequence_results", False):
        _get_bus_sequence_results(net, ppc, ppc_0, ppc_index)

    net.res_bus_sc = net.res_bus_sc.loc[bus, :]


def _warn_without_n(net, ppc, ppc_index, bus):
    """One warning naming the faulted buses whose Ik is 0 (fed by asynchronous machines alone): no n, Ith NaN."""
    without = (ppc["bus"][ppc_index, IK] == 0) & np.isin(net.bus.index, bus)
    if not without.any():
        return
    said = [str(b) for b in net.bus.index[without]]
    more = len(said) - NAMED_ELEMENTS
    logger.warning("ith not computed at bus %s%s: Ik is 0 there, and annex A of IEC 60909-0:2016 has no n for it"
                   % (", ".join(said[:NAMED_ELEMENTS]), " and %d more" % more if more > 0 else ""))


def _warn_kappa_beyond_formula(net, ppc, ppc_index, bus):
    """
    One warning naming the faulted buses where formula (57) on the R/X behind kappa (RX_KAPPA) is above 2, inf
    beyond float64, or where the X behind it (X_KAPPA) is 0 or below: no kappa with X = 0 (NaN), and 2 with R = 0
    and X < 0. It states kappa, as given (method B's limited), and the R/X.
    """
    rx, x, kappa = (ppc["bus"][ppc_index, column] for column in (RX_KAPPA, X_KAPPA, KAPPA))
    with np.errstate(invalid="ignore"):
        beyond = ((_kappa(rx) > 2) | (x <= 0)) & np.isin(net.bus.index, bus)
    if not beyond.any():
        return
    said = ["%s (X = 0, kappa nan)" % b if xb == 0 else "%s (kappa %.6g, R/X %.6g)" % (b, k, r)
            for b, k, r, xb in zip(net.bus.index[beyond], kappa[beyond], rx[beyond], x[beyond])]
    more = len(said) - NAMED_ELEMENTS
    how = "topology radial" if net._options["topology"] == "radial" else \
        "method %s" % net._options["kappa_method"].upper()
    logger.warning("kappa (%s) above 2 or from X <= 0 at bus %s%s" % (
        how, ", ".join(said[:NAMED_ELEMENTS]), " and %d more" % more if more > 0 else ""))


def _get_bus_sequence_results(net, ppc, ppc_0, ppc_index):
    """
    The current into the fault per phase and per sequence, the earth current, why a bus is not
    computed or solved otherwise, and what earths its zero sequence.
    """
    bus = ppc["bus"][ppc_index]
    sequences = [bus[:, magnitude] * np.exp(1j * np.deg2rad(bus[:, angle])) for magnitude, angle in
                 ((IKSS_SEQ0, PHI_IKSS_SEQ0_DEGREE), (IKSS_SEQ1, PHI_IKSS_SEQ1_DEGREE),
                  (IKSS_SEQ2, PHI_IKSS_SEQ2_DEGREE))]
    phases = np.array(_phase_currents(*sequences))
    # a phase without current is the components' rounding: none, at 0 degrees
    largest = np.abs(phases).max(axis=0, initial=0.)
    phases[np.abs(phases) <= 1e-9 * largest] = 0.
    for name, current in zip(("a", "b", "c"), phases):
        net.res_bus_sc["ikss_%s_ka" % name] = np.abs(current)
        net.res_bus_sc["ikss_%s_degree" % name] = np.angle(current, deg=True)
    for name, magnitude, angle in (("0", IKSS_SEQ0, PHI_IKSS_SEQ0_DEGREE), ("1", IKSS_SEQ1, PHI_IKSS_SEQ1_DEGREE),
                                   ("2", IKSS_SEQ2, PHI_IKSS_SEQ2_DEGREE)):
        net.res_bus_sc["ikss%s_ka" % name] = bus[:, magnitude]
        net.res_bus_sc["ikss%s_degree" % name] = bus[:, angle]
    to_earth = net._options["fault"] in ("1ph", "2ph-e")
    # with the current sources: IEC 60909-0:2016, formulas (53) and (55)
    net.res_bus_sc["ike_ka"] = 3 * bus[:, IKSS_SEQ0] * (1 + bus[:, SOURCE_RISE]) if to_earth else np.nan
    if net._options["fault"] != "3ph":
        base_z = bus[:, BASE_KV] ** 2 / ppc["baseMVA"]
        for name, column in (("rk2_ohm", R_EQUIV2), ("xk2_ohm", X_EQUIV2)):
            # inf above 1e9 per unit, as rk_ohm and xk_ohm
            net.res_bus_sc[name] = np.where(bus[:, column] > 1e9, np.inf, bus[:, column] * base_z)

    isolated = bus[:, BUS_TYPE] == NONE
    notes = dict(SC_NOTES)
    if "zero_missing" in ppc:
        notes[ZERO_DATA] = "%s: %s" % (SC_NOTES[ZERO_DATA], ppc["zero_missing"])
    if "zero_not_held" in ppc:
        notes[ZERO_NOT_HELD] = "%s: %s" % (SC_NOTES[ZERO_NOT_HELD], ppc["zero_not_held"])
        if "zero_missing" in ppc:
            # the buses carry ZERO_DATA: its note names both
            notes[ZERO_DATA] += "; " + notes[ZERO_NOT_HELD]
    note = np.array([notes.get(code, "") if code == code else "" for code in bus[:, SC_NOTE]], dtype=object)
    if "sgen_missing_at" in ppc["internal"]:
        at = ppc["internal"]["sgen_missing_at"]
        for k in np.flatnonzero(ppc_index < len(at)):
            if at[ppc_index[k]]:
                said = "%s: %s" % (SC_NOTES[SGEN_DATA], at[ppc_index[k]])
                # with zero-sequence data missing too, the note names both
                note[k] = said if bus[k, SC_NOTE] == SGEN_DATA or not note[k] else "%s; %s" % (note[k], said)
    if np.all(ppc["bus"][:, BUS_TYPE] == NONE):
        note[:] = "no source in service"
    else:
        in_service = net.bus["in_service"].values
        note[isolated & in_service] = "not connected to a source"
        note[isolated & ~in_service] = "out of service"
    net.res_bus_sc["note"] = note

    earth_path = np.full(len(bus), "", dtype=object)
    if to_earth:
        for code, name in EARTH_PATHS.items():
            earth_path[ppc_0["bus"][ppc_index, EARTH_PATH] == code] = name
        earth_path[np.isin(bus[:, SC_NOTE], (NO_EARTH_PATH, SOLVED_AS_2PH))] = "none"
    net.res_bus_sc["earth_path"] = earth_path


# the sources whose current at their bus the sequence results give
SOURCE_TABLES = ("gen", "ext_grid", "motor")


def _source_admittances(net, ppc, table, key=None):
    """
    The admittance to earth (MW and Mvar at 1 pu) each element of a source table adds to its bus in a ppc, as its
    builder keeps it under key, by default the table's name (build_bus._keep_sc_admittance), by the table's rows; NaN
    for the elements it does not add.
    """
    key = key or table
    y = np.full(len(net[table]), np.nan, dtype=np.complex128)
    if ppc is not None and key in ppc.get("sc_admittance", {}):
        index, kept = ppc["sc_admittance"][key]
        position = net[table].index.get_indexer(index)
        y[position[position >= 0]] = kept[position >= 0]
    return y


def _get_source_sequence_results(net, ppc, ppc_0, bus):
    """
    res_gen_sc, res_ext_grid_sc and res_motor_sc: the current from each source's bus into the source, for the fault
    at that bus, per phase and per sequence. With the equivalent voltage source, «the only active voltage of the
    system» (IEC 60909-0:2016, 5.3.1), a source is its admittance to earth Y at its bus, and its current is the
    bus's voltage change times it: Y dV, dV = -Z_kk I in each sequence, Z_kk the bus's Thevenin impedance without
    the fault impedance and I the fault's currents (IKSS_SEQ0 to IKSS_SEQ2), as the branch ends take it
    (currents._calc_branch_sequences). Where a fault to earth is solved as "2ph", dV(0) = dV(2), as there.

    The generators of a power station unit stand at its generator bus as pandapower solves a fault there: each at its
    own K_G,S Z_G (K_G,SO without on-load tap changer), the currents scaled by U_rG / Un, which gives IEC
    60909-0:2016 eq. (35) and (40), I''kG = c U_rG / (sqrt(3) K_G,S Z_G), in "3ph" and "2ph"; at K_S Z_G in the
    faults to earth, whose network takes the unit's factor (ppc_conversion._add_gen_sc_z_kg_ks).

    res_gen_sc.note tells the generators corrected as an equivalent generator, and those whose marked transformer
    forms no power station unit with them (ppc_conversion._power_station_notes), and in the unbalanced faults those
    that take a positive-sequence value for their Z(2) (ppc_conversion._negative_sequence_of_generators). res_sgen_sc
    has the note alone (ppc_conversion._add_sgen_negative_sequence).

    NaN where the source is out of service or not a source of the case (a motor in case "min"), its bus is not
    faulted, or the fault there is not computed.
    """
    fault = net._options["fault"]
    to_earth = fault in ("1ph", "2ph-e")
    if ppc_0 is ppc:
        ppc_0 = None  # the zero sequence was not built: no fault to earth is computed
    base_mva = ppc["baseMVA"]
    z_fault_ohm = net._options["r_fault_ohm"] + 1j * net._options["x_fault_ohm"]
    lookup = net._pd2ppc_lookups["bus"]
    net["res_motor_sc"] = pd.DataFrame(index=net.motor.index, dtype=np.float64)
    for table in SOURCE_TABLES:
        element = net[table]
        res = "res_%s_sc" % table
        at = lookup[element.bus.values]
        rows = ppc["bus"][at]
        y1 = _source_admittances(net, ppc, table)
        # a generator has its own Z(2), the others Z(2) = Z(1) (calc_sc._negative_sequence_ppci)
        y2 = _source_admittances(net, ppc, table, "gen_negative") if table == "gen" else y1
        y0 = np.nan_to_num(_source_admittances(net, ppc_0, table)) if to_earth else np.zeros(len(element))
        note = rows[:, SC_NOTE]
        computed = np.isin(element.bus.values, bus) & np.isfinite(y1) & (rows[:, BUS_TYPE] != NONE) & \
            np.isin(note, (0, SOLVED_AS_2PH))

        base_i = rows[:, BASE_KV] * np.sqrt(3) / base_mva
        z_fault = z_fault_ohm / (np.square(rows[:, BASE_KV]) / base_mva)
        i0, i1, i2 = (rows[:, magnitude] * np.exp(1j * np.deg2rad(rows[:, angle])) * base_i
                      for magnitude, angle in ((IKSS_SEQ0, PHI_IKSS_SEQ0_DEGREE), (IKSS_SEQ1, PHI_IKSS_SEQ1_DEGREE),
                                               (IKSS_SEQ2, PHI_IKSS_SEQ2_DEGREE)))
        with np.errstate(invalid="ignore"):
            z1 = rows[:, R_EQUIV] + 1j * rows[:, X_EQUIV] - z_fault
            z2 = rows[:, R_EQUIV2] + 1j * rows[:, X_EQUIV2] - z_fault
            # no I(2) where Z(2) is infinite: its generators are open
            dv1, dv2 = -z1 * i1, np.where(np.isinf(z2), 0., -z2 * i2)
            dv0 = np.zeros_like(dv1)
            if to_earth and ppc_0 is not None:
                rows_0 = ppc_0["bus"][at]
                dv0 = -(rows_0[:, R_EQUIV] + 1j * rows_0[:, X_EQUIV] - z_fault) * i0
                dv0 = np.where(note == SOLVED_AS_2PH, dv2, dv0)
            to_ka = np.sqrt(3) * rows[:, BASE_KV]
            currents = [dv0 * y0 / to_ka, dv1 * y1 / to_ka, dv2 * y2 / to_ka]
            # generators of no Z(2) carry the whole I(2) of their bus, in equal parts
            shorted = np.flatnonzero(np.abs(np.nan_to_num(y2)) > SHORTED / 1e3)
            if len(shorted):
                count = np.bincount(at[shorted], minlength=len(ppc["bus"]))[at[shorted]]
                currents[2][shorted] = -i2[shorted] * base_mva / to_ka[shorted] / count
        currents = [np.where(computed, i, np.nan) for i in currents]
        net[res] = pd.concat([net[res], pd.DataFrame(_sequence_columns(None, currents), index=element.index)],
                             axis=1)
    for table in ("gen", "sgen"):
        net["res_%s_sc" % table]["note"] = ppc.get("%s_notes" % table, np.full(len(net[table]), "", dtype=object))


def _get_line_results(net, ppc):
    branch_lookup = net._pd2ppc_lookups["branch"]
    case = net._options["case"]
    if "line" in branch_lookup:
        f, t = branch_lookup["line"]
        minmax = np.max if case == "max" else np.min
        net.res_line_sc["ikss_ka"] = minmax(ppc["branch"][f:t, [IKSS_F, IKSS_T]].real, axis=1)
        net.res_line_sc["ikss_from_ka"] = ppc["branch"][f:t, IKSS_F].real
        net.res_line_sc["ikss_from_degree"] = ppc["branch"][f:t, IKSS_ANGLE_F].real
        net.res_line_sc["ikss_to_ka"] = ppc["branch"][f:t, IKSS_T].real
        net.res_line_sc["ikss_to_degree"] = ppc["branch"][f:t, IKSS_ANGLE_T].real

        # adding columns for new calculated VPQ
        net.res_line_sc["p_from_mw"] = ppc["branch"][f:t, PKSS_F].real
        net.res_line_sc["q_from_mvar"] = ppc["branch"][f:t, QKSS_F].real

        net.res_line_sc["p_to_mw"] = ppc["branch"][f:t, PKSS_T].real
        net.res_line_sc["q_to_mvar"] = ppc["branch"][f:t, QKSS_T].real

        net.res_line_sc["vm_from_pu"] = ppc["branch"][f:t, VKSS_MAGN_F].real
        net.res_line_sc["va_from_degree"] = ppc["branch"][f:t, VKSS_ANGLE_F].real

        net.res_line_sc["vm_to_pu"] = ppc["branch"][f:t, VKSS_MAGN_T].real
        net.res_line_sc["va_to_degree"] = ppc["branch"][f:t, VKSS_ANGLE_T].real

        if net._options["ip"]:
            net.res_line_sc["ip_ka"] = minmax(ppc["branch"][f:t, [IP_F, IP_T]].real, axis=1)
        if net._options["ith"]:
            net.res_line_sc["ith_ka"] = minmax(ppc["branch"][f:t, [ITH_F, ITH_T]].real, axis=1)


def _get_switch_results(net, ppc):
    if len(net.switch) == 0:
        return
    branch_lookup = net._pd2ppc_lookups["branch"]
    case = net._options["case"]
    if "switch" in branch_lookup:
        f, t = branch_lookup["switch"]
        minmax = np.max if case == "max" else np.min
        bb_switches = net._impedance_bb_switches
        net.res_switch_sc.loc[bb_switches, "ikss_ka"] = minmax(ppc["branch"][f:t, [IKSS_F, IKSS_T]].real, axis=1)
        if net._options["ip"]:
            net.res_switch_sc.loc[bb_switches, "ip_ka"] = minmax(ppc["branch"][f:t, [IP_F, IP_T]].real, axis=1)
        if net._options["ith"]:
            net.res_switch_sc.loc[bb_switches, "ith_ka"] = minmax(ppc["branch"][f:t, [ITH_F, ITH_T]].real, axis=1)
    _copy_switch_results_from_branches(net, suffix="_sc", current_parameter="ikss_ka")
    if "ikss_ka" not in net.res_switch_sc.columns:
        # every switch is closed and none has a branch of its own: a fused switch's current is not separable
        net.res_switch_sc["ikss_ka"] = np.nan
    if "in_ka" in net.switch.columns:
        net.res_switch_sc["loading_percent"] = net.res_switch_sc["ikss_ka"].values / net.switch["in_ka"].values * 100


def _branch_elements(net, table):
    """The elements of a branch table given branch results: those the option branches names, else every one."""
    branches = net._options.get("branches")
    if branches is None:
        return net[table].index
    return pd.Index(np.atleast_1d(branches.get(table, [])), dtype=net[table].index.dtype)


def _table_rows(net, table, elements, leg=0):
    """The ppc branch rows of elements of a branch table; leg 1 and 2 are a trafo3w's mv and lv legs."""
    f, _ = net._pd2ppc_lookups["branch"][table]
    return f + leg * len(net[table]) + net[table].index.get_indexer(elements)


def _get_branch_result_from_internal(variable, ppc, ppc_index, rows):
    """A per-fault branch array at the ppc branch rows given and the faulted buses, row by row; NaN without it."""
    if variable in ppc["internal"]:
        return ppc["internal"][variable].reindex(rows, fill_value=0.).loc[:, ppc_index].values.real.reshape(-1, 1)
    else:
        return np.full(len(rows) * len(ppc_index), np.nan, dtype=np.float64)


def _get_line_all_results(net, ppc, bus):
    case = net._options["case"]

    bus, ppc_index = _get_bus_ppc_idx_for_br_all_results(net, ppc, bus)
    branch_lookup = net._pd2ppc_lookups["branch"]
    lines = _branch_elements(net, "line")

    multindex = pd.MultiIndex.from_product([lines, bus], names=['line','bus'])
    net.res_line_sc = net.res_line_sc.reindex(multindex)

    if "line" in branch_lookup:
        rows = _table_rows(net, "line", lines)
        minmax = np.maximum if case == "max" else np.minimum

        def value(variable):
            return _get_branch_result_from_internal(variable, ppc, ppc_index, rows)

        net.res_line_sc["ikss_ka"] = minmax(value("branch_ikss_f"), value("branch_ikss_t"))

        net.res_line_sc["ikss_from_ka"] = value("branch_ikss_f")
        net.res_line_sc["ikss_from_degree"] = value("branch_ikss_angle_f")

        net.res_line_sc["ikss_to_ka"] = value("branch_ikss_t")
        net.res_line_sc["ikss_to_degree"] = value("branch_ikss_angle_t")

        net.res_line_sc["p_from_mw"] = value("branch_pkss_f")
        net.res_line_sc["q_from_mvar"] = value("branch_qkss_f")

        net.res_line_sc["p_to_mw"] = value("branch_pkss_t")
        net.res_line_sc["q_to_mvar"] = value("branch_qkss_t")

        net.res_line_sc["vm_from_pu"] = value("branch_vkss_f")
        net.res_line_sc["va_from_degree"] = value("branch_vkss_angle_f")

        net.res_line_sc["vm_to_pu"] = value("branch_vkss_t")
        net.res_line_sc["va_to_degree"] = value("branch_vkss_angle_t")

        if net._options["ip"]:
            net.res_line_sc["ip_ka"] = minmax(value("branch_ip_f"), value("branch_ip_t"))
        if net._options["ith"]:
            net.res_line_sc["ith_ka"] = minmax(value("branch_ith_f"), value("branch_ith_t"))

def _get_switch_all_results(net, ppc, bus):
    """
    The currents of each switch for each faulted bus (return_all_currents), where the network has a closed bus-bus
    switch with z_ohm; no current column otherwise.

    The current at the switch's end of its branch (_switch_ends), from its bus toward its element: that of its line,
    trafo or trafo3w, or of its own branch with z_ohm; 0 at an open switch.

    A closed bus-bus switch whose buses pandapower fuses into one has no current of its own: NaN, named in a warning.
    """
    bus, ppc_index = _get_bus_ppc_idx_for_br_all_results(net, ppc, bus)
    branch_lookup = net._pd2ppc_lookups["branch"]
    switches = _branch_elements(net, "switch")

    multindex = pd.MultiIndex.from_product([switches, bus], names=['switch','bus'])
    net.res_switch_sc = net.res_switch_sc.reindex(multindex)

    if "switch" not in branch_lookup:
        return
    rows, from_end = _switch_ends(net, switches)
    closed = net.switch.closed.loc[switches].values.astype(bool)

    def per_fault(of_switch, shape):
        return np.repeat(of_switch, len(ppc_index)).reshape(shape)

    def value(variable):
        found = _get_branch_result_from_internal(variable, ppc, ppc_index, rows)
        found[per_fault(rows < 0, found.shape)] = np.nan
        return found

    def current(variable):
        at_from, at_to = value(variable + "_f"), value(variable + "_t")
        at_own_end = np.where(per_fault(from_end, at_from.shape), at_from, at_to)
        return np.where(per_fault(~closed, at_own_end.shape), 0., at_own_end)

    net.res_switch_sc["ikss_ka"] = current("branch_ikss")
    if net._options["ip"]:
        net.res_switch_sc["ip_ka"] = current("branch_ip")
    if net._options["ith"]:
        net.res_switch_sc["ith_ka"] = current("branch_ith")

    fused = switches[(rows < 0) & closed]
    if len(fused):
        more = len(fused) - NAMED_ELEMENTS
        logger.warning("switch results not computed: %s%s (a bus-bus switch without impedance joins its buses into "
                       "one: its current is not separable)" % (
                           ", ".join("switch %s" % name for name in fused[:NAMED_ELEMENTS]),
                           " and %d more" % more if more > 0 else ""))


def _get_trafo_results(net, ppc):
    branch_lookup = net._pd2ppc_lookups["branch"]
    if "trafo" in branch_lookup:
        f, t = branch_lookup["trafo"]
        net.res_trafo_sc["ikss_hv_ka"] = ppc["branch"][f:t, IKSS_F].real
        net.res_trafo_sc["ikss_hv_degree"] = ppc["branch"][f:t, IKSS_ANGLE_F].real
        net.res_trafo_sc["ikss_lv_ka"] = ppc["branch"][f:t, IKSS_T].real
        net.res_trafo_sc["ikss_lv_degree"] = ppc["branch"][f:t, IKSS_ANGLE_T].real

        # adding columns for new calculated VPQ
        net.res_trafo_sc["p_hv_mw"] = ppc["branch"][f:t, PKSS_F].real
        net.res_trafo_sc["q_hv_mvar"] = ppc["branch"][f:t, QKSS_F].real

        net.res_trafo_sc["p_lv_mw"] = ppc["branch"][f:t, PKSS_T].real
        net.res_trafo_sc["q_lv_mvar"] = ppc["branch"][f:t, QKSS_T].real

        net.res_trafo_sc["vm_hv_pu"] = ppc["branch"][f:t, VKSS_MAGN_F].real
        net.res_trafo_sc["va_hv_degree"] = ppc["branch"][f:t, VKSS_ANGLE_F].real

        net.res_trafo_sc["vm_lv_pu"] = ppc["branch"][f:t, VKSS_MAGN_T].real
        net.res_trafo_sc["va_lv_degree"] = ppc["branch"][f:t, VKSS_ANGLE_T].real


def _get_trafo_all_results(net, ppc, bus):
    bus, ppc_index = _get_bus_ppc_idx_for_br_all_results(net, ppc, bus)
    branch_lookup = net._pd2ppc_lookups["branch"]

    trafos = _branch_elements(net, "trafo")
    multindex = pd.MultiIndex.from_product([trafos, bus], names=['trafo', 'bus'])
    net.res_trafo_sc = net.res_trafo_sc.reindex(multindex)

    if "trafo" in branch_lookup:
        rows = _table_rows(net, "trafo", trafos)
        net.res_trafo_sc["ikss_hv_ka"] = _get_branch_result_from_internal("branch_ikss_f", ppc, ppc_index, rows)
        net.res_trafo_sc["ikss_lv_ka"] = _get_branch_result_from_internal("branch_ikss_t", ppc, ppc_index, rows)


def _get_trafo3w_results(net, ppc):
    branch_lookup = net._pd2ppc_lookups["branch"]
    if "trafo3w" in branch_lookup:
        f, t = net._pd2ppc_lookups["branch"]["trafo3w"]
        hv = int(f + (t - f) / 3)
        mv = int(f + 2 * (t - f) / 3)
        lv = t
        net.res_trafo3w_sc["ikss_hv_ka"] = ppc["branch"][f:hv, IKSS_F].real
        net.res_trafo3w_sc["ikss_mv_ka"] = ppc["branch"][hv:mv, IKSS_T].real
        net.res_trafo3w_sc["ikss_lv_ka"] = ppc["branch"][mv:lv, IKSS_T].real


def _get_trafo3w_all_results(net, ppc, bus):
    bus, ppc_index = _get_bus_ppc_idx_for_br_all_results(net, ppc, bus)
    branch_lookup = net._pd2ppc_lookups["branch"]

    trafos = _branch_elements(net, "trafo3w")
    multindex = pd.MultiIndex.from_product([trafos, bus], names=['trafo3w', 'bus'])
    net.res_trafo3w_sc = net.res_trafo3w_sc.reindex(multindex)

    if "trafo3w" in branch_lookup:
        for leg, (column, side) in enumerate((("ikss_hv_ka", "f"), ("ikss_mv_ka", "t"), ("ikss_lv_ka", "t"))):
            rows = _table_rows(net, "trafo3w", trafos, leg)
            net.res_trafo3w_sc[column] = _get_branch_result_from_internal("branch_ikss_%s" % side, ppc, ppc_index,
                                                                          rows)


# a branch current (kA) or voltage (per unit) below this is none, as pandapower's branch currents take it
NO_VALUE = 1e-10
# each branch table's ends: (name, leg, the side of the leg's row: f its from end, t its to end)
BRANCH_ENDS = {
    "line": (("from", 0, "f"), ("to", 0, "t")),
    "trafo": (("hv", 0, "f"), ("lv", 0, "t")),
    "trafo3w": (("hv", 0, "f"), ("mv", 1, "t"), ("lv", 2, "t")),
    "impedance": (("from", 0, "f"), ("to", 0, "t")),
}


def _sequence_columns(end, currents, voltages=None):
    """
    {column: values} of an end's sequence results: the currents (I0, I1, I2) in kA, and the voltages (V0, V1, V2)
    per unit, per phase and per sequence. A value below NO_VALUE, or a phase below 1e-9 of the largest, is the
    components' rounding: none, at 0 degrees.
    """
    suffix = "_%s" % end if end else ""
    columns = {}
    for values, magnitude, angle, unit in ((currents, "ikss", "ikss", "ka"), (voltages, "vm", "va", "pu")):
        if values is None:
            continue
        values = np.array(values)
        phases = np.array(_phase_currents(*values))
        with np.errstate(invalid="ignore"):
            values[np.abs(values) < NO_VALUE] = 0.
            phases[(np.abs(phases) <= 1e-9 * np.abs(phases).max(axis=0, initial=0.)) |
                   (np.abs(phases) < NO_VALUE)] = 0.
        for names, parts in ((("_a", "_b", "_c"), phases), (("0", "1", "2"), values)):
            for name, value in zip(names, parts):
                columns["%s%s%s_%s" % (magnitude, name, suffix, unit)] = np.abs(value)
                columns["%s%s%s_degree" % (angle, name, suffix)] = np.angle(value, deg=True)
    return columns


def _get_branch_sequence_results(net, ppc, bus):
    """
    The sequence results at the ends of every line, trafo, trafo3w, impedance and switch (those the option
    branches names), from the arrays _calc_branch_sequences keeps: per element, or per element and faulted bus
    with return_all_currents. A switch gives the current from its bus toward its element; an open one none, and
    a bus-bus switch whose buses pandapower fuses NaN.
    """
    kept = ppc["internal"].get("branch_sequences")
    all_currents = net._options["return_all_currents"]
    branch_is = np.asarray(ppc["internal"]["branch_is"], dtype=bool)
    position = np.full(len(branch_is), -1, dtype=np.int64)  # ppc branch row -> its row in the kept arrays
    if kept is not None:
        position[np.flatnonzero(branch_is)[kept["rows"]]] = np.arange(len(kept["rows"]))
    if all_currents:
        bus, ppc_index = _get_bus_ppc_idx_for_br_all_results(net, ppc, bus)
        faulted = np.concatenate(kept["bus"]) if kept is not None else np.array([], dtype=np.int64)
        column = {b: ix for ix, b in enumerate(faulted)}
        columns = np.array([column.get(b, -1) for b in ppc_index], dtype=np.int64)
    padded = {}  # key -> the kept array with a last row (and column) of NaN, which -1 picks

    def values(key, rows):
        if key not in padded:
            if all_currents:
                found = np.concatenate(kept[key], axis=1) if kept is not None else np.empty((0, 0))
                padded[key] = np.full((found.shape[0] + 1, found.shape[1] + 1), np.nan, dtype=np.complex128)
                padded[key][:-1, :-1] = found
            else:
                found = kept[key] if kept is not None else np.empty(0)
                padded[key] = np.r_[found, np.nan].astype(np.complex128)
        where = np.full(len(rows), -1, dtype=np.int64)
        if kept is not None:
            where[rows >= 0] = position[rows[rows >= 0]]
        if all_currents:
            return padded[key][np.ix_(where, columns)].ravel()
        return padded[key][where]

    def end_values(rows, side):
        return ([values("i%s_%s" % (s, side), rows) for s in "012"],
                [values("v%s_%s" % (s, side), rows) for s in "012"])

    lookup = net._pd2ppc_lookups["branch"]
    for table, ends in BRANCH_ENDS.items():
        if not len(net[table]) or table not in lookup:
            continue
        elements = _branch_elements(net, table)
        found = {}
        for end, leg, side in ends:
            found.update(_sequence_columns(end, *end_values(_table_rows(net, table, elements, leg), side)))
        res = "res_%s_sc" % table
        if table == "impedance":
            index = pd.MultiIndex.from_product([elements, bus], names=["impedance", "bus"]) if all_currents \
                else elements
            net[res] = pd.DataFrame(index=index, dtype=np.float64)
        net[res] = pd.concat([net[res], pd.DataFrame(found, index=net[res].index)], axis=1)

    if len(net.switch):
        switches = _branch_elements(net, "switch")
        rows, from_end = _switch_ends(net, switches)
        currents_f, _ = end_values(rows, "f")
        currents_t, _ = end_values(rows, "t")
        repeat = len(columns) if all_currents else 1
        from_end = np.repeat(from_end, repeat)
        currents = [np.where(from_end, f, t) for f, t in zip(currents_f, currents_t)]
        open_switch = np.repeat(~net.switch.closed.loc[switches].values.astype(bool), repeat)
        currents = [np.where(open_switch, 0., c) for c in currents]
        net.res_switch_sc = pd.concat([net.res_switch_sc, pd.DataFrame(_sequence_columns(None, currents),
                                                                       index=net.res_switch_sc.index)], axis=1)
