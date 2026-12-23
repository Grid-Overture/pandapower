# -*- coding: utf-8 -*-

# Copyright (c) 2016-2026 by University of Kassel and Fraunhofer Institute for Energy Economics
# and Energy System Technology (IEE), Kassel. All rights reserved.
import warnings

from collections import deque

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from pandapower.auxiliary import _sum_by_group
from pandapower.pypower.idx_bus import BASE_KV, VM, VA
from pandapower.pypower.idx_brch import TAP, F_BUS, T_BUS
from pandapower.pypower.idx_brch_sc import IKSS_F, IKSS_T, IP_F, IP_T, ITH_F, ITH_T, \
    PKSS_F, QKSS_F, PKSS_T, QKSS_T, VKSS_MAGN_F, VKSS_MAGN_T, VKSS_ANGLE_F, VKSS_ANGLE_T, IKSS_ANGLE_F, IKSS_ANGLE_T
from pandapower.pypower.idx_bus_sc import C_MIN, C_MAX, KAPPA, R_EQUIV, IKSS1, IP, ITH, \
    X_EQUIV, IKSS2, IKSS2_PHASOR, IKCV, M, R_EQUIV_OHM, X_EQUIV_OHM, V_G, K_SG, SKSS, \
    PHI_IKSS1_DEGREE, PHI_IKSS2_DEGREE, PHI_IKCV_DEGREE, IKSS_SEQ0, PHI_IKSS_SEQ0_DEGREE, \
    IKSS_SEQ1, PHI_IKSS_SEQ1_DEGREE, IKSS_SEQ2, PHI_IKSS_SEQ2_DEGREE, SC_NOTE, IK, N, R_EQUIV2, X_EQUIV2, \
    SOURCE_RISE
from pandapower.shortcircuit.breaking import _n_factor
from pandapower.shortcircuit.impedance import _calc_zbus_diag
from pandapower.shortcircuit.ppc_conversion import _current_sources, _source_angles, _source_current_factor

import logging

logger = logging.getLogger(__name__)

# the operator a of symmetrical components, 120 degrees
A = np.exp(2j * np.pi / 3)
# a Z(0) above this, per unit, is no path to earth (as the results take Z(0) as infinite above it)
UNEARTHED_PU = 1e9
# SC_NOTE: why a fault is not computed at a bus, or solved otherwise (results.SC_NOTES)
NO_EARTH_PATH = 1  # a fault to earth where the zero sequence has no path to earth
SOLVED_AS_2PH = 2  # "2ph-e" where the zero sequence has no path to earth: the "2ph" fault
ZERO_UNSOLVED = 3  # the zero-sequence network could not be factorized or inverted
IMPEDANCES_CANCEL = 4  # the sequence impedances in series add up to zero
ZERO_DATA = 5  # a fault to earth where zero-sequence data are missing or zero (the elements in ppc["zero_missing"])
ZERO_NOT_HELD = 6  # a fault to earth where an element's zero sequence is not held yet (ppc["zero_not_held"])
SGEN_DATA = 7  # a fault in the island of an sgen whose data are missing or zero (internal "sgen_missing_at")
NEGATIVE_UNSOLVED = 8  # the negative-sequence network could not be factorized or inverted
# with branch_results and return_all_currents, the faults are solved in groups whose per-fault arrays hold
# about this many entries (n_bus + n_branch per fault), so that a sweep's memory does not grow with it
BRANCH_RESULTS_ENTRIES = 1e7
# the per-fault branch arrays of the sequence results: the current into the branch at its from (f) and
# to (t) end, kA, and the voltage there, per unit, of each sequence
BRANCH_SEQUENCE_KEYS = tuple("%s%s_%s" % (quantity, sequence, side) for quantity in ("i", "v")
                             for side in ("f", "t") for sequence in "012")
# two faults give a branch end the same current (relative) or voltage (per unit) within this: their rounding
SAME_FAULT = 1e-9


def _phase_currents(i0, i1, i2):
    """(Ia, Ib, Ic) of the symmetrical components (I0, I1, I2) of phase a."""
    return i0 + i1 + i2, i0 + A ** 2 * i1 + A * i2, i0 + A * i1 + A ** 2 * i2


def _sequence_currents(fault, c, z1, z2, z0=None):
    """
    The symmetrical components (I0, I1, I2) of the current into the fault, per unit, with the
    equivalent voltage source c at 0 degrees on phase a, and an SC_NOTE per bus (0 where none).
    "2ph" is the fault between phases b and c (IEC 60909-0:2016, 7.3, eq. 45),
    "2ph-e" that of phases b and c to earth (7.4, eq. 48 to 50), "1ph" that of phase a to earth
    (7.5, eq. 54). A Z(0) above UNEARTHED_PU, or not finite, is no path to earth: "1ph" draws
    (next to) no current there, noted, and "2ph-e" is solved as "2ph". Where the impedances in
    series cancel, or Z(2) is NaN (its network could not be solved), nothing is computed. A Z(2) infinite
    (generators open in the negative sequence) carries no I(2): "2ph" and "1ph" draw no current, and in
    "2ph-e" I(0) = -I(1).
    """
    zero = np.zeros_like(z1)
    note = np.zeros(z1.shape)
    with np.errstate(divide="ignore", invalid="ignore"):
        if fault == "2ph":
            i1 = c / (z1 + z2)
            i0, i2 = zero, -i1
        else:
            earthed = np.abs(z0) <= UNEARTHED_PU  # False where Z(0) is not finite
            if fault == "1ph":
                i1 = c / (z1 + z2 + z0)
                i0 = i2 = i1
                note[~earthed] = NO_EARTH_PATH
            elif fault == "2ph-e":
                z0 = np.where(earthed, z0, 0)
                i1 = np.where(earthed, c / (z1 + z2 * z0 / (z2 + z0)), c / (z1 + z2))
                i2 = np.where(earthed, -i1 * z0 / (z2 + z0), -i1)
                i0 = np.where(earthed, -i1 * z2 / (z2 + z0), 0)
                opened = earthed & np.isinf(z2)
                if np.any(opened):
                    i1 = np.where(opened, c / (z1 + z0), i1)
                    i0, i2 = np.where(opened, -i1, i0), np.where(opened, 0, i2)
                note[~earthed] = SOLVED_AS_2PH
            else:
                raise ValueError("No unbalanced fault %s" % fault)
    cancel = ~(np.isfinite(i0) & np.isfinite(i1) & np.isfinite(i2)) & (note == 0)
    note[cancel] = IMPEDANCES_CANCEL
    unsolved = np.isnan(z2)
    note[unsolved] = NEGATIVE_UNSOLVED
    cancel |= unsolved
    i0, i1, i2 = (np.where(cancel, np.nan, i) for i in (i0, i1, i2))
    return i0, i1, i2, note


def _write_sequence_currents(ppci, bus_idx, i0, i1, i2, note, baseI):
    """The components (per unit) into the ppci in kA and degrees, with their SC_NOTE."""
    for i, magnitude, angle in ((i0, IKSS_SEQ0, PHI_IKSS_SEQ0_DEGREE),
                                (i1, IKSS_SEQ1, PHI_IKSS_SEQ1_DEGREE),
                                (i2, IKSS_SEQ2, PHI_IKSS_SEQ2_DEGREE)):
        ppci["bus"][bus_idx, magnitude] = np.abs(i / baseI)
        ppci["bus"][bus_idx, angle] = np.angle(i, deg=True)
    ppci["bus"][bus_idx, SC_NOTE] = note


def _calc_ikss(net, ppci, bus_idx):
    fault = net._options["fault"]
    case = net._options["case"]
    c = ppci["bus"][bus_idx, C_MIN] if case == "min" else ppci["bus"][bus_idx, C_MAX]
    baseI = ppci["internal"]["baseI"] = ppci["bus"][:, BASE_KV] * np.sqrt(3) / ppci["baseMVA"]

    # Only for test, should correspondant to PF result
    baseZ = ppci["bus"][bus_idx, BASE_KV] ** 2 / ppci["baseMVA"]
    ppci["bus"][bus_idx, R_EQUIV_OHM] = baseZ * ppci["bus"][bus_idx, R_EQUIV]
    ppci["bus"][bus_idx, X_EQUIV_OHM] = baseZ * ppci["bus"][bus_idx, X_EQUIV]

    # init V0 for the superposition method
    # todo: explain the background better
    n_sc_bus = np.shape(bus_idx)[0]
    n_bus = ppci["bus"].shape[0]

    valid_V = True
    if net._options.get("use_pre_fault_voltage", False):
        V0 = np.full((n_bus, n_sc_bus), ppci["bus"][:, [VM]] * np.exp(np.deg2rad(ppci["bus"][:, [VA]]) * 1j))
    else:
        V0 = np.full((n_bus, n_sc_bus), ppci["bus"][bus_idx, C_MAX if case == "max" else C_MIN], dtype=np.complex128)

        if np.any(ppci["branch"][:, TAP] != 1):
            msg = "Calculation does not support calculation of voltages and branch powers for grids that have" \
                  " transformers with rated voltages unequal to bus voltages. Change the transformer data or" \
                  "try using the superposition method by passing 'use_pre_fault_voltage=True'"
            # raise NotImplementedError(msg)
            warnings.warn(msg)
            valid_V = False
    ppci["internal"]["valid_V"] = valid_V

    z_equiv = ppci["bus"][bus_idx, R_EQUIV] + ppci["bus"][bus_idx, X_EQUIV] * 1j  # removed the abs()
    ikss1 = V0[bus_idx, np.arange(n_sc_bus)] / z_equiv

    if fault == "3ph":
        if net["_options"]["inverse_y"]:
            Zbus = ppci["internal"]["Zbus"]
            # I don't know how to do this without reshape
            V_ikss = V0 - ikss1 * Zbus[:, bus_idx] if valid_V else -ikss1 * Zbus[:, bus_idx]
        else:
            ybus_fact = ppci["internal"]["ybus_fact"]
            V_ikss = np.zeros((n_bus, n_sc_bus), dtype=np.complex128)
            for ix, b in enumerate(bus_idx):
                ikss = np.zeros((n_bus, 1), dtype=np.complex128)
                ikss[b] = ikss1[ix]
                V_ikss[:, [ix]] = V0[:, [ix]] - ybus_fact(ikss) if valid_V else -ybus_fact(ikss)

        V_ikss[np.abs(V_ikss) < 1e-10] = 0
        # ikss1 = -Ybus.dot(V_ikss) / baseI.reshape(-1, 1)
        # ikss1 = ikss1[bus_idx]
        # ikss1 = c / z_equiv / ppci["bus"][bus_idx, BASE_KV] / np.sqrt(3) * ppci["baseMVA"]
        # ikss1 = c / z_equiv / baseI[bus_idx]  # should be same as above
        ikss1 /= baseI[bus_idx]
        # added abs here:
        ppci["bus"][bus_idx, IKSS1] = abs(ikss1)
        # added angle calculation in degree:
        ppci["bus"][bus_idx, PHI_IKSS1_DEGREE] = np.angle(ikss1, deg=True)
        ppci["internal"]["V_ikss"] = V_ikss
    elif fault == "2ph":
        z2 = ppci["bus"][bus_idx, R_EQUIV2] + ppci["bus"][bus_idx, X_EQUIV2] * 1j
        with np.errstate(invalid="ignore"):  # Z(2) NaN, noted by _sequence_currents
            ppci["bus"][bus_idx, IKSS1] = np.abs(c / (z_equiv + z2) / ppci["bus"][bus_idx, BASE_KV] * ppci["baseMVA"])

    _current_source_current(net, ppci, bus_idx)

    ikss = ppci["bus"][bus_idx, IKSS1] + ppci["bus"][bus_idx, IKSS2]
    if fault == "3ph":
        ppci["bus"][bus_idx, SKSS] = np.sqrt(3) * ikss * ppci["bus"][bus_idx, BASE_KV]
    elif fault == "2ph":
        ppci["bus"][bus_idx, SKSS] = ikss * ppci["bus"][bus_idx, BASE_KV] / np.sqrt(3)

    # Correct voltage of generator bus inside power station
    if np.any(~np.isnan(ppci["bus"][:, K_SG])):
        gen_bus_idx = bus_idx[~np.isnan(ppci["bus"][bus_idx, K_SG])]
        ppci["bus"][gen_bus_idx, IKSS1] *=\
            (ppci["bus"][gen_bus_idx, V_G] / ppci["bus"][gen_bus_idx, BASE_KV])
        ppci["bus"][gen_bus_idx, SKSS] *=\
            (ppci["bus"][gen_bus_idx, V_G] / ppci["bus"][gen_bus_idx, BASE_KV])

    # the symmetrical components of the equivalent voltage source's current, scaled as IKSS1
    if fault == "3ph":
        i1 = ppci["bus"][bus_idx, IKSS1] * np.exp(1j * np.deg2rad(ppci["bus"][bus_idx, PHI_IKSS1_DEGREE]))
        zero = np.zeros_like(i1)
        _write_sequence_currents(ppci, bus_idx, zero, i1, zero, np.zeros(n_sc_bus), 1.)
    else:
        i0, i1, i2, note = _sequence_currents(fault, c, z_equiv, z2)
        k_sg = ppci["bus"][bus_idx, K_SG]
        scale = np.where(np.isnan(k_sg), 1., ppci["bus"][bus_idx, V_G] / ppci["bus"][bus_idx, BASE_KV])
        _write_sequence_currents(ppci, bus_idx, i0, i1, i2, note, baseI[bus_idx] / scale)


def _calc_ikss_1ph(net, ppci, ppci_0, bus_idx):
    """
    Ikss of the faults to earth, "1ph" and "2ph-e", from the positive- and the zero-sequence
    networks and Z(2) (R_EQUIV2, X_EQUIV2), with their symmetrical components (_sequence_currents).
    """
    case = net._options["case"]
    fault = net._options["fault"]
    c = ppci["bus"][bus_idx, C_MIN] if case == "min" else ppci["bus"][bus_idx, C_MAX]
    ppci["internal"]["baseI"] = ppci["bus"][:, BASE_KV] * np.sqrt(3) / ppci["baseMVA"]
    ppci_0["internal"]["baseI"] = ppci_0["bus"][:, BASE_KV] * np.sqrt(3) / ppci_0["baseMVA"]

    z1 = ppci["bus"][bus_idx, R_EQUIV] + ppci["bus"][bus_idx, X_EQUIV] * 1j
    z2 = ppci["bus"][bus_idx, R_EQUIV2] + ppci["bus"][bus_idx, X_EQUIV2] * 1j
    z0 = ppci_0["bus"][bus_idx, R_EQUIV] + ppci_0["bus"][bus_idx, X_EQUIV] * 1j
    z_equiv = abs(z1 + z2 + z0)

    # Only for test, should correspondant to PF result
    baseZ = ppci["bus"][bus_idx, BASE_KV] ** 2 / ppci["baseMVA"]
    ppci["bus"][bus_idx, R_EQUIV_OHM] = baseZ * ppci['bus'][bus_idx, R_EQUIV]
    ppci["bus"][bus_idx, X_EQUIV_OHM] = baseZ * ppci['bus'][bus_idx, X_EQUIV]
    ppci_0["bus"][bus_idx, R_EQUIV_OHM] = baseZ * ppci_0['bus'][bus_idx, R_EQUIV]
    ppci_0["bus"][bus_idx, X_EQUIV_OHM] = baseZ * ppci_0['bus'][bus_idx, X_EQUIV]

    # # ppci["bus"][bus_idx, IKSS1] = abs(c * ppci["internal"]["baseI"][bus_idx] * ppci["baseMVA"] / (z_equiv * baseZ))
    # # ppci_0["bus"][bus_idx, IKSS1] = abs(c * ppci_0["internal"]["baseI"][bus_idx] * ppci["baseMVA"] / (z_equiv * baseZ))
    # ppci["bus"][bus_idx, IKSS1] = abs(np.sqrt(3) * c / z_equiv / ppci["bus"][bus_idx, BASE_KV] * ppci["baseMVA"])
    # ppci_0["bus"][bus_idx, IKSS1] = abs(np.sqrt(3) * c / z_equiv / ppci_0["bus"][bus_idx, BASE_KV] * ppci["baseMVA"])
    ppci["bus"][bus_idx, IKSS1] = np.sqrt(3) * c / z_equiv / ppci["bus"][bus_idx, BASE_KV] * ppci["baseMVA"]
    ppci_0["bus"][bus_idx, IKSS1] = np.sqrt(3) * c / z_equiv / ppci_0["bus"][bus_idx, BASE_KV] * ppci_0["baseMVA"]
    ppci["bus"][bus_idx, PHI_IKSS1_DEGREE] = 0
    ppci_0["bus"][bus_idx, PHI_IKSS1_DEGREE] = 0

    if ppci_0["internal"].get("zero_solved", True):
        i0, i1, i2, note = _sequence_currents(fault, c, z1, z2, z0)
    else:
        i0 = i1 = i2 = np.full(z1.shape, np.nan, dtype=np.complex128)
        note = np.full(z1.shape, ZERO_UNSOLVED)
    _write_sequence_currents(ppci, bus_idx, i0, i1, i2, note, ppci["internal"]["baseI"][bus_idx])
    # Ikss: the largest current of the faulted phases, a in "1ph" (eq. 54), b or c in "2ph-e"
    # (eq. 48, 49); not computed where the components are not
    if fault == "2ph-e":
        _, i_b, i_c = _phase_currents(i0, i1, i2)
        ikss = np.maximum(np.abs(i_b), np.abs(i_c)) / ppci["internal"]["baseI"][bus_idx]
        ppci["bus"][bus_idx, IKSS1] = ikss
        ppci_0["bus"][bus_idx, IKSS1] = ikss
    not_computed = np.isnan(i1)
    ppci["bus"][bus_idx[not_computed], IKSS1] = np.nan
    ppci_0["bus"][bus_idx[not_computed], IKSS1] = np.nan

    _current_source_current(net, ppci, bus_idx)


def _current_source_current(net, ppci, bus_idx):
    """
    The current of the sgen that are current sources (IKCV) and what they add to the faults at bus_idx (IKSS2).

    In "3ph" with case "max" and no current_angle_degree it is the last term of formula (34) of IEC 60909-0:2016,
    1/Zii * sum(Zij * IskPFj), where "Zii, Zij are the absolute values of the elements of the nodal impedance matrix
    of the positive-sequence system" (7.2.1): a sum of magnitudes.

    In the unbalanced faults it is that of formulas (47), "2ph", (51) and (52), "2ph-e", and (55), "1ph". In each of
    them, and in (53) for the current to earth, sum(Z(1)ij * I(1)skj) stands beside cmax Un / sqrt(3), with the same
    factor of Z(1)ii, Z(2)ii and Z(0)ii: the current sources add to I''k of the equivalent voltage source the share by
    which they raise its voltage (SOURCE_RISE). The source current is that of the fault
    (ppc_conversion._source_current_factor).

    Interpretations: (47), (51) to (53) and (55) sum magnitudes as (34) does, though their legends say only "elements of
    the nodal impedance matrix" (IEC 60909-0:2026, 7.3 to 7.5: "the absolute value of the element"). With
    current_angle_degree, the angles the user gives count and the currents add up as phasors, in every fault; the
    branch currents of "3ph" are those of the phasors in both cases (IKSS2_PHASOR), so that they balance at every bus.
    use_pre_fault_voltage, which is not a method of the standard, adds phasors.
    """
    case = net._options["case"]
    fault_impedance = net._options["fault_impedance"]
    ppci["bus"][:, IKCV] = 0
    ppci["bus"][:, PHI_IKCV_DEGREE] = -90
    ppci["bus"][:, IKSS2] = 0
    ppci["bus"][:, SOURCE_RISE] = 0
    type_c = net._options["use_pre_fault_voltage"]
    # sgen current source contribution only for Type A and case "max" or type C:
    if case != "max" and not type_c:
        return

    bus_lookup = net["_pd2ppc_lookups"]["bus"]
    fault = net._options["fault"]
    # _is_elements_final exists for some reason, and weirdly it can be different than _is_elements. 
    # it is not documented anywhere why it exists and I don't have any time to find out, but this here fixes the problem.

    # one whose data are missing is left out: the faults of its island are not computed (_missing_sgen_data)
    complete = net._is_elements_final["sgen"] & (ppci["internal"]["sgen_missing"] == "")
    if not np.any(complete):
        return
    sources = _current_sources(net, complete)
    sgen = net.sgen[sources]
    if len(sgen) == 0:
        return
    sgen_angle = _source_angles(net)
    if sgen_angle is not None:
        sgen_angle = np.deg2rad(sgen_angle[sources])

    baseI = ppci["internal"]["baseI"]
    sgen_buses = sgen.bus.values
    sgen_buses_ppc = bus_lookup[sgen_buses]

    if type_c:
        # voltage difference between pre-fault condition and the voltage from the calculation with
        # rotating machines only is used to determine the current injection. The parameter kappa here
        # is used to denote the maximal current contribution of the sgen in the short-circuit case "Type C"
        V_ikss = ppci["internal"]["V_ikss"]
        i_sgen_n_pu = (sgen.sn_mva.values.reshape(-1, 1) / net.sn_mva)
        delta_V = ppci["bus"][sgen_buses_ppc][:, [VM]] - np.abs(V_ikss[sgen_buses_ppc])
        i_sgen_pu = np.where(sgen.k.values.reshape(-1, 1) * delta_V < sgen.kappa.values.reshape(-1, 1),
                             sgen.k.values.reshape(-1, 1) * i_sgen_n_pu * delta_V,
                             i_sgen_n_pu * sgen.kappa.values.reshape(-1, 1))
        i_sgen_pu = np.abs(i_sgen_pu)
        extra_angle = ppci["bus"][sgen_buses_ppc, VA]
    else:
        i_sgen_pu = (sgen.sn_mva.values / net.sn_mva * _source_current_factor(net)[0][sources])
        extra_angle = 0

    if sgen_angle is not None:
        i_sgen_pu = i_sgen_pu * np.exp(sgen_angle * 1j)
    # if case == "min":
    #     i_sgen_pu *= 0

    buses, ikcv_pu, _ = _sum_by_group(sgen_buses_ppc, i_sgen_pu, i_sgen_pu)
    ikcv_pu = ikcv_pu.flatten()
    ppci["bus"][buses, [IKCV]] = ikcv_pu if sgen_angle is None else np.abs(ikcv_pu)
    if sgen_angle is not None:
        ppci["bus"][buses, PHI_IKCV_DEGREE] = np.angle(ikcv_pu, deg=True)

    if fault != "3ph":
        c = ppci["bus"][bus_idx, C_MAX]
        ppci["bus"][bus_idx, SOURCE_RISE] = _source_voltage(net, ppci, buses, ikcv_pu, bus_idx, sgen_angle is None) / c
        ppci["bus"][bus_idx, IKSS2] = ppci["bus"][bus_idx, IKSS1] * ppci["bus"][bus_idx, SOURCE_RISE]
        ppci["bus"][:, PHI_IKSS2_DEGREE] = 0
        ppci["bus"][buses, IKCV] /= baseI[buses]
        return

    if net["_options"]["inverse_y"]:
        Zbus = ppci["internal"]["Zbus"]
        diagZ = np.diag(Zbus).copy()  # here diagZ is not writeable
        if sgen_angle is None:
            ppci["bus"][buses, PHI_IKCV_DEGREE] = -np.angle(diagZ[buses], deg=True) + extra_angle
        diagZ[bus_idx] += fault_impedance
        i_kss_2 = 1 / diagZ * np.dot(Zbus, ppci["bus"][:, IKCV] * np.exp(np.deg2rad(ppci["bus"][:, PHI_IKCV_DEGREE]) * 1j))
    else:
        ybus_fact = ppci["internal"]["ybus_fact"]
        diagZ = _calc_zbus_diag(net, ppci)
        if sgen_angle is None:
            ppci["bus"][buses, PHI_IKCV_DEGREE] = -np.angle(diagZ[buses], deg=True) + extra_angle
        diagZ[bus_idx] += fault_impedance
        i_kss_2 = ybus_fact(ppci["bus"][:, IKCV] * np.exp(np.deg2rad(ppci["bus"][:, PHI_IKCV_DEGREE]) * 1j)) / diagZ

    ppci["bus"][:, IKSS2] = ppci["bus"][:, IKSS2_PHASOR] = np.abs(i_kss_2 / baseI)
    if sgen_angle is None and not type_c:
        v_abs = _source_voltage(net, ppci, buses, ikcv_pu, bus_idx, True)
        ppci["bus"][bus_idx, IKSS2] = v_abs / np.abs(diagZ[bus_idx]) / baseI[bus_idx]
    ppci["bus"][:, PHI_IKSS2_DEGREE] = np.angle(i_kss_2, deg=True)
    ppci["bus"][buses, IKCV] /= baseI[buses]


def _source_voltage(net, ppci, buses, current, bus_idx, magnitudes):
    """
    sum(Z(1)ij * Ij) at the ppci buses bus_idx (i), per unit, of the currents of the ppci buses given (j): the sum of
    magnitudes, or the magnitude of the phasors' sum.
    """
    v = np.zeros(len(bus_idx), dtype=np.float64 if magnitudes else np.complex128)
    for bus, i_source in zip(buses, current):
        z = _z_columns(net, ppci, [bus])[bus_idx, 0]
        v += np.abs(z) * i_source if magnitudes else z * i_source
    return np.abs(v)


def _calc_ip(net, ppci):
    ip = np.sqrt(2) * (ppci["bus"][:, KAPPA] * ppci["bus"][:, IKSS1] + ppci["bus"][:, IKSS2])
    ppci["bus"][:, IP] = ip


def _calc_ith(net, ppci):
    tk_s = net["_options"]["tk_s"]
    kappa = ppci["bus"][:, KAPPA]
    f = net.f_hz
    n = _thermal_n(net, ppci)
    # IEC 60909-0:2016, annex A, for any kappa: m tends to 2 as kappa tends to 2 (no resistance), and above 2 grows
    # as (kappa - 1)^(4 f Tk), inf beyond float64 and for kappa inf; NaN stays NaN
    m = np.full(len(kappa), 2.)
    formula = kappa != 2
    with np.errstate(over="ignore", invalid="ignore"):
        ln_kappa = np.log(kappa[formula] - 1)
        m[formula] = np.expm1(4 * f * tk_s * ln_kappa) / (2 * f * tk_s * ln_kappa)
    m[np.isposinf(kappa)] = np.inf
    ppci["bus"][:, M] = m
    ith = (ppci["bus"][:, IKSS1] + ppci["bus"][:, IKSS2]) * np.sqrt(m + n)
    ppci["bus"][:, ITH] = ith


def _thermal_n(net, ppci):
    """
    The factor n of Ith at each bus (N): with the option ik, that of IEC 60909-0:2016, annex A, of I''k / Ik
    (breaking._n_factor), 1 where Ik is NaN, and NaN where Ik is 0 (a fault fed by asynchronous machines alone, for
    which annex A has no n); else 1, as clause 14 allows "For distribution networks (far-from-generator short
    circuits)".
    """
    n = np.ones(ppci["bus"].shape[0])
    if net._options.get("ik") and net._options["fault"] == "3ph":
        ikss = ppci["bus"][:, IKSS1] + ppci["bus"][:, IKSS2]
        ik = ppci["bus"][:, IK]
        with np.errstate(divide="ignore", invalid="ignore"):
            n = np.where(np.isnan(ik), 1., np.where(ik > 0, _n_factor(ikss / ik, net._options["tk_s"]), np.nan))
    ppci["bus"][:, N] = n
    return n


def _voltages_of_currents(net, ppci, current):
    """
    The voltage of every internal bus (row) in each fault (column), per unit, of the currents in kA fed into every
    bus (column) in each fault (row): Zbus times them, from its inverse or Ybus's factorization.
    """
    current = (current * ppci["internal"]["baseI"]).T
    if net["_options"]["inverse_y"]:
        return np.dot(ppci["internal"]["Zbus"], current)
    ybus_fact = ppci["internal"]["ybus_fact"]
    V = np.zeros(current.shape, dtype=np.complex128)
    for ix in range(current.shape[1]):
        V[:, ix] = ybus_fact(current[:, ix])
    return V


def _calc_branch_currents(net, ppci, bus_idx):
    """
    pandapower's branch currents of the unbalanced faults: the whole fault current spread by the positive-sequence
    network, a simplification. The exact currents are those of each sequence (_calc_branch_sequences).
    """
    n_sc_bus = np.shape(bus_idx)[0]

    case = net._options["case"]
    minmax = np.nanmin if case == "min" else np.nanmax

    Yf = ppci["internal"]["Yf"]
    Yt = ppci["internal"]["Yt"]
    baseI = ppci["internal"]["baseI"]
    n_bus = ppci["bus"].shape[0]
    fb = np.real(ppci["branch"][:, 0]).astype(np.int64)
    tb = np.real(ppci["branch"][:, 1]).astype(np.int64)

    # calculate voltage source branch current
    if net["_options"]["inverse_y"]:
        Zbus = ppci["internal"]["Zbus"]
        V_ikss = (ppci["bus"][:, IKSS1] * baseI) * Zbus
        V_ikss = V_ikss[:, bus_idx]
    else:
        ybus_fact = ppci["internal"]["ybus_fact"]
        V_ikss = np.zeros((n_bus, n_sc_bus), dtype=np.complex128)
        for ix, b in enumerate(bus_idx):
            ikss = np.zeros(n_bus, dtype=np.complex128)
            ikss[b] = ppci["bus"][b, IKSS1] * baseI[b]
            V_ikss[:, ix] = ybus_fact(ikss)

    ikss1_all_f = np.conj(Yf.dot(V_ikss))
    ikss1_all_t = np.conj(Yt.dot(V_ikss))
    ikss1_all_f[abs(ikss1_all_f) < 1e-10] = 0.
    ikss1_all_t[abs(ikss1_all_t) < 1e-10] = 0.

    # add current source branch current if there is one
    current_sources = any(~np.isnan(ppci["bus"][:, IKCV])) and np.any(ppci["bus"][:, IKCV] != 0)
    if current_sources:
        current = np.where(_in_island(ppci, bus_idx), -ppci["bus"][:, IKCV], 0.)
        for ix, b in enumerate(bus_idx):
            current[ix, b] += ppci["bus"][b, IKSS2]

        V = _voltages_of_currents(net, ppci, current)

        fb = np.real(ppci["branch"][:, 0]).astype(np.int64)
        tb = np.real(ppci["branch"][:, 1]).astype(np.int64)
        ikss2_all_f = np.conj(Yf.dot(V))
        ikss2_all_t = np.conj(Yt.dot(V))

        ikss_all_f = abs(ikss1_all_f + ikss2_all_f)
        ikss_all_t = abs(ikss1_all_t + ikss2_all_t)
    else:
        ikss_all_f = abs(ikss1_all_f)
        ikss_all_t = abs(ikss1_all_t)

    if net._options["return_all_currents"]:
        ppci["internal"]["branch_ikss_f"] = ikss_all_f / baseI[fb, None]
        ppci["internal"]["branch_ikss_t"] = ikss_all_t / baseI[tb, None]
    else:
        ikss_all_f[abs(ikss_all_f) < 1e-10] = np.nan
        ikss_all_t[abs(ikss_all_t) < 1e-10] = np.nan
        ppci["branch"][:, IKSS_F] = np.nan_to_num(minmax(ikss_all_f, axis=1) / baseI[fb])
        ppci["branch"][:, IKSS_T] = np.nan_to_num(minmax(ikss_all_t, axis=1) / baseI[tb])

    if net._options["ip"]:
        kappa = ppci["bus"][:, KAPPA]
        if current_sources:
            ip_all_f = np.sqrt(2) * (ikss1_all_f * kappa[bus_idx] + ikss2_all_f)
            ip_all_t = np.sqrt(2) * (ikss1_all_t * kappa[bus_idx] + ikss2_all_t)
        else:
            ip_all_f = np.sqrt(2) * ikss1_all_f * kappa[bus_idx]
            ip_all_t = np.sqrt(2) * ikss1_all_t * kappa[bus_idx]

        if net._options["return_all_currents"]:
            ppci["internal"]["branch_ip_f"] = abs(ip_all_f) / baseI[fb, None]
            ppci["internal"]["branch_ip_t"] = abs(ip_all_t) / baseI[tb, None]
        else:
            ip_all_f[abs(ip_all_f) < 1e-10] = np.nan
            ip_all_t[abs(ip_all_t) < 1e-10] = np.nan
            # kappa inf (_kappa) gives ip inf, not float64's largest number
            ppci["branch"][:, IP_F] = np.nan_to_num(minmax(abs(ip_all_f), axis=1) / baseI[fb], posinf=np.inf)
            ppci["branch"][:, IP_T] = np.nan_to_num(minmax(abs(ip_all_t), axis=1) / baseI[tb], posinf=np.inf)

    if net._options["ith"]:
        # the faulted bus's n (_thermal_n)
        n = ppci["bus"][bus_idx, N]
        m = ppci["bus"][bus_idx, M]
        ith_all_f = ikss_all_f * np.sqrt(m + n)
        ith_all_t = ikss_all_t * np.sqrt(m + n)

        if net._options["return_all_currents"]:
            ppci["internal"]["branch_ith_f"] = ith_all_f / baseI[fb, None]
            ppci["internal"]["branch_ith_t"] = ith_all_t / baseI[tb, None]
        else:
            ppci["branch"][:, ITH_F] = np.nan_to_num(minmax(ith_all_f, axis=1) / baseI[fb], posinf=np.inf)
            ppci["branch"][:, ITH_T] = np.nan_to_num(minmax(ith_all_t, axis=1) / baseI[tb], posinf=np.inf)

    # Update bus index for branch results
    if net._options["return_all_currents"]:
        ppci["internal"]["br_res_ks_ppci_bus"] = bus_idx
        _keep_branch_rows(ppci)


def nan_minmax(a, rows, argminmax):
    # because numpy won't sort complex values by magnitude :(
    rows_allnan = np.isnan(a[rows, :]).all(axis=1)
    aa = a[rows, :]
    minmax_a = np.zeros(a.shape[0], dtype=np.complex128)
    minmax_a[~rows_allnan] = aa[~rows_allnan, argminmax(np.abs(aa[~rows_allnan, :]), axis=1)]
    return minmax_a


def _calc_branch_currents_complex(net, ppci, bus_idx):
    net["ppci"] = ppci  #todo remove this

    case = net._options["case"]
    minmax = np.nanmin if case == "min" else np.nanmax
    argminmax = np.nanargmin if case == "min" else np.nanargmax

    ikss1 = ppci["bus"][:, IKSS1] * np.exp(1j * np.deg2rad(ppci["bus"][:, PHI_IKSS1_DEGREE]))
    V_ikss = ppci["internal"]["V_ikss"]
    valid_V = ppci["internal"]["valid_V"]

    Yf = ppci["internal"]["Yf"]
    Yt = ppci["internal"]["Yt"]
    baseI = ppci["internal"]["baseI"]
    fb = np.real(ppci["branch"][:, 0]).astype(np.int64)
    tb = np.real(ppci["branch"][:, 1]).astype(np.int64)

    # branch = ppci["branch"]
    # offtap = np.flatnonzero(branch[:, TAP] != 1)
    # if len(offtap) != 0:
    #     branch[offtap, BR_R] *= branch[offtap, TAP]
    #     branch[offtap, BR_X] *= branch[offtap, TAP]
    #     Ybus_corr, _, _ = makeYbus(ppci["baseMVA"], ppci["bus"], branch)
    #     Zbus = inv(Ybus_corr.toarray())
    # else:
    #     Zbus = ppci["internal"]["Zbus"]

    # # calculate voltage source branch current
    # if net["_options"]["inverse_y"]:
    #     Zbus = ppci["internal"]["Zbus"]
    #     ikss1 = ppci["bus"][:, IKSS1] * np.exp(1j * np.deg2rad(ppci["bus"][:, PHI_IKSS1_DEGREE]))
    #     # V_ikss1 = (ikss1 * baseI * Zbus)  # making it a complex calculation
    #     # V_ikss1 = V_ikss1[:, bus_idx]
    #     # V_ikss11 = V_ikss1[np.argmax(np.abs(V_ikss1), axis=0), np.arange(V_ikss1.shape[1])] - V_ikss1  # numpy indexing issue
    #     # todo explain formula
    #     V_ikss = V0 - Zbus[:, bus_idx] / Zbus[bus_idx, bus_idx] * V0[bus_idx]
    #     V_ikss[np.abs(V_ikss) < 1e-10] = 0
    #     # ikss1 = ppci["internal"]["Ybus"] * V_ikss
    #     V_ikss[0] / Zbus[bus_idx,bus_idx] / ppci["bus"][bus_idx, BASE_KV] / np.sqrt(3) * ppci["baseMVA"]
    #     print(abs(V_ikss), np.angle(V_ikss, deg=True))
    #     I0 = ppci["internal"]["Ybus"] * V0
    #     ikss1[bus_idx] = I0[bus_idx] - ikss1[bus_idx]
    #     abs(V0[0]) / Zbus[bus_idx, bus_idx] / ppci["bus"][bus_idx, BASE_KV] / np.sqrt(3) * ppci["baseMVA"]
    #
    # else:
    #     # todo
    #     ybus_fact = ppci["internal"]["ybus_fact"]
    #     V_ikss = np.zeros((n_bus, n_sc_bus), dtype=np.complex128)
    #     for ix, b in enumerate(bus_idx):
    #         ikss = np.zeros(n_bus, dtype=np.complex128)
    #         ikss[b] = ppci["bus"][b, IKSS1] * np.exp(1j * np.deg2rad(ppci["bus"][b, PHI_IKSS1_DEGREE])) * baseI[b]
    #         V_ikss[:, ix] = ybus_fact(ikss)

    # net_copy = copy.deepcopy(net)
    # pp.runpp(net_copy)
    # Ybus_p = net_copy._ppc["internal"]["Ybus"]
    # Yf_p = net_copy._ppc["internal"]["Yf"]
    # Yt_ = net_copy._ppc["internal"]["Yt"]
    # from scipy.linalg import inv
    # Zbus_p = inv(Ybus_p.toarray())

    # V_ikss_p = (ikss1 * baseI * Zbus_p)[:, bus_idx]
    #

    # z = 1.05 / (ikss1 * baseI)[bus_idx]
    # # ppci["bus"][0, [4, 5]] = 0
    # ppci["bus"][bus_idx, 4] = z.real
    # ppci["bus"][bus_idx, 5] = z.imag
    # Ybus, Yf, Yt = makeYbus(ppci["baseMVA"], ppci["bus"], ppci["branch"])
    # Zbus = inv(Ybus.toarray())
    # V_ikss = (ikss1 * baseI * Zbus)[:, bus_idx]

    # if len(tap_branch) != 0:
    #     factor[tap_branch[:, F_BUS].real.astype(np.int64)] = tap_branch[:, TAP].real

    # branch = ppci["branch"]
    # offtap = np.flatnonzero(branch[:, TAP] != 1)
    # if len(offtap) != 0:
    #     branch[offtap, BR_R] *= branch[offtap, TAP]
    #     branch[offtap, BR_X] *= branch[offtap, TAP]
    #     Ybus_corr, Yf, Yt = makeYbus(ppci["baseMVA"], ppci["bus"], branch)
    #     Zbus = inv(Ybus_corr.toarray())
    # else:
    #     Zbus = ppci["internal"]["Zbus"]

    # V_ikss = V_ikss[np.argmax(np.abs(V_ikss), axis=0), np.arange(V_ikss.shape[1])] - V_ikss  # numpy indexing issue

    # V_ikss = V0 - V_ikss  # numpy indexing issue
    # V_ikss[bus_idx] = - 1.05  # numpy indexing issue
    # Ybus = ppci["internal"]["Ybus"]
    # diff_i = Ybus @ V_ikss
    # V2=((diff_i + ikss1 * baseI) * Zbus)[:, bus_idx]

    ikss1_all_f = Yf.dot(V_ikss)
    ikss1_all_t = Yt.dot(V_ikss)
    ikss1_all_f[np.abs(ikss1_all_f) < 1e-10] = 0.
    ikss1_all_t[np.abs(ikss1_all_t) < 1e-10] = 0.

    # add current source branch current if there is one
    current_sources = any(~np.isnan(ppci["bus"][:, IKCV])) and np.any(ppci["bus"][:, IKCV] != 0)
    if current_sources:
        ikcv = ppci["bus"][:, IKCV] * np.exp(np.deg2rad(ppci["bus"][:, PHI_IKCV_DEGREE]) * 1j)
        ikss2 = ppci["bus"][:, IKSS2_PHASOR] * np.exp(1j * np.deg2rad(ppci["bus"][:, PHI_IKSS2_DEGREE]))
        current = np.where(_in_island(ppci, bus_idx), ikcv, 0.)
        # np.fill_diagonal(current, current.diagonal() - ikss2)
        for ix, b in enumerate(bus_idx):
            # current[ix, b] -= ppci["bus"][b, IKSS2] * np.exp(np.deg2rad(ppci["bus"][b, PHI_IKSS2_DEGREE])*1j)
            current[ix, b] -= ikss2[b]

        V = _voltages_of_currents(net, ppci, current)

        fb = np.real(ppci["branch"][:, 0]).astype(np.int64)
        tb = np.real(ppci["branch"][:, 1]).astype(np.int64)

        V[np.abs(V) < 1e-10] = 0

        ikss2_all_f = Yf.dot(V)
        ikss2_all_t = Yt.dot(V)
        ikss2_all_f[np.abs(ikss2_all_f) < 1e-10] = 0.
        ikss2_all_t[np.abs(ikss2_all_t) < 1e-10] = 0.

        V_ikss += V  # superposition
        if not net._options["use_pre_fault_voltage"]:
            ppci["internal"]["V_ikcv"] = V  # for _calc_branch_sequences

        # ikss_all_f = Yf.dot(V_ikss)
        # ikss_all_t = Yt.dot(V_ikss)
        ikss_all_f = ikss1_all_f + ikss2_all_f
        ikss_all_t = ikss1_all_t + ikss2_all_t

    else:

        ikss_all_f = ikss1_all_f
        ikss_all_t = ikss1_all_t

    # ikss_all_f[np.abs(ikss_all_f) < 1e-10] = np.nan
    # ikss_all_t[np.abs(ikss_all_t) < 1e-10] = np.nan

    # calculate active and reactive power, voltages
    skss_all_f = np.conj(ikss_all_f) * V_ikss[fb]
    pkss_all_f = skss_all_f.real
    qkss_all_f = skss_all_f.imag

    skss_all_t = np.conj(ikss_all_t) * V_ikss[tb]
    pkss_all_t = skss_all_t.real
    qkss_all_t = skss_all_t.imag

    rows_fb = np.arange(len(fb))
    rows_tb = np.arange(len(tb))
    minmax_vkss_all_f = V_ikss[fb][rows_fb, argminmax(np.abs(V_ikss[fb]), axis=1)].flatten()
    minmax_vkss_all_t = V_ikss[tb][rows_tb, argminmax(np.abs(V_ikss[tb]), axis=1)].flatten()

    ikss_all_f[abs(ikss_all_f) < 1e-10] = np.nan
    ikss_all_t[abs(ikss_all_t) < 1e-10] = np.nan
    # minmax_ikss_all_f = ikss_all_f[rows_fb, argminmax(np.abs(ikss_all_f), axis=1)].flatten()
    # minmax_ikss_all_t = ikss_all_t[rows_tb, argminmax(np.abs(ikss_all_t), axis=1)].flatten()
    minmax_ikss_all_f = nan_minmax(ikss_all_f, rows_fb, argminmax)
    minmax_ikss_all_t = nan_minmax(ikss_all_t, rows_tb, argminmax)

    if net._options["return_all_currents"]:
        ppci["internal"]["branch_ikss_f"] = np.nan_to_num(np.abs(ikss_all_f)) / baseI[fb, None]
        ppci["internal"]["branch_ikss_t"] = np.nan_to_num(np.abs(ikss_all_t)) / baseI[tb, None]

        ppci["internal"]["branch_ikss_angle_f"] = np.nan_to_num(np.angle(ikss_all_f, deg=True))
        ppci["internal"]["branch_ikss_angle_t"] = np.nan_to_num(np.angle(ikss_all_t, deg=True))

        if valid_V:
            ppci["internal"]["branch_pkss_f"] = np.nan_to_num(pkss_all_f) * ppci["baseMVA"]
            ppci["internal"]["branch_pkss_t"] = np.nan_to_num(pkss_all_t) * ppci["baseMVA"]

            ppci["internal"]["branch_qkss_f"] = np.nan_to_num(qkss_all_f) * ppci["baseMVA"]
            ppci["internal"]["branch_qkss_t"] = np.nan_to_num(qkss_all_t) * ppci["baseMVA"]

            ppci["internal"]["branch_vkss_f"] = np.nan_to_num(np.abs(V_ikss[fb]))
            ppci["internal"]["branch_vkss_t"] = np.nan_to_num(np.abs(V_ikss[tb]))

            ppci["internal"]["branch_vkss_angle_f"] = np.nan_to_num(np.angle(V_ikss[fb], deg=True))
            ppci["internal"]["branch_vkss_angle_t"] = np.nan_to_num(np.angle(V_ikss[tb], deg=True))
    else:
        # ikss_all_f[np.abs(ikss_all_f) < 1e-10] = np.nan
        # ikss_all_t[np.abs(ikss_all_t) < 1e-10] = np.nan
        ppci["branch"][:, IKSS_F] = np.abs(minmax_ikss_all_f) / baseI[fb]
        ppci["branch"][:, IKSS_ANGLE_F] = np.angle(minmax_ikss_all_f, deg=True)
        ppci["branch"][:, IKSS_T] = np.abs(minmax_ikss_all_t) / baseI[tb]
        ppci["branch"][:, IKSS_ANGLE_T] = np.angle(minmax_ikss_all_t, deg=True)

        if valid_V:
            ppci["branch"][:, PKSS_F] = np.nan_to_num(minmax(pkss_all_f, axis=1)) * ppci["baseMVA"]
            ppci["branch"][:, QKSS_F] = np.nan_to_num(minmax(qkss_all_f, axis=1)) * ppci["baseMVA"]

            ppci["branch"][:, PKSS_T] = np.nan_to_num(minmax(pkss_all_t, axis=1)) * ppci["baseMVA"]
            ppci["branch"][:, QKSS_T] = np.nan_to_num(minmax(qkss_all_t, axis=1)) * ppci["baseMVA"]

            ppci["branch"][:, VKSS_MAGN_F] = np.abs(minmax_vkss_all_f)
            ppci["branch"][:, VKSS_MAGN_T] = np.abs(minmax_vkss_all_t)

            ppci["branch"][:, VKSS_ANGLE_F] = np.angle(minmax_vkss_all_f, deg=True)
            ppci["branch"][:, VKSS_ANGLE_T] = np.angle(minmax_vkss_all_t, deg=True)

    if net._options["ip"]:
        kappa = ppci["bus"][:, KAPPA]
        if current_sources:
            ip_all_f = np.sqrt(2) * (ikss1_all_f * kappa[bus_idx] + ikss2_all_f)
            ip_all_t = np.sqrt(2) * (ikss1_all_t * kappa[bus_idx] + ikss2_all_t)
        else:
            ip_all_f = np.sqrt(2) * ikss1_all_f * kappa[bus_idx]
            ip_all_t = np.sqrt(2) * ikss1_all_t * kappa[bus_idx]

        if net._options["return_all_currents"]:
            # a fault without kappa has no ip; kappa inf (_kappa) gives ip inf, not float64's largest number
            no_kappa = np.isnan(kappa[bus_idx])
            for end, ip_all, at in (("f", ip_all_f, fb), ("t", ip_all_t, tb)):
                ppci["internal"]["branch_ip_" + end] = np.where(
                    no_kappa, np.nan, np.nan_to_num(np.abs(ip_all), posinf=np.inf)) / baseI[at, None]
        else:
            ip_all_f[np.abs(ip_all_f) < 1e-10] = np.nan
            ip_all_t[np.abs(ip_all_t) < 1e-10] = np.nan
            # ppci["branch"][:, IP_F] = minmax(np.abs(ip_all_f), axis=1) / baseI[fb]
            # ppci["branch"][:, IP_T] = minmax(np.abs(ip_all_t), axis=1) / baseI[tb]
            ppci["branch"][:, IP_F] = np.nanmax(np.abs(ip_all_f), axis=1) / baseI[fb]
            ppci["branch"][:, IP_T] = np.nanmax(np.abs(ip_all_t), axis=1) / baseI[tb]

    if net._options["ith"]:
        # the faulted bus's n (_thermal_n)
        n = ppci["bus"][bus_idx, N]
        m = ppci["bus"][bus_idx, M]
        ith_all_f = np.abs(ikss_all_f * np.sqrt(m + n))
        ith_all_t = np.abs(ikss_all_t * np.sqrt(m + n))

        if net._options["return_all_currents"]:
            no_kappa = np.isnan(m)
            for end, ith_all, at in (("f", ith_all_f, fb), ("t", ith_all_t, tb)):
                ppci["internal"]["branch_ith_" + end] = np.where(
                    no_kappa, np.nan, np.nan_to_num(np.abs(ith_all), posinf=np.inf)) / baseI[at, None]
        else:
            ith_all_f[np.abs(ith_all_f) < 1e-10] = np.nan
            ith_all_t[np.abs(ith_all_t) < 1e-10] = np.nan
            # ppci["branch"][:, ITH_F] = minmax(np.abs(ith_all_f), axis=1) / baseI[fb]
            # ppci["branch"][:, ITH_T] = minmax(np.abs(ith_all_t), axis=1) / baseI[tb]
            ppci["branch"][:, ITH_F] = np.nanmax(np.abs(ith_all_f), axis=1) / baseI[fb]
            ppci["branch"][:, ITH_T] = np.nanmax(np.abs(ith_all_t), axis=1) / baseI[tb]

    # Update bus index for branch results
    if net._options["return_all_currents"]:
        ppci["internal"]["br_res_ks_ppci_bus"] = bus_idx
        _keep_branch_rows(ppci)


def _keep_branch_rows(ppci):
    """The per-fault branch arrays reduced to the rows chosen by the option branches (branch_rows), if any."""
    from pandapower.results import BRANCH_RESULTS_KEYS
    rows = ppci["internal"].get("branch_rows")
    if rows is None:
        return
    for key in BRANCH_RESULTS_KEYS:
        if key in ppci["internal"] and ppci["internal"][key].shape[0] == ppci["branch"].shape[0]:
            ppci["internal"][key] = ppci["internal"][key][rows]


def _fault_groups(net, ppci, bus_idx):
    """
    The faulted ppci buses in the groups they are solved in: a single group, except for the per-fault branch
    results (branch_results with return_all_currents), whose groups hold at most
    BRANCH_RESULTS_ENTRIES / (n_bus + n_branch) buses each. The results do not depend on the grouping.
    """
    if not (net._options["branch_results"] and net._options["return_all_currents"]):
        return [bus_idx]
    size = max(1, int(BRANCH_RESULTS_ENTRIES // (ppci["bus"].shape[0] + ppci["branch"].shape[0])))
    return [bus_idx[start:start + size] for start in range(0, len(bus_idx), size)]


def _switch_ends(net, index):
    """
    (external branch row, whether it is the row's from end) of each switch given: the end of its line, trafo or
    trafo3w at the switch's bus, or the branch of a bus-bus switch with impedance; row -1 for a bus-bus switch
    whose buses pandapower fuses, whose current is not separable.
    """
    lookup = net._pd2ppc_lookups["branch"]
    switch = net.switch.loc[index]
    rows = np.full(len(switch), -1, dtype=np.int64)
    from_end = np.ones(len(switch), dtype=bool)
    for et, table, columns in (("l", "line", ("from_bus", "to_bus")), ("t", "trafo", ("hv_bus", "lv_bus")),
                               ("t3", "trafo3w", ("hv_bus", "mv_bus", "lv_bus"))):
        mask = (switch.et == et).values
        if not mask.any() or table not in lookup:
            continue
        f, _ = lookup[table]
        position = net[table].index.get_indexer(switch.element.values[mask])
        elements = net[table].iloc[position]
        at = switch.bus.values[mask]
        for leg, column in enumerate(columns):
            here = elements[column].values == at
            # a trafo3w's mv and lv legs start at its star: their end at the bus is the to end
            rows[np.flatnonzero(mask)[here]] = f + (leg * len(net[table]) if table == "trafo3w" else 0) + \
                position[here]
            from_end[np.flatnonzero(mask)[here]] = leg == 0 if table == "trafo3w" else column == columns[0]
    if "switch" in lookup:
        f, _ = lookup["switch"]
        with_impedance = np.asarray(net._impedance_bb_switches, dtype=bool)
        rank = np.cumsum(with_impedance) - 1
        position = net.switch.index.get_indexer(switch.index)
        here = with_impedance[position]
        rows[here] = f + rank[position[here]]
    return rows, from_end


def _chosen_branch_rows(net, ppci):
    """
    The internal branch rows of the elements the option branches names ({table: element indices}), every end
    of each, or None where it names none (every branch).
    """
    branches = net._options.get("branches")
    if branches is None:
        return None
    lookup = net._pd2ppc_lookups["branch"]
    external = []
    for table, index in branches.items():
        if table == "switch":
            rows, _ = _switch_ends(net, index)
            external.extend(rows[rows >= 0])
        elif table in lookup:
            f, _ = lookup[table]
            position = net[table].index.get_indexer(index)
            legs = 3 if table == "trafo3w" else 1
            external.extend(f + leg * len(net[table]) + position for leg in range(legs))
    external = np.unique(np.concatenate([np.atleast_1d(e) for e in external] or [[]]).astype(np.int64))
    branch_is = np.asarray(ppci["internal"]["branch_is"], dtype=bool)
    return (np.cumsum(branch_is) - 1)[external[branch_is[external]]]


def _branch_clocks(net, ppci):
    """
    The degrees by which each internal branch's to end lags its from end: shift_degree of a trafo, shift_mv_degree
    and shift_lv_degree of a trafo3w (whose mv and lv legs start at its star), none elsewhere. The short circuit
    solves without them (calculate_voltage_angles is False); the sequence results turn by them afterwards.
    """
    branch_is = np.asarray(ppci["internal"]["branch_is"], dtype=bool)
    shift = np.zeros(len(branch_is))
    lookup = net._pd2ppc_lookups["branch"]
    if "trafo" in lookup and "shift_degree" in net.trafo:
        f, t = lookup["trafo"]
        shift[f:t] = net.trafo.shift_degree.values.astype(float)
    if "trafo3w" in lookup:
        f, t = lookup["trafo3w"]
        n = len(net.trafo3w)
        for leg, column in ((1, "shift_mv_degree"), (2, "shift_lv_degree")):
            if column in net.trafo3w:
                shift[f + leg * n:f + (leg + 1) * n] = net.trafo3w[column].values.astype(float)
    return np.nan_to_num(shift)[branch_is]


def _islands(ppci):
    """The number of the island of every internal bus: the parts of the network its branches in service join."""
    if "island" not in ppci["internal"]:
        n = ppci["bus"].shape[0]
        fb = ppci["branch"][:, F_BUS].real.astype(np.int64)
        tb = ppci["branch"][:, T_BUS].real.astype(np.int64)
        _, ppci["internal"]["island"] = connected_components(
            coo_matrix((np.ones(len(fb)), (fb, tb)), shape=(n, n)), directed=False)
    return ppci["internal"]["island"]


def _in_island(ppci, bus_idx):
    """
    Whether each internal bus (column) is in the island of each faulted bus (row). A current source feeds the
    faults of its own island only: IEC 60909-0:2016, 7.2.1, formula (34), takes its current by Z_ij, the element
    of the impedance matrix between the faulted bus and the source's, which is 0 where nothing joins them.
    """
    island = _islands(ppci)
    return island[bus_idx][:, None] == island


def _clock_angles(net, ppci):
    """
    (theta, island) of every internal bus: the degrees by which its positive sequence leads that of a bus of its
    island, from the transformers' clocks (_branch_clocks: a branch's to end lags its from end by its shift, as in
    pandapower's power flow), and the number of its island. An island whose clocks disagree around a loop has no
    angles (NaN), with a warning naming its transformers.
    """
    if "clock_angles" in ppci["internal"]:
        return ppci["internal"]["clock_angles"]
    n = ppci["bus"].shape[0]
    fb = ppci["branch"][:, F_BUS].real.astype(np.int64)
    tb = ppci["branch"][:, T_BUS].real.astype(np.int64)
    shift = _branch_clocks(net, ppci)
    island = _islands(ppci)
    links = [[] for _ in range(n)]
    for f, t, degrees in zip(fb, tb, shift):
        links[f].append((t, -degrees))
        links[t].append((f, degrees))
    theta = np.full(n, np.nan)
    for root in np.unique(island, return_index=True)[1]:
        theta[root] = 0.
        waiting = deque([root])
        while waiting:
            at = waiting.popleft()
            for other, degrees in links[at]:
                if np.isnan(theta[other]):
                    theta[other] = theta[at] + degrees
                    waiting.append(other)
    loop = np.abs((theta[tb] - theta[fb] + shift + 180.) % 360. - 180.) > 1e-6
    if np.any(loop):
        logger.warning("The clocks (shift_degree) of %s disagree around a loop: the sequence results at the "
                       "branches of their island are not computed" %
                       ", ".join(_branch_names(net, ppci, np.flatnonzero(loop))))
        theta[np.isin(island, island[fb[loop]])] = np.nan
    ppci["internal"]["clock_angles"] = theta, island
    return theta, island


def _branch_names(net, ppci, rows):
    """'table index' of the elements of internal branch rows."""
    external = np.flatnonzero(ppci["internal"]["branch_is"])[rows]
    names = []
    for table, (f, t) in net._pd2ppc_lookups["branch"].items():
        for row in external[(external >= f) & (external < t)]:
            names.append("%s %s" % (table, net[table].index[(row - f) % len(net[table])]) if table != "switch"
                         else "switch row %d" % (row - f))
    return names


def _z_columns(net, ppci, bus_idx):
    """
    The columns of Zbus at the ppci buses given, from its inverse or Ybus's factorization; NaN for a negative-sequence
    network that could not be solved.
    """
    if not ppci["internal"].get("solved", True):
        return np.full((ppci["bus"].shape[0], len(bus_idx)), np.nan, dtype=np.complex128)
    if net._options["inverse_y"]:
        return ppci["internal"]["Zbus"][:, bus_idx]
    solve = ppci["internal"]["ybus_fact"]
    n = ppci["bus"].shape[0]
    columns = np.zeros((n, len(bus_idx)), dtype=np.complex128)
    for ix, b in enumerate(bus_idx):
        unit = np.zeros(n, dtype=np.complex128)
        unit[b] = 1.
        columns[:, ix] = solve(unit)
    return columns


def _zero_sequence_spread(ppci_0, z0, bus_idx):
    """
    V(0) of every bus (row) over that of the faulted bus, for the faults at bus_idx (columns) solved as "2ph": in a
    part with no path to earth, the voltage that leaves its branches without current, and none in the other parts
    (impedance._voltage_without_current; NaN where there is no such voltage). A part whose Z(0) is above
    UNEARTHED_PU but finite is spread by it, the columns z0.
    """
    spread = z0 / z0[bus_idx, np.arange(len(bus_idx))]
    unearthed = ppci_0["internal"]["unearthed"][bus_idx]
    spread[:, unearthed] = _unearthed_spread(ppci_0, bus_idx[unearthed])
    return spread


def _unearthed_spread(ppci, at):
    """V of every bus (row) over that of the faulted bus, for faults at the buses at of parts with no path to earth."""
    part, v = ppci["internal"]["unearthed_voltage"]
    return np.where(part[:, None] == part[at], v[:, None] / v[at], 0.)


def _zero_rows(ppci, ppci_0, rows):
    """
    The zero-sequence ppci's internal rows of positive-sequence internal rows, -1 where it has none: both are
    built on the same external branch rows.
    """
    external = np.flatnonzero(ppci["internal"]["branch_is"])[rows]
    kept = np.asarray(ppci_0["internal"]["branch_is"], dtype=bool)
    return np.where(kept[external], np.cumsum(kept)[external] - 1, -1)


def _calc_branch_sequences(net, ppci, ppci_0, ppci_2, bus_idx, store):
    """
    The sequence results at the branch ends of the faults at the ppci buses bus_idx: for each branch row kept
    (branch_rows, else every row) and each fault, the current into the branch at its from and its to end (kA)
    and the voltage there (per unit), of each sequence (BRANCH_SEQUENCE_KEYS).

    The currents into the faults are those of the equivalent voltage source (IKSS_SEQ0 to IKSS_SEQ2, as at the
    faulted bus). The change of each sequence network, dV = -Z I, gives each branch's current, Yf dV and Yt dV,
    (the negative sequence has the branches of the positive one, ppci_2 is ppci where Z(2) = Z(1)) and each bus's
    voltage: c + dV(1) in the positive sequence, with the c of the faulted bus at every bus (the
    pre-fault voltage of the equivalent voltage source), dV(2) and dV(0). In "3ph", dV(1) also holds the voltages
    of the current sources (V_ikcv), those _calc_branch_currents_complex adds to pandapower's own columns; with
    use_pre_fault_voltage it does not. Where a fault to earth is solved as "2ph" (no zero-sequence path to
    earth), V(0) = V(2) at the fault and no zero-sequence current flows (_zero_sequence_spread); where no V(0)
    does that, the zero sequence and the phases are NaN at the branch ends of the faulted part. The positive
    sequence is then turned by the transformers' clocks between the faulted bus and the branch end, the
    negative one against them, the zero one not (_clock_angles). A fault not computed, and the branch ends
    outside its island, are NaN.

    Kept in store["branch_sequences"]: with return_all_currents, the arrays of every fault, appended per group
    with its faulted buses ("bus"); otherwise, per branch end, those of the fault whose largest phase current
    there is the largest ("max") or the smallest ("min") (_keep_one_fault). For "2ph-e", pandapower's magnitudes
    (IKSS_F, IKSS_T, or branch_ikss_f and branch_ikss_t) are the largest phase current at each end, without the
    clocks, as pandapower's columns of every fault.
    """
    if not len(bus_idx):
        return
    rows = ppci["internal"].get("branch_rows")
    if rows is None:
        rows = np.arange(ppci["branch"].shape[0])
    bus = ppci["bus"]
    base_i = bus[:, BASE_KV] * np.sqrt(3) / ppci["baseMVA"]
    i0, i1, i2 = (bus[bus_idx, magnitude] * np.exp(1j * np.deg2rad(bus[bus_idx, angle])) * base_i[bus_idx]
                  for magnitude, angle in ((IKSS_SEQ0, PHI_IKSS_SEQ0_DEGREE), (IKSS_SEQ1, PHI_IKSS_SEQ1_DEGREE),
                                           (IKSS_SEQ2, PHI_IKSS_SEQ2_DEGREE)))
    note = bus[bus_idx, SC_NOTE]
    computed = np.isin(note, (0, SOLVED_AS_2PH)) & np.isfinite(i0) & np.isfinite(i1) & np.isfinite(i2)
    c = bus[bus_idx, C_MIN if net._options["case"] == "min" else C_MAX]

    with np.errstate(divide="ignore", invalid="ignore"):
        z1 = _z_columns(net, ppci, bus_idx)
        z2 = z1 if ppci_2 is ppci else _z_columns(net, ppci_2, bus_idx)
        dv1, dv2 = -z1 * i1, -z2 * i2
        if "V_ikcv" in ppci["internal"]:
            dv1 += ppci["internal"].pop("V_ikcv")
        opened = np.flatnonzero(ppci_2["internal"]["unearthed"][bus_idx]) if "unearthed" in ppci_2["internal"] else []
        if len(opened):
            # Z(2) infinite: no I(2), and the V(2) the fault asks for, V(1) between the phases b and c, and -V(1) in
            # "1ph", which draws no current
            v2 = c[opened] + dv1[bus_idx[opened], opened]
            dv2[:, opened] = _unearthed_spread(ppci_2, bus_idx[opened]) * (
                -v2 if net._options["fault"] == "1ph" else v2)
        if ppci_0 is None:
            dv0 = np.zeros_like(dv1)
        elif ppci_0["internal"].get("zero_solved", True):
            z0 = _z_columns(net, ppci_0, bus_idx)
            dv0 = -z0 * i0
            as_2ph = np.flatnonzero(note == SOLVED_AS_2PH)
            if len(as_2ph):
                dv0[:, as_2ph] = _zero_sequence_spread(ppci_0, z0[:, as_2ph], bus_idx[as_2ph]) * \
                    dv2[bus_idx[as_2ph], as_2ph]
        else:
            dv0 = np.full_like(dv1, np.nan)
        # held apart: a branch open in the zero sequence would take it to its other end, by its 1e-20
        unknown = np.isnan(dv0)

        branch = ppci["branch"][rows]
        ends = {"f": branch[:, F_BUS].real.astype(np.int64), "t": branch[:, T_BUS].real.astype(np.int64)}
        admittances = {"f": ppci["internal"]["Yf"][rows], "t": ppci["internal"]["Yt"][rows]}
        if ppci_0 is not None:
            rows_0 = _zero_rows(ppci, ppci_0, rows)
            in_zero = rows_0 >= 0
        theta, island = _clock_angles(net, ppci)
        found, unturned = {}, {}
        for side, at in ends.items():
            zero = np.zeros((len(rows), len(bus_idx)), dtype=np.complex128)
            if ppci_0 is not None:
                zero[in_zero] = ppci_0["internal"]["Y%s" % side][rows_0[in_zero]] @ np.where(unknown, 0., dv0)
                zero[unknown[at]] = np.nan
            unit = base_i[at][:, None]
            in_island = island[at][:, None] == island[bus_idx][None, :]
            currents = [zero / unit, admittances[side] @ dv1 / unit, admittances[side] @ dv2 / unit]
            for s, value in zip("012", currents):
                unturned["i%s_%s" % (s, side)] = np.where(in_island & computed[None, :], value, np.nan)
            turn = np.exp(1j * np.deg2rad(theta[at][:, None] - theta[bus_idx][None, :]))
            values = [currents[0], currents[1] * turn, currents[2] * np.conj(turn),
                      dv0[at], (c + dv1[at]) * turn, dv2[at] * np.conj(turn)]
            for key, value in zip(("i0", "i1", "i2", "v0", "v1", "v2"), values):
                value[~in_island | ~computed[None, :]] = np.nan
                found["%s_%s" % (key, side)] = value

    if net._options["fault"] == "2ph-e":
        # pandapower's own columns do not turn
        _largest_phase_currents(net, ppci, rows, unturned, bus_idx)

    if net._options["return_all_currents"]:
        kept = store.setdefault("branch_sequences", {"rows": rows, "bus": []})
        kept["bus"].append(bus_idx)
        for key in BRANCH_SEQUENCE_KEYS:
            kept.setdefault(key, []).append(found[key])
        return

    kept = store.setdefault("branch_sequences", {"rows": rows})
    for side in ("f", "t"):
        _keep_one_fault(kept, found, side, bus_idx, net._options["case"])


def _keep_one_fault(kept, found, side, bus_idx, case):
    """
    The sequence results of one fault per branch end, in kept[key]: the fault whose largest phase current there is
    the largest (case "max") or the smallest ("min"). A branch that carries a current source's current only carries
    the same in every fault beyond it, at another voltage: among the faults within SAME_FAULT of the largest, the one
    with the largest positive-sequence voltage there (the smallest in "min"). Where that is the same too, as in two
    faults on opposite sides of equal branches, whose currents there have opposite directions, nothing physical
    chooses: it is the first in the order of the ppci's buses. kept["tied_" + side] holds the faults within SAME_FAULT
    of the largest so far, so that the fault kept depends neither on the groups the faults are solved in nor on their
    order. An end where the zero sequence of one of the faults is not known (_zero_sequence_unknown) has no largest
    fault: NaN.
    """
    sign = -1. if case == "min" else 1.
    n = len(kept["rows"])
    keys = [key for key in BRANCH_SEQUENCE_KEYS if key.endswith("_" + side)]

    def best(values, row):
        out = np.full(n, -np.inf)
        np.maximum.at(out, row, values)
        return out[row]

    current = sign * _largest_phase(found, side)
    with np.errstate(invalid="ignore"):
        row, fault = np.nonzero(current >= np.fmax.reduce(current, axis=1, initial=-np.inf)[:, None] -
                                SAME_FAULT * np.abs(current))
    tied = {"row": row, "bus": bus_idx[fault], "current": current[row, fault],
            "voltage": sign * np.abs(found["v1_" + side][row, fault]), **{key: found[key][row, fault] for key in keys}}
    if "tied_" + side in kept:
        tied = {name: np.concatenate((values, tied[name])) for name, values in kept["tied_" + side].items()}
    still = tied["current"] >= best(tied["current"], tied["row"]) - SAME_FAULT * np.abs(tied["current"])
    tied = kept["tied_" + side] = {name: values[still] for name, values in tied.items()}

    same = np.flatnonzero(tied["voltage"] >= best(tied["voltage"], tied["row"]) - SAME_FAULT)
    same = same[np.lexsort((tied["bus"][same], tied["row"][same]))]
    rows, first = np.unique(tied["row"][same], return_index=True)
    unknown = kept["unknown_" + side] = _zero_sequence_unknown(found, side).any(axis=1) | \
        kept.get("unknown_" + side, False)
    for key in keys:
        kept[key] = np.full(n, np.nan, dtype=np.complex128)
        kept[key][rows] = tied[key][same[first]]
        kept[key][unknown] = np.nan


def _zero_sequence_unknown(found, side):
    """
    Where a computed fault has no zero sequence at a branch end, per row and fault: in a part with no path to earth
    whose ratios disagree around a loop (_zero_sequence_spread).
    """
    return np.isnan(found["i0_" + side]) & ~np.isnan(found["i1_" + side])


def _largest_phase(found, side):
    """The largest phase current at a branch end, per row and fault; NaN where (next to) none flows."""
    largest = np.abs(np.array(_phase_currents(*(found["i%s_%s" % (s, side)] for s in "012")))).max(axis=0)
    largest[~(largest > 1e-10)] = np.nan
    return largest


def _largest_phase_currents(net, ppci, rows, found, bus_idx):
    """
    pandapower's branch magnitudes of a "2ph-e" fault: the largest phase current at each end; NaN where the zero
    sequence of the fault, or of one of the faults it is the largest (or smallest) of, is not known.
    """
    largest = {side: _largest_phase(found, side) for side in ("f", "t")}
    unknown = {side: _zero_sequence_unknown(found, side) for side in ("f", "t")}
    if net._options["return_all_currents"]:
        for side in ("f", "t"):
            ppci["internal"]["branch_ikss_%s" % side] = np.where(unknown[side], np.nan, np.nan_to_num(largest[side]))
        ppci["internal"]["br_res_ks_ppci_bus"] = bus_idx
    else:
        minmax = np.nanmin if net._options["case"] == "min" else np.nanmax
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)  # a branch where no fault's current flows
            for side, column in (("f", IKSS_F), ("t", IKSS_T)):
                ppci["branch"][rows, column] = np.where(unknown[side].any(axis=1), np.nan,
                                                        np.nan_to_num(minmax(largest[side], axis=1)))
