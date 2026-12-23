# -*- coding: utf-8 -*-

# Copyright (c) 2016-2026 by University of Kassel and Fraunhofer Institute for Energy Economics
# and Energy System Technology (IEE), Kassel. All rights reserved.

import warnings
from numbers import Number

import numpy as np
import pandas as pd
from scipy.sparse.linalg import factorized

from pandapower.auxiliary import _clean_up, _add_ppc_options, _add_sc_options, _add_auxiliary_elements
from pandapower.build_branch import _series_capacitors
from pandapower.pd2ppc_zero import _pd2ppc_zero
from pandapower.pypower.idx_brch import F_BUS
from pandapower.pypower.idx_brch_sc import K_ST, IKSS_F, IKSS_T, IP_F, IP_T, ITH_F, ITH_T, PKSS_F, QKSS_F, PKSS_T, \
    QKSS_T, VKSS_MAGN_F, VKSS_MAGN_T, VKSS_ANGLE_F, VKSS_ANGLE_T, IKSS_ANGLE_F, IKSS_ANGLE_T
from pandapower.pypower.idx_bus import GS, BS
from pandapower.pypower.idx_bus_sc import R_EQUIV, X_EQUIV, SC_NOTE, GS_GEN, GS_GEN2, BS_GEN2, GS_IN2, BS_IN2, \
    R_EQUIV2, X_EQUIV2, GS_SGEN2, BS_SGEN2
from pandapower.results import _copy_results_ppci_to_ppc, BRANCH_RESULTS_KEYS
from pandapower.results import init_results
from pandapower.shortcircuit.currents import _calc_ikss, \
    _calc_ikss_1ph, _calc_ip, _calc_ith, _calc_branch_currents, _calc_branch_currents_complex, \
    _calc_branch_sequences, _chosen_branch_rows, _fault_groups, _islands, ZERO_DATA, ZERO_NOT_HELD, SGEN_DATA
from pandapower.shortcircuit.breaking import _breaking_sources, _calc_ib_ik, _Topology, _warn_ib_ik, TMIN_S
from pandapower.shortcircuit.impedance import _calc_zbus, _calc_ybus, _calc_ybus_zero, _calc_rx, _inverse, \
    _unearthed, _voltage_without_current
from pandapower.shortcircuit.kappa import _add_kappa_to_ppc, _generator_admittance
from pandapower.shortcircuit.ppc_conversion import _init_ppc, _create_k_updated_ppci, _get_is_ppci_bus, \
    _missing_zero_sequence_data, _zero_sequence_not_held, _named_sgens
from pandapower.shortcircuit.results import _extract_results, _copy_result_to_ppci_orig

import logging

logger = logging.getLogger(__name__)

# the tables with branch results
BRANCH_TABLES = ("line", "trafo", "trafo3w", "impedance", "switch")
# the ppci columns of the branch results over every fault
BRANCH_RESULTS_COLUMNS = [IKSS_F, IKSS_T, IP_F, IP_T, ITH_F, ITH_T, IKSS_ANGLE_F, IKSS_ANGLE_T, PKSS_F, QKSS_F, PKSS_T,
                          QKSS_T, VKSS_MAGN_F, VKSS_MAGN_T, VKSS_ANGLE_F, VKSS_ANGLE_T]


def calc_sc(net, bus=None,
            fault="3ph", case='max', lv_tol_percent=10, topology="auto", ip=False,
            ith=False, tk_s=1., kappa_method="C", r_fault_ohm=0., x_fault_ohm=0.,
            branch_results=False, check_connectivity=True, return_all_currents=False,
            inverse_y=True, use_pre_fault_voltage=False, sequence_results=False, branches=None,
            limited_series_capacitors="included", ib=False, ik=False, tmin_s=None,
            trafo_zero_leakage="whole", trafo_zero_mag_correction=False):
    """
    Calculates minimal or maximal symmetrical short-circuit currents.
    The calculation is based on the method of the equivalent voltage source
    according to DIN/IEC EN 60909.
    The initial short-circuit alternating current *ikss* is the basis of the short-circuit
    calculation and is therefore always calculated.
    Other short-circuit currents can be calculated from *ikss* with the conversion factors defined
    in DIN/IEC EN 60909.

    The output is stored in the net.res_bus_sc table as a short_circuit current
    for each bus.

    The faults of the part of the network joined to an sgen whose short-circuit data are missing (k of a current
    source; lrc_pu, rx and sn_mva, or max_ik_ka, kappa and rx, of an asynchronous one) are not computed (NaN); a
    warning, and the note of sequence_results, name the sgen and its data.

    INPUT:
        **net** (pandapowerNet) pandapower Network

        **bus** (int, list, np.array, None) defines if short-circuit calculations should only be calculated for
        defined bus

        ***fault** (str, 3ph) type of fault

            - "3ph" for three-phase

            - "2ph" for two-phase (phase-to-phase) short-circuits

            - "1ph" for single-phase-to-ground faults

            - "2ph-e" for two-phase-to-ground faults (phases b and c to earth), without fault
              impedance, pre-fault voltage, ip or ith; where the zero sequence has
              no path to earth, it is solved as "2ph"

            The unbalanced faults are solved by symmetrical components. In the negative sequence each
            generator has its own impedance r2_ohm + j x2_ohm, with the correction factor of the positive
            one, and Z(2) = Z(1) where these are not given (IEC 60909-0:2016, 6.6.1). So has each sgen
            (6.8.3 and 6.9), without a factor: without them a doubly fed or asynchronous unit has
            Z(2) = Z(1), and a full size converter is open (IEC 60909-0:2026, 6.11.5); of a converter with
            one of them the other is zero. Every other element has Z(2) = Z(1) (6.1). A gen or an sgen with
            a negative r2_ohm or x2_ohm is left out of these faults, with a warning; zero and infinite
            values are taken as given

            In case "max" the full size converters (sgen with current_source) add to them by formulas (47),
            (51) to (53) and (55), with the source current of each fault: k_2ph in "2ph" and "2ph-e", k_1ph
            in "1ph", and k, that of "3ph", where these are not given

        **case** (str, "max")

            - "max" for maximal current calculation

            - "min" for minimal current calculation: the impedance correction factors (K_T, K_G, K_S, K_SO)
              are 1, and motors and asynchronous sgens (generator_type "async" and "async_doubly_fed")
              contribute nothing (IEC 60909-0:2016, 7.1.2)

        **lv_tol_percent** (int, 10) voltage tolerance in low voltage grids

            - 6 for 6% voltage tolerance

            - 10 for 10% voltage olerance

        **ip** (bool, False) if True, calculate aperiodic short-circuit current

        **ith** (bool, False)
            if True, calculate equivalent thermical short-circuit current Ith. With ik, its factor n is that of IEC
            60909-0:2016, annex A, of I''k / Ik at each faulted bus (at its branches too), 1 where Ik is NaN; without
            ik, n = 1 ("For distribution networks (far-from-generator short circuits) usually n = 1 can be used.",
            clause 14)

        **ib** (bool, False)
            if True, res_bus_sc.ib_ka gives the symmetrical short-circuit breaking current Ib (IEC 60909-0:2016,
            clause 9) at each faulted bus, after the minimum time delay tmin_s; case "max" only. In "3ph", single-fed
            and multiple single-fed faults sum the contributions of their sources, mu I''kG of synchronous generators
            and power station units, mu q I''kM of asynchronous motors, mu I''k of wind units with asynchronous
            generator (sgen of generator_type "async"), I''k of network feeders (ext_grid, ward, xward);
            multiple-fed faults take Formula (77). The unbalanced faults give Ib = I''k (78) to (80). See
            shortcircuit.breaking

        **ik** (bool, False)
            if True, res_bus_sc.ik_ka gives the steady-state short-circuit current Ik (IEC 60909-0:2016, clause 11)
            at each faulted bus: lambda IrG of a generator or a unit feeding the fault alone, from gen.xdsat_pu and
            gen.rotor_type (lambda_max of TR 60909-1:2002, Formula (88), in case "max"; lambda_min in case "min", or
            Formula (85) with gen.ikp_ka), 0 of asynchronous machines, I''k of network feeders; multiple-fed faults
            Ib without asynchronous machines (case "max", Formula (90)) or I''kmin (case "min", Formula (91)). The
            unbalanced faults give Ik = I''k (92) to (95)

            Ib and Ik are NaN where a source that counts lacks the data it needs (gen.static_exciter, gen.xdsat_pu,
            gen.rotor_type, gen.cos_phi, motor.pole_pairs), and in case "max" in the parts of the network with a
            doubly fed or full size converter sgen, whose currents are not held yet; one warning names them

        **tmin_s** (float, None)
            the minimum time delay tmin of the breaking current, at least 0.02 s; needed with ib, and with ik in
            "3ph" case "max"

        **topology** (str, "auto") define option for meshing (only relevant for ip and ith)

            - "meshed" - it is assumed all buses are supplied over multiple paths

            - "radial" - it is assumed all buses are supplied over exactly one path

            - "auto" - topology check for each bus is performed to see if it is supplied over multiple paths, and with
              kappa_method "B" if one of their branches has R/X >= 0.3, which asks for the factor 1.15

        With ip or ith, kappa is formula (57) of IEC 60909-0:2016, 1.02 + 0.98 e^(-3 R/X), on whatever R/X results:
        above 2 where it is negative, inf where its value is beyond float64, and NaN only where X is 0. One warning
        names the buses where kappa comes from R/X < 0 or X <= 0, with kappa and the R/X

        **tk_s** (float, 1) failure clearing time in seconds (only relevant for ith)

        **r_fault_ohm** (float, 0) fault resistance in Ohm

        **x_fault_ohm** (float, 0) fault reactance in Ohm

        **branch_results** (bool, False) defines if short-circuit results should also be generated for branches.
        In "2ph" and "1ph" their ikss_ka is a simplification, the whole fault current spread by the
        positive-sequence network; the exact currents are those per phase and per sequence of sequence_results

        **check_connectivity** (bool, True) has no effect: the parts of the network without a source are always
        looked for, and their faults are not computed, because the calculation cannot hold them

        **return_all_currents** (bool, False) applies only if branch_results=True, if True short-circuit currents for
        each (branch, bus) tuple is returned otherwise only the max/min is returned

        **inverse_y** (bool, True) defines if complete inverse should be used instead of LU factorization,
        factorization version is in experiment which should be faster and memory efficienter

        **use_pre_fault_voltage** (bool, False) whether to consider the pre-fault grid state (superposition method,
        "Type C")

        **sequence_results** (bool, False) if True, res_bus_sc also gives at each fault bus:

            - the current into the fault of each phase and of each sequence of phase a
              (ikss_a_ka, ikss_a_degree ... ikss2_ka, ikss2_degree), with angles referred to the
              equivalent voltage source c Un / sqrt(3) of phase a; the phasors are those of the
              equivalent voltage source, and the current sources of sgen add to ikss_ka and ike_ka only:
              where the branches hold them (below), those at the faulted bus do not add up to ikss1_ka

            - the current to earth ike_ka, with what the current sources of sgen add to it (IEC
              60909-0:2016, formulas (53) and (55)), so that it is not 3 ikss0_ka where they feed the fault

            - in the unbalanced faults, the negative-sequence impedance rk2_ohm, xk2_ohm

            - a note saying why the fault is not computed at the bus (NaN), or why it is solved
              otherwise (a fault to earth where the zero sequence has no path to earth)

            - earth_path, for a fault to earth, what earths the part of the zero-sequence network the bus
              is in: "equipment"; "line capacitance", the lines' c0_nf_per_km alone; or "none". It tells
              what is connected, not how much it carries nor the sign of X(0): a very weak earthing is
              equipment, and so are a trafo's magnetisation and the admittances to earth of an impedance
              (gf0_pu, bf0_pu), even one that stands for a line. Empty for the other faults, and where the
              zero sequence is not solved

            res_gen_sc, res_ext_grid_sc and res_motor_sc give, for the fault at each source's bus, the
            current from the bus into the source per phase and per sequence (ikss_a_ka, ikss_a_degree ...
            ikss2_ka, ikss2_degree), with the same angles: a source feeding the fault is about 180 degrees
            from its contribution. NaN where the source's bus is not faulted, the fault there is not
            computed, or the source is out of service or not one of the case (a motor in case "min").
            They are those of the equivalent voltage source: the current sources of sgen change them
            only with a fault impedance, and that part is not held. In res_gen_sc, a note says where the
            generator takes the factor of the equivalent generator of its power station unit, where the
            transformer it names or that is marked at its bus forms no unit with it, where its K_G
            is not calculated, and in the unbalanced faults where its r2_ohm or x2_ohm is missing and its
            positive-sequence value is taken, or negative and it is left out. In the unbalanced faults of
            case "max", the note of res_sgen_sc says the same of each sgen, and where its source current is
            that of the three-phase fault because k_2ph or k_1ph is missing;

            and, with branch_results, res_line_sc, res_trafo_sc, res_trafo3w_sc, res_impedance_sc and
            res_switch_sc give at each end (from, to; hv, mv, lv; a switch's from its bus toward its
            element):

            - the current into the element of each phase and of each sequence (ikss_a_from_ka,
              ikss_a_from_degree ... ikss2_from_ka, ikss2_from_degree)

            - the voltage of each phase and of each sequence there (vm_a_from_pu, va_a_from_degree ...
              vm2_from_pu, va2_from_degree), per unit of Un / sqrt(3), with the pre-fault voltage c of the
              faulted bus at every bus

            of the equivalent voltage source and, in fault "3ph" with case "max", of the current sources
            of sgen joined to the faulted bus, added as phasors. The other faults, case "min" and
            use_pre_fault_voltage hold the equivalent voltage source only (with use_pre_fault_voltage,
            without the pre-fault load flow either),

            with angles referred to c Un / sqrt(3) of phase a at the faulted bus, turned by the
            transformers' clocks (shift_degree, shift_mv_degree, shift_lv_degree) between the faulted bus
            and the end: the positive sequence by them, the negative one against them, the zero one not.
            A fault not computed, and the ends outside its island, are NaN. With several faults and
            without return_all_currents, each end gives the fault whose largest phase current there is
            the largest (case "max") or the smallest (case "min"); among faults that give the same
            current, the one with the largest (or the smallest) positive-sequence voltage there, and where
            that is the same too (opposite directions), always the same one of them.

            In a "2ph-e" fault where the zero sequence has no path to earth, no zero-sequence current
            flows in the faulted part, and its zero-sequence voltage is that of the fault through the
            transformers' rated ratios. Where those ratios disagree around a loop by more than 1e-5
            (transformers in parallel, earthed at both windings), no voltage leaves the part without
            current: at its ends the zero sequence, the phases and ikss_ka (also without
            sequence_results) are NaN, and without return_all_currents every column of them

        **branches** (dict, None) with branch_results and return_all_currents, the elements whose
        branch results are computed, {table: element indices} of "line", "trafo", "trafo3w",
        "impedance" and "switch"; None for every element. The res_*_sc tables then hold the chosen
        elements only. With return_all_currents the faults are solved in groups, so that a sweep of
        every bus with chosen elements keeps memory bounded by the network and the chosen elements

        **limited_series_capacitors** (str, "included") the series capacitors equipped with a voltage limiter:
        an impedance marked series_capacitor and voltage_limiter (True; absent or NaN is False)

            - "included" - in the calculation as every other series capacitor

            - "neglected" - out of every calculation, its buses joined as by a closed bus-bus switch: "The effect of
              series capacitors can be neglected in the calculation of short-circuit currents, if they are
              equipped with voltage-limiting devices in parallel, acting if a short circuit occurs." (IEC
              60909-0:2016, 6.12). Its branch results are NaN

        A series capacitor is an impedance marked series_capacitor, with xft_pu < 0, rtf_pu = rft_pu and
        xtf_pu = xft_pu, between buses of the same vn_kv; another mark raises a ValueError. An included one is
        R - jXC in Ik'' and every other result, and -XC f/fc in method C's network at fc, the reactance of a
        capacitor there. Nothing else is one: a line or an unmarked impedance of negative reactance, or a star leg
        of a trafo3w, is scaled to fc as an inductance, -X fc/f

        **trafo_zero_leakage** (str, "whole") the leakage (vk0_percent, vkr0_percent) that the zero sequence of a YNy or
        a Yyn trafo has in series with its magnetising leg, seen from the earthed star. The standard does not say:
        "The subdivision between the two elements is arbitrary, and either can be put equal to zero." (IEC
        60076-8:1997, 4.3)

            - "whole" - all of it, whatever si0_hv_partial

            - "split" - the part of the earthed winding by si0_hv_partial

            - "bounds" - in case "max" none, all of it being on the unearthed side, and in case "min" all of it

            The other vector groups keep si0_hv_partial, a YNyn with an open end too

        **trafo_zero_mag_correction** (bool, False) if True, the correction factor of a two-winding trafo's leakage
        (K_T, or K_S or K_SO in a power station unit) corrects the magnetising leg of its zero sequence too, in case
        "max". IEC 60909-0:2016, 6.3.3, does not say whether that leg is one of "the zero-sequence impedances"

    OUTPUT:

    EXAMPLE:
        calc_sc(net)

        print(net.res_bus_sc)
    """
    if fault not in ["3ph", "2ph", "1ph", "2ph-e"]:
        raise NotImplementedError(
            "Only 3ph, 2ph, 1ph and 2ph-e short-circuit currents implemented")

    if fault == "2ph-e" and (r_fault_ohm or x_fault_ohm or use_pre_fault_voltage or ip or ith):
        raise NotImplementedError(
            "2ph-e short-circuit currents are implemented without fault impedance, pre-fault voltage, "
            "ip and ith")

    if branches is not None:
        _check_branches(net, branches, branch_results, return_all_currents)
    _check_series_capacitors(net, limited_series_capacitors)
    _check_breaking_options(fault, case, ib, ik, tmin_s, use_pre_fault_voltage)
    if trafo_zero_leakage not in ("whole", "split", "bounds"):
        raise ValueError('trafo_zero_leakage must be "whole", "split" or "bounds", not %r' % (trafo_zero_leakage,))

    if len(net.gen) and (ip or (ith and not ik)):
        logger.warning("aperiodic, thermal short-circuit currents are only implemented for "
                       "faults far from generators!")

    if case not in ['max', 'min']:
        raise ValueError('case can only be "min" or "max" for minimal or maximal short "\
                                "circuit current')

    if topology not in ["meshed", "radial", "auto"]:
        raise ValueError(
            'specify network structure as "meshed", "radial" or "auto"')

    if branch_results:
        logger.warning("Branch results are in beta mode and might not always be reliable, "
                       "especially for transformers")

    if use_pre_fault_voltage:
        init_vm_pu = init_va_degree = "results"
        trafo_model = net._options["trafo_model"]  # trafo model for SC must match the trafo model for PF calculation
        if not isinstance(bus, Number) and len(net.sgen.query("in_service")) > 0:
            raise NotImplementedError("Short-circuit with Type C method and sgen is only implemented for a single bus")
    else:
        init_vm_pu = init_va_degree = "flat"
        trafo_model = "pi"

    # Convert bus to numpy array
    if bus is None:
        bus = net.bus.index.values
    else:
        bus = np.array([bus]).ravel()

    kappa = ith or ip
    net["_options"] = {}
    _add_ppc_options(net, calculate_voltage_angles=False, trafo_model=trafo_model,
                     check_connectivity=check_connectivity, mode="sc", switch_rx_ratio=2,
                     init_vm_pu=init_vm_pu, init_va_degree=init_va_degree, enforce_q_lims=False,
                     enforce_p_lims=False, recycle=None)
    _add_sc_options(net, fault=fault, case=case, lv_tol_percent=lv_tol_percent, tk_s=tk_s, topology=topology,
                    r_fault_ohm=r_fault_ohm, x_fault_ohm=x_fault_ohm, kappa=kappa, ip=ip, ith=ith,
                    branch_results=branch_results, kappa_method=kappa_method, return_all_currents=return_all_currents,
                    inverse_y=inverse_y, use_pre_fault_voltage=use_pre_fault_voltage,
                    sequence_results=sequence_results, branches=branches,
                    limited_series_capacitors=limited_series_capacitors, ib=ib, ik=ik, tmin_s=tmin_s,
                    trafo_zero_leakage=trafo_zero_leakage, trafo_zero_mag_correction=trafo_zero_mag_correction)
    init_results(net, "sc")

    if fault in ("2ph", "3ph"):
        _calc_sc(net, bus)
    elif fault in ("1ph", "2ph-e"):
        _calc_sc_1ph(net, bus)
    else:
        raise ValueError("Invalid fault %s" % fault)


def _calc_current(net, ppci_orig, bus):
    if not ppci_orig["bus"].shape[0]:
        # no source in service: nothing to solve, every bus is not computed
        return

    # Select required ppci bus
    ppci_bus, not_computed = _faults_to_solve(net, ppci_orig, bus)
    if net._options["branch_results"]:
        ppci_orig["internal"]["branch_rows"] = _chosen_branch_rows(net, ppci_orig)

    # Ib and Ik of the three-phase fault: the sources, and the parts of the network without each faulted bus
    breaking = "breaking_sources" in ppci_orig["internal"]
    if breaking:
        sources = ppci_orig["internal"].pop("breaking_sources")
        topology = _Topology(ppci_orig)
        notes = {}

    # update ppci
    non_ps_gen_ppci_bus, non_ps_gen_ppci, ps_gen_bus_ppci_dict = \
        _create_k_updated_ppci(net, ppci_orig, ppci_bus=ppci_bus)

    # For each ps_gen_bus one unique ppci is required
    ps_gen_ppci_bus = list(ps_gen_bus_ppci_dict.keys())

    for calc_bus in ps_gen_ppci_bus + [non_ps_gen_ppci_bus]:
        if isinstance(calc_bus, np.ndarray):
            # Use ppci for general bus
            this_ppci, this_ppci_bus = non_ps_gen_ppci, calc_bus
        else:
            # Use specific ps_gen_bus ppci
            this_ppci, this_ppci_bus = ps_gen_bus_ppci_dict[calc_bus], np.array([calc_bus])
        if not len(this_ppci_bus):
            # no faulted bus fed by a source: nothing to solve
            continue

        _calc_ybus(this_ppci)
        if net["_options"]["inverse_y"]:
            _calc_zbus(net, this_ppci)
        else:
            # Factorization Ybus once
            # scipy.sparse.linalg.factorized converts the input matrix to csc from csr and raises a warning
            # todo: create Ybus in CSC format instead of CSR format if known that inverse_y is False?
            this_ppci["internal"]["ybus_fact"] = factorized(this_ppci["internal"]["Ybus"].tocsc())
        this_ppci_2 = _negative_sequence_ppci(net, this_ppci)

        for group in _fault_groups(net, this_ppci, this_ppci_bus):
            _calc_rx(net, this_ppci, group)
            _calc_rx_negative(net, this_ppci, this_ppci_2, group)
            _calc_ikss(net, this_ppci, group)
            _add_kappa_to_ppc(net, this_ppci, group)
            if breaking:
                _calc_ib_ik(net, this_ppci, group, sources, topology, notes)
            if net["_options"]["ip"]:
                _calc_ip(net, this_ppci)
            if net["_options"]["ith"]:
                _calc_ith(net, this_ppci)

            if net._options["branch_results"]:
                if net._options["fault"] == "3ph":
                    _calc_branch_currents_complex(net, this_ppci, group)
                else:
                    _calc_branch_currents(net, this_ppci, group)
                if net._options["sequence_results"]:
                    _calc_branch_sequences(net, this_ppci, None, this_ppci_2, group, ppci_orig["internal"])

            _copy_result_to_ppci_orig(ppci_orig, this_ppci, group,
                                      calc_options=net._options)
    _branch_results_not_computed(net, ppci_orig, not_computed)
    if breaking:
        _warn_ib_ik(notes)


def _faults_to_solve(net, ppci, bus):
    """
    The internal buses of the faults at bus, those to solve and those not computed: in the island of an sgen whose
    data are missing (ppc_conversion._missing_sgen_data), every Z_kk holds its impedance and every I''k its current,
    by the Z_ij of IEC 60909-0:2016, 7.2.1, formula (34) (currents._in_island); in the others, none does. The latter
    get their SC_NOTE, internal "sgen_missing_at" the sgens and data by bus, and one warning names them.
    """
    ppci_bus = _get_is_ppci_bus(net, bus)
    missing = ppci["internal"]["sgen_missing"]
    rows = np.flatnonzero(missing != "")
    if not len(rows):
        return ppci_bus, ppci_bus[:0]
    island = _islands(ppci)
    of_sgen = island[net._pd2ppc_lookups["bus"][net.sgen.bus.values[rows]]]
    at = np.full(len(island), "", dtype=object)
    for i in np.unique(of_sgen):
        at[island == i] = _named_sgens(missing[rows[of_sgen == i]])
    ppci["internal"]["sgen_missing_at"] = at
    needed = np.isin(island[ppci_bus], of_sgen)
    to_solve, not_computed = ppci_bus[~needed], ppci_bus[needed]
    if len(not_computed):
        ppci["bus"][not_computed, SC_NOTE] = SGEN_DATA
        logger.warning("faults not computed: sgen data missing or zero: %s" % _named_sgens(
            missing[rows[np.isin(of_sgen, island[not_computed])]]))
    return to_solve, not_computed


def _branch_results_not_computed(net, ppci, not_computed):
    """
    NaN in the branch results of the faults not computed (_faults_to_solve): in each of them with
    return_all_currents, else at the branches of their islands, whose largest or smallest current is not known.
    """
    if not net._options["branch_results"] or not len(not_computed):
        return
    internal = ppci["internal"]
    if not net._options["return_all_currents"]:
        island = _islands(ppci)
        rows = np.isin(island[ppci["branch"][:, F_BUS].real.astype(np.int64)], island[not_computed])
        ppci["branch"][np.ix_(rows, BRANCH_RESULTS_COLUMNS)] = np.nan
    elif "br_res_ks_ppci_bus" in internal:
        for key in BRANCH_RESULTS_KEYS:
            if key in internal:
                internal[key] = np.c_[internal[key], np.full((len(internal[key]), len(not_computed)), np.nan)]
        internal["br_res_ks_ppci_bus"] = np.r_[internal["br_res_ks_ppci_bus"], not_computed]


def _calc_sc(net, bus):
    ppc, ppci = _init_ppc(net)
    if (net._options["ib"] or net._options["ik"]) and net._options["fault"] == "3ph":
        ppci["internal"]["breaking_sources"] = _breaking_sources(net, ppc)

    _calc_current(net, ppci, bus)

    ppc = _copy_results_ppci_to_ppc(ppci, ppc, "sc")
    _extract_results(net, ppc, ppc_0=None, bus=bus)
    _clean_up(net)

    if "ybus_fact" in ppci["internal"]:
        # Delete factorization object
        ppci["internal"].pop("ybus_fact")


def _solve_sequence(net, ppci):
    """
    Inverts (inverse_y) or factorizes the Ybus of the zero- or the negative-sequence network; returns False where it
    cannot (a singular matrix), and the faults that need it are then not computed.
    """
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            if net["_options"]["inverse_y"]:
                Zbus = _inverse(ppci["internal"]["Ybus"])
                if not np.all(np.isfinite(Zbus)):
                    return False
                ppci["internal"]["Zbus"] = Zbus
            else:
                ppci["internal"]["ybus_fact"] = factorized(ppci["internal"]["Ybus"])
    except (RuntimeError, np.linalg.LinAlgError):
        return False
    return True


def _negative_sequence_ppci(net, ppci):
    """
    The negative-sequence network of an unbalanced fault, solved: the positive-sequence one with each generator's
    Z(2)G in place of its Z(1)G, both with the factor ppci takes (ppc_conversion._add_gen_sc_z_kg_ks), and the Z(2)
    given for each sgen in place of its Z(1) (ppc_conversion._add_sgen_negative_sequence): Z(2)ii "is the ith diagonal
    element of the nodal impedance matrix of the negative-sequence system including the impedances of the power station
    units with full size converter" (IEC 60909-0:2016, formula (47)). Everything else keeps Z(2) = Z(1):

    - "In network feeders, transformers, overhead lines, cables and reactors, positive-sequence and negative-sequence
      short-circuit impedances are equal: Z(2) = Z(1)." (IEC 60909-0:2016, 6.1);
    - asynchronous motors have one impedance "in the positive- and negative-sequence systems" (6.10).

    Where no generator and no sgen changes, ppci itself: Z(2) = Z(1), with nothing more to solve. internal "solved" is
    False where the network cannot be solved.

    A connected part whose every source is open in the negative sequence (an infinite Z(2)) has no path to earth there:
    its Z(2) is infinite, held as the zero sequence's (internal "unearthed" and "unearthed_voltage",
    impedance._calc_ybus_zero).
    """
    if net._options["fault"] == "3ph":
        return ppci
    gen = np.flatnonzero(~np.isnan(ppci["bus"][:, GS_GEN]))
    rows = ppci["bus"][gen]
    y2 = _generator_admittance(rows, (GS_GEN2, BS_GEN2, GS_IN2, BS_IN2))
    change = y2 - _generator_admittance(rows)
    sgen_change = ppci["bus"][:, [GS_SGEN2, BS_SGEN2]]
    if not np.any(change) and not np.any(sgen_change):
        return ppci
    ppci_2 = {"baseMVA": ppci["baseMVA"], "bus": ppci["bus"].copy(), "branch": ppci["branch"], "internal": {}}
    ppci_2["bus"][gen, GS] += change.real
    ppci_2["bus"][gen, BS] += change.imag
    ppci_2["bus"][:, [GS, BS]] += sgen_change
    _calc_ybus(ppci_2)
    if np.any(y2 == 0) or np.any(sgen_change):
        unearthed = _unearthed(ppci_2["internal"]["Ybus"], ppci_2["bus"], ppci_2["branch"], ppci_2["baseMVA"])
        if np.any(unearthed):
            ppci_2["bus"][unearthed, GS] += ppci_2["baseMVA"]
            _calc_ybus(ppci_2)
            ppci_2["internal"]["unearthed"] = unearthed
            ppci_2["internal"]["unearthed_voltage"] = _voltage_without_current(ppci_2["branch"], unearthed)
    ppci_2["internal"]["solved"] = _solve_sequence(net, ppci_2)
    return ppci_2


def _calc_rx_negative(net, ppci, ppci_2, bus_idx):
    """Z(2) at the ppci buses bus_idx, into R_EQUIV2 and X_EQUIV2 of ppci; NaN where its network cannot be solved."""
    if not ppci_2["internal"].get("solved", True):
        ppci["bus"][np.ix_(bus_idx, [R_EQUIV2, X_EQUIV2])] = np.nan
        return
    if ppci_2 is not ppci:
        _calc_rx(net, ppci_2, bus_idx)
    ppci["bus"][np.ix_(bus_idx, [R_EQUIV2, X_EQUIV2])] = ppci_2["bus"][np.ix_(bus_idx, [R_EQUIV, X_EQUIV])]


def _check_breaking_options(fault, case, ib, ik, tmin_s, use_pre_fault_voltage):
    """The options ib, ik and tmin_s."""
    if not (ib or ik):
        return
    if use_pre_fault_voltage:
        raise NotImplementedError("ib and ik are implemented with the equivalent voltage source at the short-circuit "
                                  "location, without use_pre_fault_voltage")
    if ib and case != "max":
        raise ValueError('ib is the breaking current of the maximum short-circuit current, Ib = mu I\'\'kmax (IEC '
                         '60909-0:2016, Formula (66)): case "max"')
    if ib or (ik and fault == "3ph" and case == "max"):
        if not isinstance(tmin_s, Number) or isinstance(tmin_s, bool) or not tmin_s >= TMIN_S[0]:
            raise ValueError("tmin_s, the minimum time delay of the breaking current, at least %s s, is needed with ib "
                             "and with ik in case \"max\", not %r" % (TMIN_S[0], tmin_s))


def _check_branches(net, branches, branch_results, return_all_currents):
    """The option branches: {table: element indices} of the branch tables, with per-fault branch results."""
    if not (branch_results and return_all_currents):
        raise ValueError("branches applies to the branch results of every fault: branch_results=True and "
                         "return_all_currents=True")
    if not isinstance(branches, dict):
        raise ValueError("branches must be a dict {table: element indices}")
    unknown = set(branches) - set(BRANCH_TABLES)
    if unknown:
        raise ValueError("branches names tables without branch results: %s (of %s)" %
                         (sorted(unknown), ", ".join(BRANCH_TABLES)))
    for table, index in branches.items():
        missing = pd.Index(np.atleast_1d(index)).difference(net[table].index)
        if len(missing):
            raise ValueError("branches names %s elements that do not exist: %s" % (table, list(missing)))


def _check_series_capacitors(net, limited_series_capacitors):
    """
    The option limited_series_capacitors, and the impedances marked series_capacitor: xft_pu < 0, the same in both
    directions, between buses of the same vn_kv.
    """
    if limited_series_capacitors not in ("included", "neglected"):
        raise ValueError('limited_series_capacitors must be "included" or "neglected", not %r' %
                         (limited_series_capacitors,))
    marked = _series_capacitors(net)
    if not marked.any():
        return
    impedance = net.impedance[marked]
    vn_kv = net.bus.vn_kv
    valid = ((impedance.xft_pu < 0) & (impedance.xtf_pu == impedance.xft_pu) &
             (impedance.rtf_pu == impedance.rft_pu)).values & \
        (vn_kv.loc[impedance.from_bus].values == vn_kv.loc[impedance.to_bus].values)
    if not valid.all():
        raise ValueError("series_capacitor marks an impedance of xft_pu < 0, with rtf_pu = rft_pu and xtf_pu = "
                         "xft_pu, between buses of the same vn_kv; impedance %s is not one" %
                         ", ".join(map(str, impedance.index[~valid])))


def _calc_branch_results_1ph(net, ppci, ppci_0, ppci_2, group, kept):
    """
    The branch results of a group of faults to earth; with return_all_currents, its per-fault arrays are moved
    into kept, a list per key, to be joined after the last group.
    """
    if net._options["fault"] == "2ph-e":
        _calc_branch_sequences(net, ppci, ppci_0, ppci_2, group, ppci["internal"])
    else:
        _calc_branch_currents(net, ppci, group)
        if net._options["sequence_results"]:
            _calc_branch_sequences(net, ppci, ppci_0, ppci_2, group, ppci["internal"])
    if net._options["return_all_currents"]:
        for key in BRANCH_RESULTS_KEYS + ("br_res_ks_ppci_bus",):
            if key in ppci["internal"]:
                kept.setdefault(key, []).append(ppci["internal"].pop(key))


def _calc_sc_1ph(net, bus):
    """
    calculation method for the short-circuit currents to earth, "1ph" and "2ph-e"
    """
    _add_auxiliary_elements(net)
    # pos. seq bus impedance
    ppc, ppci = _init_ppc(net)
    if ppci["bus"].shape[0]:
        ppci_bus, not_computed = _faults_to_solve(net, ppci, bus)
    zero_missing = _missing_zero_sequence_data(net, ppc) if ppci["bus"].shape[0] else ""
    zero_not_held = _zero_sequence_not_held(net, ppc) if ppci["bus"].shape[0] else ""
    if not ppci["bus"].shape[0] or zero_missing or zero_not_held:
        # no source in service, or zero-sequence data missing or zero, or a zero sequence not held, anywhere in
        # the calculation: nothing to solve, every bus is not computed
        if zero_missing:
            logger.warning("faults to earth not computed: zero-sequence data missing or zero: %s" % zero_missing)
            ppc["zero_missing"] = zero_missing
        if zero_not_held:
            logger.warning("faults to earth not computed: zero sequence not held: %s" % zero_not_held)
            ppc["zero_not_held"] = zero_not_held
        if zero_missing or zero_not_held:
            ppc["bus"][:, SC_NOTE] = ZERO_DATA if zero_missing else ZERO_NOT_HELD
            if "sgen_missing_at" in ppci["internal"]:
                ppc["internal"]["sgen_missing_at"] = ppci["internal"]["sgen_missing_at"]
        _extract_results(net, ppc, ppc, bus=bus)
        _clean_up(net)
        return
    # Create k updated ppci
    _, ppci, _ = _create_k_updated_ppci(net, ppci, ppci_bus=ppci_bus)
    _calc_ybus(ppci)

    # zero seq bus impedance
    ppc_0, ppci_0 = _pd2ppc_zero(net, ppc['branch'][:, K_ST])
    _calc_ybus_zero(net, ppci_0)

    if net["_options"]["inverse_y"]:
        _calc_zbus(net, ppci)
    else:
        # Factorization Ybus once
        ppci["internal"]["ybus_fact"] = factorized(ppci["internal"]["Ybus"])
    ppci_2 = _negative_sequence_ppci(net, ppci)
    ppci_0["internal"]["zero_solved"] = _solve_sequence(net, ppci_0)

    if net._options["branch_results"]:
        ppci["internal"]["branch_rows"] = _chosen_branch_rows(net, ppci)
    solved, kept = [], {}
    for group in _fault_groups(net, ppci, ppci_bus):
        if not len(group):
            # no faulted bus fed by a source: nothing to solve
            continue
        _calc_rx(net, ppci, group)
        _calc_rx_negative(net, ppci, ppci_2, group)
        _add_kappa_to_ppc(net, ppci, group)

        if ppci_0["internal"]["zero_solved"]:
            _calc_rx(net, ppci_0, group)
        else:
            ppci_0["bus"][group, R_EQUIV] = np.nan
            ppci_0["bus"][group, X_EQUIV] = np.nan
        _calc_ikss_1ph(net, ppci, ppci_0, group)

        if net._options["branch_results"]:
            _calc_branch_results_1ph(net, ppci, ppci_0, ppci_2, group, kept)
        # a group's call writes some columns at every bus (_current_source_current): each keeps its own rows
        solved.append((group, ppci["bus"][group].copy()))
    for group, rows in solved:
        ppci["bus"][group] = rows
    for key, parts in kept.items():
        ppci["internal"][key] = np.concatenate(parts, axis=parts[0].ndim - 1)
    _branch_results_not_computed(net, ppci, not_computed)

    ppc_0 = _copy_results_ppci_to_ppc(ppci_0, ppc_0, "sc")
    ppc = _copy_results_ppci_to_ppc(ppci, ppc, "sc")
    _extract_results(net, ppc, ppc_0, bus=bus)
    _clean_up(net)
