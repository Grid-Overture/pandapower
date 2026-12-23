# -*- coding: utf-8 -*-

"""
Copyright (c) 2016-2026 by University of Kassel and Fraunhofer Institute for Energy Economics
and Energy System Technology (IEE), Kassel. All rights reserved.

"""

import math
import re
import numpy as np

from pandapower.auxiliary import _select_is_elements_numba, _sum_by_group
from pandapower.pypower.idx_bus_dc import DC_NONE, DC_BUS_TYPE
from pandapower.build_bus import (
    _build_bus_ppc,
    _build_svc_ppc,
    _build_ssc_ppc,
    _build_vsc_ppc,
    _build_bus_dc_ppc,
    _keep_sc_admittance,
)
from pandapower.build_gen import _build_gen_ppc
from pandapower.pypower.idx_brch import (
    BR_G,
    BR_B,
    BR_R,
    BR_X,
    F_BUS,
    T_BUS,
    branch_cols,
    BR_STATUS,
    SHIFT,
    TAP,
    BR_R_ASYM,
    BR_X_ASYM,
    BR_G_ASYM,
    BR_B_ASYM,
)
from pandapower.pypower.idx_bus import BASE_KV, BS, GS, BUS_TYPE, NONE
from pandapower.pypower.idx_brch_sc import branch_cols_sc
from pandapower.pypower.idx_bus_sc import C_MAX, C_MIN
from pandapower.build_branch import (
    _calc_tap_from_dataframe,
    _transformer_correction_factor,
    _generator_correction_factor,
    _power_station_units,
    _calc_nominal_ratio_from_dataframe,
    get_trafo_values,
    _trafo_df_from_trafo3w,
    _calc_branch_values_from_trafo_df,
    _calc_switch_parameter,
    _calc_impedance_parameters_from_dataframe,
    _neglected_series_capacitors,
    _build_tcsc_ppc,
    _build_branch_dc_ppc,
    _with_zero_sequence_columns,
)
from pandapower.build_branch import (
    _switch_branches,
    _branches_with_oos_buses,
    _initialize_branch_lookup,
    _end_temperature_correction_factor,
)
from pandapower.pd2ppc import _ppc2ppci, _init_ppc


def _pd2ppc_zero(net, k_st, sequence=0):
    """
    Builds the ppc data structure for zero impedance system. Includes the impedance values of
    lines and transformers, but no load or generation data.

    For short-circuit calculation, the short-circuit impedance of external grids is also considered.
    """
    # select elements in service (time consuming, so we do it once)
    net["_is_elements"] = _select_is_elements_numba(net, sequence=sequence)

    ppc = _init_ppc(net, sequence)

    _build_bus_ppc(net, ppc)
    _build_bus_dc_ppc(net, ppc)
    _build_gen_ppc(net, ppc)
    _build_svc_ppc(net, ppc, "sc")  # needed for shape reasons
    _build_tcsc_ppc(net, ppc, "sc")  # needed for shape reasons
    _build_ssc_ppc(net, ppc, "sc")  # needed for shape reasons
    _build_vsc_ppc(net, ppc, "sc")  # needed for shape reasons
    _add_gen_sc_impedance_zero(net, ppc)
    _add_ext_grid_sc_impedance_zero(net, ppc)
    if net["_options"]["mode"] == "sc":
        _add_shunt_sc_impedance_zero(net, ppc)
    _build_branch_ppc_zero(net, ppc, k_st)
    _build_branch_dc_ppc(net, ppc)  # needed for shape reasons

    # adds auxilary buses for open switches at branches
    _switch_branches(net, ppc)

    # add auxilary buses for out of service buses at in service lines.
    # Also sets lines out of service if they are connected to two out of service buses
    _branches_with_oos_buses(net, ppc)
    if hasattr(net, "_isolated_buses"):
        ppc["bus"][net._isolated_buses, BUS_TYPE] = NONE
    if hasattr(net, "_isolated_buses_dc"):
        ppc["bus_dc"][net._isolated_buses_dc, DC_BUS_TYPE] = DC_NONE

    # generates "internal" ppci format (for powerflow calc) from "external" ppc format and updates the bus lookup
    # Note: Also reorders buses and gens in ppc
    ppci = _ppc2ppci(ppc, net)
    # net._ppc0 = ppc    <--Obsolete. now covered in _init_ppc
    return ppc, ppci


def _build_branch_ppc_zero(net, ppc, k_st=None):
    """
    Takes the empty ppc network and fills it with the zero imepdance branch values. The branch
    datatype will be np.complex 128 afterwards.

    .. note:: The order of branches in the ppc is:
            1. Lines
            2. Transformers

    **INPUT**:
        **net** -The pandapower format network

        **ppc** - The PYPOWER format network to fill in values

    """
    length = _initialize_branch_lookup(net)
    lookup = net._pd2ppc_lookups["branch"]
    mode = net._options["mode"]
    ppc["branch"] = np.zeros(shape=(length, branch_cols), dtype=np.complex128)
    if mode == "sc":
        branch_sc = np.empty(shape=(length, branch_cols_sc), dtype=float)
        branch_sc.fill(np.nan)
        ppc["branch"] = np.hstack((ppc["branch"], branch_sc))
    ppc["branch"][:, :13] = np.array([0, 0, 0, 0, 0, 250, 250, 250, 1, 0, 1, -360, 360])

    _add_line_sc_impedance_zero(net, ppc)
    _add_impedance_sc_impedance_zero(net, ppc)
    _add_trafo_sc_impedance_zero(net, ppc, k_st=k_st)
    if "switch" in lookup:
        _calc_switch_parameter(net, ppc)
    if mode == "sc":
        _add_trafo3w_sc_impedance_zero(net, ppc)
    else:
        if "trafo3w" in lookup:
            raise NotImplementedError(
                "Three winding transformers are not implemented for unbalanced calculations"
            )


def _add_trafo_sc_impedance_zero(net, ppc, trafo_df=None, k_st=None):
    """
    The zero sequence of the two-winding transformers, from each one's T: the leakage split into a high- and a
    low-voltage leg by si0_hv_partial (vk0_percent, vkr0_percent), the magnetising leg from the T's star point to
    earth (mag0_percent of the leakage, mag0_rx), and each earthed winding's 3 Z_N in series with its own leg.

    In the short circuit (mode "sc"):

    - a transformer out of service is an open branch, whatever its vector group: a group the zero sequence does not
      hold raises only on a transformer in service;
    - the leakage has the correction factor K_T (eq. 12a), or K_S or K_SO in a power station unit (k_st), and 3 Z_N
      has none. The magnetising leg has that factor with trafo_zero_mag_correction alone, off by default;
    - the groups of Y, YN and D windings (Dyn, YNd, Yyn, YNy, YNyn) take the T reduced by the connection of each
      winding, the same in both trafo_model: an earthed star's leg joins its bus, a delta's leg is closed to earth
      inside the transformer, an unearthed star's leg is open (_earthed_star_admittance; a YNyn, the pi of the T).
      The zigzag groups keep pandapower's reductions of the T;
    - how much of the leakage is in the leg of a YNy's or a Yyn's earthed star is trafo_zero_leakage
      (_earthed_star_share), all of it by default. Every other group takes the split of si0_hv_partial: a YNyn with
      its other end open is by default not the YNy of the same data.

    Interpretation: the factor on the magnetising leg. "In case of unbalanced short-circuits the impedance correction
    factors shall be applied also to the negative-sequence and the zero-sequence impedances." and "Impedances between
    a star point and earth shall be introduced without correction factor." (IEC 60909-0:2016, 6.3.3); "Z(0)K = KT
    Z(0), KT from equation (12a) or (12b) of IEC 60909-0; ZN without correction factor." (IEC TR 60909-4:2000, table 1,
    note 2)). Neither says whether the magnetising leg is one of those impedances. K_T was found from the short-circuit
    reactance alone, in a three-phase fault: "This configuration has been used for the development of the impedance
    correction factor KT", "single-fed short circuits at the low-voltage side" (IEC TR 60909-1:2002, 2.3.1), with
    X_T = u_Xr / 100 % U_rTLV^2 / S_rT (formula (60)). The default follows upstream pandapower and PowerFactory.

    Interpretation: the place of a YNy's or a Yyn's leakage. "The subdivision between the two elements is arbitrary,
    and either can be put equal to zero." (IEC 60076-8:1997, 4.3), but the transformer's Z(0) seen from its star
    depends on it. The default follows upstream pandapower and PowerFactory: the whole leakage and then the
    magnetising leg. Upstream does so in the "pi" model, that of calc_sc; in the "t" model, which
    use_pre_fault_voltage can bring, it splits a YNy's leakage, and here the option means the same in both.

    Interpretation: the magnetising leg with a delta winding. Table 1 of IEC TR 60909-4 gives the transformer's Z(0)
    as one impedance, and "The zero-sequence impedance may have several values because it depends on how the terminals
    of the other winding or windings are connected and loaded." (IEC 60076-1, 3.7.3, note 1). vk0_percent and
    mag0_percent are the T's legs, so the T is reduced by that connection: from a YNd's or a Dyn's star, its own leg
    and then the magnetising leg in parallel with the delta's leg.

    The unbalanced power flow (mode "pf_3ph") keeps its formulas.
    """
    if trafo_df is None:
        trafo_df = net["trafo"]
    if k_st is None:
        k_st = np.ones(len(ppc["branch"]))
    if "xn_ohm" not in trafo_df.columns:
        trafo_df["xn_ohm"] = 0.0
    branch_lookup = net["_pd2ppc_lookups"]["branch"]
    if "trafo" not in branch_lookup:
        return
    bus_lookup = net["_pd2ppc_lookups"]["bus"]
    mode = net["_options"]["mode"]
    trafo_model = net["_options"]["trafo_model"]
    f, t = branch_lookup["trafo"]
    trafo_df["_ppc_idx"] = range(f, t)
    trafo_df["k_st"] = k_st[trafo_df["_ppc_idx"].values].real
    trafo_df = _with_zero_sequence_columns(net, trafo_df, "trafo")
    if mode == "sc":
        # the transformers K_T does not correct, as in the positive sequence
        trafo_df = trafo_df.assign(power_station_unit=_power_station_units(net)[2]["trafo"])

    hv_bus = get_trafo_values(trafo_df, "hv_bus").astype(np.int64)
    lv_bus = get_trafo_values(trafo_df, "lv_bus").astype(np.int64)
    in_service = get_trafo_values(trafo_df, "in_service").astype(np.int64)
    ppc["branch"][f:t, F_BUS] = bus_lookup[hv_bus]
    ppc["branch"][f:t, T_BUS] = bus_lookup[lv_bus]
    BIG_NUMBER = 1e20 * ppc["baseMVA"]
    # Should be considered as connected for all in_service branches
    ppc["branch"][f:t, BR_X] = BIG_NUMBER
    ppc["branch"][f:t, BR_R] = BIG_NUMBER
    ppc["branch"][f:t, BR_B] = 0
    ppc["branch"][f:t, BR_G] = 0
    ppc["branch"][f:t, BR_STATUS] = in_service

    if "vector_group" not in trafo_df:
        raise ValueError(
            "Vector Group of transformer needs to be specified for zero "
            "sequence modelling \n Try : net.trafo[\"vector_group\"] = 'Dyn'"
        )

    # in the short circuit, a transformer out of service takes no part: it keeps the open branch written above, and
    # its vector group is not read
    in_calculation = trafo_df[trafo_df["in_service"].values.astype(bool)] if mode == "sc" else trafo_df
    for vector_group, trafos in in_calculation.groupby("vector_group"):
        # TODO Roman: check this/expand this
        ppc_idx = trafos["_ppc_idx"].values.astype(np.int64)

        if vector_group.lower() in ["yy", "yd", "dy", "dd"]:
            continue

        vk_percent = trafos["vk_percent"].values.astype(float)
        vkr_percent = trafos["vkr_percent"].values.astype(float)
        sn_trafo_mva = trafos["sn_mva"].values.astype(float)
        # Just put pos seq parameter if zero seq parameter is zero
        if "vk0_percent" not in trafos:
            raise ValueError(
                "Short circuit voltage of transformer Vk0 needs to be specified for zero "
                'sequence modelling \n Try : net.trafo["vk0_percent"] = net.trafo["vk_percent"]'
            )
        vk0_percent = (
            trafos["vk0_percent"].values.astype(float)
            if np.abs(trafos["vk0_percent"].values.astype(float)).max() > 1e-8
            else trafos["vk_percent"].values.astype(float)
        )
        if mode == "sc":
            # in the short circuit, per transformer: its own vk0_percent, or its vk_percent where it is 0,
            # whatever the other transformers of its vector group have
            vk0_percent = _own_or_positive(trafos, "vk0_percent", "vk_percent")
        # Just put pos seq parameter if zero seq parameter is zero
        if "vkr0_percent" not in trafos:
            raise ValueError(
                "Real part of short circuit voltage Vk0(Real) needs to be specified for transformer "
                'modelling \n Try : net.trafo["vkr0_percent"] = net.trafo["vkr_percent"]'
            )
        vkr0_percent = (
            trafos["vkr0_percent"].values.astype(float)
            if np.abs(trafos["vkr0_percent"].values.astype(float)).max() > 1e-8
            else trafos["vkr_percent"].values.astype(float)
        )
        if mode == "sc":
            vkr0_percent = _own_or_positive(trafos, "vkr0_percent", "vkr_percent")
        lv_buses = trafos["lv_bus"].values.astype(np.int64)
        hv_buses = trafos["hv_bus"].values.astype(np.int64)
        lv_buses_ppc = bus_lookup[lv_buses]
        hv_buses_ppc = bus_lookup[hv_buses]
        if "mag0_percent" not in trafos:
            # For Shell Type transformers vk0 = vk * 1
            #        and mag0_percent = 10 ... 100  Zm0/ Zsc0
            # --pg 50 DigSilent Power Factory Transformer manual
            raise ValueError(
                "Magnetizing impedance to vk0 ratio needs to be specified for transformer "
                'modelling  \n Try : net.trafo["mag0_percent"] = 100'
            )
        mag0_ratio = trafos.mag0_percent.values.astype(float) * 1e-2
        if "mag0_rx" not in trafos:
            raise ValueError(
                "Magnetizing impedance R/X ratio needs to be specified for transformer "
                'modelling \n Try : net.trafo["mag0_rx"] = 0 '
            )
        mag0_rx = trafos["mag0_rx"].values.astype(float)
        if "si0_hv_partial" not in trafos:
            raise ValueError(
                "Zero sequence short circuit impedance partition towards HV side needs to be specified "
                'for transformer modelling \n Try : net.trafo["si0_hv_partial"] = 0.9 '
            )
        si0_hv_partial = trafos.si0_hv_partial.values.astype(float)
        parallel = trafos.parallel.values.astype(float)
        if "power_station_unit" in trafos.columns:
            power_station_unit = trafos.power_station_unit.fillna(False).astype(bool)
        else:
            power_station_unit = np.zeros(len(trafos), dtype=bool)
        in_service = trafos["in_service"].astype(np.int64)
        vn_trafo_hv, vn_trafo_lv, shift = _calc_tap_from_dataframe(net, trafos)
        vn_bus_lv = ppc["bus"][lv_buses_ppc, BASE_KV]
        vn_bus_hv = ppc["bus"][hv_buses_ppc, BASE_KV]
        ratio = _calc_nominal_ratio_from_dataframe(
            ppc, trafos, vn_trafo_hv, vn_trafo_lv, bus_lookup
        )
        ppc["branch"][ppc_idx, TAP] = ratio
        ppc["branch"][ppc_idx, SHIFT] = shift

        # zero seq. transformer impedance
        tap_lv = np.square(vn_trafo_lv / vn_bus_lv) * net.sn_mva
        tap_hv = np.square(vn_trafo_hv / vn_bus_hv) * net.sn_mva
        if mode == "pf_3ph":
            if vector_group.lower() not in ["ynyn", "dyn", "yzn"]:
                raise NotImplementedError(
                    "Calculation of 3-phase power flow is only implemented for the transformer "
                    "vector groups 'YNyn', 'Dyn', 'Yzn'"
                )
            # =============================================================================
            #     Changing base from transformer base to Network base to get Zpu(Net)
            #     Zbase = (kV).squared/S_mva
            #     Zpu(Net)={Zpu(trafo) * Zb(trafo)} / {Zb(Net)}
            #        Note:
            #             Network base voltage is Line-Neutral voltage in each phase
            #             Line-Neutral voltage= Line-Line Voltage(vn_bus_lv) divided by sq.root(3)
            # =============================================================================
            tap_lv = np.square(vn_trafo_lv / vn_bus_lv) * (3 * net.sn_mva)
            tap_hv = np.square(vn_trafo_hv / vn_bus_hv) * (3 * net.sn_mva)

        # per unit on the side of the earthed winding (a YNyn's T model on the low-voltage one)
        on_hv_side = vector_group.lower() in ("ynd", "yny", *ZIGZAG_HV)
        tap_corr = tap_hv if on_hv_side else tap_lv
        z_sc = vk0_percent / 100.0 / sn_trafo_mva * tap_corr
        r_sc = vkr0_percent / 100.0 / sn_trafo_mva * tap_corr
        z_sc = z_sc.astype(float)
        r_sc = r_sc.astype(float)
        x_sc = np.sign(z_sc) * np.sqrt(z_sc**2 - r_sc**2)
        # TODO: This equation needs to be checked!
        # z0_k = (r_sc + x_sc * 1j) / parallel  * max(1, ratio) **2
        # z0_k = (r_sc + x_sc * 1j) / parallel * vn_trafo_hv / vn_bus_hv
        # z0_k = (r_sc + x_sc * 1j) / parallel * tap_hv
        z0_k = (r_sc + x_sc * 1j) / parallel
        k_st_tr = trafos["k_st"].fillna(1).values

        # =============================================================================
        #       Transformer magnetising impedance for zero sequence
        # =============================================================================
        z_m = z_sc * mag0_ratio
        x_m = z_m / np.sqrt(mag0_rx**2 + 1)
        r_m = x_m * mag0_rx
        r0_trafo_mag = r_m / parallel
        x0_trafo_mag = x_m / parallel
        z0_mag = r0_trafo_mag + x0_trafo_mag * 1j

        if mode == "sc":  # or trafo_model == "pi":
            cmax = net._ppc["bus"][lv_buses_ppc, C_MAX]
            case = net._options["case"]
            kt = _transformer_correction_factor(power_station_unit, vk_percent, vkr_percent, sn_trafo_mva, cmax, case)
            # K_T, or K_S or K_SO (K_ST) in a power station unit (IEC 60909-0:2016, 6.3.3 and 6.7), on the leakage,
            # and on the magnetising leg where asked
            z0_k *= kt * k_st_tr
            if net["_options"]["trafo_zero_mag_correction"]:
                z0_mag *= kt * k_st_tr

        # The neutral earthing impedance Z_N of each winding: the current in it is three times the winding's I(0),
        # so the winding's own leg of the T model has 3 Z_N in series, whole, whatever share of the leakage
        # si0_hv_partial gives the leg (IEC TR 60909-4:2000, table 1, no. 4a and 4b). Without the correction factors,
        # so it is added after them: "Impedances between a star point and earth shall be introduced without
        # correction factor." (IEC 60909-0:2016, 6.3.3; 6.7.2 says it of K_SO)
        zn_hv = zn_lv = 0.
        if mode == "sc":
            zn_hv, zn_lv = _neutral_per_winding(trafos, vector_group)
            # per unit on the voltage of the winding's own bus, and from there to the side z0_k is on
            zn_hv = 3 * zn_hv / ((vn_bus_hv ** 2) / net.sn_mva)
            zn_lv = 3 * zn_lv / ((vn_bus_lv ** 2) / net.sn_mva)
            if on_hv_side:
                zn_lv = zn_lv * tap_hv / tap_lv
            else:
                zn_hv = zn_hv * tap_lv / tap_hv
            if vector_group.lower() == "yzn":
                # the factor on this group's admittance is the transformer's, not its neutral impedance's
                zn_lv = YZN_FACTOR * zn_lv
        else:
            # the unbalanced power flow keeps one Z_N, in the leakage that si0_hv_partial splits
            zn_ohm = _ohm(trafos, "rn_ohm") + 1j * _ohm(trafos, "xn_ohm")
            if np.any(np.abs(zn_ohm) > 0):
                vn_earth = vn_bus_hv if vector_group.lower() in EARTHED_HV else vn_bus_lv
                z0_k = z0_k + 3 * zn_ohm / ((vn_earth ** 2) / net.sn_mva)

        # the leakage and the earthed winding's 3 Z_N in series, for the "pi" model
        z0_kn = z0_k + zn_hv + zn_lv
        y0_k = 1 / z0_kn  # adding admittance for "pi" model
        # y0_k = 1 / (z0_k * k_st_tr + 3j * z_n_ohm)  # adding admittance for "pi" model

        # =============================================================================
        #         Star - Delta conversion ( T model to Pi Model)
        #      ----------- |__zc=ZAB__|-----------------
        #            _|                   _|
        #     za=ZAN|_|                  |_| zb=ZBN
        #            |                    |
        # =============================================================================
        z1 = si0_hv_partial * z0_k + zn_hv
        z2 = (1 - si0_hv_partial) * z0_k + zn_lv
        z3 = z0_mag
        z_temp = z1 * z2 + z2 * z3 + z1 * z3
        if mode == "sc":
            # a leg of no impedance (z3: mag0_percent 0; z1, z2: si0_hv_partial 0, 1) leaves the branch of the pi
            # opposite to it open
            za, zb, zc = (np.divide(z_temp, leg, out=np.full(len(trafos), np.inf, dtype=np.complex128),
                                    where=leg != 0) for leg in (z2, z1, z3))
        else:
            za = z_temp / z2
            #        za = z_temp / (z2+z3)
            zb = z_temp / z1
            #        zb = z_temp / (z1+z3)
            zc = z_temp / z3  # ZAB  Transfer impedance
            #        zc = z_temp / (z1+z2)  # ZAB  Transfer impedance
        YAB = 1 / zc.astype(complex)
        YAN = 1 / za.astype(complex)
        YBN = 1 / zb.astype(complex)

        #        YAB_AN = (zc + za) /(zc * za).astype(complex)  # Series conn YAB and YAN
        #        YAB_BN = (zc + zb) / (zc * zb).astype(complex)  # Series conn YAB and YBN

        YAB_AN = 1 / (zc + za).astype(complex)  # Series conn YAB and YAN
        YAB_BN = 1 / (zc + zb).astype(complex)  # Series conn YAB and YBN
        y_sym = np.zeros(len(trafos), dtype=np.complex128)
        # y0_k = 1 / z0_k #adding admittance for "pi" model
        if vector_group.lower() == "dyn":
            if mode == "sc":
                y = _earthed_star_admittance(z2, z1, z3, other_is_delta=True)
            elif trafo_model == "pi":
                y = y0_k  # pi model
            else:
                y = (YAB + YBN).astype(complex)  # T model
            y_asym = y * in_service.values * 2

        elif vector_group.lower() == "ynd":
            if mode == "sc":
                y = _earthed_star_admittance(z1, z2, z3, other_is_delta=True)
            elif trafo_model == "pi":
                y = y0_k  # pi model
            else:
                y = (YAB_BN + YAN).astype(complex)  # T model
            y_sym = y * in_service.values * 2 * ppc["branch"][ppc_idx, TAP] ** 2
            y_asym = -y_sym

        elif vector_group.lower() == "yyn":
            if mode == "sc":
                own = _earthed_star_share(net, vector_group, si0_hv_partial) * z0_k + zn_lv
                y = _earthed_star_admittance(own, None, z3, other_is_delta=False)
            elif trafo_model == "pi":
                y = 1 / (z0_mag + z0_kn).astype(complex)  # pi model
            else:
                # y = (YAB_AN + YBN).astype(complex)  # T model
                y = (YAB + YAB_BN + YBN).astype(complex)  # T model
            y_asym = y * in_service.values * 2

        elif vector_group.lower() == "ynyn":
            ppc["branch"][ppc_idx, BR_STATUS] = in_service
            # Need to update this.
            # zc = ZAB
            opened = (z3 == 0) & (mode == "sc")
            ppc["branch"][ppc_idx, BR_R] = np.where(opened, BIG_NUMBER, zc.real)
            ppc["branch"][ppc_idx, BR_X] = np.where(opened, BIG_NUMBER, zc.imag)
            y_sym = (
                YAN
                * in_service.values
                * 2
                * (tap_lv / tap_hv)
                * ppc["branch"][ppc_idx, TAP] ** 2
            )
            y_asym = YBN * in_service.values * 2 - y_sym

        elif vector_group.lower() == "yny":
            if mode == "sc":
                own = _earthed_star_share(net, vector_group, si0_hv_partial) * z0_k + zn_hv
                y = _earthed_star_admittance(own, None, z3, other_is_delta=False)
            elif trafo_model == "pi":
                y = 1 / (z0_mag + z0_kn).astype(complex)  # pi model
            else:
                y = (YAB_BN + YAN).astype(complex)  # T model
            y_sym = y * in_service.values * 2 * ppc["branch"][ppc_idx, TAP] ** 2
            y_asym = -y_sym

        elif vector_group.lower() == "yzn":
            #            y = 1/(z0_mag+z0_k).astype(complex)* int(ppc["baseMVA"])#T model
            #            y= (za+zb+zc)/((za+zc)*zb).astype(complex)* int(ppc["baseMVA"])#pi model
            y = (YAB_AN + YBN).astype(complex)
            if mode == "sc":
                # y is 1 / (z2 + z3), which the pi does not give where z1 = z3 = 0
                y = np.where((z1 == 0) & (z3 == 0), y0_k, y)
            # y is per unit on the network's base, as a branch's admittance is: the
            # short circuit does not take the base again
            base = 1. if mode == "sc" else ppc["baseMVA"]
            y_asym = YZN_FACTOR * y * in_service.values * base * 2

        elif vector_group.lower() in ZIGZAG_HV:
            # Zigzag earthing transformer. The zigzag (ZN) winding presents a low
            # zero-sequence impedance as a SHUNT to ground at its (HV-side)
            # terminal, and -- per the IEC / PowerFactory transformer reference --
            # "a zig-zag winding completely decouples the primary and secondary
            # sides of the zero sequence system". So the HV and LV zero sequences
            # are INDEPENDENT shunts-to-ground; the series HV-LV branch stays open
            # (positive/negative sequence still couple via the normal model).
            # Per the YNzn T-model (PF TechRef Fig 8.3, J&P App.5): the HV zigzag
            # shunt = the HV-WINDING leakage portion (si0_hv_partial) in series
            # with 3*Z_N at the star-point node -- NOT the full HV+LV leakage.
            z0_hv = z1
            # Both are written on the branch's ends, as the other groups' are: they
            # follow it behind an open switch and out of the calculation.
            y_sym = in_service.values / z0_hv * 2 * ppc["branch"][ppc_idx, TAP] ** 2
            y_asym = -y_sym
            # An earthed-wye secondary (ZNyn) has its OWN zero-sequence path to
            # ground = LV leakage + zero-sequence magnetising impedance (the
            # primary being decoupled). A delta / unearthed-wye secondary (ZNd /
            # ZNy) has no LV zero-sequence path.
            if vector_group.lower() == "znyn":
                # with the star's own neutral impedance (rn_lv_ohm, xn_lv_ohm) in z2
                z0_lv = (z0_mag + z2) * tap_lv / tap_hv
                y_asym = in_service.values / z0_lv * 2 - y_sym

        elif vector_group[-1].isdigit():
            raise ValueError(
                "Unknown transformer vector group %s - "
                "please specify vector group without "
                "phase shift number. Phase shift can be "
                "specified in net.trafo.shift_degree" % vector_group
            )
        else:
            raise ValueError(
                "Transformer vector group %s is unknown "
                "/ not implemented for three phase load flow" % vector_group
            )
        ppc["branch"][ppc_idx, BR_G] = y_sym.astype(complex).real
        ppc["branch"][ppc_idx, BR_B] = y_sym.astype(complex).imag
        ppc["branch"][ppc_idx, BR_G_ASYM] = y_asym.astype(complex).real
        ppc["branch"][ppc_idx, BR_B_ASYM] = y_asym.astype(complex).imag

    del net.trafo["_ppc_idx"]


def _earthed_star_share(net, vector_group, si0_hv_partial):
    """
    The share of the leakage in the leg of the earthed star of each YNy or Yyn, by the option trafo_zero_leakage of
    the short circuit: "whole", all of it; "split", the earthed winding's by si0_hv_partial; "bounds", the end of the
    arbitrary subdivision (IEC 60076-8:1997, 4.3) with the largest current in case "max", none, and with the smallest
    one in case "min", all of it.
    """
    leakage = net["_options"]["trafo_zero_leakage"]
    if leakage == "split":
        return si0_hv_partial if vector_group.lower() == "yny" else 1 - si0_hv_partial
    none = leakage == "bounds" and net["_options"]["case"] == "max"
    return np.full(len(si0_hv_partial), 0. if none else 1.)


def _earthed_star_admittance(own, other, magnetising, other_is_delta):
    """
    The admittance to earth of a two-winding transformer's zero-sequence T seen from the bus of its earthed star
    winding, the T reduced by the connection of the other winding: the star's own leg (with its 3 Z_N), then from
    the T's star point to earth the magnetising leg, in parallel with the other winding's leg where that winding is
    a delta (closed to earth inside the transformer), alone where it is an unearthed star (its leg open, other not
    read). Infinite where that impedance is 0: the short circuit notes the transformer (_trafo_zero_limits).
    """
    if other_is_delta:
        # the parallel of two legs, 0 where either is 0
        with np.errstate(divide="ignore", invalid="ignore"):
            to_earth = np.where((other == 0) | (magnetising == 0), 0., 1 / (1 / other + 1 / magnetising))
    else:
        to_earth = magnetising
    z = own + to_earth
    with np.errstate(divide="ignore"):
        return np.where(z == 0, np.inf, 1 / np.where(z == 0, 1., z)).astype(np.complex128)


def _own_or_positive(trafos, zero_column, positive_column):
    """Each transformer's zero-sequence value, or its positive-sequence one where the former is 0."""
    zero = trafos[zero_column].values.astype(float)
    return np.where(np.abs(zero) > 1e-8, zero, trafos[positive_column].values.astype(float))


# the neutral impedance of each winding of a trafo, in ohms
NEUTRAL_PER_WINDING = ("rn_hv_ohm", "xn_hv_ohm", "rn_lv_ohm", "xn_lv_ohm")
# the vector groups whose high-voltage winding has an earthed neutral, and those whose low-voltage one has
EARTHED_HV = ("ynd", "yny", "ynyn", "znyn", "znd", "zny", "zd")
EARTHED_LV = ("dyn", "yyn", "ynyn", "yzn", "znyn")
# and the ones whose high-voltage winding is a zigzag
ZIGZAG_HV = ("znyn", "znd", "zny", "zd")
# pandapower's factor on the zero-sequence admittance of a Yzn
YZN_FACTOR = 1.1547


def _neutral_per_winding(trafos, vector_group):
    """
    The neutral impedance of the high-voltage and of the low-voltage winding of each transformer, each in ohms of
    its own side, 0 for a winding without an earthed neutral: where a row gives one per winding (rn_hv_ohm,
    xn_hv_ohm, rn_lv_ohm, xn_lv_ohm), those. Elsewhere rn_ohm and xn_ohm, on the earthed winding; where both are
    (YNyn, ZNyn), on the high-voltage one, the low-voltage one being solidly earthed.
    """
    group = vector_group.lower()
    one = _ohm(trafos, "rn_ohm") + 1j * _ohm(trafos, "xn_ohm")
    none = np.zeros(len(trafos), dtype=np.complex128)
    given = np.zeros(len(trafos), dtype=bool)
    for column in NEUTRAL_PER_WINDING:
        if column in trafos.columns:
            given |= trafos[column].notna().values
    hv = _ohm(trafos, "rn_hv_ohm") + 1j * _ohm(trafos, "xn_hv_ohm")
    lv = _ohm(trafos, "rn_lv_ohm") + 1j * _ohm(trafos, "xn_lv_ohm")
    return (np.where(given, hv, one) if group in EARTHED_HV else none,
            np.where(given, lv, none if group in EARTHED_HV else one) if group in EARTHED_LV else none)


def _earthed(gen):
    """Whether each generator's star point is earthed (the column earthed); not earthed where not given."""
    if "earthed" not in gen.columns:
        return np.zeros(len(gen), dtype=bool)
    return np.array([e is not None and e == e and bool(e) for e in gen["earthed"].values], dtype=bool)


def _ohm(df, column):
    """A column in ohms, 0 where it is not given."""
    return df[column].fillna(0).values.astype(float) if column in df.columns else np.zeros(len(df))


def _add_gen_sc_impedance_zero(net, ppc):
    """
    The generators earthed at their star point, as an admittance to earth of K_G Z(0)G + 3 Z_N
    (IEC 60909-0:2016, 6.6.1, eq. 20: K_G corrects Z(0)G, not the impedance between the neutral
    and earth), with K_G of eq. 18 as for the positive sequence. A generator not earthed has no
    zero-sequence path to earth.
    """
    mode = net["_options"]["mode"]
    if mode == "pf_3ph":
        return

    gen = net["gen"][net._is_elements["gen"]]
    gen = gen[_earthed(gen)]
    if len(gen) == 0:
        return
    bus_lookup = net["_pd2ppc_lookups"]["bus"]
    gen_buses_ppc = bus_lookup[gen.bus.values]

    vn_net = net.bus.loc[gen.bus.values, "vn_kv"].values
    kg = _generator_correction_factor(gen, vn_net, ppc["bus"][gen_buses_ppc, C_MAX], net._options["case"])
    # a generator whose K_G cannot be calculated is not corrected, as in the positive sequence
    kg = np.where(np.isfinite(kg), kg, 1.)

    z0_ohm = (kg * (_ohm(gen, "r0_ohm") + 1j * _ohm(gen, "x0_ohm")) +
              3 * (_ohm(gen, "rn_ohm") + 1j * _ohm(gen, "xn_ohm")))
    # an admittance to earth in MW and Mvar at 1 pu, as GS and BS hold it
    y0 = np.square(ppc["bus"][gen_buses_ppc, BASE_KV]) / z0_ohm
    buses, gs, bs = _sum_by_group(gen_buses_ppc, y0.real, y0.imag)
    ppc["bus"][buses, GS] += gs
    ppc["bus"][buses, BS] += bs
    if mode == "sc":
        _keep_sc_admittance(ppc, "gen", gen.index, y0)


def _add_shunt_sc_impedance_zero(net, ppc):
    """
    The earthing impedances, shunts with rn_ohm or xn_ohm: an admittance to earth of 3 (R + jX) in
    the zero sequence, at their bus, without correction factor (open in the positive and the negative
    sequence, where the short circuit neglects shunts).
    """
    shunt = net["shunt"]
    if not len(shunt) or ("rn_ohm" not in shunt.columns and "xn_ohm" not in shunt.columns):
        return
    shunt = shunt[net._is_elements["shunt"]]
    given = np.zeros(len(shunt), dtype=bool)
    for column in ("rn_ohm", "xn_ohm"):
        if column in shunt.columns:
            given |= shunt[column].notna().values
    z0_ohm = 3 * (_ohm(shunt, "rn_ohm") + 1j * _ohm(shunt, "xn_ohm"))
    # one of no impedance makes the faults to earth not computed where it is energized
    # (_missing_zero_sequence_data); elsewhere it changes nothing
    given &= z0_ohm != 0
    shunt, z0_ohm = shunt[given], z0_ohm[given]
    if not len(shunt):
        return
    buses_ppc = net["_pd2ppc_lookups"]["bus"][shunt.bus.values]
    y0 = np.square(ppc["bus"][buses_ppc, BASE_KV]) / z0_ohm
    buses, gs, bs = _sum_by_group(buses_ppc, y0.real, y0.imag)
    ppc["bus"][buses, GS] += gs
    ppc["bus"][buses, BS] += bs


def _add_ext_grid_sc_impedance_zero(net, ppc):
    mode = net["_options"]["mode"]

    if mode == "sc":
        case = net._options["case"]
    else:
        case = "max"
    bus_lookup = net["_pd2ppc_lookups"]["bus"]
    is_egs = net._is_elements["ext_grid"]
    eg = net["ext_grid"][is_egs]
    if len(eg) == 0:
        return
    eg_buses = eg.bus.values
    eg_buses_ppc = bus_lookup[eg_buses]

    if mode == "sc":
        c = (
            ppc["bus"][eg_buses_ppc, C_MAX]
            if case == "max"
            else ppc["bus"][eg_buses_ppc, C_MIN]
        )
    else:
        c = 1.1
    if "s_sc_%s_mva" % case not in eg:
        raise ValueError(
            "short circuit apparent power s_sc_%s_mva needs to be specified for " % case
            + "external grid"
        )
    s_sc = eg["s_sc_%s_mva" % case].values
    if "rx_%s" % case not in eg:
        raise ValueError(
            "short circuit R/X rate rx_%s needs to be specified for external grid"
            % case
        )
    rx = eg["rx_%s" % case].values

    z_grid = c / s_sc
    if mode == "pf_3ph":
        z_grid = c / (s_sc / 3)
    x_grid = z_grid / np.sqrt(rx**2 + 1)
    r_grid = rx * x_grid
    eg["r"] = r_grid
    eg["x"] = x_grid

    # ext_grid zero sequence impedance
    x0_grid = net.ext_grid[is_egs]["x0x_%s" % case].values * x_grid
    r0_grid = net.ext_grid[is_egs]["r0x0_%s" % case].values * x0_grid
    y0_grid = 1 / (r0_grid + x0_grid * 1j)

    # added to what other elements put at the same bus (an earthed generator, an earthing impedance)
    buses, gs, bs = _sum_by_group(eg_buses_ppc, y0_grid.real, y0_grid.imag)
    ppc["bus"][buses, GS] += gs
    ppc["bus"][buses, BS] += bs
    if mode == "sc":
        _keep_sc_admittance(ppc, "ext_grid", eg.index, y0_grid)


def _add_line_sc_impedance_zero(net, ppc):
    branch_lookup = net["_pd2ppc_lookups"]["branch"]
    mode = net["_options"]["mode"]
    if "line" not in branch_lookup:
        return
    line = _with_zero_sequence_columns(net, net["line"], "line")
    bus_lookup = net["_pd2ppc_lookups"]["bus"]
    length = line["length_km"].values
    parallel = line["parallel"].values

    fb = bus_lookup[line["from_bus"].values]
    tb = bus_lookup[line["to_bus"].values]
    baseR = np.square(ppc["bus"][fb, BASE_KV]) / net.sn_mva
    if mode == "pf_3ph":
        baseR = np.square(ppc["bus"][fb, BASE_KV]) / (3 * net.sn_mva)
    f, t = branch_lookup["line"]
    # line zero sequence impedance
    ppc["branch"][f:t, F_BUS] = fb
    ppc["branch"][f:t, T_BUS] = tb
    ppc["branch"][f:t, BR_R] = line["r0_ohm_per_km"].values * length / baseR / parallel
    if mode == "sc":
        # temperature correction
        if net["_options"]["case"] == "min":
            ppc["branch"][f:t, BR_R] *= _end_temperature_correction_factor(
                net, short_circuit=True
            )
    ppc["branch"][f:t, BR_X] = line["x0_ohm_per_km"].values * length / baseR / parallel
    ppc["branch"][f:t, BR_B] = (
        2
        * net["f_hz"]
        * math.pi
        * line["c0_nf_per_km"].values
        * 1e-9
        * baseR
        * length
        * parallel
    )
    ppc["branch"][f:t, BR_STATUS] = line["in_service"].astype(np.int64)


def _add_impedance_sc_impedance_zero(net, ppc):
    branch_lookup = net["_pd2ppc_lookups"]["branch"]
    if "impedance" not in branch_lookup:
        return
    bus_lookup = net["_pd2ppc_lookups"]["bus"]
    branch = ppc["branch"]

    f, t = branch_lookup["impedance"]

    # impedance zero sequence impedance
    rij, xij, r_asym, x_asym, gi, bi, g_asym, b_asym = (
        _calc_impedance_parameters_from_dataframe(net, zero_sequence=True)
    )
    branch[f:t, BR_R] = rij
    branch[f:t, BR_X] = xij
    branch[f:t, BR_R_ASYM] = r_asym
    branch[f:t, BR_X_ASYM] = x_asym
    branch[f:t, BR_G] = gi
    branch[f:t, BR_B] = bi
    branch[f:t, BR_G_ASYM] = g_asym
    branch[f:t, BR_B_ASYM] = b_asym
    branch[f:t, F_BUS] = bus_lookup[net.impedance["from_bus"].values]
    branch[f:t, T_BUS] = bus_lookup[net.impedance["to_bus"].values]
    # a series capacitor neglected joins its buses into one (build_bus._fuse_neglected_series_capacitors)
    branch[f:t, BR_STATUS] = (net["impedance"]["in_service"].values.astype(bool) &
                              ~_neglected_series_capacitors(net)).astype(np.int64)


def _add_trafo3w_sc_impedance_zero(net, ppc):
    """
    The zero sequence of each trafo3w by the connection of its windings (vector_group: hv, mv, lv, see
    _trafo3w_windings), on its three legs around the star bus, each winding's model in the star equivalent
    (the arrangements of IEC TR 60909-4, table 1):

    - an earthed star (YN): its leg joins its bus to the star, in series with 3 Z_N, the winding's neutral
      impedance (rn_hv_ohm, xn_hv_ohm, rn_mv_ohm, xn_mv_ohm, rn_lv_ohm, xn_lv_ohm; 0 where not given), in per
      unit on its bus's voltage and without K_T (IEC 60909-0:2016, 6.3.3);
    - a delta (D): its leg is open at its bus and closed to earth inside the transformer, an admittance to
      earth at the star;
    - an unearthed star (Y): its leg is open.

    A trafo3w without an earthed winding has every leg open.
    """
    branch_lookup = net["_pd2ppc_lookups"]["branch"]
    if "trafo3w" not in branch_lookup:
        return
    bus_lookup = net["_pd2ppc_lookups"]["bus"]
    branch = ppc["branch"]
    f, t = net["_pd2ppc_lookups"]["branch"]["trafo3w"]
    trafo_df = _trafo_df_from_trafo3w(net, sequence=0)
    hv_bus = get_trafo_values(trafo_df, "hv_bus").astype(np.int64)
    lv_bus = get_trafo_values(trafo_df, "lv_bus").astype(np.int64)
    in_service = get_trafo_values(trafo_df, "in_service").astype(np.int64)
    branch[f:t, F_BUS] = bus_lookup[hv_bus]
    branch[f:t, T_BUS] = bus_lookup[lv_bus]

    r, x, *_, ratio, shift = _calc_branch_values_from_trafo_df(
        net, ppc, trafo_df, sequence=0
    )

    t3 = net.trafo3w
    stars = bus_lookup[np.asarray(net["_pd2ppc_lookups"]["aux"]["trafo3w"], dtype=np.int64)]
    # a trafo3w out of service, or whose star point no side energizes, carries nothing: every leg open,
    # whatever its data
    energized = t3.in_service.values.astype(bool)
    if hasattr(net, "_isolated_buses"):
        energized = energized & ~np.isin(stars, net._isolated_buses)
    windings = [(OPEN, OPEN, OPEN)] * len(t3)
    for k in np.flatnonzero(energized):
        vector_group = t3.vector_group.values[k]
        found = _trafo3w_windings(vector_group)
        # the short circuit's check refuses a zigzag winding before this (_zero_sequence_not_held)
        if found is None or ZIGZAG in found:
            raise UserWarning(f"{vector_group} not supported yet for trafo3w!")
        windings[k] = found
    # each leg's role, in the order of the legs: the hv legs of every trafo3w, then the mv legs, then the lv legs
    roles = np.array(windings, dtype=object).reshape(len(t3), 3).T.ravel()
    earthed = np.tile([EARTHED_STAR in w for w in windings], 3)
    leg = r + 1j * x

    # an earthed star's leg in series with 3 Z_N, on the voltage of its own bus
    neutral = np.concatenate([_ohm(t3, "rn_%s_ohm" % side) + 1j * _ohm(t3, "xn_%s_ohm" % side)
                              for side in ("hv", "mv", "lv")])
    own_bus = bus_lookup[np.concatenate([t3.hv_bus.values, t3.mv_bus.values, t3.lv_bus.values]).astype(np.int64)]
    star_leg = leg + 3 * neutral * ppc["baseMVA"] / np.square(ppc["bus"][own_bus, BASE_KV].real)

    # a delta's leg as an admittance to earth at the star, as the star sees it: the hv leg's star is its to end
    # (Ytt = Ys), the mv and lv legs' star their from end, behind the ratio (Yff = Ys / tap^2)
    delta = (roles == DELTA) & earthed
    tap = np.where(np.arange(len(roles)) < len(t3), 1., np.real(ratio))
    if np.any(delta):
        y = ppc["baseMVA"] / (leg[delta] * np.square(tap[delta]))
        buses, gs, bs = _sum_by_group(np.tile(stars, 3)[delta], y.real, y.imag)
        ppc["bus"][buses, GS] += gs
        ppc["bus"][buses, BS] += bs

    BIG_NUMBER = 1e20 * ppc["baseMVA"]
    closed = roles == EARTHED_STAR
    branch[f:t, BR_R] = np.where(closed, star_leg.real, BIG_NUMBER)
    branch[f:t, BR_X] = np.where(closed, star_leg.imag, BIG_NUMBER)
    branch[f:t, BR_B] = 0
    branch[f:t, TAP] = ratio
    branch[f:t, SHIFT] = shift
    branch[f:t, BR_STATUS] = in_service


# the role of a trafo3w's winding in the zero sequence, by its connection: an earthed star (YN), a delta (D),
# an unearthed star (Y), a zigzag (ZN, Z: not held)
EARTHED_STAR, DELTA, OPEN, ZIGZAG = "earthed star", "delta", "open", "zigzag"
WINDING_ROLES = {"yn": EARTHED_STAR, "d": DELTA, "y": OPEN, "zn": ZIGZAG, "z": ZIGZAG}
TRAFO3W_VECTOR_GROUP = re.compile("(yn|y|d|zn|z)" * 3)


def _trafo3w_windings(vector_group):
    """
    The roles (EARTHED_STAR, DELTA, OPEN or ZIGZAG) of the hv, mv and lv windings of a trafo3w's vector group,
    three connections of YN, Y, D, ZN or Z in any case, such as "YNynd"; None where it is not one.
    """
    if not isinstance(vector_group, str):
        return None
    found = TRAFO3W_VECTOR_GROUP.fullmatch(vector_group.lower())
    return None if found is None else tuple(WINDING_ROLES[c] for c in found.groups())
