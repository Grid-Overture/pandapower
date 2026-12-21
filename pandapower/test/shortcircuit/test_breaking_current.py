# -*- coding: utf-8 -*-

# Copyright (c) 2016-2026 by University of Kassel and Fraunhofer Institute for Energy Economics
# and Energy System Technology (IEE), Kassel. All rights reserved.

"""
The symmetrical short-circuit breaking current Ib (IEC 60909-0:2016, clause 9), the steady-state short-circuit current
Ik (clause 11), and the factor n of Ith from them (annex A). The expected values are worked out here from the circuits'
own algebra, in ohms and kA, with the standard's formulas written out again.
"""

import logging

import numpy as np
import pytest

from pandapower.create import create_empty_network, create_bus, create_ext_grid, create_gen, create_motor, \
    create_line_from_parameters, create_transformer_from_parameters, create_sgen
from pandapower.shortcircuit.breaking import _mu, _q, _lambda_max, _lambda_min, _n_factor
from pandapower.shortcircuit.calc_sc import calc_sc
from pandapower.test.shortcircuit.test_iec60909_4 import iec_60909_4

C_MAX, C_MIN = 1.1, 1.0
SQRT3 = np.sqrt(3)


# the standard's formulas, written out again
def mu(ratio, tmin_s):
    """IEC 60909-0:2016, Formula (67), at one of its minimum time delays; 1 where I''kG / IrG <= 2."""
    a, b, c = {0.02: (0.84, 0.26, 0.26), 0.05: (0.71, 0.51, 0.30), 0.1: (0.62, 0.72, 0.32),
               0.25: (0.56, 0.94, 0.38)}[tmin_s]
    return a + b * np.exp(-c * ratio) if ratio > 2 else 1.


def q(power_per_pole_pair_mw, tmin_s):
    """Formula (69), at most 1."""
    a, b = {0.02: (1.03, 0.12), 0.05: (0.79, 0.12), 0.1: (0.57, 0.12), 0.25: (0.26, 0.10)}[tmin_s]
    return min(a + b * np.log(power_per_pole_pair_mw), 1.)


def lambda_max(ratio, xdsat, xdss, cos_phi, u_fmax):
    """IEC TR 60909-1:2002, Formula (88), not above I''kG / IrG."""
    s = np.sqrt(1 - cos_phi ** 2)
    return min(u_fmax * np.sqrt(1 + xdsat ** 2 + 2 * xdsat * s) / (xdsat - xdss + (1 + xdss * s) / ratio), ratio)


def lambda_min(ratio, xdsat, xdss, cos_phi):
    """Formula (88) with no-load excitation."""
    s = np.sqrt(1 - cos_phi ** 2)
    return 1 / (xdsat - xdss + (1 + xdss * s) / ratio)


U_FMAX = {"turbo_series1": 1.3, "turbo_series2": 1.6, "salient_pole1": 1.6, "salient_pole2": 2.0}
XDSAT_MIN = {"turbo_series1": 2.0, "turbo_series2": 2.0, "salient_pole1": 1.0, "salient_pole2": 1.0}

# the generator of the single-fed networks: 50 MVA, 10.5 kV, x''d = 0.12, R_G = 0.01 ohm, cos phi = 0.8
SN, UN, XDSS, RG, COS = 50., 10.5, 0.12, 0.01, 0.8
XDSAT = 1.6
Z_G = RG + 1j * XDSS * UN ** 2 / SN
I_RG = SN / (SQRT3 * UN)
# K_G of Formula (18), Un = UrG
K_G = C_MAX / (1 + XDSS * np.sqrt(1 - COS ** 2))
# the line between the generator and bus 1
Z_L = 2 * (0.1 + 0.35j)


def single_generator(rotor_type="turbo_series1", **gen):
    """A generator at bus 0 and a line to bus 1: every fault is single-fed."""
    net = create_empty_network(sn_mva=100.)
    b0, b1 = create_bus(net, UN), create_bus(net, UN)
    data = dict(vn_kv=UN, sn_mva=SN, xdss_pu=XDSS, rdss_ohm=RG, cos_phi=COS, pg_percent=0., xdsat_pu=XDSAT,
                rotor_type=rotor_type, static_exciter=False)
    data.update(gen)
    create_gen(net, b0, p_mw=40., **{key: value for key, value in data.items() if value is not None})
    create_line_from_parameters(net, b0, b1, length_km=2., r_ohm_per_km=0.1, x_ohm_per_km=0.35, c_nf_per_km=0.,
                                max_i_ka=1., endtemp_degree=20.)
    return net


def test_formulas_against_the_figures_and_iec_tr_60909_4():
    # IEC TR 60909-4:2000, 5.3.1.3: mu = 0.859 at I''kG / IrG = 3.45, and 0.71 at 6.51 (5.3.2), tmin = 0.1 s
    assert np.isclose(_mu(3.45, 0.1), 0.859, atol=5e-4)
    assert np.isclose(_mu(6.51, 0.1), 0.71, atol=5e-3)
    assert _mu(2., 0.02) == 1. and _mu(1.5, 0.25) == 1.
    # its Table 9: q = 0.72 at PrM / p = 3.4 MW and 0.62 at 1.55 MW, tmin = 0.1 s
    assert np.allclose(_q([3.4, 1.55], 0.1), [0.72, 0.62], atol=5e-3)
    assert _q(1000., 0.02) == 1.
    # between the curves, linearly ("linear interpolation between curves is acceptable", 9.1.1); the last from 0.25 s
    assert np.isclose(_mu(3.45, 0.075), (mu(3.45, 0.05) + mu(3.45, 0.1)) / 2, rtol=1e-12)
    assert np.isclose(_q(2., 0.035), (q(2., 0.02) + q(2., 0.05)) / 2, rtol=1e-12)
    assert _mu(5., 1.) == mu(5., 0.25)
    # Figures 15 and 16 (x''d = 0.2, cos phi = 0.85): lambda_max at I''kG / IrG = 8, read off them
    s = np.sqrt(1 - 0.85 ** 2)
    for u_fmax, xdsat, read in ((1.3, 1.2, 2.2), (1.3, 2.2, 1.75), (1.6, 1.2, 2.72), (1.6, 2.2, 2.15),
                                (1.6, 0.6, 4.25), (1.6, 2.0, 2.25), (2.0, 0.6, 5.3), (2.0, 2.0, 2.8)):
        assert np.isclose(_lambda_max(8., xdsat, 0.2, s, u_fmax), read, atol=0.06)
    # below the curves, the line lambda = I''kG / IrG
    assert _lambda_max(1., 2., 0.2, s, 1.3) == 1.
    # the single lambda_min curve: 0.42 and 0.52 (Figure 15) and 0.75 and 1.1 (Figure 16) at 2 and 8, to reading
    # precision: a digitization of the curves meets the formula within about 4 % at 2 and 2.2 % at 8
    assert np.allclose(_lambda_min(np.array([2., 8.]), 0.2, s, 2.), [0.42, 0.52], rtol=0.05)
    assert np.allclose(_lambda_min(np.array([2., 8.]), 0.2, s, 1.), [0.75, 1.1], rtol=0.05)
    # IEC TR 60909-4:2000, 5.3.1.4 and 5.3.2: lambda_max 1.65 at 3.45 and 1.75 at 6.51, read off Figure 18a for
    # xdsat = 2.0, series 1; Formula (88) with the generator's x''d = 0.17 and cos phi = 0.78
    s = np.sqrt(1 - 0.78 ** 2)
    assert np.isclose(_lambda_max(3.45, 2., 0.17, s, 1.3), 1.65, atol=0.01)
    assert np.isclose(_lambda_max(6.51, 2., 0.17, s, 1.3), 1.75, atol=0.04)


def test_n_against_figure_19():
    # n = 1 at I''k / Ik = 1, and up to 1.25 (IEC 60909-0:2026, (B.5))
    assert np.all(_n_factor(np.array([1., 1.1, 1.25]), 1.) == 1.)
    # Figure 19 of IEC 60909-0:2016, read off it
    for ratio, tk_s, read in ((1.5, 10., 0.52), (2., 10., 0.33), (2., 1., 0.62), (3., 1., 0.44), (10., 10., 0.02)):
        assert np.isclose(_n_factor(ratio, tk_s), read, atol=0.02)
    # n tends to 1 as Tk tends to 0, whatever the ratio
    assert np.allclose(_n_factor(np.array([1.5, 5., 10.]), 1e-6), 1., atol=1e-4)
    assert np.isnan(_n_factor(np.nan, 1.))


@pytest.mark.parametrize("rotor_type", sorted(U_FMAX))
def test_single_fed_generator(rotor_type):
    net = single_generator(rotor_type)
    calc_sc(net, case="max", ib=True, ik=True, tmin_s=0.1)
    for bus, z_n in ((0, 0.), (1, Z_L)):
        # Formula (35) of a generator: I''kG = c Un / (sqrt(3) |K_G Z_G + Z_N|)
        ikss = C_MAX * UN / SQRT3 / abs(K_G * Z_G + z_n)
        assert np.isclose(net.res_bus_sc.ikss_ka.at[bus], ikss, rtol=1e-9)
        ratio = ikss / I_RG
        # Formula (66), Ib = mu I''kG, and (83), Ikmax = lambda_max IrG
        assert np.isclose(net.res_bus_sc.ib_ka.at[bus], mu(ratio, 0.1) * ikss, rtol=1e-9)
        assert np.isclose(net.res_bus_sc.ik_ka.at[bus], lambda_max(ratio, XDSAT, XDSS, COS, U_FMAX[rotor_type]) * I_RG,
                          rtol=1e-9)
    calc_sc(net, case="min", ik=True)
    for bus, z_n in ((0, 0.), (1, Z_L)):
        # case "min": K_G = 1, c = cmin; Formula (84), Ikmin = lambda_min IrG, its xdsat that of the rotor type
        ratio = C_MIN * UN / SQRT3 / abs(Z_G + z_n) / I_RG
        assert np.isclose(net.res_bus_sc.ik_ka.at[bus], lambda_min(ratio, XDSAT_MIN[rotor_type], XDSS, COS) * I_RG,
                          rtol=1e-9)


def test_static_exciter(caplog):
    net = single_generator(static_exciter=True)
    ikss = [C_MAX * UN / SQRT3 / abs(K_G * Z_G + z_n) for z_n in (0., Z_L)]
    calc_sc(net, case="max", ib=True, ik=True, tmin_s=0.1)
    # at its terminals no contribution to Ik (11.2.1.1); behind an impedance, its lambda_max
    assert net.res_bus_sc.ik_ka.at[0] == 0.
    assert np.isclose(net.res_bus_sc.ik_ka.at[1], lambda_max(ikss[1] / I_RG, XDSAT, XDSS, COS, 1.3) * I_RG,
                      rtol=1e-9)
    # mu of Formula (67) below 0.25 s with a ceiling below 1.6 times the rated excitation, that of series 1 of a
    # cylindrical rotor (1.3); mu = 1 otherwise (9.1.1)
    assert np.isclose(net.res_bus_sc.ib_ka.at[0], mu(ikss[0] / I_RG, 0.1) * ikss[0], rtol=1e-9)
    calc_sc(net, case="max", ib=True, tmin_s=0.25)
    assert np.allclose(net.res_bus_sc.ib_ka.values, ikss, rtol=1e-12)
    for rotor_type in ("turbo_series2", "salient_pole1", "salient_pole2", np.nan):
        net.gen["rotor_type"] = rotor_type
        calc_sc(net, case="max", ib=True, tmin_s=0.02)
        assert np.allclose(net.res_bus_sc.ib_ka.values, ikss, rtol=1e-12)
    net.gen["rotor_type"] = "turbo_series1"
    calc_sc(net, case="min", ik=True)
    assert net.res_bus_sc.ik_ka.at[0] == 0.
    ratio = C_MIN * UN / SQRT3 / abs(Z_G + Z_L) / I_RG
    assert np.isclose(net.res_bus_sc.ik_ka.at[1], lambda_min(ratio, 2., XDSS, COS) * I_RG, rtol=1e-9)
    # annex A has no n where Ik is 0: Ith NaN there, named in one warning
    with caplog.at_level(logging.WARNING, logger="pandapower.shortcircuit.results"):
        calc_sc(net, case="max", ik=True, tmin_s=0.1, ith=True)
    assert np.isnan(net.res_bus_sc.ith_ka.at[0]) and net.res_bus_sc.ith_ka.at[1] > 0
    assert [r.getMessage() for r in caplog.records if r.name == "pandapower.shortcircuit.results"] == \
        ["ith not computed at bus 0: Ik is 0 there, and annex A of IEC 60909-0:2016 has no n for it"]
    # a rotating exciter gives mu at 0.25 s
    net.gen["static_exciter"] = False
    calc_sc(net, case="max", ib=True, tmin_s=0.3)
    assert np.isclose(net.res_bus_sc.ib_ka.at[0], mu(ikss[0] / I_RG, 0.25) * ikss[0], rtol=1e-9)


def test_compound_excitation():
    ikp_ka = 2 * I_RG
    net = single_generator(ikp_ka=ikp_ka)
    calc_sc(net, case="min", ik=True)
    # Formula (85), Ikmin = cmin Un / (sqrt(3) Zk), with X_dP = UrG / (sqrt(3) IkP) (86)
    x_p = UN / (SQRT3 * ikp_ka)
    for bus, z_n in ((0, 0.), (1, Z_L)):
        assert np.isclose(net.res_bus_sc.ik_ka.at[bus], C_MIN * UN / SQRT3 / abs(RG + 1j * x_p + z_n), rtol=1e-9)


def warned(caplog, net, **options):
    """The warnings of breaking.py in one calculation."""
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="pandapower.shortcircuit.breaking"):
        calc_sc(net, case="max", **options)
    return [r.getMessage() for r in caplog.records if r.name == "pandapower.shortcircuit.breaking"]


MISSING = "Ib or Ik not computed where they need data that are missing: gen 0 (%s)"
STATIC_IB = "static_exciter for Ib where I''kG / IrG > 2 unless rotor_type is turbo_series1 and tmin_s is below 0.25 s"
STATIC_IK = "static_exciter for Ik at its terminals"


def test_missing_data(caplog):
    net = single_generator(xdsat_pu=None, rotor_type=None, static_exciter=None)
    calc_sc(net, case="max", ith=True, tk_s=1.)
    ith_n1 = net.res_bus_sc.ith_ka.values
    ikss = net.res_bus_sc.ikss_ka.values
    assert np.all(ikss / I_RG > 2)
    said = warned(caplog, net, ib=True, ik=True, tmin_s=0.1, ith=True, tk_s=1.)
    # without static_exciter, mu is 1 or that of Formula (67) without rotor_type; Ik needs xdsat_pu and rotor_type,
    # and static_exciter at the terminals
    assert net.res_bus_sc.ib_ka.isna().all() and net.res_bus_sc.ik_ka.isna().all()
    assert said == [MISSING % ", ".join((STATIC_IB, "xdsat_pu", "rotor_type", STATIC_IK))]
    # n stays 1 where Ik is NaN
    assert np.allclose(net.res_bus_sc.ith_ka.values, ith_n1, rtol=1e-12)
    # series 1 of a cylindrical rotor below 0.25 s: mu by Formula (67) either way
    net.gen["rotor_type"], net.gen["xdsat_pu"] = "turbo_series1", XDSAT
    said = warned(caplog, net, ib=True, ik=True, tmin_s=0.1)
    assert np.allclose(net.res_bus_sc.ib_ka.values, [mu(i / I_RG, 0.1) * i for i in ikss], rtol=1e-9)
    assert np.isnan(net.res_bus_sc.ik_ka.at[0]) and net.res_bus_sc.ik_ka.at[1] > 0
    assert said == [MISSING % STATIC_IK]
    # from 0.25 s on it decides again
    said = warned(caplog, net, ib=True, tmin_s=0.25)
    assert net.res_bus_sc.ib_ka.isna().all()
    assert said == [MISSING % STATIC_IB]
    # where I''kG / IrG <= 2 it decides nothing: mu = 1 either way
    net.gen["xdss_pu"] = 0.6
    assert warned(caplog, net, bus=1, ib=True, tmin_s=0.25) == []
    assert np.isclose(net.res_bus_sc.ib_ka.at[1], net.res_bus_sc.ikss_ka.at[1], rtol=1e-12)


# IEC TR 60909-4:2000, clause 5: a power station unit at a 220 kV network feeder of I''kQ = 21 kA, R/X = 0.12;
# SrT = 250 MVA, 240 kV / 21 kV, ukr = 15 %, PkrT = 520 kW, on-load tap changer; SrG = 250 MVA, UrG = 21 kV,
# RG = 0.0025 ohm, x''d = 17 %, xdsat = 200 %, cos phi_rG = 0.78
def power_station_unit():
    net = create_empty_network(sn_mva=100.)
    q, g = create_bus(net, 220.), create_bus(net, 21.)
    create_ext_grid(net, q, s_sc_max_mva=SQRT3 * 220. * 21., rx_max=0.12)
    t = create_transformer_from_parameters(net, q, g, sn_mva=250., vn_hv_kv=240., vn_lv_kv=21., vk_percent=15.,
                                           vkr_percent=0.52 / 250. * 100., pfe_kw=0., i0_percent=0., oltc=True,
                                           power_station_unit=True)
    create_gen(net, g, p_mw=200., vn_kv=21., sn_mva=250., xdss_pu=0.17, rdss_ohm=0.0025, cos_phi=0.78,
               pg_percent=0., power_station_trafo=t, xdsat_pu=2., rotor_type="turbo_series1", static_exciter=False)
    return net


def test_power_station_unit_multiple_single_fed():
    net = power_station_unit()
    calc_sc(net, bus=0, case="max", ib=True, ik=True, tmin_s=0.1, sequence_results=True)
    # each source alone: the fault at the high-voltage side is multiple single-fed (Figure 9), its parts apart
    parts = {}
    for alone in ("ext_grid", "gen"):
        single = power_station_unit()
        single[alone].in_service = False
        calc_sc(single, bus=0, case="max", sequence_results=True)
        kept = "gen" if alone == "ext_grid" else "ext_grid"
        parts[kept] = single.res_bus_sc.ikss1_ka.at[0] * np.exp(1j * np.deg2rad(single.res_bus_sc.ikss1_degree.at[0]))
    i_q, i_s = parts["ext_grid"], parts["gen"]
    # Kirchhoff: the parts add up to I''k
    assert np.isclose(net.res_bus_sc.ikss_ka.at[0], abs(i_q + i_s), rtol=1e-9)
    # IEC TR 60909-4:2000, 5.3.1.1: I''kQ = 21 kA, I''kS = 2.075 kA, I''k = 23.064 kA
    assert np.isclose(abs(i_q), 21., rtol=1e-4) and np.isclose(abs(i_s), 2.075, rtol=1e-3)
    assert np.isclose(net.res_bus_sc.ikss_ka.at[0], 23.064, rtol=1e-4)
    # mu of I''kG / IrG, I''kG = t_r I''kS (9.1.1)
    ratio = abs(i_s) * 240. / 21. / (250. / (SQRT3 * 21.))
    ib = abs(i_q + mu(ratio, 0.1) * i_s)
    assert np.isclose(net.res_bus_sc.ib_ka.at[0], ib, rtol=1e-9)
    # IrGt, IrG transferred to the high-voltage side (11.2.6)
    ik = abs(i_q + lambda_max(ratio, 2., 0.17, 0.78, 1.3) * 250. / (SQRT3 * 240.) * i_s / abs(i_s))
    assert np.isclose(net.res_bus_sc.ik_ka.at[0], ik, rtol=1e-9)
    # IEC TR 60909-4:2000, 5.3.1.3 and 5.3.1.4 add the parts' magnitudes: Ib = 21 kA + 0.859 x 2.075 kA = 22.78 kA,
    # Ik = 21 kA + 1.65 x 0.601 kA (lambda_max read off Figure 18a); their phasors differ by 5 degrees here
    assert np.isclose(net.res_bus_sc.ib_ka.at[0], 22.78, rtol=1e-3)
    assert np.isclose(net.res_bus_sc.ik_ka.at[0], 21. + 1.65 * 0.601, rtol=1e-3)


def test_power_station_unit_at_its_generator_bus():
    net = power_station_unit()
    net.ext_grid.in_service = False
    calc_sc(net, bus=1, case="max", ib=True, ik=True, tmin_s=0.1)
    # the generator alone at its terminals: Formula (35) with its own K_G,S (36), and its mu and lambda_max
    s = np.sqrt(1 - 0.78 ** 2)
    z_g = 0.0025 + 1j * 0.17 * 21. ** 2 / 250.
    ikss = C_MAX * 21. / SQRT3 / abs(C_MAX / (1 + 0.17 * s) * z_g)
    assert np.isclose(net.res_bus_sc.ikss_ka.at[1], ikss, rtol=1e-9)
    ratio = ikss / (250. / (SQRT3 * 21.))
    assert np.isclose(net.res_bus_sc.ib_ka.at[1], mu(ratio, 0.1) * ikss, rtol=1e-9)
    assert np.isclose(net.res_bus_sc.ik_ka.at[1], lambda_max(ratio, 2., 0.17, 0.78, 1.3) * 250. / (SQRT3 * 21.),
                      rtol=1e-9)
    # with a terminal-fed static exciter: none at its terminals, its lambda_max at the high-voltage side (11.2.1.1)
    net.gen["static_exciter"] = True
    calc_sc(net, case="max", ik=True, tmin_s=0.1)
    assert net.res_bus_sc.ik_ka.at[1] == 0. and net.res_bus_sc.ik_ka.at[0] > 0.


# a generator and a motor at bus 0, a line to bus 1: every fault is multiple-fed
PN_M, COS_M, ETA_M, LRC_M, RX_M, UN_M, POLES = 5., 0.88, 0.975, 5., 0.1, 10., 2


def generator_and_motor():
    net = single_generator()
    create_motor(net, 0, pn_mech_mw=PN_M, cos_phi=COS_M, cos_phi_n=COS_M, efficiency_n_percent=ETA_M * 100,
                 vn_kv=UN_M, lrc_pu=LRC_M, rx=RX_M, pole_pairs=POLES)
    return net


def motor_impedance():
    s_m = PN_M / (ETA_M * COS_M)
    z = UN_M ** 2 / s_m / LRC_M
    x = z / np.sqrt(1 + RX_M ** 2)
    return RX_M * x + 1j * x, s_m / (SQRT3 * UN_M)


@pytest.mark.parametrize("tmin_s", [0.02, 0.05, 0.1, 0.25])
def test_multiple_fed_formula_77(tmin_s):
    net = generator_and_motor()
    calc_sc(net, case="max", ib=True, ik=True, tmin_s=tmin_s)
    z_gk = K_G * Z_G
    z_m, i_rm = motor_impedance()
    z_a = 1 / (1 / z_gk + 1 / z_m)
    e = C_MAX * UN / SQRT3
    for bus, z_n in ((0, 0.), (1, Z_L)):
        ikss = e / (z_a + z_n)
        assert np.isclose(net.res_bus_sc.ikss_ka.at[bus], abs(ikss), rtol=1e-9)
        # the voltage at bus 0 and each machine's current
        u_a = ikss * z_a
        i_g, i_m = u_a / z_gk, u_a / z_m
        mu_g, mu_m = mu(abs(i_g) / I_RG, tmin_s), mu(abs(i_m) / i_rm, tmin_s)
        mu_q = 1. if mu_m == 1 else mu_m * q(PN_M / POLES, tmin_s)
        # Formula (77): Z_GK I''kG = Z_M I''kM = U_A
        ib = abs(ikss - u_a / e * (1 - mu_g) * i_g - u_a / e * (1 - mu_q) * i_m)
        assert np.isclose(net.res_bus_sc.ib_ka.at[bus], ib, rtol=1e-9)
        # Formula (76) is larger
        assert net.res_bus_sc.ib_ka.at[bus] < net.res_bus_sc.ikss_ka.at[bus]
        ikss_m0 = abs(e / (z_gk + z_n))
        if bus == 0:
            # both machines at the faulted bus: multiple single-fed (11.2.6), lambda_max IrG of the generator and 0 of
            # the motor (11.2.2)
            ik = lambda_max(ikss_m0 / I_RG, XDSAT, XDSS, COS, 1.3) * I_RG
        else:
            # Formula (90): IbM0, the generator alone, single-fed: mu I''kG
            ik = mu(ikss_m0 / I_RG, tmin_s) * ikss_m0
        assert np.isclose(net.res_bus_sc.ik_ka.at[bus], ik, rtol=1e-9)
    calc_sc(net, case="min", ik=True)
    # Formula (91), Ikmin = I''kmin (no motor in case "min": the generator alone is single-fed then)
    ratio = [C_MIN * UN / SQRT3 / abs(Z_G + z_n) / I_RG for z_n in (0., Z_L)]
    assert np.allclose(net.res_bus_sc.ik_ka.values, [lambda_min(r, 2., XDSS, COS) * I_RG for r in ratio], rtol=1e-9)


def meshed():
    """A 10.5 kV triangle: a feeder at bus 0, the generator at bus 1, the motor at bus 2."""
    net = create_empty_network(sn_mva=100.)
    for _ in range(3):
        create_bus(net, UN)
    create_ext_grid(net, 0, s_sc_max_mva=500., rx_max=0.1)
    create_gen(net, 1, p_mw=40., vn_kv=UN, sn_mva=SN, xdss_pu=XDSS, rdss_ohm=RG, cos_phi=COS, pg_percent=0.,
               xdsat_pu=XDSAT, rotor_type="turbo_series1", static_exciter=False)
    create_motor(net, 2, pn_mech_mw=PN_M, cos_phi=COS_M, cos_phi_n=COS_M, efficiency_n_percent=ETA_M * 100,
                 vn_kv=UN_M, lrc_pu=LRC_M, rx=RX_M, pole_pairs=POLES)
    for f, t, km in ((0, 1, 2.), (1, 2, 1.5), (2, 0, 3.)):
        create_line_from_parameters(net, f, t, length_km=km, r_ohm_per_km=0.1, x_ohm_per_km=0.35, c_nf_per_km=0.,
                                    max_i_ka=1., endtemp_degree=20.)
    return net


def test_meshed_formula_77():
    net = meshed()
    tmin_s = 0.05
    calc_sc(net, case="max", ib=True, ik=True, tmin_s=tmin_s)
    z_q = C_MAX * UN ** 2 / 500.
    z_q = (0.1 + 1j) * z_q / np.sqrt(1.01)
    z_m, i_rm = motor_impedance()
    y_source = np.array([1 / z_q, 1 / (K_G * Z_G), 1 / z_m])
    y = np.diag(y_source).astype(complex)
    for f, t, km in ((0, 1, 2.), (1, 2, 1.5), (2, 0, 3.)):
        y_l = 1 / (km * (0.1 + 0.35j))
        y[f, f] += y_l
        y[t, t] += y_l
        y[f, t] -= y_l
        y[t, f] -= y_l
    z = np.linalg.inv(y)
    e = C_MAX * UN / SQRT3
    ib, ik = [], []
    for k in range(3):
        ikss = e / z[k, k]
        u = z[:, k] * ikss  # the voltage change at each bus, in kV
        i = u * y_source  # each source's current
        mu_g, mu_m = mu(abs(i[1]) / I_RG, tmin_s), mu(abs(i[2]) / i_rm, tmin_s)
        mu_q = 1. if mu_m == 1 else mu_m * q(PN_M / POLES, tmin_s)
        ib.append(abs(ikss - u[1] / e * (1 - mu_g) * i[1] - u[2] / e * (1 - mu_q) * i[2]))
        # IbM0, without the motor
        y0 = y.copy()
        y0[2, 2] -= y_source[2]
        z0 = np.linalg.inv(y0)
        ikss0 = e / z0[k, k]
        u0 = z0[:, k] * ikss0
        i0 = u0[1] * y_source[1]
        if k == 0:
            # the feeder at the faulted bus, the generator alone in the rest: multiple single-fed, I''kQ + mu I''kG
            ik.append(abs(ikss0 - (1 - mu(abs(i0) / I_RG, tmin_s)) * i0))
        else:
            # the feeder and the generator in one part: multiple-fed, Formula (77)
            ik.append(abs(ikss0 - u0[1] / e * (1 - mu(abs(i0) / I_RG, tmin_s)) * i0))
    assert np.allclose(net.res_bus_sc.ib_ka.values, ib, rtol=1e-9)
    assert np.allclose(net.res_bus_sc.ik_ka.values, ik, rtol=1e-9)


def test_far_from_generator_and_n():
    net = create_empty_network(sn_mva=100.)
    b0, b1, b2 = create_bus(net, 110.), create_bus(net, 20.), create_bus(net, 20.)
    create_ext_grid(net, b0, s_sc_max_mva=3000., rx_max=0.1, s_sc_min_mva=2000., rx_min=0.1)
    create_transformer_from_parameters(net, b0, b1, sn_mva=40., vn_hv_kv=110., vn_lv_kv=20., vk_percent=12.,
                                       vkr_percent=0.4, pfe_kw=0., i0_percent=0.)
    create_line_from_parameters(net, b1, b2, length_km=5., r_ohm_per_km=0.2, x_ohm_per_km=0.4, c_nf_per_km=0.,
                                max_i_ka=1., endtemp_degree=80.)
    calc_sc(net, case="max", ith=True, tk_s=1.)
    ith = net.res_bus_sc.ith_ka.values.copy()
    calc_sc(net, case="max", ib=True, ik=True, tmin_s=0.02, ith=True, tk_s=1.)
    # Ib = Ik = I''k (9.1.5, 11.2.5), n = 1 at I''k / Ik = 1
    assert np.allclose(net.res_bus_sc.ib_ka.values, net.res_bus_sc.ikss_ka.values, rtol=1e-12)
    assert np.allclose(net.res_bus_sc.ik_ka.values, net.res_bus_sc.ikss_ka.values, rtol=1e-12)
    assert np.allclose(net.res_bus_sc.ith_ka.values, ith, rtol=1e-12)
    calc_sc(net, case="min", ik=True)
    assert np.allclose(net.res_bus_sc.ik_ka.values, net.res_bus_sc.ikss_ka.values, rtol=1e-12)


@pytest.mark.parametrize("fault", ["2ph", "2ph-e", "1ph"])
def test_unbalanced_faults(fault):
    # a generator beside a feeder: Ib = Ik = I''k of the unbalanced faults, Formulas (78) to (80) and (92) to (95)
    net = single_generator(earthed=True, r0_ohm=0.01, x0_ohm=0.1)
    create_ext_grid(net, 1, s_sc_max_mva=200., rx_max=0.1, x0x_max=1., r0x0_max=0.1)
    net.line["r0_ohm_per_km"], net.line["x0_ohm_per_km"], net.line["c0_nf_per_km"] = 0.3, 1.0, 0.
    calc_sc(net, fault=fault, case="max", ib=True, ik=True, tmin_s=0.1)
    assert net.res_bus_sc.ikss_ka.notna().all()
    assert np.array_equal(net.res_bus_sc.ib_ka.values, net.res_bus_sc.ikss_ka.values)
    assert np.array_equal(net.res_bus_sc.ik_ka.values, net.res_bus_sc.ikss_ka.values)


def test_ith_with_n():
    net = single_generator()
    options = dict(case="max", ith=True, tk_s=0.5, branch_results=True, return_all_currents=True)
    calc_sc(net, **options)
    ikss = net.res_bus_sc.ikss_ka.values
    # m of n = 1 (Formula (102) with n = 1)
    m = net.res_bus_sc.ith_ka.values ** 2 / ikss ** 2 - 1
    calc_sc(net, ik=True, tmin_s=0.1, **options)
    n = _n_factor(ikss / net.res_bus_sc.ik_ka.values, 0.5)
    assert np.all(n < 1)
    # Formula (102): Ith = I''k sqrt(m + n); a branch's, for each fault, with the faulted bus's m and n
    assert np.allclose(net.res_bus_sc.ith_ka.values, ikss * np.sqrt(m + n), rtol=1e-9)
    for bus in (0, 1):
        assert np.isclose(net.res_line_sc.ith_ka.at[(0, bus)],
                          net.res_line_sc.ikss_ka.at[(0, bus)] * np.sqrt(m[bus] + n[bus]), rtol=1e-9)


def test_identical_generators_add_up():
    one = single_generator()
    calc_sc(one, case="max", ib=True, ik=True, tmin_s=0.1)
    # a second identical generator adds its contribution; it is one of twice the rating, x''d and xdsat per unit
    two = single_generator()
    create_gen(two, 0, p_mw=40., vn_kv=UN, sn_mva=SN, xdss_pu=XDSS, rdss_ohm=RG, cos_phi=COS, pg_percent=0.,
               xdsat_pu=XDSAT, rotor_type="turbo_series1", static_exciter=False)
    double = single_generator(sn_mva=2 * SN, rdss_ohm=RG / 2)
    for net in (two, double):
        calc_sc(net, case="max", ib=True, ik=True, tmin_s=0.1)
    assert np.allclose(two.res_bus_sc.values, double.res_bus_sc.values, rtol=1e-12)
    assert np.isclose(two.res_bus_sc.ik_ka.at[0], 2 * one.res_bus_sc.ik_ka.at[0], rtol=1e-12)
    assert np.isclose(two.res_bus_sc.ib_ka.at[0], 2 * one.res_bus_sc.ib_ka.at[0], rtol=1e-12)


# IEC TR 60909-4:2021, Table 22 (= IEC TR 60909-4:2000, Table 12), tmin = 0.1 s, buses 1 to 8
TABLE_22_IB = [40.645, 31.570, 19.388, 16.017, 32.795, 34.028, 23.212, 13.578]
TABLE_22_IK = [40.635, 31.663, 19.623, 16.196, 32.997, 34.356, 22.276, 13.573]


def iec_60909_4_breaking():
    """The network of IEC TR 60909-4 with its data of Ib and Ik: pole pairs, xdsat (its 6.2)."""
    net = iec_60909_4()
    net.motor["pole_pairs"] = [1., 2., 2.]
    net.gen["xdsat_pu"] = [1.8, 2.0, 1.8]
    net.gen["rotor_type"] = "turbo_series1"
    net.gen["static_exciter"] = False
    return net


def test_iec_60909_4():
    net = iec_60909_4_breaking()
    calc_sc(net, case="max", ib=True, ik=True, tmin_s=0.1)
    ib, ik = net.res_bus_sc.ib_ka.values, net.res_bus_sc.ik_ka.values
    # where the editions agree, Table 22 to its +-0.02 %: bus 1 and bus 8, far from generators and motors
    assert np.allclose(ib[[0, 7]], np.array(TABLE_22_IB)[[0, 7]], rtol=2e-4)
    assert np.allclose(ik[[0, 7]], np.array(TABLE_22_IK)[[0, 7]], rtol=2e-4)
    # Formula (77) as printed in 2016, each power station unit through Z_SK I''kS at its high-voltage side; Table 22
    # prints the 2001 edition's reading (each unit through its generator, voltages by reactances: 31.570, 19.388,
    # 16.017, 32.795, 34.028 and 23.212 kA at buses 2 to 7)
    assert np.allclose(ib[:10], [40.6424, 31.4683, 19.1807, 15.7947, 32.5973, 33.9937, 23.2239, 13.5778, 42.3867,
                                 68.4172], rtol=1e-5)
    # Formula (90), Ikmax = IbM0 as printed in 2016; Table 22 prints I''kM0, the 2001 edition's rule (31.663,
    # 19.623, 16.196, 32.997, 34.356 and 22.276 kA at buses 2 to 7)
    assert np.allclose(ik[:10], [40.6315, 31.3753, 19.1396, 15.7593, 32.4577, 32.2833, 21.5654, 13.5726, 42.3733,
                                 68.3954], rtol=1e-5)
    # Ib is never above I''k (76), Ik never above Ib at these faults
    assert np.all(ib <= net.res_bus_sc.ikss_ka.values * (1 + 1e-12))


def test_iec_60909_4_inverse_and_factorization():
    results = []
    for inverse_y in (True, False):
        net = iec_60909_4_breaking()
        calc_sc(net, case="max", ib=True, ik=True, tmin_s=0.05, inverse_y=inverse_y)
        results.append(net.res_bus_sc[["ib_ka", "ik_ka"]].values)
    assert np.allclose(results[0], results[1], rtol=1e-9)


def test_order_does_not_matter():
    net = iec_60909_4_breaking()
    calc_sc(net, case="max", ib=True, ik=True, tmin_s=0.1)
    expected = net.res_bus_sc[["ikss_ka", "ib_ka", "ik_ka"]]
    shuffled = iec_60909_4_breaking()
    for table in ("bus", "gen", "motor", "line", "trafo", "trafo3w", "ext_grid"):
        shuffled[table] = shuffled[table].iloc[::-1]
    calc_sc(shuffled, case="max", ib=True, ik=True, tmin_s=0.1)
    assert np.allclose(shuffled.res_bus_sc.loc[expected.index, expected.columns].values, expected.values, rtol=1e-10)


def test_missing_pole_pairs(caplog):
    net = iec_60909_4_breaking()
    net.motor["pole_pairs"] = [1., np.nan, 2.]
    with caplog.at_level(logging.WARNING, logger="pandapower.shortcircuit.breaking"):
        calc_sc(net, case="max", ib=True, ik=True, tmin_s=0.1)
    # NaN where the motor's mu < 1, its bus and the one next to it; the others as with the datum
    ib = net.res_bus_sc.ib_ka
    assert ib.isna().sum() > 0
    complete = iec_60909_4_breaking()
    calc_sc(complete, case="max", ib=True, ik=True, tmin_s=0.1)
    assert np.allclose(ib[ib.notna()], complete.res_bus_sc.ib_ka[ib.notna()], rtol=1e-12)
    # Ik does not need it (IbM0 is without the motors)
    assert np.allclose(net.res_bus_sc.ik_ka.values, complete.res_bus_sc.ik_ka.values, rtol=1e-12)
    said = [r.getMessage() for r in caplog.records if r.name == "pandapower.shortcircuit.breaking"]
    assert said == ["Ib or Ik not computed where they need data that are missing: motor 1 (pole_pairs)"]


def test_without_new_data_nothing_changes():
    # the new options off: every result as before; on without data, Ib of multiple-fed faults below 0.25 s needs none
    net = iec_60909_4()
    calc_sc(net, case="max", ip=True, ith=True)
    before = net.res_bus_sc.copy()
    calc_sc(net, case="max", ip=True, ith=True, ib=True, tmin_s=0.1)
    assert np.allclose(net.res_bus_sc[before.columns].values, before.values, rtol=0, atol=0, equal_nan=True)


def test_sgen_not_held(caplog):
    net = single_generator()
    create_sgen(net, 1, p_mw=5., sn_mva=6., k=1.2)
    with caplog.at_level(logging.WARNING, logger="pandapower.shortcircuit.breaking"):
        calc_sc(net, case="max", ib=True, ik=True, tmin_s=0.1)
    assert net.res_bus_sc.ib_ka.isna().all() and net.res_bus_sc.ik_ka.isna().all()
    said = [r.getMessage() for r in caplog.records if r.name == "pandapower.shortcircuit.breaking"]
    assert len(said) == 1 and "sgen 0" in said[0]
    # case "min" holds no wind or converter unit (7.1.2): Ik as without it
    calc_sc(net, case="min", ik=True)
    assert net.res_bus_sc.ik_ka.notna().all()


def test_async_wind_unit():
    # the wind unit at bus 1, at the end of the generator's line: the fault at bus 1 is multiple single-fed
    net = single_generator()
    sn_w, lrc_w, rx_w = 2.5, 5., 0.1
    create_sgen(net, 1, p_mw=2., sn_mva=sn_w, generator_type="async", lrc_pu=lrc_w, rx=rx_w,
                current_source=False)
    calc_sc(net, bus=1, case="max", ib=True, ik=True, tmin_s=0.02)
    e = C_MAX * UN / SQRT3
    z_w = UN ** 2 / sn_w / lrc_w * (rx_w + 1j) / np.sqrt(1 + rx_w ** 2)
    i_g, i_w = e / (K_G * Z_G + Z_L), e / z_w
    assert np.isclose(net.res_bus_sc.ikss_ka.at[1], abs(i_g + i_w), rtol=1e-9)
    # Formula (67) "shall also be used [...] of wind power stations with asynchronous generator" (9.1.2)
    i_rw = sn_w / (SQRT3 * UN)
    ib = abs(mu(abs(i_g) / I_RG, 0.02) * i_g + mu(abs(i_w) / i_rw, 0.02) * i_w)
    assert np.isclose(net.res_bus_sc.ib_ka.at[1], ib, rtol=1e-9)
    # its Ik is 0 (11.2.2): the generator's alone
    ik = lambda_max(abs(i_g) / I_RG, XDSAT, XDSS, COS, 1.3) * I_RG
    assert np.isclose(net.res_bus_sc.ik_ka.at[1], ik, rtol=1e-9)


@pytest.mark.parametrize("options, error", [
    (dict(ib=True), ValueError),
    (dict(ib=True, tmin_s=0.01), ValueError),
    (dict(ib=True, tmin_s=0.1, case="min"), ValueError),
    (dict(ik=True), ValueError),
    (dict(ib=True, tmin_s=0.1, use_pre_fault_voltage=True), NotImplementedError),
])
def test_options(options, error):
    net = single_generator()
    with pytest.raises(error):
        calc_sc(net, **options)


def test_rotor_type_unknown():
    net = single_generator(rotor_type="turbo")
    with pytest.raises(ValueError, match="rotor_type"):
        calc_sc(net, case="max", ik=True, tmin_s=0.1)
