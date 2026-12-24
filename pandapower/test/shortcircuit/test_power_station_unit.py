# -*- coding: utf-8 -*-

# Copyright (c) 2016-2026 by University of Kassel and Fraunhofer Institute for Energy Economics
# and Energy System Technology (IEE), Kassel. All rights reserved.

"""
Power station units (IEC 60909-0:2016, 6.7, 7.2.2 and 7.2.3) with one or several generators on one transformer. The
standard gives K_S and K_SO for one generator; several take those of the equivalent generator, as PowerFactory does.
"""

import itertools
import logging

import numpy as np
import pytest

from pandapower.create import create_empty_network, create_bus, create_ext_grid, create_gen, create_switch, \
    create_sgen, create_transformer_from_parameters, create_transformer3w_from_parameters, create_line_from_parameters
from pandapower.shortcircuit.calc_sc import calc_sc
from pandapower.test.shortcircuit.test_iec60909_4 import iec_60909_4

# generators of 10.5 kV with p_G 7.5 %: the one of T2 of IEC TR 60909-4, and others
G = {"sn_mva": 100., "xdss_pu": 0.16, "rdss_ohm": 0.005, "cos_phi": 0.9}
G20 = {"sn_mva": 100., "xdss_pu": 0.20, "rdss_ohm": 0.005, "cos_phi": 0.85}
G50 = {"sn_mva": 50., "xdss_pu": 0.16, "rdss_ohm": 0.01, "cos_phi": 0.9}
G60 = {"sn_mva": 60., "xdss_pu": 0.12, "rdss_ohm": 0.008, "cos_phi": 0.8}
U_RG, P_G, P_T = 10.5, 0.075, 0.05
T_R2 = (120. / 10.5) ** 2
FAULTS = ("3ph", "2ph", "1ph", "2ph-e")
RESULTS = ["ikss_ka", "rk_ohm", "xk_ohm"]


def grid():
    net = create_empty_network(sn_mva=7.)
    create_ext_grid(net, create_bus(net, 110.), s_sc_max_mva=2000., s_sc_min_mva=1500., rx_max=0.1, rx_min=0.1,
                    x0x_max=1.2, x0x_min=1.2, r0x0_max=0.1, r0x0_min=0.1)
    return net


def add_trafo(net, hv, lv, oltc=False, marked=True, **data):
    data = {"vector_group": "YNd", "vk_percent": 12., **data}
    return create_transformer_from_parameters(
        net, hv, lv, sn_mva=100., vn_hv_kv=120., vn_lv_kv=U_RG, vkr_percent=0.5, pfe_kw=0., i0_percent=0.,
        vk0_percent=11., vkr0_percent=0.5, mag0_percent=100., mag0_rx=0., si0_hv_partial=0.9, oltc=oltc,
        pt_percent=100 * P_T, power_station_unit=marked, **data)


def add_gen(net, bus, data, trafo):
    data = {"vn_kv": U_RG, "pg_percent": 100 * P_G, "power_station_trafo": np.nan if trafo is None else trafo, **data}
    k = create_gen(net, bus, p_mw=0., **data)
    for column in ("cos_phi", "power_station_trafo"):
        if column not in net.gen.columns:
            net.gen[column] = np.nan
    return k


def add_unit(net, gens, oltc=False, marks=(True, True), **data):
    """A 10 kV bus with the generators given, and its transformer to bus 0, marked at the generators and at itself."""
    lv = create_bus(net, 10.)
    trafo = add_trafo(net, 0, lv, oltc, marks[1], **data)
    for g in gens:
        add_gen(net, lv, g, trafo if marks[0] else None)
    return lv


def one_unit(gens, **options):
    net = grid()
    add_unit(net, gens, **options)
    return net


def unmarked(net):
    net.gen["power_station_trafo"] = np.nan
    net.trafo["power_station_unit"] = False
    if len(net.trafo3w):
        net.trafo3w["power_station_unit"] = False
    return net


def parallel(*z):
    return 1 / sum(1 / z_i for z_i in z)


# by hand, in ohm: at 110 kV, but for a generator's own

def z_grid(case, zero=False):
    z = (1.1 if case == "max" else 1.) * 110. ** 2 / (2000. if case == "max" else 1500.) / np.sqrt(1.01)
    return z * (0.1 + 1j) * (1.2 if zero else 1.)


def z_trafo(vk=12.):
    return complex(0.5, np.sqrt(vk ** 2 - 0.5 ** 2)) / 100 * 120. ** 2 / 100.


def z_trafo0(k):
    """
    Z(0) of the YNd transformer seen from its star: its T (si0_hv_partial 0.9, mag0_percent 100), the delta's leg in
    parallel with the magnetizing leg, the factor k on the leakage (6.7.2) and not on the magnetizing leg.
    """
    z = k * z_trafo(11.)
    return 0.9 * z + parallel(0.1 * z, 0.11j * 120. ** 2 / 100.)


def z_gen(g, r_gf=None):
    x = g["xdss_pu"] * U_RG ** 2 / g["sn_mva"]
    return (g["rdss_ohm"] if r_gf is None else r_gf * x) + 1j * x


def k_own(g, oltc, case):
    """(36), (41)"""
    if case == "min":
        return 1.
    return 1.1 / (1 + g["xdss_pu"] * np.sqrt(1 - g["cos_phi"] ** 2)) / (1. if oltc else 1 + P_G)


def k_unit(gens, oltc, case):
    """(22), (24) of the equivalent generator"""
    if case == "min":
        return 1.
    s = np.array([g["sn_mva"] for g in gens])
    x = s.sum() / np.sum(s / [g["xdss_pu"] for g in gens])
    sin_phi = np.average([np.sqrt(1 - g["cos_phi"] ** 2) for g in gens], weights=s)
    if oltc:
        return (110. / U_RG) ** 2 / T_R2 * 1.1 / (1 + abs(x - np.sqrt(0.12 ** 2 - 0.005 ** 2)) * sin_phi)
    return 110. / (U_RG * (1 + P_G)) * U_RG / 120. * (1 - P_T) * 1.1 / (1 + x * sin_phi)


def z_unit(gens, oltc, case):
    return k_unit(gens, oltc, case) * (T_R2 * parallel(*[z_gen(g) for g in gens]) + z_trafo())


def current(fault, c_un, z1, z0=None):
    """Ik'' of (33), (45), (54) and the largest of (48) and (49)."""
    if fault == "3ph":
        return c_un / np.sqrt(3) / abs(z1)
    if fault == "2ph":
        return c_un / abs(2 * z1)
    if fault == "1ph":
        return np.sqrt(3) * c_un / abs(2 * z1 + z0)
    a = np.exp(2j * np.pi / 3)
    return max(abs(c_un * (z0 - k * z1) / (z1 * (z1 + 2 * z0))) for k in (a, a ** 2))


PF = {
    # second generator, case: Ik'' at bus 3 and at the terminals; G2 and G2b for each of the two faults
    ("equal", "max"): (20.45916074, 120.0719492, 15.80582883, 15.80582883, 39.50420985, 39.50420985),
    ("equal", "min"): (10.60981407, 100.5992485, 12.59914412, 12.59914412, 34.35229131, 34.35229131),
    ("50 MVA", "max"): (20.13533113, 100.3215752, 18.59458075, 9.297290377, 39.50420985, 19.75210493),
    ("50 MVA", "min"): (10.35085622, 83.42459805, 14.82211438, 7.411057189, 34.35229131, 17.17614566),
    ("20 %", "max"): (20.38075301, 113.2257574, 17.06290603, 13.65229722, 39.50420985, 32.66023395),
    ("20 %", "min"): (10.51605631, 93.7309735, 13.40286929, 10.72384474, 34.35229131, 27.485804),
}


@pytest.mark.parametrize("reverse", (False, True))
@pytest.mark.parametrize("second, case", PF)
def test_two_generators_against_powerfactory(second, case, reverse):
    """
    PowerFactory 2026 SP4, IEC 60909-0:2016: the network of IEC TR 60909-4 with a second generator at the terminals of
    G2 (T2, without on-load tap changer), in kA. In a fault at the 110 kV side each generator gives the share of the
    unit's current of its own impedance, 1 / Z_G.
    """
    other = {"equal": G, "50 MVA": G50, "20 %": G20}[second]
    net = iec_60909_4()
    net.line["endtemp_degree"] = 80.
    net.ext_grid["s_sc_min_mva"], net.ext_grid["rx_min"] = net.ext_grid.s_sc_max_mva / 10, net.ext_grid.rx_max
    g2b = create_gen(net, 9, p_mw=0., vn_kv=U_RG, pg_percent=7.5, power_station_trafo=1, **other)
    if reverse:
        net.gen = net.gen.iloc[::-1]
    calc_sc(net, case=case, bus=[2, 9], branch_results=True, return_all_currents=True, sequence_results=True)
    res = net.res_trafo_sc.loc[(1, 2)]
    unit_ka = res.ikss1_lv_ka * np.exp(1j * np.deg2rad(res.ikss1_lv_degree))
    z = [z_gen(G), z_gen(other)]
    found = [*net.res_bus_sc.ikss_ka, *[abs(unit_ka * parallel(*z) / z_i) for z_i in z],
             *net.res_gen_sc.ikss1_ka.loc[[1, g2b]]]
    assert np.allclose(found, PF[second, case], rtol=1e-7, atol=0)


def test_the_factors_of_the_two_sides():
    """K_G,SO at the terminals and K_SO of the equivalent generator at 110 kV (PowerFactory 2026 SP4), without taps."""
    net = one_unit([G, G20])
    net.trafo["pt_percent"] = 0.
    calc_sc(net, branch_results=True, return_all_currents=True, sequence_results=True)
    for k, g, expected in ((0, G, 0.95654), (1, G20, 0.92572)):
        k_g = 1.1 * U_RG / (np.sqrt(3) * abs(z_gen(g)) * net.res_gen_sc.ikss1_ka.at[k])
        assert np.isclose(k_g, expected, rtol=0, atol=5e-6)
    z = T_R2 * parallel(z_gen(G), z_gen(G20)) + z_trafo()
    k_so = 1.1 * 110. / (np.sqrt(3) * abs(z) * net.res_trafo_sc.ikss_hv_ka.at[(0, 0)])
    # 4e-6 above PowerFactory's
    assert np.isclose(k_so, k_unit([G, G20], False, "max") / (1 - P_T), rtol=1e-9, atol=0)
    assert np.isclose(k_so, 0.86404, rtol=0, atol=1e-5)


UNITS = {
    "one": [([G], False)],
    "two": [([G, G20], False)],
    "three": [([G, G20, G60], False)],
    "three, oltc": [([G, G20, G60], True)],
    "four, oltc": [([G60, G50, G, G20], True)],
    "units of one, two and three": [([G20], True), ([G, G60], False), ([G20, G50, G60], True)],
}


@pytest.mark.parametrize("inverse_y", (True, False))
@pytest.mark.parametrize("fault", FAULTS)
@pytest.mark.parametrize("case", ("max", "min"))
@pytest.mark.parametrize("name", UNITS)
def test_units_by_hand(name, case, fault, inverse_y):
    """
    Units on one 110 kV bus: at 110 kV each with K_S or K_SO of its equivalent generator, also in the zero sequence
    (6.7.2); at the terminals of one, each of its generators with its own factor and its transformer without (7.2.2,
    7.2.3), the other units with theirs.
    """
    net = grid()
    buses = [add_unit(net, gens, oltc) for gens, oltc in UNITS[name]]
    calc_sc(net, case=case, fault=fault, inverse_y=inverse_y, sequence_results=True)
    c = 1.1 if case == "max" else 1.
    z = [z_unit(gens, oltc, case) for gens, oltc in UNITS[name]]
    z_0 = parallel(z_grid(case, zero=True), *[z_trafo0(k_unit(gens, oltc, case)) for gens, oltc in UNITS[name]])
    assert np.isclose(net.res_bus_sc.ikss_ka.at[0], current(fault, c * 110., parallel(z_grid(case), *z), z_0),
                      rtol=1e-9, atol=0)
    if fault in ("1ph", "2ph-e"):
        return
    k = 0
    for n, ((gens, oltc), bus) in enumerate(zip(UNITS[name], buses)):
        beyond = (z_trafo() + parallel(z_grid(case), *z[:n], *z[n + 1:])) / T_R2
        own = [k_own(g, oltc, case) * z_gen(g) for g in gens]
        assert np.isclose(net.res_bus_sc.ikss_ka.at[bus], current(fault, c * U_RG, parallel(beyond, *own)),
                          rtol=1e-9, atol=0)
        for z_g in own:
            # half of the voltage stays at the bus in the positive sequence of a line-to-line fault
            expected = c * U_RG / np.sqrt(3) / abs(z_g) / (1 if fault == "3ph" else 2)
            assert np.isclose(net.res_gen_sc.ikss1_ka.at[k], expected, rtol=1e-9, atol=0)
            k += 1


@pytest.mark.parametrize("fault", FAULTS)
@pytest.mark.parametrize("case", ("max", "min"))
def test_the_order_of_the_generators_changes_nothing(case, fault):
    earthed = {**G20, "earthed": True, "r0_ohm": 0.005, "x0_ohm": 0.08, "rn_ohm": 0.5}
    peak = {"ip": True, "ith": True} if fault in ("3ph", "2ph") else {}
    reference = None
    for order in itertools.permutations(range(3)):
        net = one_unit([G, earthed, G60])
        add_unit(net, [G50])
        net.gen = net.gen.iloc[[order[0], 3, *order[1:]]]
        calc_sc(net, case=case, fault=fault, sequence_results=True, branch_results=True, **peak)
        tables = [net.res_bus_sc.drop(columns=["note", "earth_path"]), net.res_gen_sc.sort_index().drop(columns="note"),
                  net.res_trafo_sc]
        notes = net.res_gen_sc.note.sort_index().tolist()
        if reference is None:
            reference, reference_notes = tables, notes
            continue
        assert notes == reference_notes
        for found, expected in zip(tables, reference):
            degrees = [c for c in found if "degree" in c]
            assert np.allclose(found.drop(columns=degrees), expected.drop(columns=degrees), rtol=1e-9, atol=1e-9,
                               equal_nan=True)
            turn = (found[degrees] - expected[degrees] + 180.) % 360. - 180.
            assert np.allclose(turn.fillna(0.), 0., atol=1e-6)


@pytest.mark.parametrize("kappa_method", ("B", "C"))
@pytest.mark.parametrize("oltc", (True, False))
def test_equal_generators_are_one_of_their_size(oltc, kappa_method):
    found = []
    for gens in ([G, G, G], [{**G, "sn_mva": 300., "rdss_ohm": G["rdss_ohm"] / 3}]):
        net = one_unit(gens, oltc=oltc)
        calc_sc(net, ip=True, ith=True, kappa_method=kappa_method)
        found.append(net.res_bus_sc[[*RESULTS, "ip_ka", "ith_ka"]].values)
    assert np.allclose(*found, rtol=1e-9, atol=0)


@pytest.mark.parametrize("gens, r_gf", (([G, G20], 0.05), ([G60, G50], 0.07)), ids=("100 MVA", "below"))
@pytest.mark.parametrize("oltc", (True, False))
def test_the_peak_takes_the_factors_of_the_initial_current(oltc, gens, r_gf):
    """kappa of method C, with R_Gf of 8.1.1: 0.05 X''d from 100 MVA and 0.07 X''d below."""
    net = one_unit(gens, oltc=oltc)
    calc_sc(net, ip=True)

    def at_fc(z):
        return z.real + 0.4j * z.imag

    z_g = [at_fc(z_gen(g, r_gf)) for g in gens]
    z_q, z_t = at_fc(z_grid("max")), at_fc(z_trafo())
    z_c = [parallel(z_q, k_unit(gens, oltc, "max") * (T_R2 * parallel(*z_g) + z_t)),
           parallel((z_q + z_t) / T_R2, *[k_own(g, oltc, "max") * z for g, z in zip(gens, z_g)])]
    kappa = [1.02 + 0.98 * np.exp(-3 * z.real / z.imag * 0.4) for z in z_c]
    assert np.allclose(net.res_bus_sc.ip_ka / (np.sqrt(2) * net.res_bus_sc.ikss_ka), kappa, rtol=1e-9, atol=0)


def test_the_neutral_impedance_is_not_corrected():
    """6.7.2: K_SO "shall not be applied to this impedance", between the star point of the transformer and earth."""
    net = one_unit([G, G20, G60])
    net.trafo["xn_ohm"] = 22.
    calc_sc(net, bus=0, fault="1ph")
    z_0 = parallel(z_grid("max", zero=True), z_trafo0(k_unit([G, G20, G60], False, "max")) + 3 * 22j)
    assert np.isclose(complex(net.res_bus_sc.rk0_ohm.at[0], net.res_bus_sc.xk0_ohm.at[0]), z_0, rtol=1e-9, atol=0)


@pytest.mark.parametrize("vn_kv, expected", ((10.5, 0.96361), (11., 0.91981)))
def test_generators_on_the_network_take_their_own_k_g(vn_kv, expected):
    """Bus 6 of IEC TR 60909-4: the generator of 10 MVA and another of 15 MVA, 20 %, cos phi 0.9 (PowerFactory)."""
    net = iec_60909_4()
    k = create_gen(net, 5, p_mw=0., vn_kv=vn_kv, sn_mva=15., xdss_pu=0.2, rdss_ohm=0.02, cos_phi=0.9)
    calc_sc(net, bus=5, sequence_results=True)
    for at, k_g in ((2, 0.98832), (k, expected)):
        gen = net.gen.loc[at]
        z = abs(complex(gen.rdss_ohm, gen.xdss_pu * gen.vn_kv ** 2 / gen.sn_mva))
        assert np.isclose(1.1 * 10. / (np.sqrt(3) * z * net.res_gen_sc.ikss1_ka.at[at]), k_g, rtol=0, atol=5e-6)
    assert (net.res_gen_sc.note == "").all()


# what marks a unit

@pytest.mark.parametrize("fault", ("3ph", "1ph"))
@pytest.mark.parametrize("case", ("max", "min"))
@pytest.mark.parametrize("gens", ([G], [G, G20, G60]), ids=("one", "three"))
@pytest.mark.parametrize("oltc", (True, False))
def test_either_mark_makes_the_unit(oltc, gens, case, fault):
    """
    The generators name the transformer, or the transformer is marked and the generators at its node name none: either
    says which generators and which transformer are the unit of 6.7, and (21) takes Z_THV "without correction factor
    KT".
    """
    found = []
    for marks in ((True, True), (True, False), (False, True)):
        net = one_unit(gens, oltc=oltc, marks=marks)
        calc_sc(net, case=case, fault=fault, sequence_results=True)
        found.append(net.res_bus_sc[RESULTS].values)
        # none is said of the unit (in "1ph" the note also tells the missing Z(2))
        assert net.res_gen_sc.note.str.contains("unit").any() == (len(gens) > 1 and case == "max")
    assert np.allclose(found[1], found[0], rtol=1e-9, atol=0, equal_nan=True)
    assert np.allclose(found[2], found[0], rtol=1e-9, atol=0, equal_nan=True)


def test_a_generator_without_the_mark_is_in_the_unit_of_its_node():
    found = []
    for named in ([0, 0, 0], [0, np.nan, np.nan]):
        net = one_unit([G, G20, G60])
        net.gen["power_station_trafo"] = named
        calc_sc(net, sequence_results=True)
        found.append(net.res_bus_sc[RESULTS].values)
        assert net.res_gen_sc.note.str.contains("equivalent generator of gen 0, 1, 2").all()
    assert np.allclose(*found, rtol=1e-12, atol=0)


def test_no_mark_is_no_unit():
    net = one_unit([G, G20], marks=(False, False))
    calc_sc(net, sequence_results=True)
    assert (net.res_gen_sc.note == "").all()
    k_t = 0.95 * 1.1 / (1 + 0.6 * np.sqrt(0.12 ** 2 - 0.005 ** 2))
    z_g = [10. / (U_RG * (1 + P_G)) * 1.1 / (1 + g["xdss_pu"] * np.sqrt(1 - g["cos_phi"] ** 2)) * z_gen(g)
           for g in (G, G20)]
    z = parallel(z_grid("max"), T_R2 * parallel(*z_g) + k_t * z_trafo())
    assert np.isclose(net.res_bus_sc.ikss_ka.at[0], 1.1 * 110. / np.sqrt(3) / abs(z), rtol=1e-9, atol=0)


def joined_by_a_switch(closed):
    net = one_unit([G])
    bus = create_bus(net, 10.)
    create_switch(net, 1, bus, "b", closed=closed)
    add_gen(net, bus, G20, 0)
    return net


def test_buses_joined_by_a_closed_switch_are_one_node():
    net, together = joined_by_a_switch(True), one_unit([G, G20])
    for n in (net, together):
        calc_sc(n, sequence_results=True)
    assert np.allclose(net.res_bus_sc.loc[[0, 1], RESULTS], together.res_bus_sc[RESULTS], rtol=1e-12, atol=0)
    assert np.allclose(net.res_gen_sc.ikss1_ka, together.res_gen_sc.ikss1_ka, rtol=1e-12, atol=0)


def behind_a_line():
    net = one_unit([])
    bus = create_bus(net, 10.)
    create_line_from_parameters(net, 1, bus, 0.1, r_ohm_per_km=0.05, x_ohm_per_km=0.1, c_nf_per_km=0., max_i_ka=1.,
                                r0_ohm_per_km=0.15, x0_ohm_per_km=0.3, c0_nf_per_km=0., endtemp_degree=20.)
    add_gen(net, bus, G, 0)
    return net


def one_at_the_node_one_behind_a_line():
    net = behind_a_line()
    add_gen(net, 1, G20, 0)
    return net


def lv_switch_open():
    net = one_unit([G])
    create_switch(net, 1, 0, "t", closed=False)
    return net


def hv_bus_out_of_service(gens, marks, hv_switch=True):
    """The unit's own 110 kV bus is out of service, with the grid at another: the transformer is in service."""
    net = one_unit(gens, marks=marks)
    net.trafo["hv_bus"] = create_bus(net, 110., in_service=False)
    create_switch(net, net.trafo.hv_bus.at[0], 0, "t", closed=hv_switch)
    return net


def at_the_hv_bus():
    net = one_unit([])
    add_gen(net, 0, {**G, "vn_kv": 120.}, 0)
    return net


def two_trafos(gens, named):
    net = one_unit(gens)
    add_trafo(net, 0, 1, vk_percent=10.)
    net.gen["power_station_trafo"] = named
    return net


def three_windings(named=np.nan, sides=(1, 2)):
    net = grid()
    create_bus(net, 10.), create_bus(net, 10.)
    create_transformer3w_from_parameters(
        net, 0, 1, 2, vn_hv_kv=120., vn_mv_kv=10.5, vn_lv_kv=10.5, sn_hv_mva=200., sn_mv_mva=100., sn_lv_mva=100.,
        vk_hv_percent=12., vk_mv_percent=12., vk_lv_percent=20., vkr_hv_percent=0.5, vkr_mv_percent=0.5,
        vkr_lv_percent=0.5, pfe_kw=0., i0_percent=0., vector_group="YNdd", vk0_hv_percent=12., vk0_mv_percent=12.,
        vk0_lv_percent=20., vkr0_hv_percent=0.5, vkr0_mv_percent=0.5, vkr0_lv_percent=0.5)
    net.trafo3w["power_station_unit"] = True
    for side, g in zip(sides, (G, G20)):
        add_gen(net, side, g, None)
    net.gen["power_station_trafo"] = named
    return net


NO_UNIT = {
    "another U_rG": (lambda: one_unit([G, {**G20, "vn_kv": 11.}]), "different vn_kv"),
    "another U_rG, not marked": (
        lambda: one_unit([G, G20, {**G60, "vn_kv": 11., "power_station_trafo": np.nan}]), "different vn_kv"),
    "another p_G": (lambda: one_unit([G, {**G20, "pg_percent": 0.}]), "different pg_percent"),
    "another p_G, oltc": (lambda: one_unit([G, {**G20, "pg_percent": np.nan}], oltc=True), "different pg_percent"),
    "another p_G, trafo marked": (
        lambda: one_unit([G, {**G20, "pg_percent": 0.}], marks=(False, True)), "different pg_percent"),
    "no cos_phi, one": (lambda: one_unit([{**G, "cos_phi": np.nan}]), "no cos_phi"),
    "no cos_phi, two": (lambda: one_unit([G, {**G20, "cos_phi": np.nan}]), "no cos_phi"),
    "behind a line": (behind_a_line, "trafo 0: it does not exist, it or its high-voltage bus is out of service, or"),
    "one behind a line": (one_at_the_node_one_behind_a_line, "trafo 0: "),
    "at the hv bus": (at_the_hv_bus, "not joined"),
    "lv switch open": (lv_switch_open, "not joined"),
    "bus switch open": (lambda: joined_by_a_switch(False), "trafo 0: "),
    "trafo out of service": (lambda: one_unit([G, G20], in_service=False), "out of service"),
    "trafo out of service, trafo marked": (
        lambda: one_unit([G, G20], marks=(False, True), in_service=False), "trafo 0: "),
    "hv bus out of service": (lambda: hv_bus_out_of_service([G, G20], (True, True)), "its high-voltage bus is out of"),
    "hv bus out of service, trafo marked": (
        lambda: hv_bus_out_of_service([G], (False, True)), "its high-voltage bus is out of service"),
    "hv bus out of service, generators marked": (
        lambda: hv_bus_out_of_service([G, G20, G60], (True, False)), "its high-voltage bus is out of service"),
    "hv bus out of service and hv switch open": (
        lambda: hv_bus_out_of_service([G, G20], (True, True), hv_switch=False), "its high-voltage bus is out of"),
    "trafo that does not exist": (lambda: one_unit([{**G, "power_station_trafo": 7}]), "trafo 7: it does not exist"),
    "two trafos named": (lambda: two_trafos([G, G20], [0, 1]), "trafo 0, 1: the generators of the bus name different"),
    "two trafos marked": (lambda: two_trafos([G, G20], np.nan), "trafo 0, 1: marked power_station_unit at one bus"),
    "three windings": (three_windings, "trafo3w 0 is marked power_station_unit too"),
    "three windings, named": (lambda: three_windings(0), "trafo 0: it does not exist"),
}


# in the minimum case every factor is 1, and p_G and cos phi make no difference
@pytest.mark.parametrize("fault", ("3ph", "1ph"))
@pytest.mark.parametrize("name, case", [(name, case) for name in NO_UNIT for case in ("max", "min")
                                        if case == "max" or not ("p_G" in name or "cos_phi" in name)])
def test_any_other_arrangement_is_as_without_marks(name, case, fault):
    """K_G for each generator and K_T for the transformer, in every sequence, and the note of each generator says so."""
    make, text = NO_UNIT[name]
    net, plain = make(), unmarked(make())
    peak = {"ip": True, "ith": True} if fault == "3ph" else {}
    for n in (net, plain):
        calc_sc(n, case=case, fault=fault, sequence_results=True, **peak)
    columns = [*RESULTS, *("%s_ka" % c for c in ("ip", "ith") if peak), *("rk0_ohm", "xk0_ohm")[:0 if peak else 2]]
    assert np.allclose(net.res_bus_sc[columns], plain.res_bus_sc[columns], rtol=1e-9, atol=0, equal_nan=True)
    assert np.allclose(net.res_gen_sc.ikss1_ka, plain.res_gen_sc.ikss1_ka, rtol=1e-9, atol=1e-12, equal_nan=True)
    assert net.res_gen_sc.note.str.contains(text, regex=False).any()
    assert (net.res_gen_sc.note != "").all()
    assert not plain.res_gen_sc.note.str.contains("unit").any()


@pytest.mark.parametrize("marks", ((True, True), (True, False), (False, True)))
@pytest.mark.parametrize("case", ("max", "min"))
def test_a_unit_switched_off_at_its_hv_side_is_still_a_unit(case, marks):
    """At the terminals each generator has its own K_G,SO and U_rG, with nothing beyond the transformer."""
    net = one_unit([G, G20], marks=marks)
    create_switch(net, 0, 0, "t", closed=False)
    calc_sc(net, case=case, sequence_results=True)
    z = parallel(*[k_own(g, False, case) * z_gen(g) for g in (G, G20)])
    c = 1.1 if case == "max" else 1.
    assert np.isclose(net.res_bus_sc.ikss_ka.at[1], current("3ph", c * U_RG, z), rtol=1e-9, atol=0)
    assert not net.res_gen_sc.note.str.contains("no power station unit").any()


def test_a_marked_trafo_out_of_the_calculation_is_not_named_beside_a_unit():
    net = two_trafos([G, G20], 0)
    net.trafo.loc[1, "hv_bus"] = create_bus(net, 110., in_service=False)
    calc_sc(net, sequence_results=True)
    alone = one_unit([G, G20])
    calc_sc(alone, sequence_results=True)
    assert np.allclose(net.res_bus_sc.loc[[0, 1], RESULTS], alone.res_bus_sc[RESULTS], rtol=1e-9, atol=0)
    assert net.res_gen_sc.note.tolist() == alone.res_gen_sc.note.tolist()


@pytest.mark.parametrize("gens", ([G], [G, G20]), ids=("one", "two"))
def test_the_unit_of_one_of_two_parallel_trafos(gens):
    """The trafo the generators name is of the unit, and the other is as without its mark, with K_T."""
    nets = [two_trafos(gens, 0) for _ in range(2)]
    nets[1].trafo.loc[1, "power_station_unit"] = False
    for net in nets:
        calc_sc(net, sequence_results=True)
    assert np.allclose(*[net.res_bus_sc[RESULTS] for net in nets], rtol=1e-12, atol=0)
    assert nets[0].res_gen_sc.note.str.contains("trafo 1 is marked power_station_unit too and is of no unit").all()
    assert not nets[1].res_gen_sc.note.str.contains("marked").any()


def test_the_mark_of_a_wind_power_station_stays():
    """
    A marked transformer with no synchronous generator has no K_T: 6.8.1, "An impedance correction factor KT for the
    unit transformers of a wind power station unit shall not be taken into account." Beside a synchronous generator,
    an asynchronous one keeps its own impedance, as a motor does, whatever mark makes the unit.
    """
    def with_async(gens, marks):
        net = one_unit(gens, marks=marks)
        create_sgen(net, 1, p_mw=0., sn_mva=20., generator_type="async", current_source=False, rx=0.1, lrc_pu=5.)
        calc_sc(net, bus=0)
        return net.res_bus_sc.ikss_ka.at[0]

    z_m = 10. ** 2 / (5. * 20.) * (0.1 + 1j) / np.sqrt(1.01) * T_R2
    alone = parallel(z_grid("max"), z_trafo() + z_m)
    assert np.isclose(with_async([], (False, True)), 1.1 * 110. / np.sqrt(3) / abs(alone), rtol=1e-9, atol=0)
    k = k_unit([G], False, "max")
    beside = parallel(z_grid("max"), k * z_trafo() + parallel(k * T_R2 * z_gen(G), z_m))
    for marks in ((True, True), (False, True), (True, False)):
        assert np.isclose(with_async([G], marks), 1.1 * 110. / np.sqrt(3) / abs(beside), rtol=1e-9, atol=0)


def test_the_note_is_of_the_sequence_results_and_the_warning_always(caplog):
    for sequence_results in (True, False):
        net = one_unit([G, G20])
        with caplog.at_level(logging.WARNING):
            caplog.clear()
            calc_sc(net, sequence_results=sequence_results)
        assert ("note" in net.res_gen_sc) == sequence_results
        said = [r.getMessage() for r in caplog.records if "equivalent generator of gen 0, 1" in r.getMessage()]
        assert len(said) == 1


def test_a_gen_table_without_cos_phi_does_not_raise():
    net, missing = (one_unit([{**G, "cos_phi": np.nan}, {**G20, "cos_phi": np.nan}]) for _ in range(2))
    missing.gen = missing.gen.drop(columns="cos_phi")
    for n in (net, missing):
        calc_sc(n, sequence_results=True)
    assert np.allclose(net.res_bus_sc[RESULTS], missing.res_bus_sc[RESULTS], rtol=1e-12, atol=0)
    assert missing.res_gen_sc.note.str.contains("its K_G needs cos_phi").all()


if __name__ == '__main__':
    pytest.main([__file__, "-xs"])
