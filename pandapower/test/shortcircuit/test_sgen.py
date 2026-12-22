# -*- coding: utf-8 -*-

# Copyright (c) 2016-2026 by University of Kassel and Fraunhofer Institute for Energy Economics
# and Energy System Technology (IEE), Kassel. All rights reserved.

import numpy as np
import pandas as pd
import pytest

from pandapower.create import create_empty_network, create_bus, create_ext_grid, create_transformer, create_sgen, \
    create_buses, create_transformer_from_parameters, create_line_from_parameters, create_line, create_gen, \
    create_load, create_motor
from pandapower.pypower.idx_brch import BR_R, BR_X
from pandapower.pypower.idx_bus import GS, BS
from pandapower.run import runpp
from pandapower.shortcircuit.calc_sc import calc_sc
from pandapower.test.shortcircuit.test_iec60909_4 import iec_60909_4


def simplest_test_grid(generator_type, step_up_trafo=False):
    net = create_empty_network(sn_mva=6)
    if step_up_trafo:
        b0 = create_bus(net, 20)
        b1 = create_bus(net, 0.4)
        create_transformer(net, b0, b1, "0.25 MVA 20/0.4 kV", parallel=10)
    else:
        b0 = b1 = create_bus(net, 20)

    create_ext_grid(net, b0, s_sc_max_mva=1e-12, rx_max=0)
    if generator_type == "async_doubly_fed":
        create_sgen(net, b1, 0, 0, 2.5, current_source=False,
                    generator_type=generator_type, max_ik_ka=0.388, kappa=1.7, rx=0.1)
    elif generator_type == "current_source":
        create_sgen(net, b1, 0, 0, 2.5, generator_type=generator_type, current_source=True, k=1.3, rx=0.1)
    elif generator_type == "async":
        create_sgen(net, b1, 0, 0, 2.5, generator_type=generator_type, current_source=False, rx=0.1, lrc_pu=5)
    else:
        raise NotImplementedError(f"unknown sgen generator type {generator_type}, can be one of "
                                  f"'full_size_converter', 'async', 'async_doubly_fed'")
    return net


def wind_park_example():
    net = create_empty_network(sn_mva=8)
    b1 = create_bus(net, vn_kv=110., index=1)
    b2 = create_bus(net, vn_kv=110., index=2)
    b3 = create_bus(net, vn_kv=110., index=3)
    b4 = create_bus(net, vn_kv=110., index=4)
    create_ext_grid(net, b1, s_sc_max_mva=20 * 110 * np.sqrt(3), rx_max=0.1)

    create_line_from_parameters(net, from_bus=b1, to_bus=b2, length_km=100, r_ohm_per_km=0.120, x_ohm_per_km=0.393,
                                c_nf_per_km=0, max_i_ka=10)
    create_line_from_parameters(net, from_bus=b1, to_bus=b3, length_km=50, r_ohm_per_km=0.120, x_ohm_per_km=0.393,
                                c_nf_per_km=0, max_i_ka=10)
    create_line_from_parameters(net, from_bus=b2, to_bus=b3, length_km=50, r_ohm_per_km=0.120, x_ohm_per_km=0.393,
                                c_nf_per_km=0, max_i_ka=10)
    create_line_from_parameters(net, from_bus=b3, to_bus=b4, length_km=25, r_ohm_per_km=0.120, x_ohm_per_km=0.393,
                                c_nf_per_km=0, max_i_ka=10)

    create_sgen(net, b2, p_mw=0.1e3, sn_mva=100)
    create_sgen(net, b3, p_mw=0.050e3, sn_mva=50)
    create_sgen(net, b4, p_mw=0.050e3, sn_mva=50)
    net.sgen["k"] = 1.2
    return net


def three_bus_example():
    net = create_empty_network(sn_mva=9)
    b1 = create_bus(net, 110)
    b2 = create_bus(net, 110)
    b3 = create_bus(net, 110)

    create_ext_grid(net, b1, s_sc_max_mva=100., s_sc_min_mva=80., rx_min=0.4, rx_max=0.4, x0x_max=0.2, x0x_min=0.1,
                    r0x0_max=0.3, r0x0_min=0.2)
    net.ext_grid['x0x_min'] = 0.1
    net.ext_grid['r0x0_min'] = 0.1
    create_line(net, b1, b2, std_type="305-AL1/39-ST1A 110.0", length_km=20.)
    create_line(net, b2, b3, std_type="N2XS(FL)2Y 1x185 RM/35 64/110 kV", length_km=15.)
    net.line['r0_ohm_per_km'] = 0.1
    net.line['x0_ohm_per_km'] = 0.1
    net.line['c0_nf_per_km'] = 0.1
    net.line["endtemp_degree"] = 80

    create_sgen(net, b2, sn_mva=2, p_mw=0, k=1.2)
    return net


def big_sgen_three_bus_example():
    # ext_grid-bus1--line0--bus2--line1--bus3
    #                        |
    #                       sgen0
    net = create_empty_network(sn_mva=2)
    b1 = create_bus(net, 110)
    b2 = create_bus(net, 110)
    b3 = create_bus(net, 110)

    create_ext_grid(net, b1, s_sc_max_mva=100., s_sc_min_mva=80., rx_min=0.4, rx_max=0.4)
    net.ext_grid['x0x_min'] = 0.1
    net.ext_grid['r0x0_min'] = 0.1
    net.ext_grid['x0x_max'] = 0.1
    net.ext_grid['r0x0_max'] = 0.1

    create_line(net, b1, b2, std_type="305-AL1/39-ST1A 110.0", length_km=20.)
    create_line(net, b2, b3, std_type="N2XS(FL)2Y 1x185 RM/35 64/110 kV", length_km=15.)
    net.line['r0_ohm_per_km'] = 0.1
    net.line['x0_ohm_per_km'] = 0.1
    net.line['c0_nf_per_km'] = 0.1
    net.line["endtemp_degree"] = 80

    create_sgen(net, b2, sn_mva=200., p_mw=0, k=1.2)
    return net


def test_max_3ph_branch_small_sgen():
    net = three_bus_example()
    calc_sc(net, case="max", ip=True, ith=True, branch_results=True)
    assert np.allclose(net.res_bus_sc.ikss_ka.values, np.array([0.53746061, 0.50852707, 0.4988896]))
    assert np.allclose(net.res_line_sc.ikss_ka.values, np.array([0.49593034, 0.4988896]))
    assert np.allclose(net.res_line_sc.ip_ka.values, np.array([0.92787443, 0.9251165]))
    assert np.allclose(net.res_line_sc.ith_ka.values, np.array([0.49811957, 0.50106881]))


def test_max_3ph_branch_big_sgen():
    net = big_sgen_three_bus_example()
    calc_sc(net, case="max", ip=True, ith=True, branch_results=True)
    assert np.allclose(net.res_bus_sc.ikss_ka.values, np.array([1.78453722, 1.75560368, 1.72233192]))
    assert np.allclose(net.res_line_sc.ikss_ka.values, np.array([1.25967331, 1.72233192]))
    assert np.allclose(net.res_line_sc.ip_ka.values, np.array([1.78144709, 2.65532524]))
    assert np.allclose(net.res_line_sc.ith_ka.values, np.array([1.26511638, 1.7298553]))


def test_min_3ph_branch_results_small_sgen():
    net = three_bus_example()
    calc_sc(net, case="min", ip=True, ith=True, branch_results=True)
    assert np.allclose(net.res_bus_sc.ikss_ka.values, np.array([0.419891, 0.398969, 0.391938]), atol=1e-6, rtol=0)
    assert np.allclose(net.res_line_sc.ikss_ka.values, np.array([0.391938, 0.391938]), atol=1e-6, rtol=0)
    assert np.allclose(net.res_line_sc.ip_ka.values, np.array([0.744387, 0.728265]), atol=1e-6, rtol=0)
    assert np.allclose(net.res_line_sc.ith_ka.values, np.array([0.400712, 0.393625]), atol=1e-6, rtol=0)


def test_min_3ph_branch_results_big_sgen():
    net = big_sgen_three_bus_example()
    # net.sn_mva = 110 * np.sqrt(3)
    # because in case "min" sgen is ignored, it doesn't matter if sgen is big or small -
    # the results here are the same as in the test test_min_3ph_branch_results_small_sgen
    calc_sc(net, case="min", ip=True, ith=True, branch_results=True)
    assert np.allclose(net.res_bus_sc.ikss_ka.values, np.array([0.419891, 0.398969, 0.391938]), atol=1e-6, rtol=0)
    assert np.allclose(net.res_line_sc.ikss_ka.values, np.array([0.391938, 0.391938]), atol=1e-6, rtol=0)
    assert np.allclose(net.res_line_sc.ip_ka.values, np.array([0.744387, 0.728265]), atol=1e-6, rtol=0)
    assert np.allclose(net.res_line_sc.ith_ka.values, np.array([0.400712, 0.393625]), atol=1e-6, rtol=0)


def test_max_1ph_branch_small_sgen():
    # This test just check coherence between branch ikss_ka results and bus ikss_ka results

    # With generator
    net = three_bus_example()
    calc_sc(net, case="max", fault='1ph', branch_results=True)
    i_bus_with_sgen = net.res_bus_sc.copy()
    i_line_with_gen = net.res_line_sc.copy()

    # Without generator
    net = three_bus_example()
    net.sgen.in_service = False
    calc_sc(net, case="max", fault='1ph', branch_results=True)
    i_bus_without_sgen = net.res_bus_sc.copy()

    # Check coherence between bus result and branch results
    assert np.isclose(i_line_with_gen.ikss_ka.at[0], i_bus_without_sgen.ikss_ka.at[1], atol=1e-4)
    assert np.isclose(i_line_with_gen.ikss_ka.at[1], i_bus_with_sgen.ikss_ka.at[2], atol=1e-4)


def test_max_1ph_branch_big_sgen():
    # This test just check coherence between branch ikss_ka results and bus ikss_ka results

    # With generator
    net = big_sgen_three_bus_example()
    calc_sc(net, case="max", fault='1ph', branch_results=True)
    i_bus_with_sgen = net.res_bus_sc.copy()
    i_line_with_gen = net.res_line_sc.copy()

    # Without generator
    net = big_sgen_three_bus_example()
    net.sgen.in_service = False
    calc_sc(net, case="max", fault='1ph', branch_results=True)
    i_bus_without_sgen = net.res_bus_sc.copy()

    # Isolate sgen contribution
    i_bus_only_sgen = i_bus_with_sgen - i_bus_without_sgen

    # Check coherence between bus result and branch results
    # Since here sgen ikss_ka > ext_grid ikss_ka
    assert np.isclose(i_line_with_gen.ikss_ka.at[0], i_bus_only_sgen.ikss_ka.at[0], atol=1e-4)
    assert np.isclose(i_line_with_gen.ikss_ka.at[1], i_bus_with_sgen.ikss_ka.at[2], atol=1e-4)


def test_min_1ph_branch_small_sgen():
    # This test just check coherence between branch ikss_ka results and bus ikss_ka results

    # With generator
    net = three_bus_example()
    calc_sc(net, case="min", fault='1ph', branch_results=True)
    i_bus_with_sgen = net.res_bus_sc.copy()
    i_line_with_gen = net.res_line_sc.copy()

    # Without generator
    net = three_bus_example()
    net.sgen.in_service = False
    calc_sc(net, case="min", fault='1ph', branch_results=True)
    i_bus_without_sgen = net.res_bus_sc.copy()

    # Isolate sgen contribution
    i_bus_only_sgen = i_bus_with_sgen - i_bus_without_sgen

    # Check coherence between bus result and branch results
    # in case 'min' sgen does not contribute so this check does not apply:
    # assert np.isclose(i_line_with_gen.ikss_ka.at[0], i_bus_only_sgen.ikss_ka.at[0], atol=1e-4)
    assert np.isclose(0, i_bus_only_sgen.ikss_ka.at[0], atol=1e-6)
    assert np.isclose(i_line_with_gen.ikss_ka.at[1], i_bus_with_sgen.ikss_ka.at[2], atol=1e-6)


def test_min_1ph_branch_big_sgen():
    # This test just check coherence between branch ikss_ka results and bus ikss_ka results

    # With generator
    net = big_sgen_three_bus_example()
    calc_sc(net, case="min", fault='1ph', branch_results=True)
    i_bus_with_sgen = net.res_bus_sc.copy()
    i_line_with_sgen = net.res_line_sc.copy()

    # Without generator
    net = big_sgen_three_bus_example()
    net.sgen.in_service = False
    calc_sc(net, case="min", fault='1ph', branch_results=True)
    i_bus_without_sgen = net.res_bus_sc.copy()

    # Isolate sgen contribution
    i_bus_only_sgen = i_bus_with_sgen - i_bus_without_sgen

    # Applying current divider: when sc is on bus 2 a small portion sgen ikss_ka flows along line_0 in the opposite
    # direction with respect of ext_grid ikss_ka
    i_line_1 = i_bus_without_sgen.ikss_ka.at[2] - (i_bus_only_sgen.ikss_ka.at[1] - i_bus_only_sgen.ikss_ka.at[2])

    # Check coherence between bus result and branch results
    assert np.isclose(i_line_with_sgen.ikss_ka.at[0], i_line_1, atol=1e-4)
    assert np.isclose(i_line_with_sgen.ikss_ka.at[1], i_bus_with_sgen.ikss_ka.at[2], atol=1e-4)


def test_wind_park():
    net = wind_park_example()
    calc_sc(net, ip=True)
    assert np.isclose(net.res_bus_sc.ikss_ka.at[2], 3.9034, rtol=1e-4)
    assert np.isclose(net.res_bus_sc.ip_ka.at[2], 7.3746, rtol=1e-4)


def test_wind_power_station_unit():
    # full size converter (current source)
    net = simplest_test_grid('current_source')
    calc_sc(net, ip=True)

    vn_kv = net.bus.vn_kv.at[0]
    sn_mva = net.sgen.sn_mva.at[0]
    k = net.sgen.k.at[0]
    ikss_ka = k * sn_mva / (np.sqrt(3) * vn_kv)
    skss_mw = ikss_ka * vn_kv * np.sqrt(3)
    assert np.isclose(net.res_bus_sc.at[0, 'ikss_ka'], ikss_ka, rtol=0, atol=1e-12)
    assert np.isclose(net.res_bus_sc.at[0, 'ip_ka'], ikss_ka * np.sqrt(2), rtol=0, atol=1e-12)
    assert np.isclose(net.res_bus_sc.at[0, 'skss_mw'], skss_mw, rtol=0, atol=1e-9)

    # doubly fed asynchronous generator (DFIG), kappa not calculated but provided by manufacturer
    net = simplest_test_grid("async_doubly_fed")
    calc_sc(net, ip=True)

    kappa = net.sgen.kappa.at[0]
    vn_kv = net.bus.vn_kv.at[0]
    max_ik_ka = net.sgen.max_ik_ka.at[0]
    z_wd = np.sqrt(2) * kappa * vn_kv / (np.sqrt(3) * max_ik_ka)
    c = 1.1
    ikss_ka = c * net.bus.vn_kv.at[0] / (np.sqrt(3) * z_wd)
    skss_mw = ikss_ka * vn_kv * np.sqrt(3)
    assert np.isclose(net.res_bus_sc.at[0, 'ikss_ka'], ikss_ka, rtol=0, atol=1e-12)
    assert np.isclose(net.res_bus_sc.at[0, 'ip_ka'], ikss_ka * kappa * np.sqrt(2), rtol=0, atol=1e-12)
    assert np.isclose(net.res_bus_sc.at[0, 'skss_mw'], skss_mw, rtol=0, atol=1e-9)

    # asynchronous generator (also with a step-up trafo)
    net = simplest_test_grid("async")
    calc_sc(net, ip=True)

    vn_kv = net.bus.vn_kv.at[0]
    sn_mva = net.sgen.sn_mva.at[0]
    lrc_pu = net.sgen.lrc_pu.at[0]
    rx = net.sgen.rx.at[0]
    z_g = 1 / lrc_pu * vn_kv ** 2 / sn_mva
    c = 1.1
    ikss_ka = c * vn_kv / (np.sqrt(3) * z_g)
    kappa = 1.02 + 0.98 * np.exp(-3 * 0.1)
    skss_mw = ikss_ka * vn_kv * np.sqrt(3)
    assert np.isclose(net.res_bus_sc.at[0, 'ikss_ka'], ikss_ka, rtol=0, atol=1e-12)
    assert np.isclose(net.res_bus_sc.at[0, 'ip_ka'], ikss_ka * kappa * np.sqrt(2), rtol=0, atol=1e-12)
    assert np.isclose(net.res_bus_sc.at[0, 'skss_mw'], skss_mw, rtol=0, atol=1e-9)

    # now async with a step-up trafo
    net = simplest_test_grid("async", True)
    calc_sc(net, ip=True)

    vn_kv = net.bus.vn_kv.at[1]
    sn_mva = net.sgen.sn_mva.at[0]
    lrc_pu = net.sgen.lrc_pu.at[0]
    rx = net.sgen.rx.at[0]
    z_g = 1 / lrc_pu * vn_kv ** 2 / sn_mva
    z_g_complex = (rx + 1j) * z_g / (np.sqrt(1 + rx ** 2))
    c = 1.1
    ikss_ka = c * vn_kv / (np.sqrt(3) * z_g)
    kappa = 1.02 + 0.98 * np.exp(-3 * rx)
    skss_mw = ikss_ka * 0.4 * np.sqrt(3)
    assert np.isclose(net.res_bus_sc.at[1, 'ikss_ka'], ikss_ka, rtol=0, atol=1e-9)
    assert np.isclose(net.res_bus_sc.at[1, 'ip_ka'], ikss_ka * kappa * np.sqrt(2), rtol=0, atol=1e-9)
    assert np.isclose(net.res_bus_sc.at[1, 'skss_mw'], skss_mw, rtol=0, atol=1e-9)
    assert np.isclose(net.res_bus_sc.at[1, 'rk_ohm'], z_g_complex.real, rtol=0, atol=1e-9)
    assert np.isclose(net.res_bus_sc.at[1, 'xk_ohm'], z_g_complex.imag, rtol=0, atol=1e-9)

    base_z_ohm = 20 ** 2 / net.sn_mva
    z_thv = (net._ppc['branch'][0, BR_R] + 1j * net._ppc['branch'][0, BR_X]) * base_z_ohm
    t_r = 20 / 0.4
    z_block = t_r ** 2 * z_g_complex + z_thv
    ikss_block_ka = c * 20 / (np.sqrt(3) * abs(z_block))
    skss_block_mw = ikss_block_ka * 20 * np.sqrt(3)
    kappa_block = 1.02 + 0.98 * np.exp(-3 * z_block.real / z_block.imag)
    assert np.isclose(net.res_bus_sc.at[0, 'ikss_ka'], ikss_block_ka, rtol=0, atol=1e-9)
    assert np.isclose(net.res_bus_sc.at[0, 'ip_ka'], ikss_block_ka * kappa_block * np.sqrt(2), rtol=0, atol=1e-9)
    assert np.isclose(net.res_bus_sc.at[0, 'skss_mw'], skss_block_mw, rtol=0, atol=1e-9)
    assert np.isclose(net.res_bus_sc.at[0, 'rk_ohm'], z_block.real, rtol=0, atol=1e-9)
    assert np.isclose(net.res_bus_sc.at[0, 'xk_ohm'], z_block.imag, rtol=0, atol=1e-9)


Z_LINE = 5. * (0.12 + 0.39j)
KAPPA_WD = 1.7


def create_source(net, bus, source, p_mw=0.):
    """A source at a 20 kV bus."""
    if source == "ext_grid":
        create_ext_grid(net, bus, s_sc_max_mva=500., s_sc_min_mva=300., rx_max=0.1, rx_min=0.1, x0x_max=1.2,
                        x0x_min=1.2, r0x0_max=0.1, r0x0_min=0.1)
    elif source == "gen":
        create_gen(net, bus, p_mw=10., vn_kv=20., sn_mva=50., xdss_pu=0.2, rdss_ohm=0.08, cos_phi=0.8)
    elif source == "motor":
        create_motor(net, bus, pn_mech_mw=2., cos_phi=0.9, cos_phi_n=0.9, efficiency_n_percent=95., vn_kv=20.,
                     rx=0.1, lrc_pu=6.)
    elif source == "async":
        create_sgen(net, bus, p_mw=p_mw, sn_mva=2.5, generator_type="async", current_source=False, rx=0.1, lrc_pu=5.)
    else:
        create_sgen(net, bus, p_mw=p_mw, sn_mva=2.5, generator_type="async_doubly_fed", current_source=False, rx=0.1,
                    max_ik_ka=0.388, kappa=KAPPA_WD)


def source_admittance(source, case):
    """The admittance of create_source's sources in siemens, by hand."""
    c = 1.1 if case == "max" else 1.
    if source == "gen":  # K_G Z_G, IEC 60909-0:2016, eq. (17) and (18)
        k_g = 1.1 / (1 + 0.2 * 0.6) if case == "max" else 1.
        return 1 / k_g / (0.08 + 1j * 0.2 * 20. ** 2 / 50.)
    if source != "ext_grid" and case == "min":  # neither motors nor wind units: IEC 60909-0:2016, 7.1.2
        return 0.
    z = {"ext_grid": c * 20. ** 2 / (500. if case == "max" else 300.),
         "motor": 20. ** 2 / (6. * 2. / (0.95 * 0.9)),
         "async": 20. ** 2 / (5. * 2.5),
         "async_doubly_fed": np.sqrt(2) * KAPPA_WD * 20. / (np.sqrt(3) * 0.388)}[source]
    return np.sqrt(1 + 0.1 ** 2) / ((0.1 + 1j) * z)


def fed_through_a_line(sources, p_mw=0.):
    """20 kV: the sources at bus 0, 5 km of line, an external grid at bus 1."""
    net = create_empty_network(sn_mva=10)
    buses = create_buses(net, 2, 20.)
    create_line_from_parameters(net, *buses, length_km=5., r_ohm_per_km=0.12, x_ohm_per_km=0.39, c_nf_per_km=0.,
                                max_i_ka=1., r0_ohm_per_km=0.32, x0_ohm_per_km=1.26, c0_nf_per_km=0.,
                                endtemp_degree=20.)
    create_source(net, buses[1], "ext_grid")
    for source in sources:
        create_source(net, buses[0], source, p_mw=p_mw)
    return net


ASYNCHRONOUS = [("async",), ("async_doubly_fed",), ("async", "async_doubly_fed"), ("async_doubly_fed", "async")]


@pytest.mark.parametrize("case", ["max", "min"])
@pytest.mark.parametrize("sgens", ASYNCHRONOUS)
@pytest.mark.parametrize("others", [(), ("ext_grid",), ("gen",), ("motor",), ("ext_grid", "gen", "motor")])
def test_an_asynchronous_sgen_adds_to_the_other_sources_of_its_bus(others, sgens, case):
    net = fed_through_a_line(others + sgens)
    calc_sc(net, case=case)
    c = 1.1 if case == "max" else 1.
    y = [sum(source_admittance(source, case) for source in others + sgens), source_admittance("ext_grid", case)]
    expected = [c * 20. / np.sqrt(3) * abs(own + other / (1 + Z_LINE * other)) for own, other in (y, y[::-1])]
    assert np.allclose(net.res_bus_sc.ikss_ka, expected, rtol=1e-9, atol=0)


@pytest.mark.parametrize("case", ["max", "min"])
@pytest.mark.parametrize("sgens", ASYNCHRONOUS)
@pytest.mark.parametrize("fault", ["3ph", "2ph", "1ph", "2ph-e"])
def test_an_asynchronous_sgen_does_not_lower_the_fault_current(fault, sgens, case):
    without, net = fed_through_a_line(("ext_grid", "gen", "motor")), \
        fed_through_a_line(("ext_grid", "gen", "motor") + sgens)
    for n in (without, net):
        calc_sc(n, fault=fault, case=case)
    if case == "max":
        assert (net.res_bus_sc.ikss_ka > without.res_bus_sc.ikss_ka).all()
    else:
        pd.testing.assert_frame_equal(net.res_bus_sc, without.res_bus_sc)


def as_async(net):
    """The network with an asynchronous generator of the same impedance for each doubly fed one."""
    wd = net.sgen.generator_type == "async_doubly_fed"
    vn_kv = net.bus.vn_kv.loc[net.sgen.bus].values
    z_ohm = np.sqrt(2) * net.sgen.kappa * vn_kv / (np.sqrt(3) * net.sgen.max_ik_ka)
    net.sgen["lrc_pu"] = np.where(wd, 5., net.sgen.get("lrc_pu", np.nan))
    net.sgen["sn_mva"] = np.where(wd, vn_kv ** 2 / (5. * z_ohm), net.sgen.sn_mva)
    net.sgen["generator_type"] = "async"
    return net


@pytest.mark.parametrize("options", [{"kappa_method": "B"}, {"kappa_method": "C"}, {"topology": "radial"},
                                     {"topology": "meshed", "kappa_method": "B"},
                                     {"kappa_method": "C", "inverse_y": False}])
@pytest.mark.parametrize("fault", ["3ph", "2ph"])
@pytest.mark.parametrize("sources", [("async_doubly_fed",), ("async_doubly_fed", "ext_grid"),
                                     ("async_doubly_fed", "gen"), ("async_doubly_fed", "motor"),
                                     ("async_doubly_fed", "async"), ("async_doubly_fed", "async_doubly_fed")])
def test_kappa_wd_is_not_the_kappa_of_a_multiple_fed_fault(sources, fault, options):
    """
    "The factor κ shall be calculated by Formula (57) with one of the following methods a), b), or c) for determination
    of the ratio R/X." (IEC 60909-0:2016, 8.1.2): the manufacturer's kappa_WD counts in Z_WD alone, formula (28), so
    that ip and ith are those of an asynchronous generator of the same impedance.
    """
    net, expected = fed_through_a_line(sources), as_async(fed_through_a_line(sources))
    for n in (net, expected):
        calc_sc(n, fault=fault, ip=True, ith=True, branch_results=True, **options)
    assert net.res_bus_sc.ip_ka.notna().all()
    for table in ("res_bus_sc", "res_line_sc"):
        pd.testing.assert_frame_equal(net[table], expected[table], rtol=1e-9)


@pytest.mark.parametrize("options", [{"kappa_method": "B"}, {"kappa_method": "C"}, {"topology": "radial"}])
def test_kappa_wd_of_a_fault_fed_by_doubly_fed_units_alone(options):
    """
    IEC 60909-0:2016 gives no formula for the fault fed by one doubly fed unit (Figure 8e). Interpretation: its kappa
    is the manufacturer's at the unit's own bus, each unit's peak current added to the others' (formula (59)), and
    formula (57) behind a line or a fault impedance.
    """
    net = fed_through_a_line(("async_doubly_fed", "async_doubly_fed"))
    # pandapower energizes no bus without an external grid or a generator: one of no current, as simplest_test_grid's
    net.ext_grid["s_sc_max_mva"] = 1e-12
    net.sgen["kappa"] = [1.7, 1.5]
    net.sgen["max_ik_ka"] = [0.388, 0.8]
    calc_sc(net, ip=True, **options)
    # c Un / (sqrt(3) Z_WD) = c i_WDmax / (sqrt(2) kappa_WD): the peak of each unit is c i_WDmax
    assert np.isclose(net.res_bus_sc.ip_ka.at[0], 1.1 * (0.388 + 0.8), rtol=1e-9, atol=0)

    def by_formula_57(bus):
        res = net.res_bus_sc.loc[bus]
        return (1.02 + 0.98 * np.exp(-3 * res.rk_ohm / res.xk_ohm)) * np.sqrt(2) * res.ikss_ka

    assert np.isclose(net.res_bus_sc.ip_ka.at[1], by_formula_57(1), rtol=1e-9, atol=0)
    calc_sc(net, bus=0, ip=True, r_fault_ohm=5., topology="radial")
    assert np.isclose(net.res_bus_sc.ip_ka.at[0], by_formula_57(0), rtol=1e-9, atol=0)


MESH_LINES = [(0, 1, 100., 0.120 + 0.393j), (0, 2, 50., 0.120 + 0.393j), (1, 2, 50., 0.206 + 0.122j),
              (2, 3, 25., 0.120 + 0.393j)]
MESH_CONVERTERS = [(1, 100.), (2, 50.), (3, 50.), (3, 20.)]  # bus, sn_mva; k = 1.2


def meshed_network_with_converters():
    """110 kV: a grid at bus 0, a mesh of lines and a cable (bus 1 to 2), and current sources at three buses."""
    net = create_empty_network(sn_mva=8.)
    create_buses(net, 4, 110.)
    create_ext_grid(net, 0, s_sc_max_mva=20. * 110. * np.sqrt(3), rx_max=0.1)
    for f, t, length_km, z in MESH_LINES:
        create_line_from_parameters(net, f, t, length_km, r_ohm_per_km=z.real, x_ohm_per_km=z.imag, c_nf_per_km=0.,
                                    max_i_ka=1.)
    for bus, sn_mva in MESH_CONVERTERS:
        create_sgen(net, bus, p_mw=0., sn_mva=sn_mva, k=1.2, generator_type="current_source")
    return net


def mesh_impedances(z_fault=0.):
    """Its nodal impedance matrix in ohm, by hand, and Zii with a fault impedance."""
    y = np.zeros((4, 4), dtype=np.complex128)
    y[0, 0] = np.sqrt(1.01) / (0.1 + 1j) / (1.1 * 110. / (np.sqrt(3) * 20.))
    for f, t, length_km, z in MESH_LINES:
        y[[f, t], [f, t]] += 1 / (length_km * z)
        y[[f, t], [t, f]] -= 1 / (length_km * z)
    z = np.linalg.inv(y)
    return z, np.diag(z) + z_fault


@pytest.mark.parametrize("z_fault", [0., 3. + 2.j])
@pytest.mark.parametrize("inverse_y", [True, False])
@pytest.mark.parametrize("angle", [None, -80.])
def test_current_sources_by_formula_34(angle, inverse_y, z_fault):
    """
    IEC 60909-0:2016, 7.2.1, formula (34): I''kmax = 1 / Zk * c Un / sqrt(3) + 1 / Zk * sum(Zij * IskPFj), where "Zii,
    Zij are the absolute values of the elements of the nodal impedance matrix of the positive-sequence system".
    Interpretation: with current_angle_degree the sources add up as the phasors the user gives.
    """
    net = meshed_network_with_converters()
    if angle is not None:
        net.sgen["current_angle_degree"] = [angle, angle - 30., angle + 30., angle]
    calc_sc(net, ip=True, topology="radial", inverse_y=inverse_y, r_fault_ohm=np.real(z_fault),
            x_fault_ohm=np.imag(z_fault))
    z, zk = mesh_impedances(z_fault)
    buses = [bus for bus, _ in MESH_CONVERTERS]
    source_ka = np.array([1.2 * sn_mva / (np.sqrt(3) * 110.) for _, sn_mva in MESH_CONVERTERS])
    if angle is None:
        converters = np.abs(z[:, buses]) @ source_ka / np.abs(zk)
    else:
        converters = np.abs(z[:, buses] @ (source_ka * np.exp(1j * np.deg2rad(net.sgen.current_angle_degree)))) / \
            np.abs(zk)
    grid = 1.1 * 110. / np.sqrt(3) / np.abs(zk)
    kappa = 1.02 + 0.98 * np.exp(-3 * zk.real / zk.imag)
    assert np.allclose(net.res_bus_sc.ikss_ka, grid + converters, rtol=1e-9, atol=0)
    assert np.allclose(net.res_bus_sc.skss_mw, np.sqrt(3) * 110. * (grid + converters), rtol=1e-9, atol=0)
    assert np.allclose(net.res_bus_sc.ip_ka, np.sqrt(2) * (kappa * grid + converters), rtol=1e-9, atol=0)


@pytest.mark.parametrize("inverse_y", [True, False])
def test_the_branch_currents_of_current_sources_balance(inverse_y):
    """The branches hold phasors, not the sum of magnitudes of formula (34): what enters bus 0 leaves it."""
    net = meshed_network_with_converters()
    calc_sc(net, bus=2, branch_results=True, return_all_currents=True, inverse_y=inverse_y)
    res = net.res_line_sc.xs(2, level="bus")

    def current(line, end):
        return res[f"ikss_{end}_ka"].at[line] * np.exp(1j * np.deg2rad(res[f"ikss_{end}_degree"].at[line]))

    # bus 3, at the end of line 3, feeds its converters' current, and no voltage is left at the fault
    assert np.isclose(abs(current(3, "to")), 1.2 * 70. / (np.sqrt(3) * 110.), rtol=1e-6, atol=0)
    assert np.allclose(res.vm_to_pu.loc[[1, 2]], 0., rtol=0, atol=1e-9)


# an external grid, a bus with motors, and the generator buses of both power station units
@pytest.mark.parametrize("bus", [0, 6, 8, 9])
@pytest.mark.parametrize("fault", ["3ph", "2ph", "1ph", "2ph-e"])
def test_an_asynchronous_sgen_counts_as_a_motor_of_its_impedance(fault, bus):
    peak = fault in ("3ph", "2ph")
    nets = []
    for element in ("sgen", "motor"):
        net = iec_60909_4()
        if element == "sgen":
            create_sgen(net, bus, p_mw=0., sn_mva=40., generator_type="async", current_source=False, rx=0.1,
                        lrc_pu=5.)
        else:
            create_motor(net, bus, pn_mech_mw=40., cos_phi=1., cos_phi_n=1., efficiency_n_percent=100.,
                         vn_kv=net.bus.vn_kv.at[bus], rx=0.1, lrc_pu=5.)
        calc_sc(net, fault=fault, case="max", ip=peak, ith=peak, sequence_results=True)
        nets.append(net)
    for table in ("res_bus_sc", "res_gen_sc", "res_ext_grid_sc"):
        pd.testing.assert_frame_equal(nets[0][table], nets[1][table], rtol=1e-9, atol=1e-9)


@pytest.mark.parametrize("load_mva", [0., 3. + 1.j])
@pytest.mark.parametrize("sgen", ["async", "async_doubly_fed"])
def test_an_asynchronous_sgens_power_is_no_admittance_of_the_superposition_method(sgen, load_mva):
    """
    The superposition method takes the loads and the static generators' power as admittances: an asynchronous
    generator is its short-circuit impedance alone, and a load at its bus stays.
    """
    net = fed_through_a_line((sgen,), p_mw=2.)
    if load_mva:
        create_load(net, 0, p_mw=load_mva.real, q_mvar=load_mva.imag)
    runpp(net)
    vm_pu = net.res_bus.vm_pu.at[0]
    calc_sc(net, bus=0, use_pre_fault_voltage=True)
    y_mva = source_admittance(sgen, "max") * 20. ** 2 + np.conj(load_mva) / vm_pu ** 2
    assert np.isclose(complex(*net._ppc["bus"][0, [GS, BS]]), y_mva, rtol=1e-9, atol=0)


def wind_power_station_unit(generator_type, in_service=True, with_grid=True, **data):
    """A 110 kV grid, the unit's YNd transformer, and its generator on 20 kV, with the data given only."""
    net = create_empty_network(sn_mva=10.)
    hv, lv = create_bus(net, 110.), create_bus(net, 20.)
    if with_grid:
        create_ext_grid(net, hv, s_sc_max_mva=2000., s_sc_min_mva=1500., rx_max=0.1, rx_min=0.1, x0x_max=1.2,
                        x0x_min=1.2, r0x0_max=0.1, r0x0_min=0.1)
    create_transformer_from_parameters(
        net, hv, lv, sn_mva=40., vn_hv_kv=110., vn_lv_kv=20., vk_percent=12., vkr_percent=0.5, pfe_kw=0.,
        i0_percent=0., vector_group="YNd", vk0_percent=11., vkr0_percent=0.5, mag0_percent=100., mag0_rx=0.,
        si0_hv_partial=0.9)
    create_sgen(net, lv, p_mw=20., sn_mva=25., generator_type=generator_type, current_source=False,
                in_service=in_service, **data)
    return net


WIND_DATA = {"async": {"rx": 0.1, "lrc_pu": 5.}, "async_doubly_fed": {"rx": 0.1, "max_ik_ka": 3.88, "kappa": 1.7}}


def outcome(net, **kwargs):
    """The bus results of calc_sc, or the type and text of what it raises."""
    try:
        calc_sc(net, **kwargs)
    except Exception as error:
        return type(error), str(error)
    return net.res_bus_sc


@pytest.mark.parametrize("case", ["max", "min"])
@pytest.mark.parametrize("fault", ["3ph", "2ph", "1ph"])
@pytest.mark.parametrize("generator_type, column", [(generator_type, column) for generator_type in WIND_DATA
                                                    for column in WIND_DATA[generator_type]])
def test_a_column_absent_from_net_sgen_is_as_one_of_nan(generator_type, column, fault, case):
    nan, absent = (wind_power_station_unit(generator_type, **WIND_DATA[generator_type]) for _ in range(2))
    nan.sgen[column] = np.nan
    absent.sgen = absent.sgen.drop(columns=column)
    found = [outcome(net, fault=fault, case=case, ip=fault != "1ph") for net in (nan, absent)]
    if isinstance(found[0], pd.DataFrame):
        pd.testing.assert_frame_equal(found[1], found[0])
    else:
        assert found[1] == found[0]


@pytest.mark.parametrize("fault", ["3ph", "2ph", "1ph", "2ph-e"])
@pytest.mark.parametrize("with_data", [True, False])
@pytest.mark.parametrize("generator_type", WIND_DATA)
def test_min_leaves_out_wind_power_station_units(generator_type, with_data, fault):
    """
    "Contributions of wind power stations units shall be neglected." (IEC 60909-0:2016, 7.1.2): the minimum is that of
    the generator out of service, whose transformer keeps its path to earth, and its data are not needed.
    """
    peak = fault in ("3ph", "2ph")
    data = WIND_DATA[generator_type] if with_data else {}
    net, without = (wind_power_station_unit(generator_type, in_service, **data) for in_service in (True, False))
    for n in (net, without):
        calc_sc(n, fault=fault, case="min", ip=peak, ith=peak, branch_results=True, sequence_results=True)
    assert np.isfinite(net.res_bus_sc.ikss_ka.at[0])
    for table in ("res_bus_sc", "res_trafo_sc", "res_ext_grid_sc"):
        pd.testing.assert_frame_equal(net[table], without[table])


@pytest.mark.parametrize("bus", [0, 1])
@pytest.mark.parametrize("generator_type", WIND_DATA)
def test_min_leaves_out_wind_power_station_units_of_the_superposition_method(generator_type, bus):
    # neither their impedance nor their power as an admittance
    net, without = (wind_power_station_unit(generator_type, in_service, **WIND_DATA[generator_type])
                    for in_service in (True, False))
    for n in (net, without):
        runpp(n)
        calc_sc(n, bus=bus, case="min", use_pre_fault_voltage=True)
    columns = ["rk_ohm", "xk_ohm"]
    assert np.isfinite(net.res_bus_sc.loc[bus, columns].values.astype(float)).all()
    assert np.allclose(net.res_bus_sc.loc[bus, columns].values.astype(float),
                       without.res_bus_sc.loc[bus, columns].values.astype(float), rtol=1e-9, atol=0)


@pytest.mark.parametrize("fault", ["3ph", "2ph", "1ph", "2ph-e"])
@pytest.mark.parametrize("generator_type", WIND_DATA)
def test_min_with_wind_power_station_units_alone_is_not_computed(generator_type, fault):
    net = wind_power_station_unit(generator_type, with_grid=False, **WIND_DATA[generator_type])
    calc_sc(net, fault=fault, case="min", branch_results=True, sequence_results=True)
    assert net.res_bus_sc.ikss_ka.isna().all()
    assert (net.res_bus_sc.note == "no source in service").all()


SGEN_DATA = {"async": {"sn_mva": 2.5, "rx": 0.1, "lrc_pu": 5.},
             "async_doubly_fed": {"rx": 0.1, "max_ik_ka": 0.388, "kappa": KAPPA_WD},
             "current_source": {"sn_mva": 2.5, "k": 1.2}}
# the data of which 0 gives no impedance
NOT_ZERO = ("sn_mva", "lrc_pu", "max_ik_ka", "kappa")
MISSING = [(generator_type, column, value) for generator_type, data in SGEN_DATA.items() for column in data
           for value in (np.nan, None) + ((0.,) if column in NOT_ZERO and generator_type != "current_source" else ())]


def two_parts(*sgens):
    """
    Two parts of the network, nothing between them: buses 0 (110 kV), 1 and 2 (20 kV, behind an YNd transformer and a
    line), and buses 3 and 4 (20 kV, a line), each with an external grid; and sgens (bus, generator_type).
    """
    net = create_empty_network(sn_mva=10.)
    create_bus(net, 110.)
    create_buses(net, 4, 20.)
    for bus in (0, 3):
        create_source(net, bus, "ext_grid")
    create_transformer_from_parameters(
        net, 0, 1, sn_mva=40., vn_hv_kv=110., vn_lv_kv=20., vk_percent=12., vkr_percent=0.5, pfe_kw=0.,
        i0_percent=0., vector_group="YNd", vk0_percent=11., vkr0_percent=0.5, mag0_percent=100., mag0_rx=0.,
        si0_hv_partial=0.9)
    for f, t in ((1, 2), (3, 4)):
        create_line_from_parameters(net, f, t, length_km=5., r_ohm_per_km=0.12, x_ohm_per_km=0.39, c_nf_per_km=0.,
                                    max_i_ka=1., r0_ohm_per_km=0.32, x0_ohm_per_km=1.26, c0_nf_per_km=0.,
                                    endtemp_degree=20.)
    for bus, generator_type in sgens:
        create_sgen(net, bus, p_mw=0., generator_type=generator_type,
                    current_source=generator_type == "current_source", **SGEN_DATA[generator_type])
    return net


def without(net, column, value, sgen=0):
    """The network with a datum of an sgen NaN or 0, or (None) its column absent."""
    if value is None:
        net.sgen = net.sgen.drop(columns=column)
    else:
        net.sgen.loc[sgen, column] = value
    return net


def said(column, value, sgen=0):
    return "sgen data missing or zero: sgen %s (%s: %s)" % (sgen, column, "zero" if value == 0 else "missing")


@pytest.mark.parametrize("inverse_y", [True, False])
@pytest.mark.parametrize("fault", ["3ph", "2ph", "1ph", "2ph-e"])
@pytest.mark.parametrize("generator_type, column, value", MISSING)
def test_the_faults_that_need_a_missing_sgen_datum_are_not_computed(generator_type, column, value, fault, inverse_y,
                                                                    caplog):
    complete, net = two_parts((2, generator_type)), without(two_parts((2, generator_type)), column, value)
    options = dict(fault=fault, inverse_y=inverse_y, sequence_results=True)
    if fault in ("3ph", "2ph"):
        options.update(ip=True, ith=True)
    calc_sc(complete, **options)
    caplog.clear()
    calc_sc(net, **options)
    assert (net.res_bus_sc.note.loc[[0, 1, 2]] == said(column, value)).all()
    assert [r.getMessage() for r in caplog.records if "sgen" in r.getMessage()] == \
        ["faults not computed: " + said(column, value)]
    assert net.res_bus_sc.drop(columns=["note", "earth_path"]).loc[[0, 1, 2]].isna().all(axis=None)
    assert net.res_bus_sc.ikss_ka.loc[[3, 4]].notna().all()
    pd.testing.assert_frame_equal(net.res_bus_sc.loc[[3, 4]], complete.res_bus_sc.loc[[3, 4]], rtol=1e-9)
    pd.testing.assert_series_equal(net.res_ext_grid_sc.loc[1], complete.res_ext_grid_sc.loc[1], rtol=1e-9)
    assert net.res_ext_grid_sc.loc[0].isna().all()


@pytest.mark.parametrize("fault", ["3ph", "1ph"])
def test_each_note_names_the_sgens_of_its_own_part(fault):
    net = two_parts((2, "async"), (1, "current_source"), (4, "async_doubly_fed"))
    net.sgen.loc[0, ["rx", "lrc_pu"]] = np.nan, 0.
    net.sgen.loc[1, "k"] = net.sgen.loc[2, "kappa"] = np.nan
    calc_sc(net, fault=fault, sequence_results=True)
    assert net.res_bus_sc.ikss_ka.isna().all()
    assert (net.res_bus_sc.note.loc[[0, 1, 2]] ==
            "sgen data missing or zero: sgen 0 (rx: missing; lrc_pu: zero); sgen 1 (k: missing)").all()
    assert (net.res_bus_sc.note.loc[[3, 4]] == said("kappa", np.nan, 2)).all()


@pytest.mark.parametrize("fault", ["3ph", "2ph", "1ph", "2ph-e"])
@pytest.mark.parametrize("generator_type, column", [("async", "lrc_pu"), ("async_doubly_fed", "max_ik_ka"),
                                                    ("current_source", "k")])
def test_a_missing_sgen_datum_no_fault_needs_changes_nothing(generator_type, column, fault, caplog):
    def out_of_service(net):
        net.sgen["in_service"] = False

    def bus_out_of_service(net):
        net.bus.loc[2, "in_service"] = False

    def no_source(net):
        net.ext_grid.loc[0, "in_service"] = False

    for change, options in ((None, {"case": "min"}), (None, {"bus": [3, 4]}), (out_of_service, {}),
                            (bus_out_of_service, {}), (no_source, {})):
        complete, net = two_parts((2, generator_type)), without(two_parts((2, generator_type)), column, None)
        for n in (complete, net):
            if change is not None:
                change(n)
            calc_sc(n, fault=fault, sequence_results=True, **options)
        pd.testing.assert_frame_equal(net.res_bus_sc, complete.res_bus_sc)
        assert net.res_bus_sc.ikss_ka.notna().any()
    assert not [r for r in caplog.records if "sgen" in r.getMessage()]


@pytest.mark.parametrize("fault", ["3ph", "2ph", "1ph"])
def test_a_missing_current_angle_of_an_sgen(fault):
    """Only the three-phase fault reads current_angle_degree."""
    net, without_angle = two_parts((2, "current_source")), two_parts((2, "current_source"))
    net.sgen["current_angle_degree"] = np.nan
    calc_sc(net, fault=fault, sequence_results=True)
    calc_sc(without_angle, fault=fault, sequence_results=True)
    if fault == "3ph":
        assert (net.res_bus_sc.note.loc[[0, 1, 2]] == said("current_angle_degree", np.nan)).all()
        assert net.res_bus_sc.ikss_ka.loc[[0, 1, 2]].isna().all()
    pd.testing.assert_frame_equal(net.res_bus_sc.loc[[3, 4]], without_angle.res_bus_sc.loc[[3, 4]], rtol=1e-9)
    assert fault == "3ph" or np.allclose(net.res_bus_sc.ikss_ka, without_angle.res_bus_sc.ikss_ka, rtol=1e-9, atol=0)


@pytest.mark.parametrize("case", ["max", "min"])
def test_ib_and_ik_with_a_missing_sgen_datum(case):
    options = dict(case=case, ik=True, ib=case == "max", tmin_s=0.1)
    complete, net = two_parts((2, "async")), without(two_parts((2, "async")), "rx", np.nan)
    for n in (complete, net):
        calc_sc(n, **options)
    needed = [0, 1, 2] if case == "max" else []
    assert net.res_bus_sc.loc[needed].isna().all(axis=None)
    rest = net.bus.index.difference(needed)
    pd.testing.assert_frame_equal(net.res_bus_sc.loc[rest], complete.res_bus_sc.loc[rest], rtol=1e-9)


@pytest.mark.parametrize("case", ["max", "min"])
@pytest.mark.parametrize("column, value", [("k", None), ("kappa", None), ("kappa", np.nan), ("sn_mva", np.nan)])
def test_a_missing_sgen_datum_of_the_superposition_method(column, value, case):
    def network():
        net = two_parts((2, "current_source"))
        net.sgen["kappa"] = 1.3
        return net

    for bus in (0, 3):
        complete, net = network(), without(network(), column, value)
        for n in (complete, net):
            runpp(n)
            calc_sc(n, bus=bus, case=case, use_pre_fault_voltage=True, sequence_results=True)
        if bus == 0:
            assert np.isnan(net.res_bus_sc.ikss_ka.at[0])
            assert net.res_bus_sc.note.at[0] == said(column, value)
        else:
            pd.testing.assert_frame_equal(net.res_bus_sc, complete.res_bus_sc, rtol=1e-9)


BRANCH_TABLES = ("res_line_sc", "res_trafo_sc")


@pytest.mark.parametrize("branches", [None, {"line": [0, 1], "trafo": [0]}])
@pytest.mark.parametrize("inverse_y", [True, False])
@pytest.mark.parametrize("fault", ["3ph", "2ph", "1ph", "2ph-e"])
@pytest.mark.parametrize("generator_type, column", [("async", "lrc_pu"), ("current_source", "k")])
def test_the_branches_of_every_fault_with_a_missing_sgen_datum(generator_type, column, fault, inverse_y, branches):
    complete, net = two_parts((2, generator_type)), without(two_parts((2, generator_type)), column, np.nan)
    for n in (complete, net):
        calc_sc(n, fault=fault, inverse_y=inverse_y, branch_results=True, return_all_currents=True,
                sequence_results=True, branches=branches)
    for table in BRANCH_TABLES:
        found, expected = net[table], complete[table]
        needed = found.index.get_level_values("bus").isin([0, 1, 2])
        assert found[needed].isna().all(axis=None)
        pd.testing.assert_frame_equal(found[~needed], expected[~needed], rtol=1e-9)


@pytest.mark.parametrize("bus", [None, [3, 4], [0, 1, 2]])
@pytest.mark.parametrize("case", ["max", "min"])
@pytest.mark.parametrize("fault", ["3ph", "2ph", "1ph", "2ph-e"])
@pytest.mark.parametrize("generator_type, column", [("async", "lrc_pu"), ("current_source", "k")])
def test_the_branches_over_the_faults_with_a_missing_sgen_datum(generator_type, column, fault, case, bus):
    peak = fault in ("3ph", "2ph")
    complete, net = two_parts((2, generator_type)), without(two_parts((2, generator_type)), column, np.nan)
    for n in (complete, net):
        calc_sc(n, bus=bus, fault=fault, case=case, branch_results=True, ip=peak, ith=peak)
    if case == "max" and bus != [3, 4]:
        assert net.res_line_sc.loc[0].isna().all()
        assert net.res_trafo_sc.isna().all(axis=None)
        if bus is None:
            # the largest of the faults computed
            calc_sc(complete, bus=[3, 4], fault=fault, case=case, branch_results=True, ip=peak, ith=peak)
            pd.testing.assert_series_equal(net.res_line_sc.loc[1], complete.res_line_sc.loc[1], rtol=1e-9)
            assert net.res_line_sc.ikss_ka.at[1] > 0
    else:
        for table in BRANCH_TABLES:
            pd.testing.assert_frame_equal(net[table], complete[table])


def test_sgen_and_zero_sequence_data_missing_at_once():
    net = without(two_parts((2, "async")), "lrc_pu", np.nan)
    net.line.loc[1, "r0_ohm_per_km"] = np.nan
    calc_sc(net, fault="1ph", sequence_results=True)
    zero = "zero-sequence data missing or zero: line 1 (r0_ohm_per_km: missing)"
    assert net.res_bus_sc.ikss_ka.isna().all()
    assert list(net.res_bus_sc.note) == 3 * [zero + "; " + said("lrc_pu", np.nan)] + 2 * [zero]


def test_an_sgen_table_without_the_flag_current_source():
    net = without(two_parts((2, "current_source")), "current_source", None)
    calc_sc(net, sequence_results=True)
    assert (net.res_bus_sc.note.loc[[0, 1, 2]] == said("current_source", None)).all()
    assert net.res_bus_sc.ikss_ka.loc[[3, 4]].notna().all()


@pytest.mark.parametrize("generator_type", WIND_DATA)
def test_an_asynchronous_sgen_marked_as_a_current_source_needs_k(generator_type):
    """create_sgen leaves current_source True, and k out of the table, whatever the generator_type."""
    net = two_parts()
    create_sgen(net, 2, p_mw=0., generator_type=generator_type, **{"sn_mva": 2.5, **SGEN_DATA[generator_type]})
    calc_sc(net, sequence_results=True)
    assert (net.res_bus_sc.note.loc[[0, 1, 2]] == said("k", None)).all()
    assert net.res_bus_sc.ikss_ka.loc[[3, 4]].notna().all()


if __name__ == '__main__':
    pytest.main([__file__, "-xs"])
