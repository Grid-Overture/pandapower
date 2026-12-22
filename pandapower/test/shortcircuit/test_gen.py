# -*- coding: utf-8 -*-

# Copyright (c) 2016-2026 by University of Kassel and Fraunhofer Institute for Energy Economics
# and Energy System Technology (IEE), Kassel. All rights reserved.

import copy

import numpy as np
import pandas as pd
import pytest

from pandapower.create import create_empty_network, create_bus, create_gen, create_line_from_parameters, create_switch, \
    create_ext_grid, create_transformer_from_parameters
from pandapower.run import runpp
from pandapower.shortcircuit.calc_sc import calc_sc
from pandapower.test.shortcircuit.reference_cases import with_unit_kg


@pytest.fixture
def one_line_one_generator():
    net = create_empty_network(sn_mva=23)
    b1 = create_bus(net, vn_kv=10.)
    b2 = create_bus(net, vn_kv=10.)
    b3 = create_bus(net, vn_kv=10.)
    create_bus(net, vn_kv=0.4, in_service=False)
    create_gen(net, b1, vn_kv=10.5, xdss_pu=0.2, rdss_ohm=0.001, cos_phi=0.8, p_mw=0.1, sn_mva=2.5)
    create_gen(net, b1, vn_kv=10.5, xdss_pu=0.2, rdss_ohm=0.001, cos_phi=0.8, p_mw=0.1, sn_mva=2.5)
    line = create_line_from_parameters(net, b2, b1, length_km=1.0, max_i_ka=0.29, r_ohm_per_km=0.1548,
                                       x_ohm_per_km=0.0816814, c_nf_per_km=165)
    net.line.loc[line, "endtemp_degree"] = 165
    create_switch(net, b3, b1, et="b")
    return net


@pytest.fixture
def gen_three_bus_example():
    net = create_empty_network(sn_mva=12)
    b1 = create_bus(net, vn_kv=10.)
    b2 = create_bus(net, vn_kv=10.)
    b3 = create_bus(net, vn_kv=10.)
    # create_bus(net, vn_kv=0.4, in_service=False)
    create_gen(net, b2, vn_kv=10.5, xdss_pu=0.2, rdss_ohm=0.001, cos_phi=0.8, p_mw=0.1, sn_mva=2.5)
    create_line_from_parameters(net, b1, b2, length_km=1.0, max_i_ka=0.29, r_ohm_per_km=0.1548, x_ohm_per_km=0.0816814,
                                c_nf_per_km=165)
    create_line_from_parameters(net, b2, b3, length_km=1.0, max_i_ka=0.29, r_ohm_per_km=0.1548, x_ohm_per_km=0.0816814,
                                c_nf_per_km=165)
    net.line["endtemp_degree"] = 165
    create_ext_grid(net, b1, s_sc_max_mva=10., s_sc_min_mva=8., rx_min=0.4, rx_max=0.4)
    # create_switch(net, b3, b1, et="b")
    return net


@pytest.mark.parametrize("case, options", [
    (case, options) for case in ("max", "min") for options in (
        {"fault": "3ph", "ip": True, "ith": True, "branch_results": True}, {"fault": "2ph"})] +
    [("max", {"fault": "3ph", "ib": True, "tmin_s": 0.1})])
def test_a_gen_without_the_column_cos_phi_is_as_one_of_nan(gen_three_bus_example, case, options):
    nan, absent = gen_three_bus_example, copy.deepcopy(gen_three_bus_example)
    nan.gen["cos_phi"] = np.nan
    absent.gen = absent.gen.drop(columns="cos_phi")
    for net in (nan, absent):
        calc_sc(net, case=case, **options)
    assert (absent.res_bus_sc.ikss_ka > 0).all()
    pd.testing.assert_frame_equal(absent.res_bus_sc, nan.res_bus_sc)


def test_max_gen(one_line_one_generator):
    net = one_line_one_generator
    calc_sc(net, case="max", inverse_y=False)
    assert np.allclose(net.res_bus_sc.ikss_ka.values[:3], [1.5395815, 1.5083952, 1.5395815], atol=1e-3)
    # assert abs(net.res_bus_sc.ikss_ka.at[0] - 1.5395815) < 1e-7
    # assert abs(net.res_bus_sc.ikss_ka.at[2] - 1.5395815) < 1e-7
    # assert abs(net.res_bus_sc.ikss_ka.at[1] - 1.5083952) < 1e-7
    assert pd.isnull(net.res_bus_sc.ikss_ka.at[3])


def test_branch_max_gen(gen_three_bus_example):
    net = gen_three_bus_example
    calc_sc(net, case="max", branch_results=True)
    assert np.allclose(net.res_line_sc.ikss_ka.values, np.array([0.76204252, 1.28698045]), atol=1e-3)


def test_min_gen(one_line_one_generator):
    net = one_line_one_generator
    calc_sc(net, case="min")
    # two generators of Z_G in parallel, with K_G = 1, and the line at its end temperature
    z_g = (0.001 + 1j * 0.2 * 10.5 ** 2 / 2.5) / 2
    z_line = 0.1548 * (1 + 0.004 * (165 - 20)) + 1j * 0.0816814
    ikss_ka = 10. / np.sqrt(3) / np.abs([z_g, z_g + z_line, z_g])
    assert np.allclose(net.res_bus_sc.ikss_ka.values[:3], ikss_ka, rtol=1e-9, atol=0)
    assert pd.isnull(net.res_bus_sc.ikss_ka.at[3])


def test_branch_min_gen(gen_three_bus_example):
    net = gen_three_bus_example
    calc_sc(net, case="min", branch_results=True)
    assert np.allclose(net.res_line_sc.ikss_ka.values, np.array([0.44525441, 1.06427483]), rtol=1e-7, atol=0)


def test_max_gen_fault_impedance(one_line_one_generator):
    net = one_line_one_generator
    calc_sc(net, case="max", r_fault_ohm=2, x_fault_ohm=10)
    assert np.allclose(net.res_bus_sc.ikss_ka.values[:3], [0.4450868, 0.4418823, 0.4450868], atol=1e-3)
    # assert abs(net.res_bus_sc.ikss_ka.at[0] - 0.4450868) < 1e-7
    # assert abs(net.res_bus_sc.ikss_ka.at[1] - 0.4418823) < 1e-7
    # assert abs(net.res_bus_sc.ikss_ka.at[2] - 0.4450868) < 1e-7
    assert pd.isnull(net.res_bus_sc.ikss_ka.at[3])


def test_gen_ext_grid_same_bus():
    net = create_empty_network()
    b = create_bus(net, 110)

    net1 = copy.deepcopy(net)
    create_ext_grid(net1, b, s_sc_max_mva=1000, rx_max=0.4)
    calc_sc(net1)

    net2 = copy.deepcopy(net)
    create_gen(net2, b, 0, sn_mva=50, vn_kv=115, xdss_pu=0.2, rdss_ohm=20, cos_phi=0.8, pg_percent=0)
    calc_sc(net2)

    net3 = copy.deepcopy(net1)
    create_gen(net3, b, 0, sn_mva=50, vn_kv=115, xdss_pu=0.2, rdss_ohm=20, cos_phi=0.8, pg_percent=0)
    calc_sc(net3)

    # no idea why it is not close to 1e-6
    assert np.isclose(net3.res_bus_sc.at[0, "ikss_ka"],
                      net1.res_bus_sc.at[0, "ikss_ka"] + net2.res_bus_sc.at[0, "ikss_ka"], rtol=0, atol=2e-4)


# def test_rdss_estimations():
#     net = create_empty_network(sn_mva=1)
#     b1 = create_bus(net, vn_kv=0.4)
#     g1 = create_gen(net, b1, vn_kv=0.4, xdss_pu=0.1, cos_phi=0.8, p_mw=0.1, sn_mva=0.1)
#     b2 = create_bus(net, vn_kv=20.)
#     g2 = create_gen(net, b2, vn_kv=21., xdss_pu=0.2, cos_phi=0.85, p_mw=0.1, sn_mva=2.5)
#     b3 = create_bus(net, vn_kv=20.)
#     g3 = create_gen(net, b3, vn_kv=30., xdss_pu=0.25, cos_phi=0.9, p_mw=0.1, sn_mva=150)

#     calc_sc(net, case="max")
#     assert np.isclose(net.res_bus_sc.ikss_ka.at[b1], 1.5130509845)
#     net.gen.at[g1, "rdss_pu"] = net.gen.xdss_pu.at[g1] * 0.15
#     calc_sc(net, case="max")
#     assert np.isclose(net.res_bus_sc.ikss_ka.at[b1], 1.5130509845)

#     calc_sc(net, case="max")
#     assert np.isclose(net.res_bus_sc.ikss_ka.at[b2], 0.37894052506)
#     net.gen.at[g2, "rdss_pu"] = net.gen.xdss_pu.at[g2] * 0.07
#     calc_sc(net, case="max")
#     assert np.isclose(net.res_bus_sc.ikss_ka.at[b2], 0.37894052506)

#     calc_sc(net, case="max")
#     assert np.isclose(net.res_bus_sc.ikss_ka.at[b3], 12.789334853)
#     net.gen.at[g3, "rdss_pu"] = net.gen.xdss_pu.at[g3] * 0.05
#     calc_sc(net, case="max")
#     assert np.isclose(net.res_bus_sc.ikss_ka.at[b3], 12.789334853)


# def test_close_to_gen_simple():
#     # from pandapower.shortcircuit import calc_sc
#     # vars = {name: getattr(calc_sc, name) for name in
#     #         dir(calc_sc) if not name.startswith('__')}
#     # globals().update(vars)
#     # del vars, calc_sc
#     # WIP
#     net = create_empty_network()
#     b1, b2, b3, b4, b5 = create_buses(net, 5, 20)
#     # skss = np.sqrt(3) * 400 * 40  # we assume 40 kA sc current in the 400-kV EHV grid
#     # create_ext_grid(net, b1, s_sc_max_mva=skss, s_sc_min_mva=0.8 * skss, rx_min=0.2, rx_max=0.4)
#     create_gen(net, b3, vn_kv=20, xdss_pu=0.2, rdss_pu=0.2*0.07, cos_phi=0.8, p_mw=5, sn_mva=5)
#     create_gen(net, b5, vn_kv=20, xdss_pu=0.2, rdss_pu=0.2*0.07, cos_phi=0.8, p_mw=10, sn_mva=10)

#     create_line(net, b1, b2, std_type="305-AL1/39-ST1A 110.0", length_km=10)
#     create_line(net, b2, b3, std_type="305-AL1/39-ST1A 110.0", length_km=10)
#     create_line(net, b3, b4, std_type="305-AL1/39-ST1A 110.0", length_km=50)
#     create_line(net, b4, b5, std_type="305-AL1/39-ST1A 110.0", length_km=10)
#     # calc_single_sc(net, b5)
#     calc_sc(net, tk_s=5e-2)


# def test_close_to_gen_simple2():
#     # WIP
#     net = create_empty_network()
#     # b1, b2 = create_buses(net, 2, 110)
#     b1 = create_bus(net, 70)
#     # skss = np.sqrt(3) * 400 * 40  # we assume 40 kA sc current in the 400-kV EHV grid
#     # create_ext_grid(net, b1, s_sc_max_mva=skss, s_sc_min_mva=0.8 * skss, rx_min=0.2, rx_max=0.4)
#     create_gen(net, b1, vn_kv=70, xdss_pu=0.2, rdss_pu=0.2*0.07, cos_phi=0.8, p_mw=0, sn_mva=50)
#     # create_gen(net, b3, vn_kv=70, xdss_pu=0.2, rdss_pu=0.001, cos_phi=0.8, p_mw=50, sn_mva=60)

#     # create_line(net, b1, b2, std_type="305-AL1/39-ST1A 110.0", length_km=10)
#     # create_line(net, b2, b3, std_type="305-AL1/39-ST1A 110.0", length_km=10)
#     # calc_single_sc(net, b2)
#     calc_sc(net, tk_s=5e-2)

# def test_generator_book():
#     net=create_empty_network()
#     b1= create_bus(net, 110)
#     b2= create_bus(net, 6)

#     create_ext_grid(net, b1, s_sc_max_mva=300, rx_max=0.1, s_sc_min_mva=250, rx_min=0.1)
#     create_transformer_from_parameters(net, b1, b2, 25, 110, 6, 0.5, 15, 15,0.1)
#     create_shunt(net, b2, 25, 0, 6)
#     create_gen(net, b2, 0, 1, sn_mva=25, vn_kv=6.3, xdss_pu=0.11, cos_phi=np.cos(np.arcsin(0.8)))
#     calc_sc(net, tk_s=2.5e-2)

# def test_shunt():
#     net=create_empty_network()
#     b1= create_bus(net, 110)
#     b2= create_bus(net, 110)

#     create_ext_grid(net, b1, s_sc_max_mva=300, rx_max=0.1)
#     # create_shunt(net, b2, 25, 0, 6)
#     create_line(net, b1, b2, std_type="305-AL1/39-ST1A 110.0", length_km=10)

#     calc_sc(net, tk_s=2.5e-2)

# def test_power_station_unit():
#     net = create_empty_network()
#     b1, b2, b3, b4 = create_buses(net, 4, 20)
#     b5 = create_bus(net, 10)

#     create_ext_grid(net, b1, s_sc_max_mva=250, rx_max=0.1)

#     create_line(net, b1, b2, std_type="305-AL1/39-ST1A 110.0", length_km=10)
#     create_line(net, b2, b3, std_type="305-AL1/39-ST1A 110.0", length_km=10)
#     create_line(net, b3, b4, std_type="305-AL1/39-ST1A 110.0", length_km=50)

#     create_transformer_from_parameters(net, b4, b5, 25, 20, 10, 0.41104, 10.3, 0.1, 0.1)
#     create_gen(net, b5, vn_kv=10, xdss_pu=0.12, cos_phi=0.8, p_mw=0, sn_mva=10)

#     calc_sc(net)


@pytest.fixture
def two_generators_one_bus():
    net = create_empty_network(sn_mva=10)
    b1 = create_bus(net, vn_kv=10.)
    b2 = create_bus(net, vn_kv=10.)
    create_ext_grid(net, b2, s_sc_max_mva=100., s_sc_min_mva=80., rx_max=0.1, rx_min=0.1)
    create_line_from_parameters(net, b1, b2, length_km=1.0, max_i_ka=0.29, r_ohm_per_km=0.1548,
                                x_ohm_per_km=0.0816814, c_nf_per_km=165)
    net.line["endtemp_degree"] = 165
    create_gen(net, b1, vn_kv=10.5, xdss_pu=0.2, rdss_ohm=0.001, cos_phi=0.8, p_mw=0.1, sn_mva=2.5)
    create_gen(net, b1, vn_kv=11., xdss_pu=0.15, rdss_ohm=0.005, cos_phi=0.9, p_mw=0.1, sn_mva=5., pg_percent=5.)
    return net


@pytest.mark.parametrize("case", ("max", "min"))
def test_kg_per_generator(two_generators_one_bus, case):
    # each generator of a bus is corrected with its own K_G: the same as each Z_GK written whole with K_G = 1; in the
    # minimum none is, and the data only K_G takes change nothing
    net = two_generators_one_bus
    if case == "max":
        expected = with_unit_kg(net)
    else:
        expected = copy.deepcopy(net)
        expected.gen[["cos_phi", "pg_percent"]] = 1., 0.
    reversed_order = copy.deepcopy(net)
    reversed_order.gen = reversed_order.gen.iloc[::-1]
    for n in (net, expected, reversed_order):
        calc_sc(n, case=case, ip=True, ith=True, branch_results=True)
    columns = ["ikss_ka", "rk_ohm", "xk_ohm", "ip_ka", "ith_ka"]
    for n in (net, reversed_order):
        assert np.allclose(n.res_bus_sc[columns].values, expected.res_bus_sc[columns].values, rtol=1e-9, atol=0)
        assert np.allclose(n.res_line_sc.ikss_ka.values, expected.res_line_sc.ikss_ka.values, rtol=1e-9, atol=0)


@pytest.mark.parametrize("same_bus", (False, True))
def test_generator_without_kg(two_generators_one_bus, same_bus):
    # a generator whose K_G cannot be calculated (cos_phi missing) is not corrected, and the others are
    net = two_generators_one_bus
    if not same_bus:
        net.gen.at[1, "bus"] = 1
    net.gen.at[1, "cos_phi"] = np.nan
    expected = copy.deepcopy(net)
    # its own Z_G with the data that make K_G 1
    held_kv = 1.1 * net.bus.at[net.gen.at[1, "bus"], "vn_kv"]
    expected.gen.loc[1, "xdss_pu"] = net.gen.at[1, "xdss_pu"] * net.gen.at[1, "vn_kv"] ** 2 / held_kv ** 2
    expected.gen.loc[1, ["vn_kv", "cos_phi", "pg_percent"]] = [held_kv, 1., 0.]
    expected = with_unit_kg(expected)
    for n in (net, expected):
        calc_sc(n, case="max", ip=True, ith=True)
    columns = ["ikss_ka", "rk_ohm", "xk_ohm", "ip_ka", "ith_ka"]
    assert np.all(np.isfinite(net.res_bus_sc[columns].values))
    assert np.allclose(net.res_bus_sc[columns].values, expected.res_bus_sc[columns].values, rtol=1e-9, atol=0)


@pytest.mark.parametrize("f_hz", (50., 60.))
def test_ith_network_frequency(gen_three_bus_example, f_hz):
    # m of IEC 60909-0:2016, 14 and annex A, with the network frequency
    net = gen_three_bus_example
    net.f_hz = f_hz
    tk_s = 0.5
    calc_sc(net, case="max", ip=True, ith=True, tk_s=tk_s)
    ikss, ip = net.res_bus_sc.ikss_ka.values, net.res_bus_sc.ip_ka.values
    kappa = ip / (np.sqrt(2) * ikss)
    m = (np.exp(4 * f_hz * tk_s * np.log(kappa - 1)) - 1) / (2 * f_hz * tk_s * np.log(kappa - 1))
    assert np.allclose(net.res_bus_sc.ith_ka.values, ikss * np.sqrt(m + 1), rtol=1e-9, atol=0)


def power_station_unit(oltc):
    """
    A 110 kV grid and a unit of a 100 MVA generator of 10.5 kV on a 10 kV bus, with data that keep every factor of the
    maximum case from being 1. Returns the network, and by hand Z_Q, Z_THV and Z(0) at 110 kV and Z_G, in ohms.
    """
    net = create_empty_network(sn_mva=7.)
    hv, lv = create_bus(net, 110.), create_bus(net, 10.)
    create_ext_grid(net, hv, s_sc_max_mva=2000., s_sc_min_mva=1500., rx_max=0.1, rx_min=0.1, x0x_max=1.2, x0x_min=1.2,
                    r0x0_max=0.1, r0x0_min=0.1)
    trafo = create_transformer_from_parameters(
        net, hv, lv, sn_mva=100., vn_hv_kv=120., vn_lv_kv=10.5, vk_percent=12., vkr_percent=0.5, pfe_kw=0.,
        i0_percent=0., vector_group="YNd", vk0_percent=11., vkr0_percent=0.5, mag0_percent=100., mag0_rx=0.,
        si0_hv_partial=0.9, oltc=oltc, pt_percent=5., power_station_unit=True)
    create_gen(net, lv, p_mw=90., vn_kv=10.5, sn_mva=100., xdss_pu=0.16, rdss_ohm=0.005, cos_phi=0.9, pg_percent=5.,
               power_station_trafo=trafo)
    x_q = 110. ** 2 / 1500. / np.sqrt(1 + 0.1 ** 2)
    z_t, z_t0 = (complex(0.5, np.sqrt(vk ** 2 - 0.5 ** 2)) / 100 * 120. ** 2 / 100. for vk in (12., 11.))
    # the YNd's T from its star: its leg, then the delta's leg in parallel with the magnetizing leg
    z_t0 = 0.9 * z_t0 + 1 / (1 / (0.1 * z_t0) + 1 / (0.11j * 120. ** 2 / 100.))
    z_0 = 1 / (1 / (1.2 * x_q * (0.1 + 1j)) + 1 / z_t0)
    return net, x_q * (0.1 + 1j), z_t, z_0, 0.005 + 1j * 0.16 * 10.5 ** 2 / 100.


@pytest.mark.parametrize("inverse_y", (True, False))
@pytest.mark.parametrize("use_pre_fault_voltage", (False, True))
@pytest.mark.parametrize("oltc", (True, False))
def test_min_power_station_unit(oltc, use_pre_fault_voltage, inverse_y):
    """
    IEC 60909-0:2016, 7.1.2, "The impedance correction factors are equal to 1.": the unit is t_r^2 Z_G + Z_THV, with or
    without an on-load tap changer. At its generator bus the voltage is U_rG and not Un, as in the maximum case (7.2.2
    and 7.2.3): the fault is solved in the network of the unit (_create_k_updated_ppci), which the factors of 1 mark.
    """
    net, z_q, z_t, _, z_g = power_station_unit(oltc)
    if use_pre_fault_voltage:
        runpp(net)  # 1 pu at both buses
    calc_sc(net, case="min", use_pre_fault_voltage=use_pre_fault_voltage, inverse_y=inverse_y, sequence_results=True)
    t_r2 = (120. / 10.5) ** 2
    z_k = [1 / (1 / z_q + 1 / (t_r2 * z_g + z_t)), 1 / (1 / z_g + t_r2 / (z_q + z_t))]
    assert np.allclose(net.res_bus_sc.rk_ohm + 1j * net.res_bus_sc.xk_ohm, z_k, rtol=1e-9, atol=0)
    assert np.allclose(net.res_bus_sc.ikss_ka, np.array([110., 10.5]) / np.sqrt(3) / np.abs(z_k), rtol=1e-9, atol=0)
    if not use_pre_fault_voltage:
        assert np.isclose(net.res_gen_sc.ikss1_ka.at[0], 10.5 / np.sqrt(3) / abs(z_g), rtol=1e-9, atol=0)


@pytest.mark.parametrize("oltc", (True, False))
def test_min_power_station_unit_fault_to_earth(oltc):
    # K_S and K_SO are 1 in the negative and the zero sequence too
    net, z_q, z_t, z_0, z_g = power_station_unit(oltc)
    calc_sc(net, case="min", fault="1ph", bus=0, sequence_results=True)
    z_1 = 1 / (1 / z_q + 1 / ((120. / 10.5) ** 2 * z_g + z_t))
    res = net.res_bus_sc.loc[0]
    assert np.isclose(complex(res.rk0_ohm, res.xk0_ohm), z_0, rtol=1e-9, atol=0)
    assert np.isclose(res.ikss_ka, np.sqrt(3) * 110. / abs(2 * z_1 + z_0), rtol=1e-9, atol=0)


@pytest.mark.parametrize("fault", ("3ph", "2ph", "1ph", "2ph-e"))
@pytest.mark.parametrize("kappa_method", ("B", "C"))
def test_min_gen_needs_no_data_of_the_correction_factors(kappa_method, fault):
    peak = fault in ("3ph", "2ph")
    results = []
    for given in (True, False):
        net = power_station_unit(True)[0]
        # a generator outside a unit, earthed at its star point
        create_gen(net, 0, p_mw=10., vn_kv=115., sn_mva=50., xdss_pu=0.2, rdss_ohm=1., cos_phi=0.8, earthed=True,
                   r0_ohm=2., x0_ohm=20.)
        if not given:
            net.gen = net.gen.drop(columns=["cos_phi", "pg_percent"])
        calc_sc(net, case="min", fault=fault, ip=peak, ith=peak, kappa_method=kappa_method, sequence_results=True)
        results.append(net)
    assert np.isfinite(results[0].res_bus_sc.ikss_ka.at[0])
    for table in ("res_bus_sc", "res_gen_sc"):
        pd.testing.assert_frame_equal(results[0][table], results[1][table])


if __name__ == '__main__':
    pytest.main([__file__, "-xs"])
