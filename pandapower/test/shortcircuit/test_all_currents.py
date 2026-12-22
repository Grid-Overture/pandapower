# -*- coding: utf-8 -*-

# Copyright (c) 2016-2026 by University of Kassel and Fraunhofer Institute for Energy Economics
# and Energy System Technology (IEE), Kassel. All rights reserved.

import logging

import numpy as np
import pandas as pd
import pytest

from pandapower.create import create_empty_network, create_bus, create_ext_grid, create_line, create_sgen, \
    create_transformer_from_parameters, create_transformers_from_parameters, create_line_from_parameters, create_buses, \
    create_lines_from_parameters, create_switch, create_load, create_shunt, create_ward, create_xward, \
    create_transformer3w_from_parameters, create_impedance
from pandapower.pypower.idx_brch import F_BUS, T_BUS, TAP, BR_R, BR_X
from pandapower.pypower.idx_brch_sc import IKSS_F, IKSS_T, ITH_F, ITH_T
from pandapower.pypower.idx_bus_sc import IKSS1, M, PHI_IKSS1_DEGREE
from pandapower.run import runpp
from pandapower.shortcircuit import currents
from pandapower.shortcircuit.calc_sc import calc_sc


def three_bus_example():
    net = create_empty_network(sn_mva=56)
    b1 = create_bus(net, 110)
    b2 = create_bus(net, 110)
    b3 = create_bus(net, 110)

    create_ext_grid(net, b1, s_sc_max_mva=100., s_sc_min_mva=80., rx_min=0.4, rx_max=0.4)
    create_line(net, b1, b2, std_type="305-AL1/39-ST1A 110.0", length_km=20.)
    create_line(net, b2, b3, std_type="N2XS(FL)2Y 1x185 RM/35 64/110 kV", length_km=15.)
    net.line["endtemp_degree"] = 80

    create_sgen(net, b2, sn_mva=2, p_mw=0, k=1.2)

    net.ext_grid['x0x_min'] = 0.1
    net.ext_grid['r0x0_min'] = 0.1
    net.ext_grid['x0x_max'] = 0.1
    net.ext_grid['r0x0_max'] = 0.1

    net.line['r0_ohm_per_km'] = 0.1
    net.line['x0_ohm_per_km'] = 0.1
    net.line['c0_nf_per_km'] = 0.1
    net.line["endtemp_degree"] = 80
    return net


def three_bus_permuted_index():
    net = create_empty_network(sn_mva=67)
    b1 = create_bus(net, 110, index=4)
    b2 = create_bus(net, 110, index=3)
    b3 = create_bus(net, 110, index=0)

    create_ext_grid(net, b1, s_sc_max_mva=100., s_sc_min_mva=80., rx_min=0.4, rx_max=0.4)
    create_line(net, b1, b2, std_type="305-AL1/39-ST1A 110.0", length_km=20., index=1)
    create_line(net, b2, b3, std_type="N2XS(FL)2Y 1x185 RM/35 64/110 kV", length_km=15., index=0)
    net.line["endtemp_degree"] = 80

    create_sgen(net, b2, sn_mva=2, p_mw=0, k=1.2)
    return net


# def gen_three_bus_example():
#     net = create_empty_network(sn_mva=2)
#     b1 = create_bus(net, vn_kv=10.)
#     b2 = create_bus(net, vn_kv=10.)
#     b3 = create_bus(net, vn_kv=10.)
#     #create_bus(net, vn_kv=0.4, in_service=False)
#     create_gen(net, b2, vn_kv=10.5, xdss_pu=0.2, rdss_pu=0.001, cos_phi=0.8, p_mw=0.1, sn_mva=2.5)
#     create_line_from_parameters(net, b1, b2, length_km=1.0, max_i_ka=0.29,
#                                    r_ohm_per_km=0.1548, x_ohm_per_km=0.0816814, c_nf_per_km=165)
#     create_line_from_parameters(net, b2, b3, length_km=1.0, max_i_ka=0.29,
#                                    r_ohm_per_km=0.1548, x_ohm_per_km=0.0816814, c_nf_per_km=165)
#     net.line["endtemp_degree"] = 165
#     create_ext_grid(net, b1, s_sc_max_mva=10., s_sc_min_mva=8., rx_min=0.4, rx_max=0.4)
#     #create_switch(net, b3, b1, et="b")
#     return net


def net_transformer_simple():
    net = create_empty_network(sn_mva=2)
    b1 = create_bus(net, vn_kv=10.)
    b2 = create_bus(net, vn_kv=.4)
    create_ext_grid(net, b1, s_sc_max_mva=100., s_sc_min_mva=40., rx_min=0.1, rx_max=0.1)
    create_transformer_from_parameters(net, b1, b2, vn_hv_kv=10., vn_lv_kv=0.4, vk_percent=6., vkr_percent=0.5,
                                       pfe_kw=14, shift_degree=0.0, tap_side="hv", tap_neutral=0, tap_min=-2, tap_max=2,
                                       tap_pos=0, tap_step_percent=2.5, parallel=1, sn_mva=0.4, i0_percent=0.5, tap_changer_type="Ratio")
    return net


def net_transformer_simple_2():
    net = create_empty_network(sn_mva=2)
    b1 = create_bus(net, vn_kv=10.)
    b1a = create_bus(net, vn_kv=10.)
    b2 = create_bus(net, vn_kv=.4)
    b3 = create_bus(net, vn_kv=.4)
    b4 = create_bus(net, vn_kv=.4)
    create_ext_grid(net, b1, s_sc_max_mva=100., s_sc_min_mva=40., rx_min=0.1, rx_max=0.1)
    create_transformers_from_parameters(net, [b1, b1a], [b2, b3], vn_hv_kv=10., vn_lv_kv=0.4, vk_percent=6.,
                                        vkr_percent=0.5, pfe_kw=14, shift_degree=0.0, tap_side="hv", tap_neutral=0,
                                        tap_min=-2, tap_max=2, tap_pos=0, tap_step_percent=2.5, parallel=1, sn_mva=0.4,
                                        i0_percent=0.5)
    create_line_from_parameters(net, b1, b1a, 1, 0.099, 0.156, 125, 0.457)
    create_line_from_parameters(net, b3, b4, 1, 0.099, 0.156, 125, 0.457)
    return net


def net_transformer_simple_3():
    net = create_empty_network(sn_mva=100)
    create_buses(net, 2, 30)
    create_buses(net, 3, 10)
    create_buses(net, 2, 0.4)

    create_ext_grid(net, 0, s_sc_max_mva=100., s_sc_min_mva=40., rx_min=0.1, rx_max=0.1)
    # 30/10
    create_transformers_from_parameters(net, [0, 1], [2, 3], sn_mva=10, vn_hv_kv=30., vn_lv_kv=10, vk_percent=6.,
                                        vkr_percent=0.5, i0_percent=0.1, pfe_kw=10, shift_degree=0.0, tap_side="hv",
                                        tap_neutral=0, tap_min=-2, tap_max=2, tap_pos=0, tap_step_percent=2.5,
                                        parallel=1)
    # 10/0.4
    create_transformer_from_parameters(net, 4, 5, sn_mva=0.4, vn_hv_kv=10., vn_lv_kv=0.4, vk_percent=6.,
                                       vkr_percent=0.5, pfe_kw=14, i0_percent=0.5, shift_degree=0.0, tap_side="hv",
                                       tap_neutral=0, tap_min=-2, tap_max=2, tap_pos=0, tap_step_percent=2.5,
                                       parallel=1, tap_changer_type="Ratio")
    create_lines_from_parameters(net, [0, 3, 5], [1, 4, 6], 1, 0.099, 0.156, 400, 0.457)
    return net


def net_transformer_simple_4():
    net = net_transformer_simple_3()

    create_bus(net, 10)
    create_bus(net, 0.4)
    create_lines_from_parameters(net, [2, 8], [7, 6], 1, 0.099, 0.156, 400, 0.457)
    create_transformer_from_parameters(net, 7, 8, sn_mva=0.4, vn_hv_kv=10., vn_lv_kv=0.4, vk_percent=6.,
                                       vkr_percent=0.5, pfe_kw=14, i0_percent=0.5, shift_degree=0.0, tap_side="hv",
                                       tap_neutral=0, tap_min=-2, tap_max=2, tap_pos=0, tap_step_percent=2.5,
                                       parallel=1, tap_changer_type="Ratio")
    create_switch(net, 6, 4, "l", closed=True)
    create_sgen(net, 3, 0, 0, 20, k=1.2, kappa=1)
    create_load(net, 6, 0.1)
    return net


def net_transformer():
    net = create_empty_network(sn_mva=2)
    b1a = create_bus(net, vn_kv=10.)
    b1b = create_bus(net, vn_kv=10.)
    b2 = create_bus(net, vn_kv=.4)
    create_bus(net, vn_kv=0.4, in_service=False)  # add out of service bus to test oos indexing
    create_ext_grid(net, b1a, s_sc_max_mva=100., s_sc_min_mva=40., rx_min=0.1, rx_max=0.1)
    create_switch(net, b1a, b1b, et="b")
    create_transformer_from_parameters(net, b1b, b2, vn_hv_kv=11., vn_lv_kv=0.42, vk_percent=6., vkr_percent=0.5,
                                       pfe_kw=14, shift_degree=0.0, tap_changer_type="Ratio", tap_side="hv", tap_neutral=0, tap_min=-2, tap_max=2,
                                       tap_pos=2, tap_step_percent=2.5, parallel=2, sn_mva=0.4, i0_percent=0.5)
    create_shunt(net, b2, q_mvar=0.050, p_mw=0.0500)  # adding a shunt shouldn't change the result
    return net


def test_all_currents_sgen():
    #
    # eg--0---l0---1---l1---2
    #              |
    #              g
    #
    net = three_bus_example()
    calc_sc(net, case="max", ip=True, ith=True, branch_results=True, return_all_currents=True)
    assert np.allclose(net.res_line_sc.ikss_ka.values,
                       np.array([0.01259673, 0.49593036, 0.48628848, 0., 0., 0.49888962]), atol=1e-5)
    assert np.allclose(net.res_line_sc.ip_ka.values, np.array([0.01781447, 0.92787447, 0.90729584, 0., 0., 0.92511655]),
                       atol=1e-5)
    assert np.allclose(net.res_line_sc.ith_ka.values, np.array([0.01265116, 0.4981196, 0.48841266, 0., 0., 0.50106884]),
                       atol=1e-5)

    calc_sc(net, case="min", ip=True, ith=True, branch_results=True, return_all_currents=True)
    assert np.allclose(net.res_line_sc.ikss_ka.values, np.array([0., 0.3989686, 0.3919381, 0., 0., 0.3919381]),
                       atol=1e-5)
    assert np.allclose(net.res_line_sc.ip_ka.values, np.array([0., 0.74438751, 0.728265, 0., 0., 0.728265]), atol=1e-5)
    assert np.allclose(net.res_line_sc.ith_ka.values, np.array([0., 0.40071219, 0.393626, 0., 0., 0.393626]), atol=1e-5)


def test_all_currents_1ph_max():
    # Only check coherence between branch currents and bus currents
    #
    # eg--0---l0---1---l1---2
    #              |
    #              g
    #
    # With generator
    net = three_bus_example()
    calc_sc(net, case="max", fault='1ph', branch_results=True, return_all_currents=True)
    i_bus_with_sgen = net.res_bus_sc.copy()
    i_line_with_gen = net.res_line_sc.copy()

    # Without generator
    net = three_bus_example()
    net.sgen.in_service = False
    calc_sc(net, case="max", fault='1ph')
    i_bus_without_sgen = net.res_bus_sc.copy()

    # Isolate sgen contrib
    i_bus_only_sgen = i_bus_with_sgen - i_bus_without_sgen

    assert np.isclose(i_line_with_gen.ikss_ka.loc[(0, 0)], i_bus_only_sgen.ikss_ka.at[0], atol=1e-4)
    assert np.isclose(i_line_with_gen.ikss_ka.loc[(0, 1)], i_bus_without_sgen.ikss_ka.at[1], atol=1e-4)
    assert np.isclose(i_line_with_gen.ikss_ka.loc[(0, 2)], i_bus_without_sgen.ikss_ka.at[2] - (
            i_bus_only_sgen.ikss_ka.at[1] - i_bus_only_sgen.ikss_ka.at[2]), atol=1e-4)
    assert np.isclose(i_line_with_gen.ikss_ka.loc[(1, 0)], 0., atol=1e-4)
    assert np.isclose(i_line_with_gen.ikss_ka.loc[(1, 1)], 0., atol=1e-4)
    assert np.isclose(i_line_with_gen.ikss_ka.loc[(1, 2)], i_bus_with_sgen.ikss_ka.at[2], atol=1e-4)


def test_all_currents_1ph_min():
    # Only check coherence between branch currents and bus currents
    #
    # eg--0---l0---1---l1---2
    #              |
    #              g
    #
    # With generator
    net = three_bus_example()
    calc_sc(net, case="min", fault='1ph', branch_results=True, return_all_currents=True)
    i_bus_with_sgen = net.res_bus_sc.copy()
    i_line_with_gen = net.res_line_sc.copy()

    # Without generator
    net.sgen.in_service = False
    calc_sc(net, case="min", fault='1ph', branch_results=True)
    i_bus_without_sgen = net.res_bus_sc.copy()

    # Isolate sgen contrib
    i_bus_only_sgen = i_bus_with_sgen - i_bus_without_sgen

    assert np.isclose(i_line_with_gen.ikss_ka.loc[(0, 0)], i_bus_only_sgen.ikss_ka.at[0], atol=1e-4)
    assert np.isclose(i_line_with_gen.ikss_ka.loc[(0, 1)], i_bus_without_sgen.ikss_ka.at[1], atol=1e-4)
    assert np.isclose(i_line_with_gen.ikss_ka.loc[(0, 2)], i_bus_without_sgen.ikss_ka.at[2] - (
            i_bus_only_sgen.ikss_ka.at[1] - i_bus_only_sgen.ikss_ka.at[2]), atol=1e-4)
    assert np.isclose(i_line_with_gen.ikss_ka.loc[(1, 0)], 0., atol=1e-4)
    assert np.isclose(i_line_with_gen.ikss_ka.loc[(1, 1)], 0., atol=1e-4)
    assert np.isclose(i_line_with_gen.ikss_ka.loc[(1, 2)], i_bus_with_sgen.ikss_ka.at[2], atol=1e-4)


def test_with_permuted_index():
    # Check that if element's index are permuted the results are still consistent
    #
    # eg--4---l1---3---l0---1
    #              |
    #              g
    #
    net = three_bus_permuted_index()
    calc_sc(net, case="max", ip=True, ith=True, branch_results=True, return_all_currents=True)
    assert np.allclose(net.res_line_sc.ikss_ka.loc[[(1, 4), (1, 3), (1, 0), (0, 4), (0, 3), (0, 0)]].values,
                       np.array([0.01259673, 0.49593036, 0.48628848, 0., 0., 0.49888962]), atol=1e-5)
    calc_sc(net, case="min", ip=True, ith=True, branch_results=True, return_all_currents=True)
    assert np.allclose(net.res_line_sc.ikss_ka.loc[[(1, 4), (1, 3), (1, 0), (0, 4), (0, 3), (0, 0)]].values,
                       np.array([0., 0.3989686, 0.3919381, 0., 0., 0.3919381]), atol=1e-5)


def test_all_currents_with_oos_elements():
    net = three_bus_example()
    net.bus.loc[2, "in_service"] = False
    net.line.loc[1, "in_service"] = False
    calc_sc(net, case="max", branch_results=True, return_all_currents=True)

    assert np.allclose(net.res_line_sc.ikss_ka.loc[[(0, 0), (0, 1)]].values, np.array([0.01259673, 0.49593036]),
                       atol=1e-5)
    assert np.allclose(net.res_line_sc.ikss_ka.loc[[(0, 2), (1, 0), (1, 1), (1, 2)]].values, 0, atol=1e-10)

    calc_sc(net, case="min", branch_results=True, return_all_currents=True)
    assert np.allclose(net.res_line_sc.ikss_ka.loc[[(0, 0), (0, 1)]].values, np.array([0, 0.3989686]),
                       atol=1e-5)  # sgen does not contribute in case == "min"
    # np.array([0.01259673, 0.3989686]), atol=1e-5)  # <- old
    assert np.allclose(net.res_line_sc.ikss_ka.loc[[(0, 2), (1, 0), (1, 1), (1, 2)]].values, 0, atol=1e-10)


# TODO: This example should not work anymore
# def test_branch_all_currents_gen():
#     net = gen_three_bus_example()
#     calc_sc(net, case="max", branch_results=True, return_all_currents=True)
#     assert np.allclose(net.res_line_sc.ikss_ka.values,
#                        np.array([0.76204252, 0.57040645, 0.55786693, 0., 0., 1.28698045]))

#     calc_sc(net, case="min", branch_results=True, return_all_currents=True)
#     assert np.allclose(net.res_line_sc.ikss_ka.values,
#                        np.array([0.69255026, 0.45574755, 0.44487882, 0., 0., 1.10747517]))


def test_branch_all_currents_trafo_simple():
    net = net_transformer_simple()
    calc_sc(net, case='max', ip=True, ith=True, lv_tol_percent=6., branch_results=True, bus=1)

    assert np.isclose(net.res_bus_sc.ikss_ka, 9.749917, atol=1e-6, rtol=0)
    assert np.isclose(net.res_bus_sc.skss_mw, 6.75494, atol=1e-6, rtol=0)

    assert np.isclose(net.res_trafo_sc.ikss_hv_ka, 0.389997, atol=1e-6, rtol=0)
    assert np.isclose(net.res_trafo_sc.ikss_lv_ka, 9.749916, atol=1e-6, rtol=0)

    assert np.isclose(net.res_trafo_sc.p_hv_mw, 0.549236, atol=1e-6, rtol=0)
    assert np.isclose(net.res_trafo_sc.q_hv_mvar, 6.567902, atol=1e-6, rtol=0)
    assert np.isclose(net.res_trafo_sc.p_lv_mw, 0, atol=1e-6, rtol=0)
    assert np.isclose(net.res_trafo_sc.q_lv_mvar, 0, atol=1e-6, rtol=0)

    assert np.isclose(net.res_trafo_sc.vm_hv_pu, 0.975705, atol=1e-6, rtol=0)
    assert np.isclose(net.res_trafo_sc.va_hv_degree, 0.065838, atol=1e-6, rtol=0)
    assert np.isclose(net.res_trafo_sc.vm_lv_pu, 0, atol=1e-6, rtol=0)
    assert np.isclose(net.res_trafo_sc.va_lv_degree, 0, atol=1e-6, rtol=0)

    calc_sc(net, case='max', ip=True, ith=True, lv_tol_percent=6., branch_results=False, bus=0)

    assert np.isclose(net.res_bus_sc.ikss_ka, 5.773503, atol=1e-6, rtol=0)
    assert np.isclose(net.res_bus_sc.skss_mw, 100, atol=1e-6, rtol=0)


def add_aux_trafo(net, trafo_idx):
    hv_bus = net.trafo.at[trafo_idx, 'hv_bus']
    aux_bus = create_bus(net, net.trafo.at[trafo_idx, 'vn_hv_kv'])
    net.trafo.at[trafo_idx, 'hv_bus'] = aux_bus
    create_transformer_from_parameters(net, hv_bus, aux_bus, net.trafo.at[trafo_idx, 'sn_mva'],
                                       net.bus.at[hv_bus, 'vn_kv'], net.bus.at[aux_bus, 'vn_kv'], 1e-6, 1e-5, 0, 0)


@pytest.mark.parametrize("inverse_y", (True, False), ids=("Inverse Y", "LU factorization"))
def test_branch_all_currents_trafo_simple_other_voltage3(inverse_y):
    net = net_transformer_simple_3()
    net.trafo.at[1, "vn_hv_kv"] = 31
    net.trafo.at[2, "vn_hv_kv"] = 11

    calc_sc(net, case='max', lv_tol_percent=6., branch_results=True, bus=6, inverse_y=inverse_y)

    assert np.allclose(net.res_bus_sc.loc[6].values, [1.16712302, 0.80860656, 0.10127268, 0.18141131], rtol=0,
                       atol=1e-6)

    res_line_sc = np.array([[0.013691, 0.013691, -60.827605, 0.013691, 119.172395, 0.4132998, 0.7358034, -0.413244,
                             -0.735716, 1.186326, -0.150470, 1.186180, -0.150091],
                            [0.042441, 0.042441, -60.827605, 0.042441, 119.172395, 0.412972, 0.732456, -0.4124366,
                             -0.7316133, 1.143870, -0.242663, 1.142514, -0.239117],
                            [1.167123, 1.167123, -60.827605, 1.167123, 119.172395, 0.404566, 0.637498, 0, 0, 0.933749,
                             -3.227445, 0.000000, 0.000000]])
    relevant = [i for i, c in enumerate(net.res_line_sc.columns) if not np.all(np.isnan(net.res_line_sc[c]))]
    assert np.allclose(net.res_line_sc.iloc[:, relevant].values, res_line_sc[:, relevant], rtol=0, atol=1e-6)
    res_trafo_sc = np.array([[0.000000, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000, 1.186326,
                              - 0.150470, 1.186326, - 0.150470],
                             [0.013691, - 60.827605, 0.042441, 119.172395, 0.413244, 0.735716, - 0.412972, - 0.732456,
                              1.186180, - 0.150091, 1.143870, - 0.242663],
                             [0.042441, - 60.827605, 1.167123, 119.172395, 0.412437, 0.731613, - 0.404566, - 0.637498,
                              1.142514, - 0.239117, 0.933749, - 3.227445]])
    relevant = [i for i, c in enumerate(net.res_trafo_sc.columns) if not np.all(np.isnan(net.res_trafo_sc[c]))]
    assert np.allclose(net.res_trafo_sc.iloc[:, relevant].values, res_trafo_sc[:, relevant], rtol=0, atol=1e-6)

    net.trafo.at[1, "vn_hv_kv"] = 29
    net.trafo.at[2, "vn_hv_kv"] = 9

    calc_sc(net, case='max', lv_tol_percent=6., branch_results=True, bus=6, inverse_y=inverse_y)

    assert np.allclose(net.res_bus_sc.loc[6].values, [1.15940813, 0.80326152, 0.10147573, 0.18288051], rtol=0,
                       atol=1e-6)

    res_line_sc = np.array([[0.017769, 0.017769, -60.975224, 0.017769, 119.024776, 0.408286, 0.728168, -0.4081925,
                             -0.7280205, 0.904182, - 0.254709, 0.903993, - 0.254055],
                            [0.051529, 0.051529, -60.975224, 0.051529, 119.024776, 0.407791, 0.723216, -0.4070021,
                             -0.7219731, 0.930252, - 0.392031, 0.928605, - 0.386736],
                            [1.159408, 1.159408, -60.975224, 1.159408, 119.024776, 0.399235, 0.629098, 0, 0, 0.927576,
                             - 3.375064, 0, 0]])
    relevant = [i for i, c in enumerate(net.res_line_sc.columns) if not np.all(np.isnan(net.res_line_sc[c]))]
    assert np.allclose(net.res_line_sc.iloc[:, relevant].values, res_line_sc[:, relevant], rtol=0, atol=1e-6)
    res_trafo_sc = np.array([[0.000000, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000, 0.904182,
                              - 0.254709, 0.904182, - 0.254709],
                             [0.017769, - 60.975224, 0.051529, 119.024776, 0.408192, 0.728021, - 0.407791, - 0.723216,
                              0.903993, - 0.254055, 0.930252, - 0.392031],
                             [0.051529, - 60.975224, 1.159408, 119.024776, 0.407002, 0.721973, - 0.399235, - 0.629098,
                              0.928605, - 0.386736, 0.927576, - 3.375064]])
    relevant = [i for i, c in enumerate(net.res_trafo_sc.columns) if not np.all(np.isnan(net.res_trafo_sc[c]))]
    assert np.allclose(net.res_trafo_sc.iloc[:, relevant].values, res_trafo_sc[:, relevant], rtol=0, atol=1e-6)

    net.trafo.at[1, "vn_hv_kv"] = 31
    net.trafo.at[2, "vn_hv_kv"] = 11

    calc_sc(net, case='max', lv_tol_percent=6., branch_results=True, bus=4, inverse_y=inverse_y)
    assert np.allclose(net.res_bus_sc.loc[4].values, [3.490484425, 60.45696064, 0.26224866, 1.80047754], rtol=0,
                       atol=3e-6)
    res_line_sc = np.array([[1.125963, 1.125963, -81.712857, 1.125963, 98.287143, 5.838649, 28.341696, -5.462115,
                             -27.748369, 0.494590, - 3.353461, 0.483378, - 2.848843],
                            [3.490484, 3.490484, -81.712857, 3.490484, 98.287143, 3.618494, 5.701869, 0, 0, 0.111701,
                             - 24.112697, 0, 0], [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]])
    relevant = [i for i, c in enumerate(net.res_line_sc.columns) if not np.all(np.isnan(net.res_line_sc[c]))]
    assert np.allclose(net.res_line_sc.iloc[:, relevant].values, res_line_sc[:, relevant], rtol=0, atol=1e-6)
    res_trafo_sc = np.array([[0, 0, 0, 0, 0, 0, 0, 0, 0.494590, -3.353461, 0.494590, -3.353461],
                             [1.125963, - 81.712857, 3.490484, 98.287143, 5.462115, 27.748369, -3.618494, -5.701869,
                              0.483378, -2.848843, 0.111701, -24.112697], [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]])
    relevant = [i for i, c in enumerate(net.res_trafo_sc.columns) if not np.all(np.isnan(net.res_trafo_sc[c]))]
    assert np.allclose(net.res_trafo_sc.iloc[:, relevant].values, res_trafo_sc[:, relevant], rtol=0, atol=1e-6)

    net.trafo.at[1, "vn_hv_kv"] = 30
    net.trafo.at[2, "vn_hv_kv"] = 10
    net.trafo.at[1, "vn_lv_kv"] = 9
    net.trafo.at[2, "vn_lv_kv"] = 0.42

    calc_sc(net, case='max', lv_tol_percent=6., branch_results=True, bus=6, inverse_y=inverse_y)

    assert np.allclose(net.res_bus_sc.loc[6].values, [1.153265, 0.799006, 0.101542, 0.184117], rtol=0, atol=1e-6)
    res_line_sc = np.array([[0.014531, 0.014531, - 61.122864, 0.014531, 118.877136, 0.404535, 0.728398, - 0.404473,
                             - 0.728299, 1.103480, - 0.169658, 1.103325, - 0.169187],
                            [0.048437, 0.048437, - 61.122864, 0.048437, 118.877136, 0.404185, 0.724860, - 0.403488,
                             - 0.723762, 0.989244, - 0.267095, 0.987697, - 0.261989],
                            [1.153265, 1.153265, - 61.122864, 1.153265, 118.877136, 0.395016, 0.622450, 0, 0, 0.922662,
                             - 3.522703, 0, 0]])
    relevant = [i for i, c in enumerate(net.res_line_sc.columns) if not np.all(np.isnan(net.res_line_sc[c]))]
    assert np.allclose(net.res_line_sc.iloc[:, relevant].values, res_line_sc[:, relevant], rtol=0, atol=1e-6)
    res_trafo_sc = np.array([[0, 0, 0, 0, 0, 0, 0, 0, 1.103480, - 0.169658, 1.103480, - 0.169658],
                             [0.014531, - 61.122864, 0.048437, 118.877136, 0.404473, 0.728299, - 0.404185, - 0.72486,
                              1.103325, - 0.169187, 0.989244, - 0.267095],
                             [0.048437, - 61.122864, 1.153265, 118.877136, 0.403488, 0.723762, - 0.395016, - 0.62245,
                              0.987697, - 0.261989, 0.922662, - 3.522703]])
    relevant = [i for i, c in enumerate(net.res_trafo_sc.columns) if not np.all(np.isnan(net.res_trafo_sc[c]))]
    assert np.allclose(net.res_trafo_sc.iloc[:, relevant].values, res_trafo_sc[:, relevant], rtol=0, atol=1e-6)


@pytest.mark.parametrize("inverse_y", (True, False), ids=("Inverse Y", "LU factorization"))
def test_type_c_trafo_simple_other_voltage4(inverse_y):
    # this tests with options for different transformer nominal voltages
    net = net_transformer_simple_4()
    net.sgen.in_service = False

    # net.trafo.at[1, "vn_hv_kv"] = 31
    net.trafo.at[2, "vn_hv_kv"] = 11

    runpp(net)
    calc_sc(net, case='max', lv_tol_percent=6., branch_results=True, bus=6, use_pre_fault_voltage=True,
            inverse_y=inverse_y)

    baseMVA = net.sn_mva  # MVA
    baseV = net.bus.vn_kv.values  # kV
    # baseI = baseMVA / (baseV * np.sqrt(3))
    # baseZ = baseV ** 2 / baseMVA

    assert np.allclose(net.res_bus_sc.loc[6].values, [2.096122, 1.452236, 0.054549, 0.085178], rtol=0, atol=1e-6)

    res_line_sc = np.array([[0.012104, 0.010331, -52.747518, 0.012104, 121.050735, 0.322524, 0.419803, -0.322487,
                             -0.529717, 0.986152, -0.281725, 0.986032, -0.281941],
                            [0.036634, 0.036019, -59.720977, 0.036634, 119.710805, 0.312602, 0.527369, -0.312210,
                             -0.538872, 0.982660, -0.378583, 0.981499, -0.376180],
                            [0.998604, 0.998594, -61.123876, 0.998604, 118.875767, 0.296171, 0.466687, 0, 0, 0.798926,
                             -3.524072, 0, 0],
                            [0.044289, 0.043675, -59.839870, 0.044289, 119.691851, 0.377698, 0.639716, -0.377123,
                             -0.650913, 0.982060, -0.398116, 0.980654, -0.395135],
                            [1.097518, 1.097507, -61.142831, 1.097518, 118.856813, 0.357750, 0.563720, 0, 0, 0.878062,
                             -3.543027, 0, 0]])
    non_i_degree = [i for i, c in enumerate(net.res_line_sc.columns) if c not in ["ikss_from_degree", "ikss_to_degree"]]
    i_degree = [i for i, c in enumerate(net.res_line_sc.columns) if c in ["ikss_from_degree", "ikss_to_degree"]]
    assert np.allclose(net.res_line_sc.values[:, non_i_degree], res_line_sc[:, non_i_degree], rtol=0, atol=2e-6)
    assert np.allclose(net.res_line_sc.values[:, i_degree], res_line_sc[:, i_degree], rtol=0, atol=2e-4)

    res_trafo_sc = np.array([[0.014655, -59.201943, 0.043675, 120.160131, 0.387670, 0.643162, -0.377698, -0.639716,
                              0.986152, -0.281725, 0.982060, -0.398116],
                             [0.012104, -58.949266, 0.036019, 120.279024, 0.322487, 0.529717, -0.312602, -0.527369,
                              0.986032, -0.281941, 0.982660, -0.378583],
                             [0.036634, -60.289196, 0.998594, 118.876124, 0.312210, 0.538872, -0.296171, -0.466687,
                              0.981499, -0.376180, 0.798926, -3.524072],
                             [0.044289, -60.308150, 1.097507, 118.857170, 0.377123, 0.650913, -0.357750, -0.563720,
                              0.980654, -0.395135, 0.878062, -3.543027]])
    non_i_degree = [i for i, c in enumerate(net.res_trafo_sc.columns) if c not in ["ikss_hv_degree", "ikss_lv_degree"]]
    i_degree = [i for i, c in enumerate(net.res_trafo_sc.columns) if c in ["ikss_lv_degree", "ikss_lv_degree"]]
    assert np.allclose(net.res_trafo_sc.values[:, non_i_degree], res_trafo_sc[:, non_i_degree], rtol=0, atol=2e-6)
    assert np.allclose(net.res_trafo_sc.values[:, i_degree], res_trafo_sc[:, i_degree], rtol=0, atol=1e-5)


@pytest.mark.parametrize("inverse_y", (True, False), ids=("Inverse Y", "LU factorization"))
def test_type_c_trafo_simple_other_voltage4_sgen(inverse_y):
    # this tests for 2 different topology configurations: ring and open ring,
    # with options for different transformer nominal voltages, with load and sgen
    # topology tests: open switch, out of service bus (important to test internal indexing)
    net = net_transformer_simple_4()
    net.sgen.p_mw = 20
    net.sgen.q_mvar = 0
    net.sgen.kappa = 1
    net.sgen.k = 1.2
    create_load(net, 7, 10, 3)
    create_switch(net, 6, 4, 'l', False)

    net.trafo.at[1, "vn_hv_kv"] = 31
    net.trafo.at[2, "vn_lv_kv"] = 0.42

    runpp(net)
    calc_sc(net, case='max', lv_tol_percent=6., branch_results=True, bus=6, use_pre_fault_voltage=True,
            inverse_y=inverse_y)

    baseMVA = net.sn_mva  # MVA
    baseV = net.bus.vn_kv.values  # kV
    baseI = baseMVA / (baseV * np.sqrt(3))
    baseZ = baseV ** 2 / baseMVA

    assert np.allclose(net.res_bus_sc.loc[6].values, [1.12072796, 0.77646312, 0.11355049, 0.15946966], rtol=0,
                       atol=1e-6)

    res_line_sc = np.array([[0.37233817, 0.37202159, -171.92326236, 0.37233817, 8.4072921, -19.05762949, 2.78907414,
                             19.09876936, -2.83670764, 0.99637, -0.24936231, 0.99798561, -0.04098874],
                            [0.04744828, 0.04684176, -52.75384134, 0.04744828, 126.82145161, 0.39363348, 0.67731344,
                             -0.39297336, -0.68797096, 0.9655717, 7.08233793, 0.96406436, 7.08617078],
                            [1.12072796, 1.12071697, -53.94177232, 1.12072796, 126.05787127, 0.37304125, 0.58781451, 0.,
                             0., 0.89663052, 3.65803177, 0., 0.],
                            [0.6275538, 0.62734921, -21.12040944, 0.6275538, 158.81863754, 10.05721887, 3.15086826,
                             -9.94029022, -2.97825453, 0.96992777, -3.72493869, 0.95467304, -4.50238709],
                            [0., 0.0000277, 85.40612729, 0., 0., 0., -0.00001832, 0., 0., 0.95459186, -4.56234781,
                             0.95460121, -4.56270483]])

    non_degree = [i for i, c in enumerate(net.res_line_sc.columns) if not "degree" in c]
    degree = [i for i, c in enumerate(net.res_line_sc.columns) if "degree" in c]
    assert np.allclose(net.res_line_sc.values[:, non_degree], res_line_sc[:, non_degree], rtol=0, atol=6e-5)
    assert np.allclose(net.res_line_sc.values[:, degree], res_line_sc[:, degree], rtol=0, atol=0.05)

    res_trafo_sc = np.array([[0.20929507, -21.10342929, 0.62734921, 158.87959058, 10.1259613, 3.85742992, -10.05721888,
                              -3.15086826, 0.99637, -0.24936231, 0.96992777, -3.72493869],
                             [0.37233817, -171.5927079, 1.15480275, 8.40493491, -19.09876937, 2.83670764, 19.30799817,
                              -0.44577867, 0.99798561, -0.04098874, 0.9655717, 7.08233793],
                             [0.04744828, -53.17854903, 1.12071698, 126.05822829, 0.39297335, 0.68797096, -0.37304126,
                              -0.58781451, 0.96406436, 7.08617078, 0.89663052, 3.65803177],
                             [0.00077159, -4.48005446, 0.0000277, -94.62521878, 0.01275854, -0.00000497, 0., 0.00001832,
                              0.95467304, -4.50238709, 0.95459186, -4.56234781]])
    non_degree = [i for i, c in enumerate(net.res_trafo_sc.columns) if "degree" not in c]
    degree = [i for i, c in enumerate(net.res_trafo_sc.columns) if "degree" in c]
    assert np.allclose(net.res_trafo_sc.values[:, non_degree], res_trafo_sc[:, non_degree], rtol=0, atol=1e-5)
    assert np.allclose(net.res_trafo_sc.values[:, degree], res_trafo_sc[:, degree], rtol=0, atol=0.07)


@pytest.mark.parametrize("inverse_y", (True, False), ids=("Inverse Y", "LU factorization"))
def test_type_c_sgen_trafo4(inverse_y):
    net = create_empty_network(sn_mva=100)
    create_buses(net, 2, 110)
    create_ext_grid(net, 0, s_sc_max_mva=100, s_sc_min_mva=80, rx_max=0.4, rx_min=0.4)
    create_line_from_parameters(net, 0, 1, 20, 0.0949, 0.38, 9.2, 0.74)
    create_sgen(net, 1, 30, 0, 50, k=1, kappa=1)
    runpp(net)
    calc_sc(net, use_pre_fault_voltage=True, branch_results=True, bus=1, inverse_y=inverse_y)

    assert np.allclose(net.res_bus_sc.values, [0.680859, 129.720994, 3.049814, 152.46668], rtol=0, atol=1e-5)

    res_line_sc = [0.4184267, 0.41833479, -87.77946741, 0.4184267, 92.21738882, 0.99691065, 3.99091307, 0., 0.,
                   0.05161055, -11.80466263, 0., 0.]
    assert np.allclose(net.res_line_sc.values, res_line_sc, rtol=0, atol=1e-6)

    net.sgen.at[0, 'kappa'] = 1.2
    calc_sc(net, use_pre_fault_voltage=True, branch_results=True, bus=1, inverse_y=inverse_y)

    assert np.allclose(net.res_bus_sc.values, [0.6821, 129.95747, 3.049814, 152.46668], rtol=0, atol=1e-5)

    res_line_sc = [0.4184267, 0.41833479, -87.77946741, 0.4184267, 92.21738882, 0.99691065, 3.99091307, 0., 0.,
                   0.05161055, -11.80466263, 0., 0.]
    assert np.allclose(net.res_line_sc.values, res_line_sc, rtol=0, atol=1e-6)


@pytest.mark.parametrize("inverse_y", (True, False), ids=("Inverse Y", "LU factorization"))
def test_load_type_c(inverse_y):
    net = create_empty_network(sn_mva=100)
    create_buses(net, 3, 110)
    create_ext_grid(net, 0, s_sc_max_mva=100, rx_max=0.1)
    create_line_from_parameters(net, 0, 1, 20, 0.0949, 0.38, 9.2, 0.74)
    create_line_from_parameters(net, 1, 2, 20, 0.099, 0.156, 400, 0.74)
    create_load(net, 1, 10, 3)

    runpp(net)
    calc_sc(net, use_pre_fault_voltage=True, branch_results=True, bus=2, inverse_y=inverse_y)

    res_bus_sc = np.array([0.31443438, 59.9077952, 66.64954063, 194.98202182])
    assert np.allclose(net.res_bus_sc.loc[2].values, res_bus_sc, rtol=0, atol=1e-5)

    res_line_sc = np.array([[0.31393855, 0.31381306, -71.61339493, 0.31393855, 108.37684429, 1.15160782, 3.16677295,
                             -0.59052299, -0.92129652, 0.05635891, -1.59736465, 0.01829535, -14.28178926],
                            [0.31443438, 0.31320255, -71.73882892, 0.31443438, 108.11805023, 0.58728173, 0.92032414, 0.,
                             0., 0.01829535, -14.28178926, 0., 0.]])
    assert np.allclose(net.res_line_sc.values, res_line_sc, rtol=0, atol=1e-6)

    # now test for fault at the load bus
    calc_sc(net, use_pre_fault_voltage=True, branch_results=True, bus=1, inverse_y=inverse_y)
    res_bus_sc = np.array([0.32128852, 61.21368488, 63.19657030, 190.67254950])
    assert np.allclose(net.res_bus_sc.loc[1].values, res_bus_sc, rtol=0, atol=1e-5)

    res_line_sc = np.array([[0.32128852, 0.32121795, -72.27006831, 0.32128852, 107.72678791, 0.58777062, 2.35301071,
                             -0.0000001, -0.0000001, 0.03962911, 3.70473647, 0., 0.],
                            [0., 0., 0., 0., 0., 0., -0., 0., 0., 0., 0., 0., 0.]])
    assert np.allclose(net.res_line_sc.values, res_line_sc, rtol=0, atol=1e-6)

    # now try with positive p_mw, negative q_mvar
    net.load.q_mvar = -2
    runpp(net)
    calc_sc(net, use_pre_fault_voltage=True, branch_results=True, bus=2, inverse_y=inverse_y)

    res_bus_sc = np.array([0.29176418, 55.58854147, 77.40936019, 208.87369732])
    assert np.allclose(net.res_bus_sc.loc[2].values, res_bus_sc, rtol=0, atol=1e-5)

    res_line_sc = np.array([[0.29093901, 0.29082267, -70.14924675, 0.29093901, 109.84097608, 0.9903086, 2.72035994,
                             -0.50842396, -0.79184572, 0.05224782, -0.1525674, 0.01697628, -12.86251045],
                            [0.29176418, 0.29062116, -70.31955011, 0.29176418, 109.53732905, 0.50565042, 0.79240043, 0,
                             0, 0.01697628, -12.86251045, 0., 0.]])
    assert np.allclose(net.res_line_sc.values, res_line_sc, rtol=0, atol=1e-6)

    # now try with negative p_mw, negative q_mvar
    net.load.p_mw = -5
    runpp(net)
    calc_sc(net, use_pre_fault_voltage=True, branch_results=True, bus=2, inverse_y=inverse_y)

    res_bus_sc = np.array([0.27677319, 52.73237570, 22.92942615, 234.25805144])
    assert np.allclose(net.res_bus_sc.loc[2].values, res_bus_sc, rtol=0, atol=1.1e-5)

    res_line_sc = np.array([[0.27533477, 0.27522443, -84.57867986, 0.27533477, 95.41156578, 0.88536175, 2.43975772,
                             -0.45378216, -0.71256769, 0.04949597, -14.52396818, 0.01610403, -27.07850858],
                            [0.27677319, 0.27568891, -84.53554824, 0.27677319, 95.32133091, 0.4550242, 0.7130645, 0, 0,
                             0.01610403, -27.07850858, 0., 0.]])
    assert np.allclose(net.res_line_sc.values, res_line_sc, rtol=0, atol=1.1e-6)

    # now try with zero p_mw and q_mvar, but the load still present
    net.load.p_mw = 0
    net.load.q_mvar = 0

    runpp(net)
    calc_sc(net, use_pre_fault_voltage=True, branch_results=True, bus=2, inverse_y=inverse_y)

    res_bus_sc = np.array([0.28905271, 55.07193832, 40.36906664, 221.27455269])
    assert np.allclose(net.res_bus_sc.loc[2].values, res_bus_sc, rtol=0, atol=1e-5)

    res_line_sc = np.array([[0.28792032, 0.28780504, -79.93483554, 0.28792032, 100.05540903, 0.96823224, 2.66644109,
                             -0.49629573, -0.77774077, 0.05173395, -9.8916964, 0.01681852, -22.48755131],
                            [0.28905271, 0.28792032, -79.94459097, 0.28905271, 99.91228819, 0.49629573, 0.77774077, 0,
                             0, 0.01681852, -22.48755131, 0., 0.]])
    assert np.allclose(net.res_line_sc.values, res_line_sc, rtol=0, atol=1e-6)


@pytest.mark.parametrize("inverse_y", (True, False), ids=("Inverse Y", "LU factorization"))
def test_sgen_type_c(inverse_y):
    net = create_empty_network(sn_mva=100)
    create_buses(net, 3, 110)
    create_ext_grid(net, 0, s_sc_max_mva=100, rx_max=0.1, s_sc_min_mva=80, rx_min=0.4)
    create_line_from_parameters(net, 0, 1, 20, 0.0949, 0.38, 9.2, 0.74)
    create_line_from_parameters(net, 1, 2, 20, 0.099, 0.156, 400, 0.74)
    create_sgen(net, 1, 10, 3, 20, k=0, kappa=0)

    # first we test the contribution of the shunt impedance component only
    runpp(net)
    calc_sc(net, use_pre_fault_voltage=True, branch_results=True, bus=2, inverse_y=inverse_y)

    res_bus_sc = np.array([0.27140996, 51.71054206, 1.86837663, 240.35204316])
    assert np.allclose(net.res_bus_sc.loc[2].values, res_bus_sc, rtol=0, atol=1.1e-5)

    res_line_sc = np.array([[0.26972109, 0.26961292, -89.61895148, 0.26972109, 90.37129854, 0.84933852, 2.34245931,
                             -0.43517822, -0.68498246, 0.0485064, -19.54879135, 0.01579197, -32.05702438],
                            [0.27140996, 0.27034668, -89.51406404, 0.27140996, 90.34281512, 0.43756039, 0.68569712, 0,
                             0, 0.01579197, -32.05702438, 0., 0.]])
    assert np.allclose(net.res_line_sc.values, res_line_sc, rtol=0, atol=1.5e-6)

    net.sgen.k = 1.
    net.sgen.kappa = 1.

    runpp(net)
    calc_sc(net, use_pre_fault_voltage=True, branch_results=True, bus=2, inverse_y=inverse_y)

    res_bus_sc = np.array([0.37460791, 71.37239201, 1.86837663, 240.35204316])
    assert np.allclose(net.res_bus_sc.loc[2].values, res_bus_sc, rtol=0, atol=1.1e-5)

    res_line_sc = np.array([[0.26731345, 0.26718739, -89.36194328, 0.26731345, 90.6256479, 1.00620834, 2.56195025,
                             -0.59943766, -0.93434154, 0.05406945, -20.80440736, 0.02179654, -32.05702438],
                            [0.37460791, 0.37314034, -89.51406404, 0.37460791, 90.34281512, 0.83356663, 1.30627509, 0,
                             0, 0.02179654, -32.05702438, 0., 0.]])

    assert np.allclose(net.res_line_sc.values, res_line_sc, rtol=0, atol=1.5e-6)

    net.sgen.p_mw = 5
    net.sgen.kappa = 1.2
    runpp(net)
    calc_sc(net, use_pre_fault_voltage=True, branch_results=True, bus=2, inverse_y=inverse_y)

    res_bus_sc = np.array([0.3757975, 71.59903955, 23.71256985, 238.47843258])
    assert np.allclose(net.res_bus_sc.loc[2].values, res_bus_sc, rtol=0, atol=1.1e-5)

    res_line_sc = np.array([[0.26809978, 0.26797339, -84.23219467, 0.26809978, 95.75537616, 1.01346202, 2.57650331,
                             -0.60429464, -0.93930479, 0.05422812, -15.70428288, 0.02186576, -26.99952079],
                            [0.3757975, 0.37432527, -84.45656046, 0.3757975, 95.4003187, 0.83886913, 1.31458458, 0, 0,
                             0.02186576, -26.99952079, 0., 0.]])

    assert np.allclose(net.res_line_sc.values, res_line_sc, rtol=0, atol=1.1e-6)

    runpp(net)
    calc_sc(net, case="min", use_pre_fault_voltage=True, branch_results=True, bus=2, inverse_y=inverse_y)

    res_bus_sc = np.array([0.33334, 63.509772, 152.076986, 240.321483])
    assert np.allclose(net.res_bus_sc.loc[2].values, res_bus_sc, rtol=0, atol=4e-5)

    res_line_sc = np.array([[0.22549428, 0.22549428, -57.7247817, 0.2256038, 122.26232395, 0.73906755, 1.86147343,
                             -0.44933665, -0.70222018, 0.04661803, 10.62047628, 0.01939536, -0.35204102],
                            [0.33203396, 0.33203396, -57.80908069, 0.33333986, 122.04779847, 0.66002583, 1.03432079, 0.,
                             0., 0.01939536, -0.35204102, 0., 0.]])

    assert np.allclose(net.res_line_sc.values, res_line_sc, rtol=0, atol=4e-6)

    # test with fault impedance
    runpp(net)
    calc_sc(net, case="max", use_pre_fault_voltage=True, branch_results=True, bus=2, inverse_y=inverse_y,
            r_fault_ohm=10, x_fault_ohm=5)

    res_bus_sc = np.array([0.36193148, 68.95720876, 33.71256985, 243.47843258])
    assert np.allclose(net.res_bus_sc.loc[2].values, res_bus_sc, rtol=0, atol=1.1e-5)

    res_line_sc = np.array([
        [0.25310399, 0.25289333, -79.00626669, 0.25310399, 100.93191475, 3.76673885, 3.49235098, -3.4021955,
         -2.03898166, 0.1066072, -36.17097137, 0.08225171, -48.13325967],
        [0.36193148, 0.35610158, -80.79001608, 0.36193148, 97.60508469, 4.69831427, 3.01125907, -3.92983193,
         -1.96491597, 0.08225171, -48.13325967, 0.06371612, -55.82986413]])

    assert np.allclose(net.res_line_sc.values, res_line_sc, rtol=0, atol=1e-6)


def test_trafo_3w():
    pass


@pytest.mark.parametrize("trafo_impedance_case", ["max", "min"])
def test_trafo_impedance(trafo_impedance_case):
    case = trafo_impedance_case

    net = create_empty_network(sn_mva=0.16)
    b0 = create_bus(net, 20)
    b1, b2 = create_buses(net, 2, 0.4)
    create_ext_grid(net, 0, s_sc_max_mva=100, s_sc_min_mva=80, rx_max=0.1, rx_min=0.1)
    v_lv = 410
    create_transformer_from_parameters(
        net=net,
        hv_bus=0,
        lv_bus=1,
        sn_mva=1,
        vn_hv_kv=20,
        vn_lv_kv=0.4,
        vkr_percent=0.96,
        vk_percent=6,
        pfe_kw=0,
        i0_percent=0
    )
    create_line_from_parameters(
        net=net,
        from_bus=1,
        to_bus=2,
        length_km=0.5,
        r_ohm_per_km=0.208,
        x_ohm_per_km=0.068,
        c_nf_per_km=1,
        max_i_ka=1,
        parallel=1,
        endtemp_degree=20
    )
    # create_load(net, 2, 0.1)

    # runpp(net)

    # trafo:
    # v_lv = 410
    # z_tlv = 4 / 100 * v_lv ** 2 / (400 * 1e3)
    # r_tlv = 4600 * v_lv ** 2 / ((400 * 1e3) ** 2)
    # x_tlv = np.sqrt(z_tlv ** 2 - r_tlv ** 2)
    # z_tlv = r_tlv + 1j * x_tlv
    # x_t = x_tlv * 400 * 1e3 / (v_lv ** 2)
    # k_t = 0.95 * 1.05 / (1 + 0.6 * x_t)
    # z_tk = k_t * z_tlv

    calc_sc(net, case=case, lv_tol_percent=6., bus=2, branch_results=True, use_pre_fault_voltage=False)

    # min test case
    if trafo_impedance_case == "min":
        assert np.allclose(net.res_bus_sc.ikss_ka, 1.906175, rtol=0, atol=1e-3)
        assert np.allclose(net.res_bus_sc.skss_mw, 1.320637, rtol=0, atol=1e-5)
        assert np.allclose(net.res_bus_sc.rk_ohm, 0.106, rtol=0, atol=1e-3)
        assert np.allclose(net.res_bus_sc.xk_ohm, 0.045, rtol=0, atol=1e-3)

    # max test case
    else:
        assert np.allclose(net.res_bus_sc.ikss_ka, 2.112413, rtol=0, atol=1e-3)
        assert np.allclose(net.res_bus_sc.skss_mw, 1.463523, rtol=0, atol=1e-5)
        assert np.allclose(net.res_bus_sc.rk_ohm, 0.106, rtol=0, atol=1e-3)
        assert np.allclose(net.res_bus_sc.xk_ohm, 0.045, rtol=0, atol=1e-3)


    # ppci = net.ppci
    # tap = ppci["branch"][:, TAP].real
    # ikss1 = ppci["bus"][:, IKSS1] * np.exp(1j * np.deg2rad(ppci["bus"][:, PHI_IKSS1_DEGREE]))

    # line:
    # z_l = 0.416 * 1e-3 + 1j * 0.136 * 1e-3  # Ohm
    #
    # v_1 = ikss1[2] * z_l / 0.4 * np.sqrt(3)  # kA * Ohm / V_base -> p.u.
    # np.abs(v_1)
    # np.angle(v_1, deg=True)
    #
    # v_0 = v_1 + ikss1[2] * z_tk / 0.4 * np.sqrt(3) * 0.4 / 0.41
    # np.abs(v_0)
    # np.angle(v_0, deg=True)
    #
    # v_0_ref = v_1 + ikss1[2] * z_tk / 0.4 * np.sqrt(3)
    #
    # Yf = ppci["internal"]["Yf"]
    # Yt = ppci["internal"]["Yt"]
    # V_diff = np.ones_like(net.bus.index.values, dtype=np.complex128)
    # V_diff[0] = v_0
    # V_diff[1] = v_1
    # V_diff[2] = 0
    # i_f = Yf.dot(V_diff) / ppci["internal"]["baseI"][ppci["branch"][:, F_BUS].real.astype(np.int64)]
    # i_t = Yt.dot(V_diff) / ppci["internal"]["baseI"][ppci["branch"][:, T_BUS].real.astype(np.int64)]
    # abs(i_f)
    # abs(i_t)


@pytest.mark.parametrize("inverse_y", (True, False), ids=("Inverse Y", "LU factorization"))
def test_one_line(inverse_y):
    net = create_empty_network(sn_mva=1)
    b1 = create_bus(net, vn_kv=10.)
    b2 = create_bus(net, vn_kv=10.)
    create_ext_grid(net, b1, s_sc_max_mva=100., s_sc_min_mva=40., rx_min=0.1, rx_max=0.1)
    create_line_from_parameters(net, b1, b2, 1, 0.099, 0.156, 400, 0.457)
    create_load(net, b2, 20)
    runpp(net)

    bus_idx = 1
    calc_sc(net, case='max', branch_results=True, bus=bus_idx, use_pre_fault_voltage=True, inverse_y=inverse_y)

    assert np.allclose(net.res_bus_sc.loc[1].values, [4.79606369, 83.07025981, 0.47005260, 1.08109377], rtol=0,
                       atol=1e-5)

    res_line_sc = np.array([[4.79606369, 4.79601668, -68.32665507, 4.79606369, 111.67298852, 6.83166135, 10.76489439,
                             0., 0., 0.15348228, -10.72685098, 0., 0.]])
    assert np.allclose(net.res_line_sc, res_line_sc, rtol=0, atol=1e-6)


@pytest.mark.parametrize("inverse_y", (True, False), ids=("Inverse Y", "LU factorization"))
def test_return_all_currents(inverse_y):
    net = create_empty_network(sn_mva=1)
    b1 = create_bus(net, vn_kv=10.)
    b2 = create_bus(net, vn_kv=10.)
    create_ext_grid(net, b1, s_sc_max_mva=100., s_sc_min_mva=40., rx_min=0.1, rx_max=0.1)
    create_line_from_parameters(net, b1, b2, 1, 0.099, 0.156, 400, 0.457)
    create_load(net, b2, 20)
    runpp(net)

    bus_idx = [0, 1]

    # first test Type C:
    calc_sc(net, case='max', branch_results=True, bus=bus_idx, return_all_currents=True, use_pre_fault_voltage=True,
            inverse_y=inverse_y)
    res_line_sc = np.array([[0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0.],
                            [4.79606369, 4.79601668, -68.32665507, 4.79606369, 111.67298852, 6.83166135, 10.76489439, 0,
                             0, 0.15348228, -10.72685098, 0., 0.]])
    assert np.allclose(net.res_line_sc, res_line_sc, rtol=0, atol=1e-6)

    # test Type A:
    calc_sc(net, case='max', branch_results=True, return_all_currents=True, bus=bus_idx, use_pre_fault_voltage=False,
            inverse_y=inverse_y)
    res_line_sc = np.array([[0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0.],
                            [5.00936688, 5.00936688, -80.53631328, 5.00936688, 99.46368672, 7.45284566, 11.74387832, 0,
                             0, 0.16030835, -22.93615278, 0., 0.]])
    assert np.allclose(net.res_line_sc, res_line_sc, rtol=0, atol=1.5e-6)

    # several buses not implemented for Type C
    create_sgen(net, 1, 0)
    with pytest.raises(NotImplementedError):
        calc_sc(net, case='max', branch_results=True, bus=bus_idx, use_pre_fault_voltage=True, inverse_y=inverse_y)


def test_branch_all_currents_trafo():
    net = net_transformer()
    calc_sc(net, case='max', ip=True, ith=True, lv_tol_percent=10., branch_results=True, return_all_currents=True)

    assert (abs(net.res_trafo_sc.ikss_lv_ka.loc[(0, 0)] - 0.) < 1e-5)
    assert (abs(net.res_trafo_sc.ikss_lv_ka.loc[(0, 1)] - 0.) < 1e-5)
    assert (abs(net.res_trafo_sc.ikss_lv_ka.loc[(0, 2)] - 16.992258758) < 1e-5)

    assert (abs(net.res_trafo_sc.ikss_hv_ka.loc[(0, 0)] - 0.) < 1e-5)
    assert (abs(net.res_trafo_sc.ikss_hv_ka.loc[(0, 1)] - 0.) < 1e-5)
    assert (abs(net.res_trafo_sc.ikss_hv_ka.loc[(0, 2)] - 0.648795) < 1e-5)


def test_against_single_sc_results_line():
    net = three_bus_permuted_index()

    calc_sc(net, case="max", branch_results=True, return_all_currents=True)
    multi_results = net.res_line_sc.copy()

    for bus in net.bus.index:
        calc_sc(net, bus=bus, case="max", branch_results=True, return_all_currents=True)
        line_bus_indices = [(line, bus) for line in net.line.index]
        single_result = net.res_line_sc.ikss_ka.values
        multi_result = multi_results.ikss_ka.loc[line_bus_indices].values
        assert np.allclose(single_result, multi_result)


def test_against_single_sc_results_trafo():
    net = net_transformer()
    calc_sc(net, case="max", branch_results=True, return_all_currents=True, inverse_y=False)
    multi_results = net.res_trafo_sc.copy()

    for bus in net.bus.index[net.bus.in_service]:
        calc_sc(net, bus=bus, case="max", branch_results=True, return_all_currents=True, inverse_y=False)
        trafo_bus_indices = [(trafo, bus) for trafo in net.trafo.index]
        single_result_lv = net.res_trafo_sc.ikss_lv_ka.values
        multi_result_lv = multi_results.ikss_lv_ka.loc[trafo_bus_indices].values
        assert np.allclose(single_result_lv, multi_result_lv)

        single_result_hv = net.res_trafo_sc.ikss_hv_ka.values
        multi_result_hv = multi_results.ikss_hv_ka.loc[trafo_bus_indices].values
        assert np.allclose(single_result_hv, multi_result_hv)


def test_ward():
    net = create_empty_network(sn_mva=9)
    create_buses(net, 2, 110)
    create_ext_grid(net, 0, s_sc_max_mva=100, rx_max=0.1)
    create_line_from_parameters(net, 0, 1, 1, 0.5, 0.5, 0, 1000)
    create_ward(net, 1, 10, 5, 200, 100)
    calc_sc(net)
    ikss_ka = [1.209707, 1.209818]
    rk_ohm = [57.719840, 57.678686]
    xk_ohm = [-1.834709, -2.740132]
    assert np.allclose(net.res_bus_sc.ikss_ka, ikss_ka, atol=1e-6, rtol=0)
    assert np.allclose(net.res_bus_sc.rk_ohm, rk_ohm, atol=1e-6, rtol=0)
    assert np.allclose(net.res_bus_sc.xk_ohm, xk_ohm, atol=1e-6, rtol=0)


def test_xward():
    net = create_empty_network(sn_mva=4)
    create_buses(net, 2, 110)
    create_ext_grid(net, 0, s_sc_max_mva=100, rx_max=0.1)
    create_line_from_parameters(net, 0, 1, 1, 0.5, 0.5, 0, 1000)
    create_xward(net, 1, 10, 5, 200, 100, 3, 1, vm_pu=1.02)
    calc_sc(net)
    ikss_ka = [1.209707, 1.209818]
    rk_ohm = [57.719840, 57.678686]
    xk_ohm = [-1.834709, -2.740132]
    assert np.allclose(net.res_bus_sc.ikss_ka, ikss_ka, atol=1e-6, rtol=0)
    assert np.allclose(net.res_bus_sc.rk_ohm, rk_ohm, atol=1e-6, rtol=0)
    assert np.allclose(net.res_bus_sc.xk_ohm, xk_ohm, atol=1e-6, rtol=0)


A, B, P, X, Y = range(5)
# the current of a source of two_parts, 100 MVA at 110 kV with k = 1.2
I_SOURCE_KA = 1.2 * 100. / (np.sqrt(3) * 110.)


def two_parts(sources=(P,), between=None):
    """110 kV: an external grid at A with lines A-B and B-P, another at X with a line X-Y, and current sources."""
    net = create_empty_network(sn_mva=100)
    create_buses(net, 5, 110.)
    for bus in (A, X):
        create_ext_grid(net, bus, s_sc_max_mva=np.sqrt(3) * 110. * 10., rx_max=0.1, x0x_max=1., r0x0_max=0.1)

    def line(from_bus, to_bus, **kwargs):
        return create_line_from_parameters(net, from_bus, to_bus, 1., r_ohm_per_km=2., x_ohm_per_km=8.,
                                           c_nf_per_km=0., max_i_ka=1., r0_ohm_per_km=6., x0_ohm_per_km=24.,
                                           c0_nf_per_km=0., **kwargs)

    line(A, B), line(B, P), line(X, Y)
    for bus in sources:
        create_sgen(net, bus, p_mw=0., sn_mva=100., k=1.2, current_source=True)
    if between in ("closed switch", "open switch"):
        create_switch(net, P, X, et="b", closed=between == "closed switch")
    elif between in ("closed switch with impedance", "open switch with impedance"):
        create_switch(net, P, X, et="b", closed=between.startswith("closed"), z_ohm=1.)
    elif between == "line":
        line(P, X)
    elif between == "line open at one end":
        create_switch(net, X, line(P, X), et="l", closed=False)
    elif between == "line out of service":
        line(P, X, in_service=False)
    elif between == "trafo out of service":
        create_transformer_from_parameters(net, P, X, 100., 110., 110., 0.5, 10., 0., 0., vector_group="Dyn",
                                           vk0_percent=10., vkr0_percent=0.5, mag0_percent=100., mag0_rx=0.,
                                           si0_hv_partial=0.9, in_service=False)
    return net


def branch_currents(net, bus, fault="3ph", **kwargs):
    calc_sc(net, bus=bus, fault=fault, case="max", ip=True, ith=True, branch_results=True, **kwargs)
    return net


def assert_branches_equal(net, expected):
    for table in ("res_line_sc", "res_trafo_sc", "res_switch_sc"):
        pd.testing.assert_frame_equal(net[table], expected[table], rtol=1e-9, atol=1e-9)


@pytest.mark.parametrize("return_all_currents", (True, False))
@pytest.mark.parametrize("inverse_y", (True, False), ids=("Inverse Y", "LU factorization"))
@pytest.mark.parametrize("between", (None, "open switch", "open switch with impedance", "line open at one end",
                                     "line out of service", "trafo out of service"))
@pytest.mark.parametrize("fault", ("3ph", "2ph", "1ph"))
def test_a_current_source_gives_no_current_in_branches_not_joined_to_the_fault(fault, between, inverse_y,
                                                                               return_all_currents):
    kwargs = {"fault": fault, "inverse_y": inverse_y, "return_all_currents": return_all_currents}
    net = branch_currents(two_parts(between=between), [Y], **kwargs)
    lines = net.res_line_sc
    assert (lines[["ikss_ka", "ikss_from_ka", "ikss_to_ka", "ip_ka"]].values[:2] == 0.).all()
    if fault == "3ph":
        assert (lines.ith_ka.values[:2] == 0.).all()
        assert np.allclose(lines[["vm_from_pu", "vm_to_pu"]].values[:2], 1.1, rtol=1e-9, atol=0)
        z_grid = 1.1 * 110. / (np.sqrt(3) * 10.) * (0.1 + 1j) / abs(0.1 + 1j)
        ikss_ka = 1.1 * 110. / (np.sqrt(3) * abs(z_grid + 2. + 8.j))
        assert np.isclose(lines.ikss_ka.values[2], ikss_ka, rtol=1e-9, atol=0)
        assert np.isclose(net.res_bus_sc.ikss_ka.at[Y], ikss_ka, rtol=1e-9, atol=0)
    assert_branches_equal(net, branch_currents(two_parts(sources=(), between=between), [Y], **kwargs))


@pytest.mark.parametrize("inverse_y", (True, False), ids=("Inverse Y", "LU factorization"))
@pytest.mark.parametrize("between", (None, "open switch", "line open at one end"))
@pytest.mark.parametrize("fault", ("3ph", "2ph", "1ph"))
def test_each_fault_sees_the_current_sources_of_its_own_part(fault, between, inverse_y):
    kwargs = {"fault": fault, "inverse_y": inverse_y}
    every = branch_currents(two_parts((P, X), between), [A, Y], return_all_currents=True, **kwargs)
    for bus, own in ((A, P), (Y, X)):
        for return_all_currents in (True, False):
            net, expected = (branch_currents(two_parts(sources, between), [bus], **kwargs,
                                             return_all_currents=return_all_currents) for sources in ((P, X), (own,)))
            assert_branches_equal(net, expected)
            if return_all_currents:
                pd.testing.assert_frame_equal(every.res_line_sc.xs(bus, level="bus"),
                                              expected.res_line_sc.xs(bus, level="bus"), rtol=1e-9, atol=1e-9)
    # the fault at A takes the whole current of its own source through A-B and B-P
    assert np.allclose(every.res_line_sc.ikss_ka.loc[[(0, A), (1, A)]], I_SOURCE_KA, rtol=1e-9, atol=0)


@pytest.mark.parametrize("fault", ("3ph", "2ph", "1ph"))
def test_the_largest_branch_current_takes_no_source_of_another_part(fault):
    # over faults of one part only, and over every fault
    for buses in ([X, Y], [A, B, P, X, Y]):
        net = branch_currents(two_parts(), buses, fault)
        every = branch_currents(two_parts(), buses, fault, return_all_currents=True)
        largest = every.res_line_sc.groupby(level="line").max()
        for column in ("ikss_ka", "ip_ka") + (("ith_ka", "vm_from_pu", "vm_to_pu") if fault == "3ph" else ()):
            assert np.allclose(net.res_line_sc[column], largest[column], rtol=1e-9, atol=0)
        assert (net.res_line_sc.ikss_ka.values[:2] == 0.).all() == (A not in buses)
        if fault == "3ph":
            # no fault of its own part lifts a voltage above the equivalent voltage source's
            assert net.res_line_sc[["vm_from_pu", "vm_to_pu"]].values.max() <= 1.1 * (1 + 1e-9)


@pytest.mark.parametrize("inverse_y", (True, False), ids=("Inverse Y", "LU factorization"))
@pytest.mark.parametrize("between", ("line", "closed switch", "closed switch with impedance"))
@pytest.mark.parametrize("fault", ("3ph", "2ph", "1ph"))
def test_a_current_source_reaches_the_fault_through_what_joins_them(fault, between, inverse_y):
    net = two_parts((Y,), between)
    net.ext_grid.loc[1, "in_service"] = False
    branch_currents(net, [A], fault, inverse_y=inverse_y)
    assert np.allclose(net.res_line_sc.ikss_ka, I_SOURCE_KA, rtol=1e-9, atol=0)
    if between == "closed switch with impedance":
        assert np.allclose(net.res_switch_sc.ikss_ka, I_SOURCE_KA, rtol=1e-9, atol=0)


@pytest.mark.parametrize("return_all_currents", (True, False))
@pytest.mark.parametrize("sources, searches", (((), 0), ((P, Y), 1)))
def test_the_parts_are_searched_once_and_only_with_current_sources(sources, searches, return_all_currents,
                                                                   monkeypatch):
    found = []
    search = currents.connected_components
    monkeypatch.setattr(currents, "connected_components", lambda *a, **kw: found.append(1) or search(*a, **kw))
    monkeypatch.setattr(currents, "BRANCH_RESULTS_ENTRIES", 1)  # with return_all_currents, a group per fault
    branch_currents(two_parts(sources), None, return_all_currents=return_all_currents)
    assert len(found) == searches


def five_voltage_levels():
    """
    220/110/20/10/0.4 kV, a line at each level (its index the level's), and current sources at the ends of the
    20, 10 and 0.4 kV lines: grid - line 0 - trafo - line 1 - trafo3w - line 2 (20 kV) - trafo - line 4 (0.4 kV),
    and from the trafo3w's lv side line 3 (10 kV).
    """
    net = create_empty_network(sn_mva=100)
    levels = (220., 110., 20., 10., 0.4)
    start, end = (create_buses(net, 5, levels) for _ in range(2))
    create_ext_grid(net, start[0], s_sc_max_mva=5000., rx_max=0.1, x0x_max=1., r0x0_max=0.1)
    for level, vn_kv in enumerate(levels):
        z_ohm = 0.02 * vn_kv ** 2 / 100.
        create_line_from_parameters(net, start[level], end[level], 1., r_ohm_per_km=z_ohm, x_ohm_per_km=4. * z_ohm,
                                    c_nf_per_km=0., max_i_ka=1., r0_ohm_per_km=3. * z_ohm,
                                    x0_ohm_per_km=12. * z_ohm, c0_nf_per_km=0.)
    for hv, lv, sn_mva in ((0, 1, 100.), (2, 4, 2.)):
        create_transformer_from_parameters(net, end[hv], start[lv], sn_mva, levels[hv], levels[lv], 0.5, 10., 0., 0.,
                                           vector_group="Dyn", vk0_percent=10., vkr0_percent=0.5, mag0_percent=100.,
                                           mag0_rx=0., si0_hv_partial=0.9)
    create_transformer3w_from_parameters(net, end[1], start[2], start[3], 110., 20., 10., 60., 40., 20., 10., 11., 12.,
                                         0.5, 0.5, 0.5, 0., 0., vector_group="YNyd", vk0_hv_percent=10.,
                                         vk0_mv_percent=11., vk0_lv_percent=12., vkr0_hv_percent=0.5,
                                         vkr0_mv_percent=0.5, vkr0_lv_percent=0.5)
    for level, sn_mva in ((2, 20.), (3, 10.), (4, 1.)):
        create_sgen(net, end[level], p_mw=0., sn_mva=sn_mva, k=1.2, current_source=True)
    return net


@pytest.mark.parametrize("return_all_currents", (True, False))
@pytest.mark.parametrize("fault", ("3ph", "2ph", "1ph"))
def test_branch_currents_do_not_depend_on_inverse_y_at_any_voltage_level(fault, return_all_currents):
    buses = five_voltage_levels().bus.index
    for bus in [buses] if return_all_currents else [buses] + [[bus] for bus in buses]:
        inverse, factorized = (branch_currents(five_voltage_levels(), bus, fault, inverse_y=inverse_y,
                                               return_all_currents=return_all_currents) for inverse_y in (True, False))
        for table in ("res_bus_sc", "res_line_sc", "res_trafo_sc", "res_trafo3w_sc"):
            assert len(inverse[table])
            pd.testing.assert_frame_equal(inverse[table], factorized[table], rtol=1e-9, atol=1e-9)


@pytest.mark.parametrize("inverse_y", (True, False), ids=("Inverse Y", "LU factorization"))
@pytest.mark.parametrize("fault", ("3ph", "2ph", "1ph"))
def test_a_current_sources_current_at_every_voltage_level(fault, inverse_y):
    net = five_voltage_levels()
    net.sgen["current_angle_degree"] = -80.  # the sources in phase: their currents add up
    branch_currents(net, [0], fault, inverse_y=inverse_y)
    # the grid's bus faulted: every source's 1.2 sn_mva flows up to it, and nothing else
    through_mva = 1.2 * np.array([31., 31., 21., 10., 1.])
    ikss_ka = through_mva / (np.sqrt(3) * np.array([220., 110., 20., 10., 0.4]))
    assert np.allclose(net.res_line_sc.ikss_ka, ikss_ka, rtol=1e-9, atol=0)
    assert np.allclose(net.res_line_sc.ip_ka, np.sqrt(2) * ikss_ka, rtol=1e-9, atol=0)
    trafo_ka = np.array([[31. / 220., 31. / 110.], [1. / 20., 1. / 0.4]]) * 1.2 / np.sqrt(3)
    assert np.allclose(net.res_trafo_sc[["ikss_hv_ka", "ikss_lv_ka"]], trafo_ka, rtol=1e-9, atol=0)
    trafo3w_ka = np.array([31. / 110., 21. / 20., 10. / 10.]) * 1.2 / np.sqrt(3)
    assert np.allclose(net.res_trafo3w_sc[["ikss_hv_ka", "ikss_mv_ka", "ikss_lv_ka"]], trafo3w_ka, rtol=1e-9, atol=0)


@pytest.mark.parametrize("fault", ("3ph", "2ph"))
def test_the_thermal_current_of_each_branch_end_is_on_its_own_base(fault):
    # no result table gives a transformer's: it is read in the ppc
    net = branch_currents(five_voltage_levels(), [9], fault)
    branch = net._ppc["branch"].real
    ratio = np.sqrt(net._ppc["bus"][net._pd2ppc_lookups["bus"][9], M] + 1)
    for ith, ikss in ((ITH_F, IKSS_F), (ITH_T, IKSS_T)):
        assert (branch[:, ikss] > 0).any()
        assert np.allclose(branch[:, ith], ratio * branch[:, ikss], rtol=1e-9, atol=1e-12)


def create_asymmetric_impedance(net, from_bus, to_bus):
    """An impedance of unequal directions, on 100 MVA: the network's impedance matrix is not symmetric with it."""
    create_impedance(net, from_bus, to_bus, rft_pu=0.02, xft_pu=0.2, rtf_pu=0.05, xtf_pu=0.35, sn_mva=100.,
                     rft0_pu=0.06, xft0_pu=0.6, rtf0_pu=0.15, xtf0_pu=1., gf0_pu=0., bf0_pu=0., gt0_pu=0., bt0_pu=0.)


@pytest.mark.parametrize("inverse_y", (True, False), ids=("Inverse Y", "LU factorization"))
@pytest.mark.parametrize("fault", ("3ph", "2ph", "1ph"))
def test_a_current_source_behind_an_asymmetric_impedance(fault, inverse_y):
    # the line A-B and an impedance B-P, with the source at P: dV = z_tf I at its to end, dV / z_ft at its from end
    net = two_parts()
    net.line.loc[1, "in_service"] = False
    create_asymmetric_impedance(net, B, P)
    branch_currents(net, [A], fault, inverse_y=inverse_y)
    ikss_ka = I_SOURCE_KA * abs(0.05 + 0.35j) / abs(0.02 + 0.2j)
    assert np.isclose(net.res_line_sc.ikss_ka.at[0], ikss_ka, rtol=1e-9, atol=0)


@pytest.mark.parametrize("return_all_currents", (True, False))
@pytest.mark.parametrize("fault", ("3ph", "2ph", "1ph"))
def test_branch_currents_do_not_depend_on_inverse_y_with_asymmetric_impedances(fault, return_all_currents):
    nets = []
    for inverse_y in (True, False):
        net = five_voltage_levels()
        for level in (1, 2, 3):
            create_asymmetric_impedance(net, net.line.from_bus.at[level], net.line.to_bus.at[level])
        nets.append(branch_currents(net, None, fault, inverse_y=inverse_y, return_all_currents=return_all_currents))
    for table in ("res_bus_sc", "res_line_sc", "res_trafo_sc", "res_trafo3w_sc"):
        assert np.nanmax(nets[0][table].values) > 0
        pd.testing.assert_frame_equal(nets[0][table], nets[1][table], rtol=1e-9, atol=1e-9)


def impedance_switches(count, other):
    """
    A 110 kV grid, a YNyn transformer to 20 kV and a chain of count closed bus-bus switches with z_ohm at its lv bus,
    with: a line from the chain's end with a switch there, and a parallel line from the lv bus open at their common
    end ("line"); a switch at the transformer's lv side ("trafo"); a bus-bus switch without impedance at the chain's
    end, no branch in the network but the transformer ("fused"); nothing more ("alone").
    """
    net = create_empty_network()
    hv, lv = create_bus(net, 110), create_bus(net, 20)
    create_ext_grid(net, hv, s_sc_max_mva=1000, s_sc_min_mva=800, rx_max=0.1, rx_min=0.1, x0x_max=1, x0x_min=1,
                    r0x0_max=0.1, r0x0_min=0.1)
    trafo = create_transformer_from_parameters(net, hv, lv, 40, 110, 20, 0.3, 12, 0, 0, vector_group="YNyn",
                                               vk0_percent=12, vkr0_percent=0.3, mag0_percent=100, mag0_rx=0,
                                               si0_hv_partial=0.9)
    end = lv
    for z_ohm in (0.1, 0.2)[:count]:
        bus = create_bus(net, 20)
        create_switch(net, end, bus, "b", z_ohm=z_ohm)
        end = bus
    if other == "line":
        far = create_bus(net, 20)
        data = dict(length_km=2, r_ohm_per_km=0.1, x_ohm_per_km=0.3, c_nf_per_km=0, max_i_ka=1, r0_ohm_per_km=0.3,
                    x0_ohm_per_km=0.9, c0_nf_per_km=0, endtemp_degree=80)
        create_switch(net, end, create_line_from_parameters(net, end, far, **data), "l")
        create_switch(net, far, create_line_from_parameters(net, lv, far, **data), "l", closed=False)
    elif other == "trafo":
        create_switch(net, lv, trafo, "t")
    elif other == "fused":
        create_switch(net, end, create_bus(net, 20), "b")
    return net


@pytest.mark.parametrize("case", ("max", "min"))
@pytest.mark.parametrize("fault", ("3ph", "2ph", "1ph"))
@pytest.mark.parametrize("other", ("line", "trafo", "fused", "alone"))
@pytest.mark.parametrize("count", (1, 2))
def test_switches_with_impedance_give_each_switch_its_current_for_every_fault(count, other, fault, case):
    """
    With return_all_currents, each switch's current for each faulted bus is the one the fault at that bus alone gives
    it: of its own branch with z_ohm, of its line or transformer at its bus, 0 open, NaN where its buses are one.
    """
    net = impedance_switches(count, other)
    calc_sc(net, fault=fault, case=case, branch_results=True, return_all_currents=True)
    expected = {}
    for bus in net.bus.index:
        alone = impedance_switches(count, other)
        calc_sc(alone, bus=bus, fault=fault, case=case, branch_results=True)
        expected[bus] = alone.res_switch_sc.ikss_ka
    expected = pd.concat(expected, names=["bus", "switch"]).swaplevel().sort_index()
    found = net.res_switch_sc.ikss_ka.sort_index()
    assert found.index.equals(expected.index)
    assert found.loc[:count - 1].max() > 0
    np.testing.assert_allclose(found.values, expected.values, rtol=1e-9, atol=1e-9)


@pytest.mark.parametrize("branches", (False, True))
def test_a_switch_whose_buses_are_one_is_not_computed_and_named(branches, caplog):
    net = impedance_switches(1, "fused")
    options = {"branches": {"switch": list(net.switch.index)}} if branches else {}
    with caplog.at_level(logging.WARNING, logger="pandapower.shortcircuit.results"):
        calc_sc(net, branch_results=True, return_all_currents=True, **options)
    assert net.res_switch_sc.ikss_ka.loc[1].isna().all()
    assert net.res_switch_sc.ikss_ka.loc[0].max() > 0
    assert [r.getMessage() for r in caplog.records if r.name == "pandapower.shortcircuit.results"] == [
        "switch results not computed: switch 1 (a bus-bus switch without impedance joins its buses into one: its "
        "current is not separable)"]


# each switch of switches_at_every_end on a line or transformer: (result table, its element, the column of its end)
SWITCH_ENDS = {
    0: ("res_trafo_sc", 0, "ikss_hv_ka"), 1: ("res_trafo_sc", 0, "ikss_lv_ka"),
    2: ("res_line_sc", 0, "ikss_from_ka"), 3: ("res_line_sc", 0, "ikss_to_ka"),
    4: ("res_line_sc", 1, "ikss_from_ka"),
    6: ("res_trafo3w_sc", 0, "ikss_hv_ka"), 7: ("res_trafo3w_sc", 0, "ikss_mv_ka"),
    8: ("res_trafo3w_sc", 0, "ikss_lv_ka"),
}
OPEN_SWITCHES = [5, 9]
FUSED_SWITCH = 10


def switches_at_every_end():
    """
    A 110 kV grid with a 110/20 kV and a 110/30/10 kV transformer and two parallel 20 kV lines, a switch at every end
    of each (SWITCH_ENDS), the second line's open at its far end; at the lines' far bus, an open, a fused and a
    z_ohm bus-bus switch.
    """
    net = create_empty_network()
    hv, lv, far, mv3, lv3 = (create_bus(net, vn_kv) for vn_kv in (110, 20, 20, 30, 10))
    create_ext_grid(net, hv, s_sc_max_mva=1000, s_sc_min_mva=800, rx_max=0.1, rx_min=0.1, x0x_max=1, x0x_min=1,
                    r0x0_max=0.1, r0x0_min=0.1)
    trafo = create_transformer_from_parameters(net, hv, lv, 40, 110, 20, 0.3, 12, 0, 0, vector_group="YNyn",
                                               vk0_percent=12, vkr0_percent=0.3, mag0_percent=100, mag0_rx=0,
                                               si0_hv_partial=0.9)
    lines = [create_line_from_parameters(net, lv, far, length_km=10, r_ohm_per_km=0.1, x_ohm_per_km=0.3,
                                         c_nf_per_km=250, max_i_ka=1, r0_ohm_per_km=0.3, x0_ohm_per_km=0.9,
                                         c0_nf_per_km=200, endtemp_degree=80) for _ in range(2)]
    trafo3w = create_transformer3w_from_parameters(
        net, hv, mv3, lv3, 110, 30, 10, 60, 40, 20, 10, 11, 12, 0.3, 0.3, 0.3, 0, 0, vector_group="YNynyn",
        vk0_hv_percent=10, vk0_mv_percent=11, vk0_lv_percent=12, vkr0_hv_percent=0.3, vkr0_mv_percent=0.3,
        vkr0_lv_percent=0.3)
    for bus in (hv, lv):
        create_switch(net, bus, trafo, "t")
    for line, closed in zip(lines, (True, False)):
        create_switch(net, lv, line, "l")
        create_switch(net, far, line, "l", closed=closed)
    for bus in (hv, mv3, lv3):
        create_switch(net, bus, trafo3w, "t3")
    create_switch(net, far, create_bus(net, 20), "b", closed=False)
    create_switch(net, far, create_bus(net, 20), "b")
    create_switch(net, far, create_bus(net, 20), "b", z_ohm=0.1)
    return net


def assert_each_switch_has_its_own_end(net):
    found = net.res_switch_sc.ikss_ka
    for switch, (table, element, column) in SWITCH_ENDS.items():
        np.testing.assert_allclose(found.loc[switch], net[table][column].loc[element], rtol=1e-9, atol=1e-9)
        assert found.loc[switch].max() > 0 or switch == 4  # the open line carries its charging alone, if any
    assert np.all(net.res_switch_sc.loc[OPEN_SWITCHES] == 0)
    assert net.res_switch_sc.loc[FUSED_SWITCH].isna().all().all()


@pytest.mark.parametrize("case", ("max", "min"))
@pytest.mark.parametrize("fault", ("3ph", "2ph", "1ph"))
def test_each_switch_gives_the_current_at_its_own_end_with_and_without_branches(fault, case):
    """Every column of res_switch_sc, and ikss_ka that of the switch's end in its element's own table."""
    every, chosen = switches_at_every_end(), switches_at_every_end()
    supplied = every.bus.index.drop(every.switch.element.at[9])  # the bus behind the open bus-bus switch has no fault
    options = dict(bus=supplied, fault=fault, case=case, branch_results=True, return_all_currents=True)
    if fault != "2ph":
        options.update(ip=True, ith=True)
    calc_sc(every, **options)
    calc_sc(chosen, branches={table: list(every[table].index) for table in ("line", "trafo", "trafo3w", "switch")},
            **options)
    assert_each_switch_has_its_own_end(every)
    assert_each_switch_has_its_own_end(chosen)
    pd.testing.assert_frame_equal(chosen.res_switch_sc, every.res_switch_sc, rtol=1e-9, atol=1e-9)

    # some switches alone, in another order and without their elements
    some = switches_at_every_end()
    calc_sc(some, branches={"switch": [8, 1, 5, 3]}, **options)
    assert list(some.res_switch_sc.index.unique("switch")) == [8, 1, 5, 3]
    pd.testing.assert_frame_equal(some.res_switch_sc, every.res_switch_sc.loc[some.res_switch_sc.index], rtol=1e-9,
                                  atol=1e-9)


@pytest.mark.parametrize("case, hv_ka, lv_ka", (("max", 1.4354, 7.8946), ("min", 1.2357, 6.7963)))
@pytest.mark.parametrize("branches", (None, {"switch": [0, 1]}))
def test_a_trafo_switch_does_not_give_the_other_windings_current(branches, case, hv_ka, lv_ka):
    net, alone = switches_at_every_end(), switches_at_every_end()
    calc_sc(net, case=case, branch_results=True, return_all_currents=True, branches=branches)
    calc_sc(alone, bus=1, case=case, branch_results=True)
    found = net.res_switch_sc.ikss_ka.loc[[(0, 1), (1, 1)]].values
    np.testing.assert_allclose(found, [hv_ka, lv_ka], atol=5e-5)
    np.testing.assert_allclose(found, alone.res_switch_sc.ikss_ka.loc[[0, 1]].values, rtol=1e-9)


@pytest.mark.parametrize("case", ("max", "min"))
@pytest.mark.parametrize("chosen", (False, True))
def test_a_line_switch_gives_its_own_end_where_the_line_charges(chosen, case):
    """use_pre_fault_voltage keeps the lines' capacitance: the two ends of a line carry different currents."""
    net = switches_at_every_end()
    runpp(net)
    branches = {table: list(net[table].index) for table in ("line", "trafo", "trafo3w", "switch")} if chosen else None
    calc_sc(net, case=case, use_pre_fault_voltage=True, branch_results=True, return_all_currents=True,
            branches=branches)
    line = net.res_line_sc.loc[(0, 2)]
    assert abs(line.ikss_from_ka - line.ikss_to_ka) > 1e-3
    assert net.res_switch_sc.ikss_ka.at[(4, 2)] > 1e-3  # the charging of the line open at its far end
    assert_each_switch_has_its_own_end(net)


if __name__ == '__main__':
    pytest.main([__file__, "-xs"])
