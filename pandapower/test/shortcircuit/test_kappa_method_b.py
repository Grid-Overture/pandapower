# -*- coding: utf-8 -*-

# Copyright (c) 2016-2026 by University of Kassel and Fraunhofer Institute for Energy Economics
# and Energy System Technology (IEE), Kassel. All rights reserved.

"""
When kappa of method B takes the factor 1.15 with topology "auto". IEC 60909-0:2016, 8.1.2 b): "As long as R/X remains
smaller than 0,3 in all branches which carry a short-circuit current, it is not necessary to use the factor 1,15. It
is also not necessary for the product 1,15⋅κ to exceed 1,8 in low-voltage networks or to exceed 2,0 in high-voltage
networks."
"""

import networkx as nx
import numpy as np
import pytest

from pandapower.create import create_empty_network, create_bus, create_ext_grid, create_gen, create_motor, \
    create_sgen, create_load, create_ward, create_line_from_parameters, create_transformer_from_parameters
from pandapower.run import runpp
from pandapower.shortcircuit import kappa as kappa_module
from pandapower.shortcircuit.calc_sc import calc_sc
from pandapower.shortcircuit.kappa import _fault_branches, _is_resistive, nxgraph_from_ppc
from pandapower.pypower.idx_bus import GS, BS
from pandapower.test.shortcircuit.reference_cases import LV_TOL_PERCENT, load_network, locations


def network(n_buses, sn_mva=1., vn_kv=10.):
    net = create_empty_network(sn_mva=sn_mva)
    for _ in range(n_buses):
        create_bus(net, vn_kv)
    return net


def grid(net, bus, s_mva, rx):
    create_ext_grid(net, bus, s_sc_max_mva=s_mva, s_sc_min_mva=s_mva, rx_max=rx, rx_min=rx)


def line(net, f, t, r, x):
    create_line_from_parameters(net, f, t, 1., r_ohm_per_km=r, x_ohm_per_km=x, c_nf_per_km=0., max_i_ka=1.)


def factor(net, **options):
    """Whether each bus has the factor: its kappa over formula (57) of its Rk/Xk. No kappa here reaches the limit."""
    calc_sc(net, ip=True, ith=True, kappa_method="B", **options)
    res = net.res_bus_sc
    kappa = res.ip_ka / (np.sqrt(2) * res.ikss_ka)
    ratio = (kappa / (1.02 + 0.98 * np.exp(-3 * res.rk_ohm / res.xk_ohm))).values
    assert np.all(np.isclose(ratio, 1., rtol=1e-9) | np.isclose(ratio, 1.15, rtol=1e-9))
    return ratio > 1.1


def test_tr_60909_4_clause_5_4():
    """
    IEC TR 60909-4:2021, 5.4.1.2, F1: "Because the R/X-ratio of ZT2K + ZL1 + ZL2 is higher than 0,3, it is necessary to
    introduce the factor 1,15 in method b)", ip = 81,35 kA. That of the parallel branch, T1, is 0.267.
    """
    net = load_network("tr60909-4-clause-3", "max")
    calc_sc(net, ip=True, kappa_method="B", lv_tol_percent=LV_TOL_PERCENT)
    assert np.isclose(net.res_bus_sc.ip_ka.at[locations(net)["F1"]], 81.35, rtol=0, atol=0.005)


@pytest.mark.parametrize("case, expected", [("ieee9", False), ("ieee14", True)])
def test_ieee_networks(case, expected):
    # every branch of ieee9 has R/X < 0.3; the lines of ieee14 reach 1.1, in the meshes that feed every bus
    net = load_network(case, "max")
    calc_sc(net, ip=True, kappa_method="B", lv_tol_percent=LV_TOL_PERCENT)
    res = net.res_bus_sc
    kappa = 1.02 + 0.98 * np.exp(-3 * res.rk_ohm / res.xk_ohm)
    if expected:
        kappa = np.minimum(1.15 * kappa, np.where(net.bus.vn_kv <= 1, 1.8, 2.))
    assert np.allclose(res.ip_ka, kappa * np.sqrt(2) * res.ikss_ka, rtol=1e-9, atol=0)


@pytest.mark.parametrize("rx, expected", [
    ((0.2, 0.2), False), ((0.29, 0.29), False), ((0.2, 0.4), True), ((0.4, 0.2), True), ((0.4, 0.4), True)])
def test_one_branch_is_enough(rx, expected):
    # a fault at bus 2, fed over two branches: each a grid and its line, of the same R/X
    net = network(3)
    for bus, rx_branch in enumerate(rx):
        grid(net, bus, 100., rx_branch)
        line(net, bus, 2, rx_branch, 1.)
    assert factor(net)[2] == expected
    assert not factor(net, topology="radial").any()
    assert factor(net, topology="meshed").all()


@pytest.mark.parametrize("sn_mva", (0.1, 1., 34., 1000.))
@pytest.mark.parametrize("s_mva, expected", [(50., False), (5000., True)])
def test_no_dependence_on_sn_mva(s_mva, expected, sn_mva):
    # the lines' R/X is 0.6; in series with a grid of R/X 0.1 and 50 MVA (2.2 ohm), 0.26
    net = network(3, sn_mva)
    for bus in (0, 1):
        grid(net, bus, s_mva, 0.1)
        line(net, bus, 2, 0.6, 1.)
    assert factor(net)[2] == expected


@pytest.mark.parametrize("r", [(0.1, 1.), (1., 0.1)])
def test_each_parallel_line_is_a_branch(r):
    net = network(2)
    grid(net, 0, 5000., 0.1)
    for r_line in r:
        line(net, 0, 1, r_line, 1.)
    assert factor(net).tolist() == [False, True]


@pytest.mark.parametrize("source", ("motor", "async", "gen"))
def test_every_source_feeds(source):
    # bus 1: a grid over a line of R/X 1, and a machine at the bus. Bus 0 has the line in series with the machine
    net = network(2)
    grid(net, 0, 500., 0.1)
    line(net, 0, 1, 1., 1.)
    if source == "motor":
        create_motor(net, 1, pn_mech_mw=5., cos_phi=0.88, cos_phi_n=0.88, efficiency_n_percent=97.5, vn_kv=10., rx=0.1,
                     lrc_pu=5.)
    elif source == "async":
        create_sgen(net, 1, p_mw=0., sn_mva=5., generator_type="async", current_source=False, rx=0.1, lrc_pu=5.)
    else:
        create_gen(net, 1, p_mw=0., vn_kv=10., sn_mva=5., xdss_pu=0.2, rdss_ohm=0.1, cos_phi=0.8)
    assert factor(net)[1]


def test_radial_network_has_no_factor():
    net = network(4)
    grid(net, 0, 500., 0.4)
    for bus in range(3):
        line(net, bus, bus + 1, 1., 1.)
    assert not factor(net).any()


@pytest.mark.parametrize("sn_mva", (1., 34.))
@pytest.mark.parametrize("bus", (0, 1, 2))
@pytest.mark.parametrize("elements", [("load",), ("sgen",), ("load", "sgen"), ("load", "load")])
def test_power_before_the_fault_feeds_nothing(elements, bus, sn_mva):
    # a radial network whose loads and sgens are admittances to earth (use_pre_fault_voltage)
    net = network(3, sn_mva)
    grid(net, 0, 500., 0.1)
    line(net, 0, 1, 0.1, 1.)
    line(net, 1, 2, 0.1, 1.)
    for element in elements:
        if element == "load":
            create_load(net, bus, 2., 0.6)
        else:
            create_sgen(net, bus, 1., 0.2, sn_mva=2., k=1.2, kappa=1.3)
    runpp(net)
    for faulted in net.bus.index:
        ip = []
        for topology in ("radial", "auto"):
            calc_sc(net, bus=faulted, ip=True, kappa_method="B", topology=topology, use_pre_fault_voltage=True)
            ip.append(net.res_bus_sc.ip_ka.at[faulted])
        assert np.isclose(ip[1], ip[0], rtol=1e-12, atol=0)


def test_a_load_leaves_the_sources_of_its_bus():
    # bus 1 is fed over a line of R/X 1 and by a motor, with a load at the same bus
    net = network(2)
    grid(net, 0, 500., 0.1)
    line(net, 0, 1, 1., 1.)
    create_motor(net, 1, pn_mech_mw=5., cos_phi=0.88, cos_phi_n=0.88, efficiency_n_percent=97.5, vn_kv=10., rx=0.1,
                 lrc_pu=5.)
    create_load(net, 1, 2., 0.6)
    runpp(net)
    assert factor(net, use_pre_fault_voltage=True)[1]


def test_a_ward_is_a_source():
    # the network equivalent it is, as in the breaking current (breaking.py)
    net = network(2)
    grid(net, 0, 500., 0.1)
    line(net, 0, 1, 1., 1.)
    create_ward(net, 1, 0., 0., pz_mw=2., qz_mvar=-20.)
    assert factor(net)[1]


def test_a_mesh_beyond_the_fault_carries_nothing():
    # grid - 0 - 1, and a ring 1 - 2 - 3 behind bus 1: only the faults in the ring are fed over its branches
    net = network(4)
    grid(net, 0, 500., 0.1)
    for f, t in ((0, 1), (1, 2), (2, 3), (3, 1)):
        line(net, f, t, 1., 1.)
    assert factor(net).tolist() == [False, False, True, True]


@pytest.mark.parametrize("vn_kv", (0.4, 10.))
def test_the_limit_is_of_the_product(vn_kv):
    # R/X 0.02: formula (57) gives 1.943, more than 1.8, with one source and with two, all of R/X < 0.3
    net = network(2, vn_kv=vn_kv)
    grid(net, 0, 20., 0.02)
    grid(net, 1, 20., 0.02)
    line(net, 0, 1, 0.0002, 0.01)
    assert not factor(net).any()
    net.ext_grid.loc[1, "in_service"] = False
    assert not factor(net).any()
    calc_sc(net, ip=True, kappa_method="B", topology="meshed")
    kappa = net.res_bus_sc.ip_ka / (np.sqrt(2) * net.res_bus_sc.ikss_ka)
    assert np.allclose(kappa, 1.8 if vn_kv == 0.4 else 2., rtol=1e-9, atol=0)


@pytest.mark.parametrize("case", ("max", "min"))
def test_a_bus_without_a_source_is_not_computed(case):
    net = network(5)
    grid(net, 0, 500., 0.1)
    line(net, 0, 1, 1., 1.)
    line(net, 0, 1, 1., 1.)
    line(net, 2, 3, 1., 1.)
    net.line["endtemp_degree"] = 80.
    calc_sc(net, case=case, ip=True, ith=True, kappa_method="B")
    assert np.isfinite(net.res_bus_sc.ip_ka.values[:2]).all()
    assert net.res_bus_sc.loc[2:, ["ikss_ka", "ip_ka", "ith_ka"]].isna().all(axis=None)


@pytest.mark.parametrize("r, x, expected", [
    (0.29, 1., False), (0.3, 1., True), (0.1, 0., True), (0., 0., False), (0.1, -1., False), (0., 1., False)])
def test_ratio_of_a_branch(r, x, expected):
    assert _is_resistive(complex(r, x)) == expected


@pytest.mark.parametrize("x", (0., -1.))
def test_branch_without_inductance(x):
    # two parallel branches, one of X = 0 (a resistance) or X < 0
    net = network(2)
    grid(net, 0, 500., 0.1)
    line(net, 0, 1, 0.1, 1.)
    line(net, 0, 1, 0.1, x)
    calc_sc(net, ip=True, ith=True, kappa_method="B")
    assert np.isfinite(net.res_bus_sc.ip_ka).all()


def branches(edges, stars=()):
    """The branches of a fault at bus 0 of a graph of edges (from, to, z), sorted."""
    mg = nx.MultiGraph()
    mg.add_nodes_from((0, "earth"))
    mg.add_edges_from((f, t, {"z": z}) for f, t, z in edges)
    graph = nx.Graph(mg)
    found = _fault_branches(mg, graph, 0, set(stars))
    # the graph is as it was for the next fault
    assert nx.utils.graphs_equal(graph, nx.Graph(mg))
    return sorted(found, key=lambda z: (z.real, z.imag))


def test_branches_of_a_fault():
    assert branches([]) == []
    assert branches([(0, 1, 1j)]) == []
    assert branches([(0, "earth", 1j)]) == [1j]
    # one series branch, and a dead end
    assert branches([(0, 1, 1j), (1, 2, 1 + 1j), (2, "earth", 2 + 1j), (1, 3, 5j)]) == [3 + 3j]
    # the current divides at bus 1
    assert branches([(0, 1, 1j), (1, "earth", 1 + 1j), (1, 2, 1 + 0j), (2, "earth", 1 + 1j)]) == [1j, 1 + 1j, 2 + 1j]


def test_star_point_of_a_trafo3w():
    # the leg of R/X = 4 is no branch: the windings by pairs are. With two sides alive there is one pair
    legs = [(0, 9, 0.1 + 2j), (9, 1, 0.04 + 0.01j), (9, 2, 0.1 + 3j)]
    sources = [(1, "earth", 1j), (2, "earth", 2j)]
    pairs = [0.14 + 3.01j, 0.14 + 6.01j, 0.2 + 7j]
    assert np.allclose(branches(legs + sources, stars=[9]), pairs, rtol=1e-12, atol=0)
    assert len(branches(legs + sources[:1], stars=[9])) == 1


@pytest.mark.parametrize("inside", (False, True))
def test_generator_with_other_elements_at_its_bus(monkeypatch, inside):
    """
    A generator is in the graph with R_Gf, the motor of its bus with its own R, also with a power station unit's
    factors: with a generator whose own R is R_Gf, their sum is what GS + jBS hold of the bus.
    """
    net = create_empty_network(sn_mva=10.)
    hv, lv = create_bus(net, 110.), create_bus(net, 10.)
    grid(net, hv, 1000., 0.1)
    trafo = create_transformer_from_parameters(net, hv, lv, sn_mva=60., vn_hv_kv=115., vn_lv_kv=10.5, vk_percent=12.,
                                               vkr_percent=0.5, pfe_kw=0., i0_percent=0., oltc=True,
                                               power_station_unit=True)
    x = 0.15 * 10.5 ** 2 / 50.
    create_gen(net, lv, p_mw=40., vn_kv=10.5, sn_mva=50., xdss_pu=0.15, rdss_ohm=0.07 * x, cos_phi=0.85,
               power_station_trafo=trafo)
    create_motor(net, lv, pn_mech_mw=5., cos_phi=0.88, cos_phi_n=0.88, efficiency_n_percent=97.5, vn_kv=10., rx=0.42,
                 lrc_pu=5.)
    seen = []

    def spy(net, ppc):
        seen.append((nxgraph_from_ppc(net, ppc), ppc))
        return seen[-1][0]

    monkeypatch.setattr(kappa_module, "nxgraph_from_ppc", spy)
    calc_sc(net, bus=lv if inside else hv, ip=True, kappa_method="B")
    (mg, ppc), = seen
    row = net._pd2ppc_lookups["bus"][lv]
    y = complex(*ppc["bus"][row, [GS, BS]])
    assert np.isclose(mg.edges[row, "earth", 0]["z"], net.sn_mva / y, rtol=1e-9, atol=0)


if __name__ == '__main__':
    pytest.main([__file__, "-xs"])
