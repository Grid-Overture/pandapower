# -*- coding: utf-8 -*-

# Copyright (c) 2016-2026 by University of Kassel and Fraunhofer Institute for Energy Economics
# and Energy System Technology (IEE), Kassel. All rights reserved.

"""
The negative-sequence impedance of the synchronous generators (gen.r2_ohm, gen.x2_ohm) in the unbalanced faults: IEC
60909-0:2016, 6.6.1, formula (19), with K_G, K_S or K_SO, and Z(2) = Z(1) in every other element (6.1).
"""

import copy
import importlib
import logging

import numpy as np
import pandas as pd
import pytest

from pandapower.create import create_bus, create_empty_network, create_ext_grid, create_gen, \
    create_line_from_parameters, create_motor
from pandapower.shortcircuit import calc_sc
from pandapower.shortcircuit.currents import NEGATIVE_UNSOLVED
from pandapower.shortcircuit.results import SC_NOTES
from pandapower.test.shortcircuit.reference_cases import LV_TOL_PERCENT, load_network, with_unit_kg
from pandapower.test.shortcircuit.test_iec60909_4 import iec_60909_4
from pandapower.test.shortcircuit.test_power_station_unit import G, G20, G60, P_G, T_R2, U_RG, add_unit, grid, k_own, \
    k_unit, one_unit, parallel, z_gen, z_grid, z_trafo, z_trafo0
from pandapower.test.shortcircuit.test_sc_source_currents import _assert_kirchhoff, _radial

A = np.exp(2j * np.pi / 3)
SQRT3 = np.sqrt(3)
UNBALANCED = ("2ph", "1ph", "2ph-e")
SOURCE_RESULTS = ("res_bus_sc", "res_gen_sc", "res_line_sc", "res_trafo_sc")


def current(fault, c_un, z1, z2, z0=None):
    """I''k of (45), (54) and the largest of (48) and (49)."""
    if fault == "2ph":
        return c_un / abs(z1 + z2)
    if fault == "1ph":
        return SQRT3 * c_un / abs(z1 + z2 + z0)
    d = z1 * z2 + z1 * z0 + z2 * z0
    return max(abs(c_un * (z0 - k * z2) / d) for k in (A, A ** 2))


def z2_at(net, bus):
    return complex(net.res_bus_sc.rk2_ohm.at[bus], net.res_bus_sc.xk2_ohm.at[bus])


def with_z2(data, r2_ohm, ratio):
    """A generator's data of test_power_station_unit with r2_ohm, and x2_ohm as a ratio of X''d."""
    return {**data, "r2_ohm": r2_ohm, "x2_ohm": ratio * z_gen(data).imag}


def z2_gen(data):
    return complex(data["r2_ohm"], data["x2_ohm"])


@pytest.mark.parametrize("inverse_y", (True, False))
@pytest.mark.parametrize("case", ("max", "min"))
@pytest.mark.parametrize("x2_ohm", (0.5, 0.2))
def test_a_generator_by_hand(x2_ohm, case, inverse_y):
    r_g, x_g, r2_ohm, z0 = 0.01, 0.16 * 10.5 ** 2 / 50., 0.03, 0.01 + 0.18j
    c = 1.1 if case == "max" else 1.
    k_g = 10. / 10.5 * 1.1 / (1 + 0.16 * np.sqrt(1 - 0.85 ** 2)) if case == "max" else 1.

    def network(**data):
        net = create_empty_network(sn_mva=7.)
        create_gen(net, create_bus(net, 10.), p_mw=0., vn_kv=10.5, sn_mva=50., xdss_pu=0.16, rdss_ohm=r_g, cos_phi=0.85,
                   earthed=True, r0_ohm=z0.real, x0_ohm=z0.imag, **data)
        return net

    z1, z2 = k_g * (r_g + 1j * x_g), k_g * (r2_ohm + 1j * x2_ohm)
    for fault in UNBALANCED:
        net = network(r2_ohm=r2_ohm, x2_ohm=x2_ohm)
        calc_sc(net, fault=fault, case=case, inverse_y=inverse_y, sequence_results=True)
        assert np.isclose(net.res_bus_sc.ikss_ka.at[0], current(fault, c * 10., z1, z2, k_g * z0), rtol=1e-9, atol=0)
        assert np.isclose(z2_at(net, 0), z2, rtol=1e-9, atol=0)
        assert np.isclose(complex(net.res_bus_sc.rk_ohm.at[0], net.res_bus_sc.xk_ohm.at[0]), z1, rtol=1e-9, atol=0)
        assert net.res_gen_sc.note.at[0] == ""
    found = []
    for data in ({"r2_ohm": r2_ohm, "x2_ohm": x2_ohm}, {}):
        net = network(**data)
        calc_sc(net, case=case, inverse_y=inverse_y, sequence_results=True)
        assert "rk2_ohm" not in net.res_bus_sc and net.res_gen_sc.note.at[0] == ""
        found.append(net)
    pd.testing.assert_frame_equal(found[0].res_bus_sc, found[1].res_bus_sc, check_exact=True)
    pd.testing.assert_frame_equal(found[0].res_gen_sc, found[1].res_gen_sc, check_exact=True)


def tr_60909_4():
    net = iec_60909_4()
    net.line["endtemp_degree"] = 80.
    net.ext_grid["s_sc_min_mva"], net.ext_grid["rx_min"] = net.ext_grid.s_sc_max_mva / 10, net.ext_grid.rx_max
    return net


# the transformers with three windings of the TR's network have no zero-sequence data
@pytest.mark.parametrize("case", ("max", "min"))
@pytest.mark.parametrize("network, fault", [(_radial, fault) for fault in UNBALANCED] +
                         [(lambda: one_unit([G, G20, G60]), fault) for fault in UNBALANCED] + [(tr_60909_4, "2ph")],
                         ids=["radial-%s" % f for f in UNBALANCED] + ["unit-%s" % f for f in UNBALANCED] + ["TR-2ph"])
def test_without_the_data_nothing_changes(network, case, fault):
    """Missing data give the very same numbers as no columns; the positive-sequence impedance as Z(2)G, the same."""
    def results(**columns):
        net = network()
        for column, values in columns.items():
            net.gen[column] = values
        calc_sc(net, fault=fault, case=case, sequence_results=True, branch_results=True)
        return [net[table].drop(columns="note", errors="ignore") for table in SOURCE_RESULTS]

    gen = network().gen
    absent = results()
    for found, expected in zip(results(r2_ohm=np.nan, x2_ohm=np.nan), absent):
        pd.testing.assert_frame_equal(found, expected, check_exact=True)
    same = results(r2_ohm=gen.rdss_ohm, x2_ohm=gen.xdss_pu * gen.vn_kv ** 2 / gen.sn_mva)
    for found, expected in zip(same, absent):
        numbers = [c for c in expected if "degree" not in c and expected[c].dtype != object]
        assert np.allclose(found[numbers], expected[numbers], rtol=1e-9, atol=1e-9, equal_nan=True)


@pytest.mark.parametrize("inverse_y", (True, False))
@pytest.mark.parametrize("case", ("max", "min"))
@pytest.mark.parametrize("oltc", (True, False))
@pytest.mark.parametrize("gens", ([with_z2(G, 0.02, 1.4)], [with_z2(G, 0.02, 1.4), G20, with_z2(G60, 0.001, 0.8)]),
                         ids=("one", "three"))
def test_the_factors_of_a_power_station_unit(gens, oltc, case, inverse_y):
    """
    K_S or K_SO on Z(2) at the high-voltage side, from x''d as in Z(1); at the terminals each generator's K_G,S or
    K_G,SO in a line-to-line fault. Each is 1 in the minimum case.
    """
    c = 1.1 if case == "max" else 1.
    k = k_unit(gens, oltc, case)
    own = [z2_gen(g) if "x2_ohm" in g else z_gen(g) for g in gens]
    z1 = parallel(z_grid(case), k * (T_R2 * parallel(*[z_gen(g) for g in gens]) + z_trafo()))
    z2 = parallel(z_grid(case), k * (T_R2 * parallel(*own) + z_trafo()))
    z0 = parallel(z_grid(case, zero=True), z_trafo0(k))
    for fault in UNBALANCED:
        net = one_unit(gens, oltc=oltc)
        calc_sc(net, fault=fault, case=case, inverse_y=inverse_y, sequence_results=True)
        assert np.isclose(z2_at(net, 0), z2, rtol=1e-9, atol=0)
        assert np.isclose(net.res_bus_sc.ikss_ka.at[0], current(fault, c * 110., z1, z2, z0), rtol=1e-9, atol=0)

    calc_sc(net, fault="2ph", case=case, inverse_y=inverse_y, sequence_results=True)
    beyond = (z_trafo() + z_grid(case)) / T_R2
    z1, z2 = (parallel(beyond, *[k_own(g, oltc, case) * z for g, z in zip(gens, impedances)])
              for impedances in ([z_gen(g) for g in gens], own))
    # U_rG at the terminals (7.2.2); the impedance is per unit of the bus, 10 kV
    assert np.isclose(net.res_bus_sc.ikss_ka.at[1], current("2ph", c * U_RG, z1, z2), rtol=1e-9, atol=0)
    assert np.isclose(z2_at(net, 1), z2, rtol=1e-9, atol=0)


def test_the_unit_beside_another():
    """A fault at one unit's terminals takes the Z(2) of the other unit with its K_SO."""
    g, other = with_z2(G, 0.02, 1.4), with_z2(G20, 0.01, 0.7)
    net = grid()
    buses = [add_unit(net, [data]) for data in (g, other)]
    calc_sc(net, fault="2ph", sequence_results=True)
    z_other = k_unit([other], False, "max") * (T_R2 * z2_gen(other) + z_trafo())
    z2 = parallel((z_trafo() + parallel(z_grid("max"), z_other)) / T_R2, k_own(g, False, "max") * z2_gen(g))
    assert np.isclose(z2_at(net, buses[0]), z2, rtol=1e-9, atol=0)


def meshed():
    """
    20 kV: a ring of four buses with a diagonal, an ext_grid, generators at buses 1, 2 (two) and 3, one of them without
    data, and a motor.
    """
    net = create_empty_network(sn_mva=10.)
    for _ in range(4):
        create_bus(net, 20.)
    create_ext_grid(net, 0, s_sc_max_mva=500., rx_max=0.1, s_sc_min_mva=300., rx_min=0.15, x0x_max=1.2, r0x0_max=0.1,
                    x0x_min=1.5, r0x0_min=0.1)
    for f, t, km in ((0, 1, 5.), (1, 2, 3.), (2, 3, 4.), (3, 0, 6.), (0, 2, 7.)):
        create_line_from_parameters(net, f, t, length_km=km, r_ohm_per_km=0.12, x_ohm_per_km=0.39, c_nf_per_km=0.,
                                    max_i_ka=1., r0_ohm_per_km=0.32, x0_ohm_per_km=1.26, c0_nf_per_km=0.,
                                    endtemp_degree=20.)
    for bus, sn_mva, r2_ohm, x2_ohm in ((1, 25., 0.09, 3.4), (2, 12., 0.2, 5.1), (2, 30., np.nan, np.nan),
                                        (3, 40., 0., 1.2)):
        create_gen(net, bus, p_mw=0., vn_kv=20., sn_mva=sn_mva, xdss_pu=0.15, rdss_ohm=0.05, cos_phi=0.85,
                   r2_ohm=r2_ohm, x2_ohm=x2_ohm)
    create_motor(net, 2, pn_mech_mw=2., cos_phi=0.9, cos_phi_n=0.9, efficiency_n_percent=95., vn_kv=20., rx=0.1,
                 lrc_pu=6.)
    return net


@pytest.mark.parametrize("inverse_y", (True, False))
@pytest.mark.parametrize("fault", UNBALANCED)
@pytest.mark.parametrize("case", ("max", "min"))
def test_a_meshed_network_against_its_own_nodal_matrix(case, fault, inverse_y):
    net = meshed()
    maximum = case == "max"
    y = {1: np.zeros((4, 4), dtype=complex), 2: np.zeros((4, 4), dtype=complex)}
    for sequence, matrix in y.items():
        for line in net.line.itertuples():
            y_line = 1 / (line.length_km * complex(line.r_ohm_per_km, line.x_ohm_per_km))
            f, t = line.from_bus, line.to_bus
            matrix[[f, t], [f, t]] += y_line
            matrix[[f, t], [t, f]] -= y_line
        s_sc, rx, c = (500., 0.1, 1.1) if maximum else (300., 0.15, 1.)
        matrix[0, 0] += 1 / (c * 20. ** 2 / s_sc / np.sqrt(1 + rx ** 2) * (rx + 1j))
        for gen in net.gen.itertuples():
            z = complex(gen.rdss_ohm, gen.xdss_pu * gen.vn_kv ** 2 / gen.sn_mva)
            if sequence == 2 and not np.isnan(gen.x2_ohm):
                z = complex(gen.r2_ohm, gen.x2_ohm)
            k_g = 1.1 / (1 + gen.xdss_pu * np.sqrt(1 - gen.cos_phi ** 2)) if maximum else 1.
            matrix[gen.bus, gen.bus] += 1 / (k_g * z)
        if maximum:
            z_m = 20. ** 2 / (6. * 2. / (0.95 * 0.9))
            matrix[2, 2] += np.sqrt(1.01) / (z_m * (0.1 + 1j))
    z1, z2 = (np.diag(np.linalg.inv(y[sequence])) for sequence in (1, 2))
    calc_sc(net, fault=fault, case=case, inverse_y=inverse_y, sequence_results=True)
    res = net.res_bus_sc
    assert np.allclose(res.rk_ohm + 1j * res.xk_ohm, z1, rtol=1e-9, atol=0)
    assert np.allclose(res.rk2_ohm + 1j * res.xk2_ohm, z2, rtol=1e-9, atol=0)
    z0 = (res.rk0_ohm + 1j * res.xk0_ohm).values if fault != "2ph" else [None] * 4
    expected = [current(fault, (1.1 if maximum else 1.) * 20., *z) for z in zip(z1, z2, z0)]
    assert np.allclose(res.ikss_ka, expected, rtol=1e-9, atol=0)


@pytest.mark.parametrize("inverse_y", (True, False))
@pytest.mark.parametrize("fault", UNBALANCED)
@pytest.mark.parametrize("case", ("max", "min"))
def test_sources_and_branch_ends_take_the_same_z2(case, fault, inverse_y):
    """In each sequence the sources and the branch ends at the faulted bus carry the whole fault current."""
    for network in (_radial, meshed):
        for bus in network().bus.index:
            net = network()
            net.gen["r2_ohm"], net.gen["x2_ohm"] = 0.1, np.linspace(1., 5., len(net.gen))
            calc_sc(net, bus=bus, fault=fault, case=case, inverse_y=inverse_y, sequence_results=True,
                    branch_results=True)
            _assert_kirchhoff(net, bus)


@pytest.mark.parametrize("fault", ("2ph", "1ph"))
def test_the_branch_currents_of_pandapower_keep_their_distribution(fault):
    """ikss_ka of the branches: the fault current spread by the positive-sequence network, whatever Z(2) is."""
    found = []
    for net in (meshed(), meshed()):
        if found:
            net.gen = net.gen.drop(columns=["r2_ohm", "x2_ohm"])
        calc_sc(net, bus=1, fault=fault, branch_results=True)
        found.append((net.res_line_sc[["ikss_from_ka", "ikss_to_ka"]] / net.res_bus_sc.ikss_ka.at[1]).values)
    assert np.allclose(found[0], found[1], rtol=1e-9, atol=1e-12)


def test_the_fault_impedance_is_in_each_sequence():
    r2_ohm, x2_ohm, z_f = 0.03, 0.5, 0.2 + 0.1j
    net = create_empty_network(sn_mva=7.)
    create_gen(net, create_bus(net, 10.), p_mw=0., vn_kv=10., sn_mva=50., xdss_pu=0.16, rdss_ohm=0.01, r2_ohm=r2_ohm,
               x2_ohm=x2_ohm)
    calc_sc(net, fault="2ph", case="min", r_fault_ohm=z_f.real, x_fault_ohm=z_f.imag, sequence_results=True)
    z1, z2 = 0.01 + 0.32j + z_f, r2_ohm + 1j * x2_ohm + z_f
    assert np.isclose(net.res_bus_sc.ikss_ka.at[0], 10. / abs(z1 + z2), rtol=1e-9, atol=0)
    i_gen = net.res_gen_sc.loc[0]
    assert np.isclose(i_gen.ikss2_ka, net.res_bus_sc.ikss2_ka.at[0], rtol=1e-9, atol=0)


def test_ip_and_ith_follow_the_initial_current():
    """8.2: "The factor kappa shall be calculated according to 8.1", that of Z(1)."""
    found = []
    for x2_ohm in (np.nan, 3.):
        net = meshed()
        net.gen["x2_ohm"] = x2_ohm
        net.gen["r2_ohm"] = np.nan
        calc_sc(net, fault="2ph", ip=True, ith=True)
        found.append(net.res_bus_sc)
    assert not np.isclose(found[0].ikss_ka, found[1].ikss_ka, rtol=1e-3).any()
    for column in ("ip_ka", "ith_ka"):
        assert np.allclose(found[0][column] / found[0].ikss_ka, found[1][column] / found[1].ikss_ka, rtol=1e-9, atol=0)


def one_generator(r2_ohm, x2_ohm, z0=0.02 + 0.1j):
    net = create_empty_network(sn_mva=7.)
    create_gen(net, create_bus(net, 10.), p_mw=0., vn_kv=10., sn_mva=50., xdss_pu=0.16, rdss_ohm=0.01, earthed=True,
               r0_ohm=z0.real, x0_ohm=z0.imag)
    net.gen["r2_ohm"], net.gen["x2_ohm"] = r2_ohm, x2_ohm
    return net


# r2_ohm, x2_ohm, Z(2)G and the note
TAKEN = (
    (0.03, 0.5, 0.03 + 0.5j, ""),
    (0., 0.5, 0.5j, ""),
    (0.03, 0., 0.03, ""),
    (0., 0., 0., ""),
    (0.03, np.inf, np.inf, ""),
    (np.inf, 0.5, np.inf, ""),
    (np.nan, 0.5, 0.01 + 0.5j, "r2_ohm missing"),
    (0.03, np.nan, 0.03 + 0.32j, "x2_ohm missing"),
    (np.nan, np.nan, 0.01 + 0.32j, "r2_ohm missing, x2_ohm missing"),
)


@pytest.mark.parametrize("inverse_y", (True, False))
@pytest.mark.parametrize("r2_ohm, x2_ohm, z2, said", TAKEN)
def test_what_is_taken_and_said(r2_ohm, x2_ohm, z2, said, inverse_y, caplog):
    """Zero and infinite values are taken as given, the infinite one as the limit of (45), (49) and (54)."""
    z1, z0 = 0.01 + 0.32j, 0.02 + 0.1j
    text = "Z(2) with the positive-sequence value: "
    for fault in UNBALANCED:
        net = one_generator(r2_ohm, x2_ohm)
        with caplog.at_level(logging.WARNING):
            calc_sc(net, fault=fault, case="min", sequence_results=True, inverse_y=inverse_y)
        if np.isinf(z2):
            assert np.isinf(net.res_bus_sc.rk2_ohm.at[0])
            expected = 0. if fault != "2ph-e" else abs(A - 1) * 10. / SQRT3 / abs(z1 + z0)
        else:
            assert np.isclose(z2_at(net, 0), z2, rtol=1e-9, atol=1e-12)
            expected = current(fault, 10., z1, z2, z0)
        assert np.isclose(net.res_bus_sc.ikss_ka.at[0], expected, rtol=1e-9, atol=1e-12), fault
        assert net.res_gen_sc.note.at[0] == (text + said if said else "")
        gen, bus = net.res_gen_sc.loc[0], net.res_bus_sc.loc[0]
        for s in "012":
            assert np.isclose(gen["ikss%s_ka" % s], bus["ikss%s_ka" % s], rtol=1e-9, atol=1e-12), (fault, s)
    assert not [r for r in caplog.records if "gen 0" in r.getMessage() or text in r.getMessage()]
    calc_sc(net, case="min", sequence_results=True)
    assert net.res_gen_sc.note.at[0] == ""


@pytest.mark.parametrize("inverse_y", (True, False))
@pytest.mark.parametrize("fault", UNBALANCED)
@pytest.mark.parametrize("given, near", ((np.inf, 1e9), (0., 1e-9)))
def test_zero_and_infinite_are_the_limits(given, near, fault, inverse_y):
    """In a meshed network, one or every generator: the values go to those of a very large and a very small Z(2)G."""
    for which in ([1], [1, 2, 3], [0, 1, 2, 3]):
        found = []
        for value in (given, near):
            net = meshed()
            net.ext_grid["in_service"] = which != [0, 1, 2, 3]
            net.motor["in_service"] = which != [0, 1, 2, 3]
            net.gen["earthed"], net.gen["r0_ohm"], net.gen["x0_ohm"] = True, 0.1, 0.8
            net.gen.loc[which, ["r2_ohm", "x2_ohm"]] = value
            calc_sc(net, fault=fault, inverse_y=inverse_y, sequence_results=True, branch_results=True,
                    return_all_currents=True)
            found.append(net)
        for table, columns in (("res_bus_sc", ["ikss_ka", "ikss0_ka", "ikss1_ka", "ikss2_ka"]),
                               ("res_gen_sc", ["ikss0_ka", "ikss1_ka", "ikss2_ka"]),
                               ("res_line_sc", ["ikss2_from_ka", "ikss2_to_ka", "ikss1_from_ka", "vm2_from_pu",
                                                "vm2_to_pu", "vm1_from_pu", "vm0_from_pu"])):
            values, limits = (n[table][columns].values.astype(float) for n in found)
            assert np.isfinite(values).all(), (table, which)
            assert np.allclose(values, limits, rtol=1e-6, atol=1e-6), (table, which)


@pytest.mark.parametrize("fault", ("2ph", "1ph"))
def test_a_zero_z2_behind_a_fault_impedance(fault):
    """The generators of no Z(2) at a bus carry its whole I(2), in equal parts, and the others there none."""
    net = one_generator(0., 0.)
    for r2_ohm, x2_ohm in ((0., 0.), (0.03, 0.5)):
        create_gen(net, 0, p_mw=0., vn_kv=10., sn_mva=50., xdss_pu=0.16, rdss_ohm=0.01, r2_ohm=r2_ohm, x2_ohm=x2_ohm)
    calc_sc(net, fault=fault, case="min", r_fault_ohm=0.2, x_fault_ohm=0.1, sequence_results=True)
    total = net.res_bus_sc.ikss2_ka.at[0]
    assert total > 1 and np.isclose(z2_at(net, 0), 0.2 + 0.1j, rtol=1e-9, atol=0)
    assert np.allclose(net.res_gen_sc.ikss2_ka, [total / 2, total / 2, 0.], rtol=1e-9, atol=1e-9)


@pytest.mark.parametrize("inverse_y", (True, False))
@pytest.mark.parametrize("fault", UNBALANCED)
def test_a_zero_z2_keeps_that_of_the_generators_after_it(fault, inverse_y):
    """At the first bus, with others of r2_ohm > 0 at later buses: in its island behind a line, and in another."""
    net = create_empty_network(sn_mva=7.)
    z_line, z2 = 0.3 + 0.9j, 0.03 + 0.4j
    for r2_ohm, x2_ohm in ((0., 0.), (z2.real, z2.imag), (z2.real, z2.imag)):
        create_gen(net, create_bus(net, 10.), p_mw=0., vn_kv=10., sn_mva=50., xdss_pu=0.16, rdss_ohm=0.01,
                   r2_ohm=r2_ohm, x2_ohm=x2_ohm, earthed=True, r0_ohm=0.02, x0_ohm=0.1)
    create_line_from_parameters(net, 0, 1, length_km=1., r_ohm_per_km=0.3, x_ohm_per_km=0.9, c_nf_per_km=0.,
                                max_i_ka=1., r0_ohm_per_km=0.9, x0_ohm_per_km=2.7, c0_nf_per_km=0., endtemp_degree=20.)
    calc_sc(net, fault=fault, case="min", inverse_y=inverse_y, sequence_results=True)
    for bus, expected in enumerate((0., parallel(z_line, z2), z2)):
        assert np.isclose(z2_at(net, bus), expected, rtol=1e-9, atol=1e-12), bus
    expected = current(fault, 10., 0.01 + 0.32j, z2, 0.02 + 0.1j)
    assert np.isclose(net.res_bus_sc.ikss_ka.at[2], expected, rtol=1e-9, atol=0)


@pytest.mark.parametrize("inverse_y", (True, False))
@pytest.mark.parametrize("case", ("max", "min"))
def test_a_zero_z2_in_a_unit_keeps_that_of_the_unit_after_it(case, inverse_y):
    """At the terminals of each of two power station units, in "2ph" (each generator with its own factor)."""
    g, other = {**G, "r2_ohm": 0., "x2_ohm": 0.}, with_z2(G20, 0.05, 0.7)
    net = grid()
    buses = [add_unit(net, [data]) for data in (g, other)]
    calc_sc(net, fault="2ph", case=case, inverse_y=inverse_y, sequence_results=True)
    z_shorted = k_unit([g], False, case) * z_trafo()
    z2 = parallel((z_trafo() + parallel(z_grid(case), z_shorted)) / T_R2, k_own(other, False, case) * z2_gen(other))
    assert np.isclose(z2_at(net, buses[0]), 0., atol=1e-12)
    assert np.isclose(z2_at(net, buses[1]), z2, rtol=1e-9, atol=0)


@pytest.mark.parametrize("network", (meshed, lambda: one_unit([G, G20, G60])), ids=("meshed", "unit"))
@pytest.mark.parametrize("r2_ohm, x2_ohm, said", ((-0.1, 0.5, "r2_ohm -0.1"), (np.nan, -0.3, "x2_ohm -0.3"),
                                                  (-0.1, -np.inf, "r2_ohm -0.1, x2_ohm -inf")))
def test_a_negative_value_leaves_the_generator_out(r2_ohm, x2_ohm, said, network, caplog):
    """Of the unbalanced faults, as if out of service, with a warning naming it; the three-phase one keeps it."""
    text = "left out of the calculation, negative "
    for fault in ("3ph",) + UNBALANCED:
        found = []
        for negative in (True, False):
            net = network()
            for column in {"r2_ohm", "x2_ohm"} - set(net.gen.columns):
                net.gen[column] = np.nan
            if negative:
                net.gen.loc[1, ["r2_ohm", "x2_ohm"]] = r2_ohm, x2_ohm
            elif fault != "3ph":
                net.gen.loc[1, "in_service"] = False
            caplog.clear()
            with caplog.at_level(logging.WARNING):
                calc_sc(net, fault=fault, sequence_results=True, branch_results=True)
            warnings = [r.getMessage() for r in caplog.records if text in r.getMessage()]
            assert len(warnings) == (negative and fault != "3ph")
            if warnings:
                assert warnings[0] == "gen 1: " + text + said
                assert net.res_gen_sc.note.at[1] == text + said
            found.append(net)
        for table in ("res_bus_sc", "res_gen_sc", "res_line_sc", "res_trafo_sc"):
            left, right = (n[table].drop(columns="note", errors="ignore") for n in found)
            pd.testing.assert_frame_equal(left, right, check_exact=True)


def test_the_only_source_left_out():
    """Its zero-sequence data are not asked for either."""
    for r0_ohm in (0.02, np.nan):
        for fault in UNBALANCED:
            net = one_generator(0.03, -0.5)
            net.gen["r0_ohm"] = r0_ohm
            calc_sc(net, fault=fault, sequence_results=True)
            assert np.isnan(net.res_bus_sc.ikss_ka.at[0])
            assert net.res_bus_sc.note.at[0] == "no source in service"
            assert net.res_gen_sc.note.at[0] == "left out of the calculation, negative x2_ohm -0.5"


def test_the_note_keeps_that_of_the_unit():
    net = one_unit([G, G20])
    calc_sc(net, fault="2ph", sequence_results=True)
    assert net.res_gen_sc.note.str.contains("equivalent generator of gen 0, 1").all()
    assert net.res_gen_sc.note.str.endswith(
        "; Z(2) with the positive-sequence value: r2_ohm missing, x2_ohm missing").all()


@pytest.mark.parametrize("x2_ohm", (-0.4, 0., np.inf))
def test_a_generator_changes_the_faults_it_feeds_alone(x2_ohm):
    def network(x2_ohm):
        net = create_empty_network(sn_mva=7.)
        for x2 in (0.5, x2_ohm):
            create_gen(net, create_bus(net, 10.), p_mw=0., vn_kv=10., sn_mva=50., xdss_pu=0.16, rdss_ohm=0.01)
            net.gen.loc[len(net.gen) - 1, ["r2_ohm", "x2_ohm"]] = 0., x2
        calc_sc(net, fault="2ph", case="min")
        return net.res_bus_sc.ikss_ka

    assert np.isclose(network(x2_ohm).at[0], network(0.4).at[0], rtol=1e-12, atol=0)


@pytest.mark.parametrize("fault", UNBALANCED)
def test_a_negative_sequence_that_cannot_be_solved_is_noted(fault, monkeypatch):
    module = importlib.import_module("pandapower.shortcircuit.calc_sc")
    solve = module._solve_sequence
    # the zero-sequence network knows its parts without a path to earth, the negative one does not
    monkeypatch.setattr(module, "_solve_sequence",
                        lambda net, ppci: "unearthed" in ppci["internal"] and solve(net, ppci))
    net = meshed()
    calc_sc(net, fault=fault, sequence_results=True, branch_results=True)
    assert net.res_bus_sc[["ikss_ka", "ikss1_ka", "ikss2_ka", "rk2_ohm"]].isna().all(axis=None)
    assert (net.res_bus_sc.note == SC_NOTES[NEGATIVE_UNSOLVED]).all()
    assert net.res_gen_sc.ikss2_ka.isna().all()


@pytest.mark.parametrize("study_case", ("max", "min"))
@pytest.mark.parametrize("case", ("ieee9", "ieee14"))
def test_the_reference_networks_with_another_x2(case, study_case):
    """
    x2 = 1.25 x''d, against Z(2) of the positive sequence of a copy whose generators are K_G Z(2)G written whole
    (reference_cases.with_unit_kg).
    """
    net = load_network(case, study_case)
    whole = with_unit_kg(net) if study_case == "max" else copy.deepcopy(net)
    whole.gen["xdss_pu"] *= 1.25
    net.gen["x2_ohm"] = 1.25 * net.gen.xdss_pu * net.gen.vn_kv ** 2 / net.gen.sn_mva
    for n in (net, whole):
        calc_sc(n, fault="2ph", case=study_case, lv_tol_percent=LV_TOL_PERCENT, sequence_results=True)
    res = net.res_bus_sc
    z2 = (whole.res_bus_sc.rk_ohm + 1j * whole.res_bus_sc.xk_ohm).values
    assert np.allclose(res.rk2_ohm + 1j * res.xk2_ohm, z2, rtol=1e-9, atol=0)
    low, high = (1.05, 1.1) if study_case == "max" else (0.95, 1.)
    c_un = np.where(net.bus.vn_kv <= 1., low, high) * net.bus.vn_kv
    assert np.allclose(res.ikss_ka, c_un / np.abs(res.rk_ohm + 1j * res.xk_ohm + z2), rtol=1e-9, atol=0)
