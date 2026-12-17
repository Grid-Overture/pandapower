# -*- coding: utf-8 -*-

# Copyright (c) 2016-2026 by University of Kassel and Fraunhofer Institute for Energy Economics
# and Energy System Technology (IEE), Kassel. All rights reserved.

"""
The sequence results at branch ends (sequence_results with branch_results): currents and voltages per phase
and per sequence with angle, turned by the transformers' clocks; fused switches; islands without a source, with
and without check_connectivity; the option branches and the faults solved in groups; the current sources; the faults to
earth where the zero sequence has no path to it.
"""

import logging
import sys

import numpy as np
import pandas as pd
import pytest

from pandapower.create import create_bus, create_empty_network, create_ext_grid, create_gen, create_impedance, \
    create_line_from_parameters, create_motor, create_sgen, create_shunt, create_switch, \
    create_transformer3w_from_parameters, create_transformer_from_parameters
from pandapower.run import runpp
from pandapower.shortcircuit import currents
from pandapower.shortcircuit.calc_sc import calc_sc
from pandapower.test.shortcircuit.reference_cases import load_network
from pandapower.test.shortcircuit.test_all_currents import five_voltage_levels, two_parts
from pandapower.test.shortcircuit.test_iec60909_4 import iec_60909_4
from pandapower.test.shortcircuit.test_sequence_currents import network, phasor

A = np.exp(2j * np.pi / 3)
FAULTS = ("3ph", "2ph", "1ph", "2ph-e")
SEQUENCES = ("0", "1", "2")


def end_phasor(res, name, end):
    return res["ikss%s_%s_ka" % (name, end)] * np.exp(1j * np.deg2rad(res["ikss%s_%s_degree" % (name, end)]))


def end_sequences(res, end):
    return [end_phasor(res, s, end) for s in SEQUENCES]


def end_phases(res, end):
    return [end_phasor(res, "_" + p, end) for p in ("a", "b", "c")]


def run(net, fault, **options):
    options = {"case": "max", "branch_results": True, "return_all_currents": True, "sequence_results": True,
               **options}
    calc_sc(net, fault=fault, **options)
    return net


def sc_tables(net):
    return {table: net[table].copy() for table in ("res_bus_sc", "res_line_sc", "res_trafo_sc", "res_trafo3w_sc",
                                                   "res_switch_sc", "res_impedance_sc") if table in net}


def assert_tables_equal(found, expected, rtol=1e-9, degree_tol=1e-6):
    """Equal tables; angles equal modulo 360 degrees (180 and -180 are one angle)."""
    assert found.keys() == expected.keys()
    for table in found:
        angles = [column for column in found[table].columns if column.endswith("_degree")]
        pd.testing.assert_frame_equal(found[table].drop(columns=angles), expected[table].drop(columns=angles),
                                      check_exact=False, rtol=rtol, atol=1e-12, check_dtype=False)
        difference = (found[table][angles].values - expected[table][angles].values + 180.) % 360. - 180.
        both_nan = np.isnan(found[table][angles].values) & np.isnan(expected[table][angles].values)
        assert np.all(both_nan | (np.abs(difference) < degree_tol)), table


@pytest.mark.parametrize("fault", ("3ph", "2ph", "1ph"))
@pytest.mark.parametrize("return_all_currents", (False, True))
def test_without_sequence_results_the_columns_are_pandapowers(fault, return_all_currents):
    """sequence_results only adds columns: pandapower's keep their values, and appear alone without it."""
    plain = run(network(), fault, return_all_currents=return_all_currents, sequence_results=False)
    full = run(network(), fault, return_all_currents=return_all_currents)
    for table in ("res_line_sc", "res_trafo_sc"):
        assert not any(column.startswith(("ikss_a", "ikss0", "ikss1", "ikss2", "vm0", "vm_a"))
                       for column in plain[table].columns)
        pd.testing.assert_frame_equal(full[table][plain[table].columns], plain[table])
    assert "res_impedance_sc" not in plain or not len(plain.res_impedance_sc.columns)


@pytest.mark.parametrize("fault", FAULTS)
def test_the_branch_feeding_a_fault_carries_its_current(fault):
    """
    A fault at the 20 kV bus of the Dyn trafo is fed through it alone: the current into the trafo at that bus is
    the fault's, against it, in every sequence; and each sequence's currents into the branches at the 110 kV bus
    between them, which has no shunt, add up to none.
    """
    net = run(network(), fault, bus=2)
    fault_current = [phasor(net.res_bus_sc.loc[2], s) for s in SEQUENCES]
    into_trafo = end_sequences(net.res_trafo_sc.loc[(0, 2)], "lv")
    assert np.allclose(into_trafo, [-i for i in fault_current], rtol=1e-9, atol=1e-9)
    at_110kv = np.array([end_sequences(net.res_line_sc.loc[(0, 2)], "to"),
                         end_sequences(net.res_trafo_sc.loc[(0, 2)], "hv"),
                         end_sequences(net.res_trafo_sc.loc[(1, 2)], "hv")])
    assert np.allclose(at_110kv.sum(axis=0), 0, atol=1e-9)


def test_a_two_phase_fault_leaves_phase_a_without_current():
    """In every branch, where no clock turns the phases (a Dyn5 spreads the fault over the three phases)."""
    net = network()
    net.trafo.shift_degree = 0.
    run(net, "2ph")
    for table, ends in (("res_line_sc", ("from", "to")), ("res_trafo_sc", ("hv", "lv"))):
        for end in ends:
            a, b, c = end_phases(net[table], end)
            computed = np.isfinite(b.values)
            assert computed.any()
            assert np.allclose(a[computed], 0, atol=1e-12)
            assert np.allclose(b[computed], -c[computed], atol=1e-12)


@pytest.mark.parametrize("fault", FAULTS)
def test_the_clocks_turn_the_positive_sequence_and_the_negative_against(fault):
    """
    The same network with shift_degree 0 and 150: the same magnitudes per sequence beyond the transformers; the
    110 kV side of a fault at a 20 kV bus leads it by 150 degrees in the positive sequence, lags it as much in the
    negative one, and the zero sequence does not turn. pandapower's own columns do not turn.
    """
    without = network()
    without.trafo.shift_degree = 0.
    run(without, fault, bus=2)
    net = run(network(), fault, bus=2)
    for table, end, turned in (("res_line_sc", "from", True), ("res_line_sc", "to", True),
                               ("res_trafo_sc", "hv", True), ("res_trafo_sc", "lv", False)):
        rows = [k for k in net[table].index if k[1] == 2]
        found, expected = net[table].loc[rows], without[table].loc[rows]
        for column in ("vm%s_%s_pu" % (s, end) for s in SEQUENCES):
            assert np.allclose(found[column], expected[column], rtol=1e-9, atol=1e-12)
        i0, i1, i2 = end_sequences(found, end)
        e0, e1, e2 = end_sequences(expected, end)
        turn = np.exp(1j * np.deg2rad(150.)) if turned else 1.
        assert np.allclose(i1, e1 * turn, atol=1e-9)
        assert np.allclose(i2, e2 / turn, atol=1e-9)
        assert np.allclose(i0, e0, atol=1e-9)
        for column in ("ikss_%s_ka" % end, "ikss_%s_degree" % end):
            if column in expected:
                pd.testing.assert_series_equal(found[column], expected[column])


def test_the_voltages_carry_the_pre_fault_voltage_c_of_the_faulted_bus():
    """Far from a two-phase fault (behind the external grid's impedance), the positive sequence is near c."""
    net = run(network(), "2ph", bus=2)
    res = net.res_line_sc.loc[(0, 2)]
    c = 1.1
    assert 0.8 * c < res.vm1_from_pu < c
    assert np.isclose(res.vm_a_from_pu, abs(res.vm1_from_pu * np.exp(1j * np.deg2rad(res.va1_from_degree)) +
                                            res.vm2_from_pu * np.exp(1j * np.deg2rad(res.va2_from_degree))),
                      rtol=1e-9)


def three_winding_network():
    net = create_empty_network(sn_mva=10)
    hv, mv, lv = create_bus(net, 110), create_bus(net, 20), create_bus(net, 10)
    create_ext_grid(net, hv, s_sc_max_mva=2000, s_sc_min_mva=1500, rx_max=0.1, rx_min=0.1)
    create_transformer3w_from_parameters(net, hv, mv, lv, vn_hv_kv=110, vn_mv_kv=20, vn_lv_kv=10, sn_hv_mva=40,
                                         sn_mv_mva=30, sn_lv_mva=20, vk_hv_percent=10, vk_mv_percent=10,
                                         vk_lv_percent=10, vkr_hv_percent=0.3, vkr_mv_percent=0.3,
                                         vkr_lv_percent=0.3, pfe_kw=0, i0_percent=0)
    return net


def test_a_trafo3w_gives_its_three_ends():
    """What flows into the trafo3w at its three ends adds up to nothing, in power: its currents times Un."""
    net = run(three_winding_network(), "2ph", bus=[1, 2])
    for faulted in (1, 2):
        res = net.res_trafo3w_sc.loc[(0, faulted)]
        total = sum(np.array(end_sequences(res, end)) * kv for end, kv in (("hv", 110), ("mv", 20), ("lv", 10)))
        assert np.allclose(total, 0, atol=1e-9)
        assert np.isfinite(res.vm1_mv_pu) and np.isfinite(res.ikss1_lv_ka)


def test_an_impedance_gives_what_the_same_line_gives():
    line = run(network(), "1ph", bus=2)
    net = network()
    z_base = 110 ** 2 / net.sn_mva
    row = net.line.loc[0]
    net.line.loc[0, "in_service"] = False
    create_impedance(net, 0, 1, rft_pu=row.r_ohm_per_km * row.length_km / z_base,
                     xft_pu=row.x_ohm_per_km * row.length_km / z_base, sn_mva=net.sn_mva,
                     rft0_pu=row.r0_ohm_per_km * row.length_km / z_base,
                     xft0_pu=row.x0_ohm_per_km * row.length_km / z_base,
                     rtf0_pu=row.r0_ohm_per_km * row.length_km / z_base,
                     xtf0_pu=row.x0_ohm_per_km * row.length_km / z_base, gf0_pu=0, bf0_pu=0, gt0_pu=0, bt0_pu=0)
    run(net, "1ph", bus=2)
    found, expected = net.res_impedance_sc.loc[(0, 2)], line.res_line_sc.loc[(0, 2)]
    for end in ("from", "to"):
        assert np.allclose(end_sequences(found, end), end_sequences(expected, end), rtol=1e-6, atol=1e-9)


def test_a_switch_gives_the_current_from_its_bus_toward_its_element():
    net = network()
    at_line = create_switch(net, 1, 0, et="l")
    at_trafo = create_switch(net, 2, 0, et="t")
    run(net, "2ph", bus=2)
    assert np.allclose(switch_sequences(net.res_switch_sc.loc[(at_line, 2)]),
                       end_sequences(net.res_line_sc.loc[(0, 2)], "to"), atol=1e-12)
    assert np.allclose(switch_sequences(net.res_switch_sc.loc[(at_trafo, 2)]),
                       end_sequences(net.res_trafo_sc.loc[(0, 2)], "lv"), atol=1e-12)


def switch_sequences(res):
    return [phasor(res, s) for s in SEQUENCES]


def test_an_open_switch_carries_nothing_and_a_fused_one_is_not_computed():
    net = network()
    spare = create_bus(net, 110)
    fused = create_switch(net, 1, spare, et="b")
    opened = create_switch(net, 0, 0, et="l", closed=False)
    other = create_line_from_parameters(net, 0, 1, 20, r_ohm_per_km=0.12, x_ohm_per_km=0.4, c_nf_per_km=0,
                                        max_i_ka=1, r0_ohm_per_km=0.36, x0_ohm_per_km=1.2, c0_nf_per_km=0,
                                        endtemp_degree=80)
    run(net, "1ph", bus=2)
    assert np.all(np.isnan(switch_sequences(net.res_switch_sc.loc[(fused, 2)])))
    assert np.allclose(switch_sequences(net.res_switch_sc.loc[(opened, 2)]), 0)
    assert np.isfinite(net.res_line_sc.loc[(other, 2), "ikss1_from_ka"])


@pytest.mark.parametrize("count", (1, 3))
@pytest.mark.parametrize("in_ka", (None, np.nan, 2.))
@pytest.mark.parametrize("sequence_results", (False, True))
@pytest.mark.parametrize("fault", FAULTS)
def test_switches_all_closed_and_fused_have_no_current_and_raise_nothing(fault, sequence_results, in_ka, count):
    expected, net = network(), network()
    for _ in range(count):
        create_switch(net, 1, create_bus(net, 110), et="b")
    if in_ka is None:
        net.switch = net.switch.drop(columns="in_ka")
    else:
        net.switch["in_ka"] = in_ka
    peak = fault != "2ph-e"
    for n in (expected, net):
        run(n, fault, bus=2, return_all_currents=False, sequence_results=sequence_results, ip=peak, ith=peak)
    assert len(net.res_switch_sc) == count and "ikss_ka" in net.res_switch_sc
    assert net.res_switch_sc.isna().all().all()
    assert ("loading_percent" in net.res_switch_sc) == (in_ka is not None)
    for table in ("res_bus_sc", "res_line_sc", "res_trafo_sc"):
        pd.testing.assert_frame_equal(net[table], expected[table], rtol=1e-12)


def test_a_fused_switch_beside_a_line_switch_is_as_it_was():
    net = network()
    fused = create_switch(net, 1, create_bus(net, 110), et="b", in_ka=2.)
    at_line = create_switch(net, 1, 0, et="l", in_ka=2.)
    run(net, "3ph", bus=2, return_all_currents=False)
    assert np.isnan(net.res_switch_sc.ikss_ka.at[fused])
    assert net.res_switch_sc.ikss_ka.at[at_line] == net.res_line_sc.ikss_ka.at[0] > 0
    assert net.res_switch_sc.loading_percent.at[at_line] == net.res_line_sc.ikss_ka.at[0] / 2. * 100


def two_islands():
    """network() and a 20 kV island without a source."""
    net = network()
    b = [create_bus(net, 20) for _ in range(3)]
    for f, t in ((b[0], b[1]), (b[1], b[2])):
        create_line_from_parameters(net, f, t, 2, r_ohm_per_km=0.12, x_ohm_per_km=0.4, c_nf_per_km=0, max_i_ka=1,
                                    r0_ohm_per_km=0.36, x0_ohm_per_km=1.2, c0_nf_per_km=0, endtemp_degree=80)
    return net, b


@pytest.mark.parametrize("fault", FAULTS)
@pytest.mark.parametrize("return_all_currents", (False, True))
@pytest.mark.parametrize("sequence_results", (False, True))
def test_faults_in_an_island_without_a_source_are_not_computed(fault, return_all_currents, sequence_results):
    net, unfed = two_islands()
    run(net, fault, bus=unfed, return_all_currents=return_all_currents, sequence_results=sequence_results)
    assert net.res_bus_sc.ikss_ka.isna().all()
    if sequence_results:
        assert net.res_line_sc.filter(like="ikss1_").isna().all().all()
        assert (net.res_bus_sc.note == "not connected to a source").all()
    # with the fed buses as well, theirs are computed
    run(net, fault, bus=[2] + unfed, return_all_currents=return_all_currents, sequence_results=sequence_results)
    assert np.isfinite(net.res_bus_sc.at[2, "ikss_ka"])


def line_open_at_both_ends():
    net = network()
    k = create_line_from_parameters(net, 0, 1, 2, r_ohm_per_km=0.12, x_ohm_per_km=0.4, c_nf_per_km=0, max_i_ka=1,
                                    r0_ohm_per_km=0.36, x0_ohm_per_km=1.2, c0_nf_per_km=0, endtemp_degree=80)
    for bus in (0, 1):
        create_switch(net, bus, k, et="l", closed=False)
    return net


def island_with_a_motor():
    net, unfed = two_islands()
    create_motor(net, unfed[0], pn_mech_mw=1., cos_phi=0.9, efficiency_percent=95., lrc_pu=5., rx=0.1, vn_kv=20.,
                 cos_phi_n=0.9, efficiency_n_percent=95.)
    return net


def island_with_a_current_source():
    net, unfed = two_islands()
    create_sgen(net, unfed[0], p_mw=1., sn_mva=1., k=1.2)
    return net


def lone_bus():
    net = network()
    create_bus(net, 110)
    return net


def no_source():
    net = network()
    net.ext_grid["in_service"] = False
    return net


@pytest.mark.parametrize("inverse_y", (True, False))
@pytest.mark.parametrize("make", (network, lone_bus, lambda: two_islands()[0], line_open_at_both_ends,
                                  island_with_a_motor, island_with_a_current_source, no_source),
                         ids=("connected", "lone bus", "two islands", "line open at both ends", "motor island",
                              "current source island", "no source"))
@pytest.mark.parametrize("fault", FAULTS)
def test_without_the_connectivity_check_the_results_are_the_same(fault, make, inverse_y):
    expected = sc_tables(run(make(), fault, return_all_currents=False, inverse_y=inverse_y))
    net = make()
    for _ in range(2):  # on a network not calculated before, and calculated
        run(net, fault, return_all_currents=False, inverse_y=inverse_y, check_connectivity=False)
        assert_tables_equal(sc_tables(net), expected)


@pytest.mark.parametrize("fault", FAULTS)
def test_without_the_connectivity_check_an_earlier_calculation_is_not_read(fault):
    def machines(count, in_service=True):
        net = network()
        for _ in range(count):
            create_gen(net, 2, p_mw=0, sn_mva=50, vn_kv=20, xdss_pu=0.2, rdss_ohm=0.08, cos_phi=0.8,
                       in_service=in_service)
        return net

    net = machines(1)
    run(net, fault)
    net.gen["in_service"] = False
    run(net, fault, check_connectivity=False)
    assert_tables_equal(sc_tables(net), sc_tables(run(machines(1, in_service=False), fault)))
    # and one more generator than before
    net = machines(1)
    run(net, fault)
    net.gen = machines(2).gen
    run(net, fault, check_connectivity=False)
    assert_tables_equal(sc_tables(net), sc_tables(run(machines(2), fault)))


@pytest.mark.parametrize("fault", FAULTS)
@pytest.mark.parametrize("return_all_currents", (False, True))
def test_no_source_in_service_gives_no_branch_result_and_no_exception(fault, return_all_currents):
    net = network()
    net.ext_grid.in_service = False
    run(net, fault, return_all_currents=return_all_currents)
    assert net.res_bus_sc.ikss_ka.isna().all()
    assert net.res_line_sc.filter(like="ikss1_").isna().all().all()


@pytest.mark.parametrize("return_all_currents", (False, True))
def test_a_two_phase_fault_to_earth_gives_branch_results(return_all_currents):
    """
    Without sequence_results, its branch magnitudes are the largest phase current at each end, without the clocks
    (as pandapower's columns of every fault): those of the sequence results where no clock turns.
    """
    plain = run(network(), "2ph-e", return_all_currents=return_all_currents, sequence_results=False)
    full = network()
    full.trafo.shift_degree = 0.
    run(full, "2ph-e", return_all_currents=return_all_currents)
    for end in ("from", "to"):
        largest = np.abs(np.array(end_phases(full.res_line_sc, end))).max(axis=0)
        assert np.allclose(plain.res_line_sc["ikss_%s_ka" % end], np.nan_to_num(largest), rtol=1e-9)
    with pytest.raises(NotImplementedError):
        calc_sc(network(), fault="2ph-e", branch_results=True, ip=True)


@pytest.mark.parametrize("fault", FAULTS)
def test_the_chosen_branches_give_what_every_branch_gives(fault):
    net = run(iec_60909_4(), fault)
    every = sc_tables(net)
    chosen = {"line": net.line.index[:2], "trafo3w": net.trafo3w.index[-1:]}
    run(net, fault, branches=chosen)
    assert set(net.res_line_sc.index.get_level_values(0)) == set(chosen["line"])
    assert set(net.res_trafo3w_sc.index.get_level_values(0)) == set(chosen["trafo3w"])
    assert not len(net.res_trafo_sc)
    for table, elements in (("res_line_sc", chosen["line"]), ("res_trafo3w_sc", chosen["trafo3w"])):
        expected = every[table].loc[list(elements)]
        pd.testing.assert_frame_equal(net[table], expected, check_exact=False, rtol=1e-9, atol=1e-12)


@pytest.mark.parametrize("branches, options, message", [
    ({"line": [0]}, {"return_all_currents": False}, "return_all_currents"),
    ({"gen": [0]}, {}, "without branch results"),
    ({"line": [99]}, {}, "do not exist"),
    ([0], {}, "dict"),
])
def test_the_option_branches_is_checked(branches, options, message):
    with pytest.raises(ValueError, match=message):
        run(network(), "3ph", branches=branches, **options)


@pytest.mark.parametrize("fault", FAULTS)
def test_the_groups_give_what_one_group_gives(fault, monkeypatch):
    """
    Faults solved one by one give what they give together, with power station units, and with both inverse_y.
    In a fault to earth, the zero-sequence voltage of a part behind a delta winding is left out of the second
    comparison: pandapower's zero sequence joins it to the rest through 1e20 per unit (GO-833 opens them).
    """
    net = iec_60909_4()
    run(net, fault)
    together = sc_tables(net)
    monkeypatch.setattr(currents, "BRANCH_RESULTS_ENTRIES", 1)
    run(net, fault)
    assert_tables_equal(sc_tables(net), together)
    run(net, fault, inverse_y=False)
    found = sc_tables(net)
    if fault in ("1ph", "2ph-e"):
        for tables in (found, together):
            for table, frame in tables.items():
                tables[table] = frame.drop(columns=[c for c in frame.columns if c.startswith(("vm0", "va0", "vm_",
                                                                                             "va_"))])
    # an inverse and a factorization round differently: currents of 1e-7 kA turn by some 1e-6 degree
    assert_tables_equal(found, together, rtol=1e-6, degree_tol=1e-4)


def test_a_loop_whose_clocks_disagree_is_not_computed(caplog):
    net = network()
    create_transformer_from_parameters(net, 1, 2, sn_mva=40, vn_hv_kv=110, vn_lv_kv=20, vk_percent=12,
                                       vkr_percent=0.5, pfe_kw=0, i0_percent=0, shift_degree=0, vector_group="Dyn",
                                       vk0_percent=11, vkr0_percent=0.5, mag0_percent=100, mag0_rx=0,
                                       si0_hv_partial=0.9)
    with caplog.at_level(logging.WARNING):
        run(net, "2ph", bus=2)
    assert "disagree around a loop" in caplog.text and "trafo" in caplog.text
    assert net.res_line_sc.filter(like="ikss1_").isna().all().all()
    assert np.isfinite(net.res_bus_sc.at[2, "ikss_ka"])


@pytest.mark.parametrize("case", ("max", "min"))
def test_several_faults_give_one_faults_results_per_end(case):
    """Without return_all_currents, an end gives every sequence of the fault whose largest phase current there is
    the largest (or the smallest non-zero)."""
    every = run(network(), "1ph", case=case)
    net = run(network(), "1ph", case=case, return_all_currents=False)
    for line, res in net.res_line_sc.iterrows():
        rows = every.res_line_sc.loc[line]
        largest = pd.Series(np.abs(np.array(end_phases(rows, "from"))).max(axis=0), index=rows.index)
        largest[~(largest > 1e-10)] = np.nan
        faulted = largest.idxmax() if case == "max" else largest.idxmin()
        assert np.allclose(end_sequences(res, "from"), end_sequences(rows.loc[faulted], "from"), rtol=1e-12)


# the current sources in the branch ends of a three-phase fault, case "max"

INVERSE_Y = pytest.mark.parametrize("inverse_y", (True, False), ids=("Inverse Y", "LU factorization"))
ENDS = {"line": ("from", "to"), "trafo": ("hv", "lv"), "trafo3w": ("hv", "mv", "lv"), "impedance": ("from", "to")}
# the clocks of the trafos and of the trafo3w of sources_at_three_levels, and the positive sequence's lag by level
TRAFO_CLOCKS, MV_CLOCK, LV_CLOCK = (150., 330.), 30., 210.
LAG = np.array([0., 150., 150. + 30., 150. + 210., 150. + 30. + 330.])


def sources_at_three_levels(clocks=True, loop=False, ratio=1., angle=None):
    """
    five_voltage_levels (sources at 20, 10 and 0.4 kV) with its transformers' clocks in series, a second trafo in
    parallel with the 220/110 kV one, an impedance in parallel with the 110 kV line, and, with loop, a 110/20 kV trafo
    in parallel with the trafo3w and the 20 kV line; ratio off the trafos' rated one.
    """
    net = five_voltage_levels()
    net.trafo["shift_degree"] = TRAFO_CLOCKS
    net.trafo3w["shift_mv_degree"], net.trafo3w["shift_lv_degree"] = MV_CLOCK, LV_CLOCK
    create_transformer_from_parameters(net, 5, 1, 60., 220., 110., 0.5, 12., 0., 0., shift_degree=TRAFO_CLOCKS[0])
    create_impedance(net, 1, 6, rft_pu=0.02, xft_pu=0.1, sn_mva=100.)
    if loop:
        create_transformer_from_parameters(net, 6, 7, 30., 110., 20., 0.5, 12., 0., 0., shift_degree=MV_CLOCK)
    net.trafo["vn_hv_kv"] *= ratio
    if not clocks:
        net.trafo["shift_degree"] = net.trafo3w["shift_mv_degree"] = net.trafo3w["shift_lv_degree"] = 0.
    if angle is not None:
        net.sgen["current_angle_degree"] = angle
    return net


SOURCE_NETWORKS = pytest.mark.parametrize("options", (
    {}, {"loop": True}, {"ratio": 1.04}, {"ratio": 1.04, "loop": True, "angle": -70.}), ids=str)


def source_by_a_weak_line(sn_mva=100.):
    """110 kV: A-B-P with a current source at P, and from A a long line to X and a short one to Y."""
    net = two_parts(sources=())
    net.ext_grid.loc[1, "in_service"] = False
    create_line_from_parameters(net, 0, 3, 1., r_ohm_per_km=64., x_ohm_per_km=640., c_nf_per_km=0., max_i_ka=1.,
                                r0_ohm_per_km=192., x0_ohm_per_km=1920., c0_nf_per_km=0.)
    create_sgen(net, 2, p_mw=0., sn_mva=sn_mva, k=1.2, current_source=True)
    return net


def end_voltage(res, name, end):
    return res["vm%s_%s_pu" % (name, end)] * np.exp(1j * np.deg2rad(res["va%s_%s_degree" % (name, end)]))


def every_end(net):
    """(table, its results, end, its buses per row, the faulted buses per row) of every branch end."""
    for table, ends in ENDS.items():
        if not len(net[table]):
            continue
        res = net["res_%s_sc" % table]
        for end in ends:
            if len(res):
                element, fault = (res.index.get_level_values(level) for level in (0, 1))
                yield table, res, end, net[table][end + "_bus"].loc[element].values, fault.values


@INVERSE_Y
@pytest.mark.parametrize("return_all_currents", (True, False))
def test_the_branches_of_a_three_phase_fault_hold_the_current_sources(return_all_currents, inverse_y):
    net = run(source_by_a_weak_line(), "3ph", bus=4, inverse_y=inverse_y, return_all_currents=return_all_currents)
    res = net.res_line_sc
    # lines A-B, B-P, X-Y, A-X: the source's current goes to the grid, and a part of it to the fault
    i_source = 1.2 * 100. / (np.sqrt(3) * 110.)
    assert np.allclose(res.ikss1_from_ka.values[:2], i_source, rtol=1e-9, atol=0)
    assert np.allclose(res.ikss1_from_ka.values[2:], 0.112765, rtol=0, atol=1e-6)
    for end in ("from", "to"):
        for phase in ("_a", "_b", "_c", "1"):
            assert np.allclose(res["ikss%s_%s_ka" % (phase, end)], res["ikss_%s_ka" % end], rtol=1e-9, atol=0)
            assert np.allclose(res["vm%s_%s_pu" % (phase, end)], res["vm_%s_pu" % end], rtol=1e-9, atol=1e-12)
        assert (res[["ikss0_%s_ka" % end, "ikss2_%s_ka" % end, "vm0_%s_pu" % end, "vm2_%s_pu" % end]] == 0).all().all()


@INVERSE_Y
@SOURCE_NETWORKS
def test_the_branches_hold_the_current_sources_of_pandapowers_columns(options, inverse_y):
    """
    Every bus faulted: at every end, the current of pandapower's columns (a line's with its angle); at the ends
    of the trafos, also off their ratio, the currents and voltages of the internal case. The clocks turn the
    whole phasor.
    """
    flat = run(sources_at_three_levels(clocks=False, **options), "3ph", inverse_y=inverse_y)
    for table, res, end, _, _ in every_end(flat):
        if table == "impedance":
            continue  # pandapower gives it no column of its own
        assert (res["ikss_%s_ka" % end] > 0).any()
        assert np.allclose(res["ikss1_%s_ka" % end], res["ikss_%s_ka" % end], rtol=1e-9, atol=1e-9)
        if table == "line":
            expected = res["ikss_%s_ka" % end] * np.exp(1j * np.deg2rad(res["ikss_%s_degree" % end]))
            assert np.allclose(end_phasor(res, "1", end), expected, rtol=1e-9, atol=1e-9)
            if "ratio" not in options:
                expected = res["vm_%s_pu" % end] * np.exp(1j * np.deg2rad(res["va_%s_degree" % end]))
                assert np.allclose(end_voltage(res, "1", end), expected, rtol=1e-9, atol=1e-9)

    internal, lookup = flat["ppci"]["internal"], flat._pd2ppc_lookups
    v_ikss = internal["V_ikss"] + (0. if internal["valid_V"] else 1.1)  # without the pre-fault voltage off ratio
    first = lookup["branch"]["trafo"][0]
    column = {bus: ix for ix, bus in enumerate(internal["br_res_ks_ppci_bus"])}
    for side, end in (("f", "hv"), ("t", "lv")):
        for (trafo, fault), res in flat.res_trafo_sc.iterrows():
            at = first + trafo, column[lookup["bus"][fault]]
            expected = internal["branch_ikss_" + side][at] * np.exp(1j * np.deg2rad(
                internal["branch_ikss_angle_" + side][at]))
            assert np.isclose(end_phasor(res, "1", end), expected, rtol=1e-9, atol=1e-9)
            expected = v_ikss[lookup["bus"][flat.trafo.at[trafo, end + "_bus"]], at[1]]
            assert np.isclose(end_voltage(res, "1", end), expected, rtol=1e-9, atol=1e-9)

    net = run(sources_at_three_levels(**options), "3ph", inverse_y=inverse_y)
    for (_, res, end, bus, fault), (_, expected, _, _, _) in zip(every_end(net), every_end(flat)):
        turn = np.exp(1j * np.deg2rad(LAG[fault % 5] - LAG[bus % 5]))
        assert np.allclose(end_phasor(res, "1", end), end_phasor(expected, "1", end) * turn, rtol=1e-9, atol=1e-9)
        assert np.allclose(end_voltage(res, "1", end), end_voltage(expected, "1", end) * turn, rtol=1e-9, atol=1e-9)


@INVERSE_Y
@SOURCE_NETWORKS
def test_kirchhoff_at_the_buses_without_source_or_fault(options, inverse_y):
    net = run(sources_at_three_levels(**options), "3ph", inverse_y=inverse_y)
    for s in SEQUENCES:
        total, largest = np.zeros((10, 10), dtype=complex), np.zeros((10, 10))
        for _, res, end, bus, fault in every_end(net):
            np.add.at(total, (bus, fault), end_phasor(res, s, end))
            np.maximum.at(largest, (bus, fault), res["ikss%s_%s_ka" % (s, end)])
        for bus in set(net.bus.index) - set(net.ext_grid.bus) - set(net.sgen.bus):
            healthy = np.arange(10) != bus
            assert np.all(np.abs(total[bus, healthy]) <= 1e-9 * np.maximum(largest[bus, healthy], 1.))
            assert (largest[bus, healthy] > 0).any() == (s == "1")


@INVERSE_Y
def test_the_sources_with_a_fault_impedance_chosen_branches_and_groups_of_one(inverse_y, monkeypatch):
    options = {"inverse_y": inverse_y, "r_fault_ohm": 1., "x_fault_ohm": 2.}
    every = run(sources_at_three_levels(), "3ph", **options)
    assert np.allclose(every.res_line_sc.ikss1_from_ka, every.res_line_sc.ikss_from_ka, rtol=1e-9, atol=1e-9)
    monkeypatch.setattr(currents, "BRANCH_RESULTS_ENTRIES", 1)
    branches = {"line": [4, 1], "trafo": [1], "trafo3w": [0], "impedance": [0]}
    net = run(sources_at_three_levels(), "3ph", branches=branches, **options)
    for table, index in branches.items():
        expected = every["res_%s_sc" % table].loc[index]
        assert_tables_equal({table: net["res_%s_sc" % table]}, {table: expected}, rtol=1e-9)


@INVERSE_Y
def test_a_switch_holds_the_current_sources(inverse_y):
    net = source_by_a_weak_line()
    create_switch(net, 1, 0, et="l")  # at B, the to end of A-B
    create_switch(net, 2, create_bus(net, 110.), et="b", z_ohm=1.)
    net.sgen.loc[0, "bus"] = 5
    run(net, "3ph", bus=4, inverse_y=inverse_y, branches={"switch": [0, 1], "line": [0]})
    expected = 1.2 * 100. / (np.sqrt(3) * 110.)
    assert np.allclose(net.res_switch_sc.ikss1_ka, expected, rtol=1e-9, atol=0)
    at_the_line = net.res_line_sc.loc[[(0, 4)]]
    assert np.allclose(switch_sequences(net.res_switch_sc.loc[[(0, 4)]]), end_sequences(at_the_line, "to"), atol=1e-12)


@INVERSE_Y
@pytest.mark.parametrize("return_all_currents", (True, False))
def test_the_branches_hold_the_sources_of_the_faults_part_only(return_all_currents, inverse_y):
    options = {"inverse_y": inverse_y, "return_all_currents": return_all_currents}
    for bus, own, outside in ((0, 2, [2]), (4, 3, [0, 1])):
        net, expected = (run(two_parts(sources), "3ph", bus=bus, **options) for sources in ((2, 3), (own,)))
        assert_tables_equal(sc_tables(net), sc_tables(expected))
        sequences = net.res_line_sc.filter(regex=r"(ikss|vm|va)(_[abc]|\d)_").isna()
        assert sequences.values[outside].all() and not sequences.drop(sequences.index[outside]).values.any()


@pytest.mark.parametrize("return_all_currents", (True, False))
@pytest.mark.parametrize("fault, case", [("3ph", "min")] + [(f, c) for f in FAULTS[1:] for c in ("max", "min")])
def test_the_other_faults_hold_the_equivalent_voltage_source_only(fault, case, return_all_currents):
    tables = []
    for in_service in (True, False):
        net = source_by_a_weak_line()
        net.ext_grid[["s_sc_min_mva", "rx_min", "x0x_min", "r0x0_min"]] = [1500., 0.1, 1., 0.1]
        net.line["endtemp_degree"] = 80.
        net.sgen["in_service"] = in_service
        run(net, fault, case=case, return_all_currents=return_all_currents)
        tables.append(net.res_line_sc.filter(regex=r"(ikss|vm|va)(_[abc]|\d)_"))
    assert (tables[0].ikss1_from_ka > 0).any()
    pd.testing.assert_frame_equal(*tables, check_exact=True)


def test_the_superposition_method_holds_no_current_source_in_the_sequence_columns():
    net = source_by_a_weak_line()
    net.sgen["kappa"] = 1.2
    net.sgen["p_mw"] = 50.
    runpp(net)
    run(net, "3ph", bus=4, use_pre_fault_voltage=True)
    assert np.isclose(net.res_line_sc.at[(2, 4), "ikss1_to_ka"], net.res_bus_sc.at[4, "ikss1_ka"], rtol=1e-9, atol=0)


def assert_one_fault_kept(net, every):
    """Every end of net gives the fault of every with the largest current and, among equal ones, voltage there."""
    tied_ends = 0
    for table, ends in ENDS.items():
        for element, res in net["res_%s_sc" % table].iterrows() if len(net[table]) else ():
            rows = every["res_%s_sc" % table].loc[element]
            for end in ends:
                current = rows[["ikss_%s_%s_ka" % (p, end) for p in "abc"]].max(axis=1)
                tied = rows[current >= current.max() * (1 - 1e-9)]
                expected = tied.loc[tied["vm1_%s_pu" % end].idxmax()]
                tied_ends += np.ptp(tied["vm1_%s_pu" % end]) > 1e-6
                for s in SEQUENCES:
                    assert np.isclose(end_phasor(res, s, end), end_phasor(expected, s, end), rtol=1e-9, atol=1e-9)
                    assert np.isclose(end_voltage(res, s, end), end_voltage(expected, s, end), rtol=1e-9, atol=1e-9)
    return tied_ends


def power_station_units_and_sources():
    net = iec_60909_4()
    for bus in (3, 5, 7, 8):
        create_sgen(net, bus, p_mw=0., sn_mva=20., k=1.2, current_source=True)
    return net


def kept_in_every_way(make, fault, monkeypatch, **options):
    """The network solved at every bus without return_all_currents: with both inverse_y, the faults in one group or
    one by one, and in either order."""
    module = sys.modules[calc_sc.__module__]
    groups = module._fault_groups
    for inverse_y in (True, False):
        for split in (None, 1, -1):
            if split is not None:
                monkeypatch.setattr(module, "_fault_groups", lambda net, ppci, bus_idx: [
                    b for group in groups(net, ppci, bus_idx) for b in np.split(group, len(group))[::split]])
            for order in (1, -1):
                net = make()
                yield run(net, fault, bus=net.bus.index.values[::order], inverse_y=inverse_y,
                          return_all_currents=False, **options)
            monkeypatch.setattr(module, "_fault_groups", groups)


@pytest.mark.parametrize("make, tied_ends", (
    (lambda: source_by_a_weak_line(600.), 2), (lambda: sources_at_three_levels(loop=True), 0),
    (power_station_units_and_sources, 0)), ids=("weak line", "three levels", "power station units"))
def test_the_fault_kept_does_not_depend_on_the_solution_the_groups_or_the_order(make, tied_ends, monkeypatch):
    """A source's current alone is the same in every fault beyond it: the end gives the fault with the largest
    voltage."""
    every = run(make(), "3ph")
    for net in kept_in_every_way(make, "3ph", monkeypatch):
        assert assert_one_fault_kept(net, every) == tied_ends


def test_two_faults_alike_but_for_the_direction_give_the_same_one_in_every_way(monkeypatch):
    """
    Two equal trafos from buses 0 and 1 to bus 2, in case "min": the faults at 0 and at 1 give their lv ends the same
    current and voltage, in opposite directions. Nothing physical chooses: it is always the same fault.
    """
    def make():
        return load_network("tr60909-4-clause-4", "max")

    every = run(make(), "3ph", case="min").res_trafo_sc.loc[0]
    assert np.isclose(every.ikss1_lv_ka[0], every.ikss1_lv_ka[1], rtol=1e-12)
    assert np.isclose(every.vm1_lv_pu[0], every.vm1_lv_pu[1], rtol=1e-12)
    assert np.isclose(abs(every.ikss1_lv_degree[0] - every.ikss1_lv_degree[1]), 180.)
    for net in kept_in_every_way(make, "3ph", monkeypatch, case="min"):
        assert np.isclose(net.res_trafo_sc.ikss1_lv_degree[0], every.ikss1_lv_degree[0])
        assert np.isclose(net.res_trafo_sc.vm1_hv_pu[0], 0., atol=1e-9)  # of its tied faults, the one at its hv bus


def test_the_current_sources_can_change_the_fault_kept():
    """Line B-P: the fault at P without the source, and with a large one a fault that its current crosses."""
    without = source_by_a_weak_line(600.)
    without.sgen["in_service"] = False
    nets = without, source_by_a_weak_line(600.)
    without, net = (run(n, "3ph", return_all_currents=False).res_line_sc for n in nets)
    assert without.ikss1_from_ka.at[1] < 3.
    assert np.isclose(net.ikss1_from_ka.at[1], 1.2 * 600. / (np.sqrt(3) * 110.), rtol=1e-9, atol=0)
    assert np.allclose(net.ikss1_from_ka, net.ikss_from_ka, rtol=1e-9, atol=0)


def grid_110kv(*levels, sn_mva=100.):
    """A 110 kV grid at bus 0 and a bus per voltage level given, from bus 1."""
    net = create_empty_network(sn_mva=sn_mva)
    create_bus(net, 110.)
    create_ext_grid(net, 0, s_sc_max_mva=2000., s_sc_min_mva=1500., rx_max=0.1, rx_min=0.1, x0x_max=1.5, r0x0_max=0.2,
                    x0x_min=1.5, r0x0_min=0.2)
    for vn_kv in levels:
        create_bus(net, vn_kv)
    return net


def overhead_line(net, f, t, c0=0., **kwargs):
    return create_line_from_parameters(net, f, t, 10., r_ohm_per_km=0.1, x_ohm_per_km=0.35, c_nf_per_km=0., max_i_ka=1.,
                                       r0_ohm_per_km=0.3, x0_ohm_per_km=1.05, c0_nf_per_km=c0, endtemp_degree=80.,
                                       **kwargs)


def two_windings(net, hv, lv, vector_group, vn_lv_kv=None):
    """A trafo of 40 MVA without zero-sequence magnetisation, at its buses' voltages but for vn_lv_kv."""
    return create_transformer_from_parameters(
        net, hv, lv, 40., net.bus.vn_kv[hv], vn_lv_kv or net.bus.vn_kv[lv], 0.5, 12., 0., 0.,
        vector_group=vector_group, vk0_percent=12., vkr0_percent=0.5, mag0_percent=1e15, mag0_rx=0.,
        si0_hv_partial=0.5)


def three_windings(net, hv, mv, lv, vector_group, vn_mv_kv=None):
    kv = net.bus.vn_kv
    return create_transformer3w_from_parameters(
        net, hv, mv, lv, vn_hv_kv=kv[hv], vn_mv_kv=vn_mv_kv or kv[mv], vn_lv_kv=kv[lv], sn_hv_mva=40., sn_mv_mva=40.,
        sn_lv_mva=40., vk_hv_percent=10., vk_mv_percent=10., vk_lv_percent=10., vkr_hv_percent=0.5,
        vkr_mv_percent=0.5, vkr_lv_percent=0.5, pfe_kw=0., i0_percent=0., vector_group=vector_group,
        vk0_hv_percent=10., vk0_mv_percent=10., vk0_lv_percent=10., vkr0_hv_percent=0.5, vkr0_mv_percent=0.5,
        vkr0_lv_percent=0.5)


# each network, and its parts without a zero-sequence path to earth: {bus: V(0) there over that of a common point}
def radial(vector_group):
    """Two lines from the delta winding of the transformer, and a healthy feeder."""
    if vector_group == "YNd":
        net = grid_110kv(20., 20., 20., 20.)
        two_windings(net, 0, 1, vector_group)
    else:  # fed from the star of a Dyn, its delta at 220 kV
        net = grid_110kv(220., 220., 220., 220.)
        two_windings(net, 1, 0, vector_group)
    for f, t in ((1, 2), (2, 3), (1, 4)):
        overhead_line(net, f, t)
    return net, [{1: 1., 2: 1., 3: 1., 4: 1.}]


def meshed():
    """A ring with an impedance in it and a bus-bus switch with impedance, behind a YNd."""
    net = grid_110kv(20., 20., 20., 20., 20.)
    two_windings(net, 0, 1, "YNd")
    for f, t in ((1, 2), (2, 3), (3, 1), (3, 4)):
        overhead_line(net, f, t)
    create_impedance(net, 2, 4, rft_pu=0.1, xft_pu=0.4, rft0_pu=0.3, xft0_pu=1.2, rtf0_pu=0.3, xtf0_pu=1.2,
                     sn_mva=100., gf0_pu=0., bf0_pu=0., gt0_pu=0., bt0_pu=0.)
    create_switch(net, 4, 5, et="b", z_ohm=0.5)
    return net, [{1: 1., 2: 1., 3: 1., 4: 1., 5: 1.}]


def behind_a_three_winding_delta():
    """Two parts: the lines of a YNynd's delta, and those of a YNd; the YNynd's star is earthed."""
    net = grid_110kv(20., 10., 10., 10., 20., 20.)
    three_windings(net, 0, 1, 2, "YNynd")
    two_windings(net, 0, 5, "YNd")
    for f, t in ((2, 3), (2, 4), (5, 6)):
        overhead_line(net, f, t)
    return net, [{2: 1., 3: 1., 4: 1.}, {5: 1., 6: 1.}]


def two_stars(vn_lv_kv=10.5, parallel=None):
    """A YNyn of 20/vn_lv_kv between lines at 20 and 10 kV, behind a YNd, with another of 20/parallel beside it."""
    net = grid_110kv(20., 20., 10., 10.)
    two_windings(net, 0, 1, "YNd")
    for vn_kv in (vn_lv_kv, parallel):
        if vn_kv is not None:
            two_windings(net, 2, 3, "YNyn", vn_lv_kv=vn_kv)
    overhead_line(net, 1, 2)
    overhead_line(net, 3, 4)
    return net, [{1: 1., 2: 1., 3: vn_lv_kv / 10., 4: vn_lv_kv / 10.}]


def two_stars_of_a_trafo3w():
    """A YNyny of 20/10.5/10 behind a YNd; its unearthed star leaves the line there a part of its own."""
    net = grid_110kv(20., 10., 10., 10., 10.)
    two_windings(net, 0, 1, "YNd")
    three_windings(net, 1, 2, 3, "YNyny", vn_mv_kv=10.5)
    overhead_line(net, 2, 4)
    overhead_line(net, 3, 5)
    return net, [{1: 1., 2: 1.05, 4: 1.05}, {3: 1., 5: 1.}]


UNEARTHED = {"YNd": lambda: radial("YNd"), "Dyn": lambda: radial("Dyn"), "meshed": meshed,
             "trafo3w delta and YNd": behind_a_three_winding_delta, "YNyn": two_stars,
             "trafo3w YNyny": two_stars_of_a_trafo3w}
UNEARTHED_NETWORKS = pytest.mark.parametrize("make", UNEARTHED.values(), ids=UNEARTHED)


@UNEARTHED_NETWORKS
@pytest.mark.parametrize("case, c", (("max", 1.1), ("min", 1.)))
@pytest.mark.parametrize("inverse_y", (True, False))
def test_no_zero_sequence_current_flows_where_nothing_earths_the_fault(make, case, c, inverse_y):
    """
    By hand: a "2ph-e" fault at each bus of a part with no path to earth is the "2ph" one, with V(2) = c / 2 there.
    No zero-sequence current flows in the part, so that V(0) is c / 2 at the fault and, in its part, follows the
    ratios from it; it is none in the other parts. The faulted phases are at earth, and phase a at 3/2 of c.
    """
    net, parts = make()
    run(net, "2ph-e", case=case, inverse_y=inverse_y, bus=[b for part in parts for b in part])
    two_phase = run(make()[0], "2ph", case=case, inverse_y=inverse_y, bus=[b for part in parts for b in part])
    assert net.res_bus_sc.note.str.endswith("solved as a line-to-line fault").all()
    part_of = {b: part for part in parts for b in part}
    for table, res, end, buses, faults in every_end(net):
        expected = [c / 2 * part_of[k].get(b, 0.) / part_of[k][k] for b, k in zip(buses, faults)]
        v0 = res["vm0_%s_pu" % end] * np.exp(1j * np.deg2rad(res["va0_%s_degree" % end]))
        assert np.allclose(v0, expected, rtol=0, atol=1e-9), (table, end)
        assert np.allclose(res["ikss0_%s_ka" % end], 0, atol=1e-9), (table, end)
        at_fault = buses == faults
        for phase, voltage in (("a", 1.5 * c), ("b", 0.), ("c", 0.)):
            assert np.allclose(res["vm_%s_%s_pu" % (phase, end)][at_fault], voltage, atol=1e-9)
        for column in ("ikss1", "ikss2", "ikss_a", "ikss_b", "ikss_c"):
            column = "%s_%s_ka" % (column, end)
            assert np.allclose(res[column], two_phase["res_%s_sc" % table][column], rtol=1e-9, atol=1e-9)
    if len(net.switch):
        assert np.allclose(net.res_switch_sc.ikss0_ka, 0, atol=1e-9)


@UNEARTHED_NETWORKS
@pytest.mark.parametrize("return_all_currents", (True, False))
@pytest.mark.parametrize("case", ("max", "min"))
def test_pandapowers_branch_currents_are_those_of_the_two_phase_fault_where_nothing_earths_it(
        make, return_all_currents, case):
    """Also without sequence_results, and with the fault kept per end among those of every unearthed bus."""
    buses = [b for part in make()[1] for b in part]
    found, expected = (run(make()[0], fault, bus=buses, case=case, return_all_currents=return_all_currents,
                           sequence_results=False) for fault in ("2ph-e", "2ph"))
    for table in ("res_line_sc", "res_trafo_sc", "res_trafo3w_sc", "res_switch_sc"):
        for column in found[table].columns.intersection(["ikss_ka", "ikss_from_ka", "ikss_to_ka", "ikss_hv_ka",
                                                         "ikss_mv_ka", "ikss_lv_ka"]):
            assert np.allclose(found[table][column], expected[table][column], rtol=1e-9, atol=1e-9), (table, column)


@UNEARTHED_NETWORKS
def test_one_fault_kept_per_end_is_one_of_the_faults_where_nothing_earths_them(make):
    net = run(make()[0], "2ph-e", return_all_currents=False)
    assert_one_fault_kept(net, run(make()[0], "2ph-e"))


@UNEARTHED_NETWORKS
@pytest.mark.parametrize("fault", FAULTS)
@pytest.mark.parametrize("return_all_currents", (True, False))
def test_no_result_depends_on_the_networks_base(make, fault, return_all_currents):
    """What is written per unit to solve the network, such as 1 pu to earth where nothing earths it, is in no result."""
    tables = []
    for sn_mva in (1., 100.):
        net = make()[0]
        net.sn_mva = sn_mva
        run(net, fault, return_all_currents=return_all_currents)
        tables.append({**sc_tables(net), "res_ext_grid_sc": net.res_ext_grid_sc})
    for table in tables[0]:
        found, expected = (t[table].select_dtypes("number") for t in tables)
        magnitudes = [column for column in found if not column.endswith("_degree")]
        assert np.allclose(found[magnitudes], expected[magnitudes], rtol=1e-8, atol=1e-9, equal_nan=True), table


@UNEARTHED_NETWORKS
def test_a_very_weak_earthing_tends_to_none(make):
    """Each part earthed through 1 Mohm, which the zero-sequence network holds as any earthing, at one bus."""
    none, parts = make()
    weak = make()[0]
    for part in parts:
        create_shunt(weak, max(part), q_mvar=0., rn_ohm=1e6)
    buses = [b for part in parts for b in part]
    run(none, "2ph-e", bus=buses)
    run(weak, "2ph-e", bus=buses)
    assert (weak.res_bus_sc.note == "").all()
    for (table, found, end, _, _), (_, expected, _, _, _) in zip(every_end(none), every_end(weak)):
        for column in ("ikss0_%s_ka", "ikss_a_%s_ka", "ikss_b_%s_ka", "ikss_c_%s_ka", "vm0_%s_pu", "vm_a_%s_pu",
                       "vm_b_%s_pu", "vm_c_%s_pu"):
            assert np.allclose(found[column % end], expected[column % end], rtol=0, atol=2e-4), (table, column % end)


def test_a_part_the_lines_capacitance_earths_feeds_the_fault_by_it():
    """By hand: a healthy feeder carries the current of its own capacitance at V(0), w C0 V(0), and it is not noted."""
    net, _ = radial("YNd")
    net.line["c0_nf_per_km"] = 250.
    run(net, "2ph-e", bus=3)
    assert net.res_bus_sc.note.at[3] == ""
    feeder = net.res_line_sc.loc[(2, 3)]
    by_hand = 2 * np.pi * 50 * 250e-9 * 10 * feeder.vm0_from_pu * 20 / np.sqrt(3)
    assert feeder.vm0_from_pu > 0.5
    # but for the line's own series impedance, w C0 X(0) / 4
    assert np.isclose(feeder.ikss0_from_ka, by_hand, rtol=3e-3)


@pytest.mark.parametrize("parallel", (10.5, 10.5 * (1 + 1e-6)), ids=("equal", "rounded"))
def test_stars_in_parallel_of_equal_ratio_carry_no_zero_sequence_current(parallel):
    """Equal but for the rounding of their data."""
    net, (part,) = two_stars(parallel=parallel)
    run(net, "2ph-e", bus=list(part))
    for table, res, end, buses, faults in every_end(net):
        expected = [0.55 * part.get(b, 0.) / part[k] for b, k in zip(buses, faults)]
        assert np.allclose(res["vm0_%s_pu" % end], expected, rtol=0, atol=2e-6), (table, end)
        assert np.allclose(res["ikss0_%s_ka" % end], 0, atol=2e-5), (table, end)


@pytest.mark.parametrize("inverse_y", (True, False))
def test_stars_in_parallel_of_different_ratio_leave_the_branches_of_their_part_not_computed(inverse_y):
    """
    No voltage leaves two windings in parallel of 20/10 and 20/10.5 kV without current: the zero sequence of a fault
    in their part is NaN at its ends, never a number, and what holds it too. The positive and the negative
    sequence, the ends outside the part and the faults outside it are computed.
    """
    net, (part,) = two_stars(vn_lv_kv=10., parallel=10.5)
    run(net, "2ph-e", inverse_y=inverse_y)
    two_phase = run(two_stars(vn_lv_kv=10., parallel=10.5)[0], "2ph", inverse_y=inverse_y)
    for table, res, end, buses, faults in every_end(net):
        unknown = np.isin(buses, list(part)) & np.isin(faults, list(part))
        of_the_end = [column for column in res if "_%s_" % end in column]
        holds_zero = [c for c in of_the_end if c.startswith(("ikss0", "va0", "vm0", "ikss_a", "ikss_b", "ikss_c", "vm_a",
                                                             "vm_b", "vm_c", "va_a", "va_b", "va_c"))]
        assert len(holds_zero) == 16
        assert res.loc[unknown, holds_zero + ["ikss_%s_ka" % end]].isna().all(axis=None)
        assert res.loc[~unknown, holds_zero + ["ikss_%s_ka" % end]].notna().all(axis=None)
        for column in ("ikss1_%s_ka", "ikss2_%s_ka", "vm1_%s_pu", "vm2_%s_pu"):
            assert np.allclose(res[column % end][unknown],
                               two_phase["res_%s_sc" % table][column % end][unknown], rtol=1e-9, atol=1e-9)
    assert net.res_line_sc.ikss_ka.isna().equals(net.res_line_sc.ikss_from_ka.isna())


@pytest.mark.parametrize("sequence_results", (True, False))
@pytest.mark.parametrize("case", ("max", "min"))
def test_an_end_is_not_computed_where_one_of_the_faults_kept_is_not(sequence_results, case):
    """The largest of several faults is not known where one of them is not; it is at the ends outside the part."""
    net, _ = two_stars(vn_lv_kv=10., parallel=10.5)
    run(net, "2ph-e", case=case, return_all_currents=False, sequence_results=sequence_results)
    assert net.res_line_sc[["ikss_ka", "ikss_from_ka", "ikss_to_ka"]].isna().all(axis=None)
    assert net.res_trafo_sc.ikss_lv_ka.isna().all()
    assert net.res_trafo_sc.ikss_hv_ka.notna().tolist() == [True, False, False]
    if sequence_results:
        assert net.res_line_sc[["ikss0_from_ka", "ikss1_from_ka", "vm0_to_pu", "vm1_to_pu"]].isna().all(axis=None)
        assert net.res_trafo_sc.ikss1_hv_ka.notna().tolist() == [True, False, False]

    # a fault outside the part alone
    run(net, "2ph-e", bus=0, case=case, return_all_currents=False, sequence_results=sequence_results)
    assert net.res_line_sc.ikss_ka.notna().all()
