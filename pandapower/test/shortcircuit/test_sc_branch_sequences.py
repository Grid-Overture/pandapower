# -*- coding: utf-8 -*-

# Copyright (c) 2016-2026 by University of Kassel and Fraunhofer Institute for Energy Economics
# and Energy System Technology (IEE), Kassel. All rights reserved.

"""
The sequence results at branch ends (sequence_results with branch_results): currents and voltages per phase
and per sequence with angle, turned by the transformers' clocks; fused switches; islands without a source, with
and without check_connectivity; the option branches and the faults solved in groups.
"""

import logging

import numpy as np
import pandas as pd
import pytest

from pandapower.create import create_bus, create_empty_network, create_ext_grid, create_gen, create_impedance, \
    create_line_from_parameters, create_motor, create_sgen, create_switch, create_transformer3w_from_parameters, \
    create_transformer_from_parameters
from pandapower.shortcircuit import currents
from pandapower.shortcircuit.calc_sc import calc_sc
from pandapower.test.shortcircuit.reference_cases import load_network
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
