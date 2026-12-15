# -*- coding: utf-8 -*-

"""
Branch results on GO Studio's reference cases (pandapower.test.shortcircuit.reference_cases): every fault at
every bus, the current at each branch end ("I" rows) and the voltage of each bus ("V" rows, unbalanced faults
only), per sequence with angle, with sequence_results, branch_results and return_all_currents.
"""

import numpy as np
import pandas as pd
import pytest

from pandapower.shortcircuit import calc_sc
from pandapower.test.shortcircuit.reference_cases import CASES, GO_834, LV_TOL_PERCENT, STUDY_CASES, \
    THREE_WINDING_ZERO, load_network, locations, mismatches, read_set, three_phase_turn, with_clocks

# the set's fault types and pandapower's
FAULTS = {"3ph": "3ph", "2ph": "2ph", "2ph-e": "2ph-e", "1ph-e": "1ph"}
# each branch table's ends: (end, the column of its bus)
ENDS = {
    "line": (("from", "from_bus"), ("to", "to_bus")),
    "trafo": (("hv", "hv_bus"), ("lv", "lv_bus")),
    "trafo3w": (("hv", "hv_bus"), ("mv", "mv_bus"), ("lv", "lv_bus")),
}
SEQUENCES = (("zero", "0"), ("positive", "1"), ("negative", "2"))


def _sources(net):
    """The names of the sources: the set's rows of their current at the faulted bus are not branch ends."""
    return {name for table in ("gen", "ext_grid", "sgen", "motor") if table in net for name in net[table].name}


def _branch_ends(net):
    """{(element name, bus): (table, element, end)} and {bus: (table, element, end)} of a branch end there."""
    by_name, at_bus = {}, {}
    for table, ends in ENDS.items():
        for k, row in net[table].iterrows():
            for end, column in ends:
                by_name[(row["name"], int(row[column]))] = (table, k, end)
                at_bus.setdefault(int(row[column]), (table, k, end))
    return by_name, at_bus


def _found(net, rows, fault, turn):
    """
    The results of the set's rows as its columns: sequence currents (kA) at the element's end and sequence
    voltages (kV) of the bus, angles turned by `turn` (degrees per faulted bus).
    """
    where = locations(net)
    by_name, at_bus = _branch_ends(net)
    found = pd.DataFrame(np.nan, index=rows.index, columns=[
        "%s_%s" % (name, part) for name, _ in SEQUENCES for part in ("mag", "deg")])
    for k, row in rows.iterrows():
        faulted, at = int(where[row.location]), int(where[row.bus])
        if row.quantity == "I":
            table, element, end = by_name[(row.element, at)]
            pattern, scale = "ikss%s_" + end + "_ka", 1.
        else:
            table, element, end = at_bus[at]
            pattern, scale = "vm%s_" + end + "_pu", net.bus.at[at, "vn_kv"] / np.sqrt(3)
        res = net["res_%s_sc" % table].loc[(element, faulted)]
        for name, sequence in SEQUENCES:
            magnitude = pattern % sequence
            angle = magnitude.replace("vm", "va").rsplit("_", 1)[0] + "_degree"
            found.at[k, name + "_mag"] = res[magnitude] * scale
            found.at[k, name + "_deg"] = res[angle] + turn.get(faulted, 0.)
    return found


@pytest.mark.parametrize("fault", list(FAULTS))
@pytest.mark.parametrize("study_case", STUDY_CASES)
@pytest.mark.parametrize("case", CASES)
def test_branch_currents_and_bus_voltages_equal_the_set(case, study_case, fault):
    _check_against_the_set(case, study_case, fault)


@pytest.mark.xfail(strict=True, reason=GO_834)
@pytest.mark.parametrize("fault", ["2ph-e", "1ph-e"])
@pytest.mark.parametrize("study_case", STUDY_CASES)
@pytest.mark.parametrize("case", list(THREE_WINDING_ZERO))
def test_faults_to_earth_through_three_winding_transformers_equal_the_set(case, study_case, fault):
    _check_against_the_set(case, study_case, fault, three_winding_zero=True)


def _check_against_the_set(case, study_case, fault, three_winding_zero=False):
    """The set's rows of a fault, those whose fault goes through a three-winding zero sequence or the others."""
    rows = read_set(case)
    rows = rows[(rows.case == study_case) & (rows.fault == fault)]
    through = rows.location.isin(THREE_WINDING_ZERO.get(case, [])) & (fault in ("2ph-e", "1ph-e"))
    rows = rows[through == three_winding_zero]
    net = load_network(case, study_case)
    sources = _sources(net)
    assert set(rows.element.dropna()) - sources <= {name for table in ENDS for name in net[table].name}
    # the sources' currents at the faulted bus are not branch results: test_reference_cases_sources.py
    expected = rows[rows.quantity.isin(["I", "V"]) & ~rows.element.isin(sources)]
    # GO Studio turns no clock in a three-phase fault: its networks as they are
    if fault != "3ph":
        with_clocks(net, case)

    calc_sc(net, fault=FAULTS[fault], case=study_case, lv_tol_percent=LV_TOL_PERCENT, inverse_y=False,
            branch_results=True, return_all_currents=True, sequence_results=True)

    turn = {}
    if fault == "3ph":
        # the set's three-phase angles carry GO Studio's rounding of rk and xk
        res = net.res_bus_sc.dropna(subset=["rk_ohm"])
        turn = dict(zip(res.index, three_phase_turn(res)))
    assert not mismatches(expected, _found(net, expected, fault, turn))


@pytest.mark.parametrize("study_case", STUDY_CASES)
@pytest.mark.parametrize("case", CASES)
def test_three_phase_branch_magnitudes_are_pandapowers(case, study_case):
    """pandapower's own branch magnitudes of a three-phase fault are the positive sequence's, and the set's."""
    net = load_network(case, study_case)
    calc_sc(net, fault="3ph", case=study_case, lv_tol_percent=LV_TOL_PERCENT, inverse_y=False,
            branch_results=True, return_all_currents=True, sequence_results=True)
    for table, ends in ENDS.items():
        if not len(net[table]):
            continue
        res = net["res_%s_sc" % table]
        for end, _ in ends:
            found = res["ikss1_%s_ka" % end].values
            computed = np.isfinite(found) & (found > 1e-9)
            assert np.allclose(res["ikss_%s_ka" % end].values[computed], found[computed], rtol=1e-9, atol=0)
            assert np.allclose(res["ikss_a_%s_ka" % end].values[computed], found[computed], rtol=1e-9, atol=0)
