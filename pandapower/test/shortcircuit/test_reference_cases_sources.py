# -*- coding: utf-8 -*-

"""
Source results on GO Studio's reference cases (pandapower.test.shortcircuit.reference_cases): every fault at every
bus, the current from the faulted bus into each source there ("I" rows of a gen, ext_grid or motor), per sequence
with angle, with sequence_results.
"""

import numpy as np
import pandas as pd
import pytest

from pandapower.shortcircuit import calc_sc
from pandapower.test.shortcircuit.reference_cases import CASES, GO_834, LV_TOL_PERCENT, STUDY_CASES, \
    THREE_WINDING_ZERO, load_network, locations, mismatches, read_set, three_phase_turn, with_clocks

# the set's fault types and pandapower's
FAULTS = {"3ph": "3ph", "2ph": "2ph", "2ph-e": "2ph-e", "1ph-e": "1ph"}
SOURCE_TABLES = ("gen", "ext_grid", "motor")
SEQUENCES = (("zero", "0"), ("positive", "1"), ("negative", "2"))


def _sources(net):
    """{(name, bus): (table, element)} of the sources in service; the out-of-service sgens share their names."""
    found = {}
    for table in SOURCE_TABLES:
        for k, row in net[table][net[table].in_service.astype(bool)].iterrows():
            found[(row["name"], int(row["bus"]))] = (table, k)
    return found


def _source_rows(net, rows):
    """The set's rows of a source's current at its bus: its "I" rows of an element that is not a branch."""
    branches = {name for table in ("line", "trafo", "trafo3w") for name in net[table].name}
    return rows[(rows.quantity == "I") & ~rows.element.isin(branches)]


def _found(net, rows, turn):
    """The results of the set's source rows as its columns, angles turned by `turn` (degrees per faulted bus)."""
    where = locations(net)
    sources = _sources(net)
    found = pd.DataFrame(np.nan, index=rows.index, columns=[
        "%s_%s" % (name, part) for name, _ in SEQUENCES for part in ("mag", "deg")])
    for k, row in rows.iterrows():
        faulted = int(where[row.location])
        table, element = sources[(row.element, int(where[row.bus]))]
        res = net["res_%s_sc" % table].loc[element]
        for name, sequence in SEQUENCES:
            found.at[k, name + "_mag"] = res["ikss%s_ka" % sequence]
            found.at[k, name + "_deg"] = res["ikss%s_degree" % sequence] + turn.get(faulted, 0.)
    return found


@pytest.mark.parametrize("study_case", STUDY_CASES)
@pytest.mark.parametrize("case", CASES)
def test_every_source_row_is_a_source_at_its_bus(case, study_case):
    """
    The set's source rows are those of a gen, ext_grid or motor in service, at the faulted bus; in the maximum case
    every case has some.
    """
    rows = read_set(case)
    net = load_network(case, study_case)
    expected = _source_rows(net, rows[rows.case == study_case])
    where = locations(net)
    sources = _sources(net)
    assert len(expected) or study_case == "min"
    for _, row in expected.iterrows():
        assert row.location == row.bus or where[row.location] == where[row.bus]
        assert (row.element, int(where[row.bus])) in sources


@pytest.mark.parametrize("fault", list(FAULTS))
@pytest.mark.parametrize("study_case", STUDY_CASES)
@pytest.mark.parametrize("case", CASES)
def test_source_currents_equal_the_set(case, study_case, fault):
    _check_against_the_set(case, study_case, fault)


@pytest.mark.xfail(strict=True, reason=GO_834)
@pytest.mark.parametrize("fault", ["2ph-e", "1ph-e"])
@pytest.mark.parametrize("study_case", STUDY_CASES)
@pytest.mark.parametrize("case", list(THREE_WINDING_ZERO))
def test_faults_to_earth_through_three_winding_transformers_equal_the_set(case, study_case, fault):
    _check_against_the_set(case, study_case, fault, three_winding_zero=True)


def _check_against_the_set(case, study_case, fault, three_winding_zero=False):
    """The set's source rows of a fault, those whose fault goes through a three-winding zero sequence or the others."""
    rows = read_set(case)
    rows = rows[(rows.case == study_case) & (rows.fault == fault)]
    through = rows.location.isin(THREE_WINDING_ZERO.get(case, [])) & (fault in ("2ph-e", "1ph-e"))
    rows = rows[through == three_winding_zero]
    net = load_network(case, study_case)
    expected = _source_rows(net, rows)
    # GO Studio turns no clock in a three-phase fault: its networks as they are
    if fault != "3ph":
        with_clocks(net, case)

    calc_sc(net, fault=FAULTS[fault], case=study_case, lv_tol_percent=LV_TOL_PERCENT, inverse_y=False,
            sequence_results=True)

    turn = {}
    if fault == "3ph":
        # the set's three-phase angles carry GO Studio's rounding of rk and xk
        res = net.res_bus_sc.dropna(subset=["rk_ohm"])
        turn = dict(zip(res.index, three_phase_turn(res)))
    assert not mismatches(expected, _found(net, expected, turn))
