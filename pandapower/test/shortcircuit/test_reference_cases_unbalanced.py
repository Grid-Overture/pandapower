# -*- coding: utf-8 -*-

"""
Unbalanced short circuits on GO Studio's reference cases (pandapower.test.shortcircuit.reference_cases):
I''k and its symmetrical components at the fault, with sequence_results.
"""

import numpy as np
import pandas as pd
import pytest

from pandapower.shortcircuit import calc_sc
from pandapower.shortcircuit.currents import SOLVED_AS_2PH
from pandapower.shortcircuit.results import SC_NOTES
from pandapower.test.shortcircuit.reference_cases import CASES, LV_TOL_PERCENT, STUDY_CASES, load_network, \
    locations, mismatches, read_set

# the set's fault types and pandapower's
FAULTS = {"2ph": "2ph", "2ph-e": "2ph-e", "1ph-e": "1ph"}
# the locations of clause 6 whose zero sequence goes through its three-winding transformers, whose windings
# GO Studio wires by their role (earthed, delta, open) where pandapower's vector groups leave every leg open
THREE_WINDING_ZERO = {"tr60909-4-clause-6": ["1", "2", "3", "4", "5", "6", "7"]}


def expected_rows(case, study_case, fault, three_winding_zero=False):
    """The set's I''k rows of a fault, those that go through a three-winding zero sequence or the others."""
    rows = read_set(case)
    rows = rows[(rows.case == study_case) & (rows.fault == fault) & (rows.quantity == "Ik''")]
    through = rows.location.isin(THREE_WINDING_ZERO.get(case, [])) & (fault != "2ph")
    return rows, rows[through == three_winding_zero]


@pytest.mark.parametrize("fault", list(FAULTS))
@pytest.mark.parametrize("study_case", STUDY_CASES)
@pytest.mark.parametrize("case", CASES)
def test_unbalanced_ikss_equals_the_set(case, study_case, fault):
    rows, expected = expected_rows(case, study_case, fault)
    _check_against_the_set(case, study_case, fault, rows, expected)


@pytest.mark.xfail(strict=True, reason="three-winding transformers by winding role in the zero sequence: GO-834")
@pytest.mark.parametrize("fault", ["2ph-e", "1ph-e"])
@pytest.mark.parametrize("study_case", STUDY_CASES)
@pytest.mark.parametrize("case", list(THREE_WINDING_ZERO))
def test_faults_to_earth_through_three_winding_transformers_equal_the_set(case, study_case, fault):
    rows, expected = expected_rows(case, study_case, fault, three_winding_zero=True)
    _check_against_the_set(case, study_case, fault, rows, expected)


def _check_against_the_set(case, study_case, fault, rows, expected):
    net = load_network(case, study_case)
    assert sorted(locations(net).index) == sorted(rows.location)

    calc_sc(net, fault=FAULTS[fault], case=study_case, lv_tol_percent=LV_TOL_PERCENT, inverse_y=False,
            sequence_results=True)

    res = net.res_bus_sc.loc[locations(net).loc[expected.location].values]
    found = pd.DataFrame({
        "value": res.ikss_ka.values,
        "zero_mag": res.ikss0_ka.values, "zero_deg": res.ikss0_degree.values,
        "positive_mag": res.ikss1_ka.values, "positive_deg": res.ikss1_degree.values,
        "negative_mag": res.ikss2_ka.values, "negative_deg": res.ikss2_degree.values,
    }, index=expected.index)
    # a bus noted, but for a fault solved otherwise, is one the set does not compute
    found[~res.note.isin(["", SC_NOTES[SOLVED_AS_2PH]]).values] = np.nan
    assert not mismatches(expected, found)
