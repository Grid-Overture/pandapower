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
    locations, mismatches, read_set, with_windings

# the set's fault types and pandapower's
FAULTS = {"2ph": "2ph", "2ph-e": "2ph-e", "1ph-e": "1ph"}


def expected_rows(case, study_case, fault):
    """The set's I''k rows of a fault."""
    rows = read_set(case)
    return rows[(rows.case == study_case) & (rows.fault == fault) & (rows.quantity == "Ik''")]


@pytest.mark.parametrize("fault", list(FAULTS))
@pytest.mark.parametrize("study_case", STUDY_CASES)
@pytest.mark.parametrize("case", CASES)
def test_unbalanced_ikss_equals_the_set(case, study_case, fault):
    expected = expected_rows(case, study_case, fault)
    # the three-winding transformers with the windings GO Studio wires them by
    net = with_windings(load_network(case, study_case), case)
    assert sorted(locations(net).index) == sorted(expected.location)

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
