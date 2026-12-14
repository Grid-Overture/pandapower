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
# GO Studio builds its own zero sequence of these networks, and refuses a fault to earth on those without
# zero-sequence data (IEEE 9, IEEE 14, IEC TR 60909-4 clauses 3 and 4) before pandapower
TO_EARTH = pytest.mark.xfail(strict=True, reason="GO Studio's zero sequence: GO-833 and GO-834")


@pytest.mark.parametrize("fault", [
    "2ph",
    pytest.param("2ph-e", marks=TO_EARTH),
    pytest.param("1ph-e", marks=TO_EARTH),
])
@pytest.mark.parametrize("study_case", STUDY_CASES)
@pytest.mark.parametrize("case", CASES)
def test_unbalanced_ikss_equals_the_set(case, study_case, fault):
    rows = read_set(case)
    expected = rows[(rows.case == study_case) & (rows.fault == fault) & (rows.quantity == "Ik''")]
    net = load_network(case, study_case)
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
