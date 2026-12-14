# -*- coding: utf-8 -*-

"""Three-phase short circuit on GO Studio's reference cases (pandapower.test.shortcircuit.reference_cases)."""

import pandas as pd
import pytest

from pandapower.shortcircuit import calc_sc
from pandapower.test.shortcircuit.reference_cases import CASES, LV_TOL_PERCENT, STUDY_CASES, TK_S, \
    load_network, locations, mismatches, read_set, three_phase_angle, with_unit_kg


def _fed(net):
    return net.ext_grid.in_service.any() or net.gen.in_service.any()


@pytest.mark.parametrize("study_case", STUDY_CASES)
@pytest.mark.parametrize("case", CASES)
def test_three_phase_ikss_equals_the_set(case, study_case):
    rows = read_set(case)
    expected = rows[(rows.case == study_case) & (rows.fault == "3ph") & (rows.quantity == "Ik''")]
    net = load_network(case, study_case)
    assert sorted(locations(net).index) == sorted(expected.location)

    calc_sc(net, fault="3ph", case=study_case, lv_tol_percent=LV_TOL_PERCENT, inverse_y=False)

    res = net.res_bus_sc.loc[locations(net).loc[expected.location].values]
    found = pd.DataFrame({"value": res.ikss_ka.values, "positive_mag": res.ikss_ka.values,
                          "positive_deg": three_phase_angle(res)}, index=expected.index)
    assert not mismatches(expected, found)


@pytest.mark.parametrize("f_hz", (50., 60.))
@pytest.mark.parametrize("study_case", STUDY_CASES)
@pytest.mark.parametrize("case", CASES)
def test_three_phase_without_the_studio_corrections(case, study_case, f_hz):
    """
    The network with each machine's own data and Tk gives what GO Studio's two corrections gave on
    pandapower 3.5.6: K_G = 1 data for each generator (with_unit_kg), and Ith at 50 Hz with
    Tk * f / 50. The frequency enters the three-phase calculation only in Ith (kappa method C takes
    fc / f = 0.4 at 50 and 60 Hz), so 50 Hz with Tk * f / 50 is the Ith pandapower 3.5.6 gave.
    """
    net = load_network(case, study_case)
    if not _fed(net):
        pytest.skip("no source in service in this case")
    net.f_hz = f_hz
    calc_sc(net, fault="3ph", case=study_case, ip=True, ith=True, tk_s=TK_S, branch_results=True,
            lv_tol_percent=LV_TOL_PERCENT, inverse_y=False)

    studio = with_unit_kg(load_network(case, study_case))
    studio.f_hz = 50.
    calc_sc(studio, fault="3ph", case=study_case, ip=True, ith=True, tk_s=TK_S * f_hz / 50.,
            branch_results=True, lv_tol_percent=LV_TOL_PERCENT, inverse_y=False)

    for table in ("res_bus_sc", "res_line_sc", "res_trafo_sc", "res_trafo3w_sc"):
        pd.testing.assert_frame_equal(net[table], studio[table], check_exact=False, rtol=1e-9, atol=1e-12)
