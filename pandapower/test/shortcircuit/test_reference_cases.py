# -*- coding: utf-8 -*-

"""Three-phase short circuit on GO Studio's reference cases (pandapower.test.shortcircuit.reference_cases)."""

import copy

import numpy as np
import pandas as pd
import pytest

from pandapower.create import create_ext_grid
from pandapower.shortcircuit import calc_sc
from pandapower.test.shortcircuit.reference_cases import CASES, LV_TOL_PERCENT, STUDY_CASES, TK_S, \
    load_network, locations, mismatches, network_of_the_set, read_set, three_phase_angle, with_unit_kg


@pytest.mark.parametrize("study_case", STUDY_CASES)
@pytest.mark.parametrize("case", CASES)
def test_three_phase_ikss_equals_the_set(case, study_case):
    rows = read_set(case)
    expected = rows[(rows.case == study_case) & (rows.fault == "3ph") & (rows.quantity == "Ik''")]
    net = network_of_the_set(case, study_case)
    assert sorted(locations(net).index) == sorted(expected.location)

    calc_sc(net, fault="3ph", case=study_case, lv_tol_percent=LV_TOL_PERCENT, inverse_y=False)

    res = net.res_bus_sc.loc[locations(net).loc[expected.location].values]
    found = pd.DataFrame({"value": res.ikss_ka.values, "positive_mag": res.ikss_ka.values,
                          "positive_deg": three_phase_angle(res)}, index=expected.index)
    assert not mismatches(expected, found)


@pytest.mark.parametrize("f_hz", (50., 60.))
@pytest.mark.parametrize("case", CASES)
def test_three_phase_without_the_studio_corrections(case, f_hz):
    """
    In the maximum case, the only one with K_G, the network with each machine's own data and Tk
    gives what GO Studio's two corrections gave on
    pandapower 3.5.6: K_G = 1 data for each generator (with_unit_kg), and Ith at 50 Hz with
    Tk * f / 50. The frequency enters the three-phase calculation only in Ith (kappa method C takes
    fc / f = 0.4 at 50 and 60 Hz), so 50 Hz with Tk * f / 50 is the Ith pandapower 3.5.6 gave.
    """
    net = load_network(case, "max")
    net.f_hz = f_hz
    calc_sc(net, fault="3ph", case="max", ip=True, ith=True, tk_s=TK_S, branch_results=True,
            lv_tol_percent=LV_TOL_PERCENT, inverse_y=False)

    studio = with_unit_kg(load_network(case, "max"))
    studio.f_hz = 50.
    calc_sc(studio, fault="3ph", case="max", ip=True, ith=True, tk_s=TK_S * f_hz / 50.,
            branch_results=True, lv_tol_percent=LV_TOL_PERCENT, inverse_y=False)

    for table in ("res_bus_sc", "res_line_sc", "res_trafo_sc", "res_trafo3w_sc"):
        pd.testing.assert_frame_equal(net[table], studio[table], check_exact=False, rtol=1e-9, atol=1e-12)


@pytest.mark.parametrize("fault", ("3ph", "2ph"))
@pytest.mark.parametrize("case", ("ieee9", "ieee14", "tr60909-4-clause-6"))
def test_a_generator_of_the_minimum_is_a_grid_of_its_own_impedance(case, fault):
    """
    The minimum apart from the set: "When calculating the minimum short-circuit current use KG = 1." (IEC
    60909-0:2016, 6.6.1), so each generator gives what an external grid of its Z_G gives, Sk'' = c_min Un^2 / |Z_G|.
    The cases left out have no source in the minimum.
    """
    net = load_network(case, "min")
    grids = copy.deepcopy(net)
    grids.gen["in_service"] = False
    for gen in net.gen[net.gen.in_service].itertuples():
        vn_kv = net.bus.vn_kv.at[gen.bus]
        z_g = complex(gen.rdss_ohm, gen.xdss_pu * gen.vn_kv ** 2 / gen.sn_mva)
        create_ext_grid(grids, gen.bus, s_sc_min_mva=(0.95 if vn_kv <= 1 else 1.) * vn_kv ** 2 / abs(z_g),
                        rx_min=z_g.real / z_g.imag)
    for n in (net, grids):
        calc_sc(n, fault=fault, case="min", lv_tol_percent=LV_TOL_PERCENT, branch_results=True)
    assert np.isfinite(net.res_bus_sc.ikss_ka).any()
    for table in ("res_bus_sc", "res_line_sc", "res_trafo_sc", "res_trafo3w_sc"):
        pd.testing.assert_frame_equal(net[table], grids[table], check_exact=False, rtol=1e-9, atol=1e-12)
