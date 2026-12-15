# -*- coding: utf-8 -*-

# Copyright (c) 2016-2026 by University of Kassel and Fraunhofer Institute for Energy Economics
# and Energy System Technology (IEE), Kassel. All rights reserved.

"""
The zero sequence of a three-winding transformer by the connection of each winding, worked by hand on the star
equivalent (IEC 60909-0:2001, eq. (11) and (13); the winding arrangements of IEC TR 60909-4, table 1):

- every combination of YN, Y and D: an earthed star's leg joins its bus to the star point, a delta's leg earths
  the star point, an unearthed star's leg is open, and a transformer without an earthed winding is open;
- the neutral impedance of each earthed winding as 3 Z_N in series with its leg, without K_T;
- a zigzag winding, or a winding of zero zero-sequence impedance with a path, leave every fault to earth of the
  calculation not computed with a note naming the transformer, instead of raising, whichever side feeds it;
- a transformer without an earthed winding needs no zero-sequence data, and a leg of zero impedance on an open
  winding changes nothing.
"""

from itertools import product

import numpy as np
import pandas as pd
import pytest

from pandapower.create import create_bus, create_empty_network, create_switch, \
    create_transformer3w_from_parameters
from pandapower.shortcircuit.calc_sc import calc_sc
from pandapower.shortcircuit.currents import ZERO_DATA, ZERO_NOT_HELD
from pandapower.shortcircuit.results import SC_NOTES
from pandapower.test.shortcircuit.test_zero_sequence import C_MAX, grid, grid_impedances, line, zero_impedance

C_MIN = 1.
# the network's buses, at the transformer's rated voltages: hv, mv, lv
VN_KV = (110., 20., 10.)
SN_MVA = (40., 40., 20.)
# the pairs hv-mv, mv-lv, hv-lv, as pandapower's columns hold them
VK = (10., 11., 12.)
VKR = (0.3, 0.3, 0.3)
VK0 = (9., 10., 13.)
VKR0 = (0.25, 0.3, 0.35)
SIDES = ("hv", "mv", "lv")
GRID_S_SC_MVA = (2000., 800., 300.)
EARTHED, DELTA, OPEN = "YN", "D", "Y"
ROLES = {"yn": EARTHED, "d": DELTA, "y": OPEN}
# every vector group of YN, Y and D windings: hv upper case, mv and lv lower case
GROUPS = [hv + mv.lower() + lv.lower() for hv, mv, lv in product((EARTHED, OPEN, DELTA), repeat=3)]


def windings(vector_group):
    """The connection of the hv, mv and lv windings of a vector group of YN, Y and D."""
    rest, found = vector_group.lower(), []
    while rest:
        connection = "yn" if rest.startswith("yn") else rest[0]
        found.append(ROLES[connection])
        rest = rest[len(connection):]
    return found


def network(vector_group, vk0=VK0, vkr0=VKR0, sn_mva=SN_MVA, **kwargs):
    """A trafo3w between three buses at its rated voltages, each bus fed by its own external grid."""
    net = create_empty_network(sn_mva=3.)
    buses = [create_bus(net, vn) for vn in VN_KV]
    for bus, s_sc in zip(buses, GRID_S_SC_MVA):
        grid(net, bus, s_sc_mva=s_sc)
    create_transformer3w_from_parameters(
        net, *buses, vn_hv_kv=VN_KV[0], vn_mv_kv=VN_KV[1], vn_lv_kv=VN_KV[2], sn_hv_mva=sn_mva[0],
        sn_mv_mva=sn_mva[1], sn_lv_mva=sn_mva[2], vk_hv_percent=VK[0], vk_mv_percent=VK[1], vk_lv_percent=VK[2],
        vkr_hv_percent=VKR[0], vkr_mv_percent=VKR[1], vkr_lv_percent=VKR[2], pfe_kw=0, i0_percent=0,
        vk0_hv_percent=vk0[0], vk0_mv_percent=vk0[1], vk0_lv_percent=vk0[2], vkr0_hv_percent=vkr0[0],
        vkr0_mv_percent=vkr0[1], vkr0_lv_percent=vkr0[2], vector_group=vector_group, **kwargs)
    return net


def k_t(vk_percent, vkr_percent):
    """IEC 60909-0:2001, eq. (13): K_TAB = 0.95 cmax / (1 + 0.6 x_TAB), x_TAB on the pair's rating."""
    return 0.95 * C_MAX / (1 + 0.6 * np.sqrt(vk_percent ** 2 - vkr_percent ** 2) / 100)


def legs(case, vk0=VK0, vkr0=VKR0, sn_mva=SN_MVA):
    """
    Z(0) of the hv, mv and lv legs of the star equivalent in ohms at each winding's rated voltage (IEC
    60909-0:2001, eq. (11)), each pair corrected by its K_T in the maximum case.
    """
    pairs = []
    for k, (a, b) in enumerate(((0, 1), (1, 2), (0, 2))):
        z = complex(vkr0[k], np.sqrt(vk0[k] ** 2 - vkr0[k] ** 2)) / 100 / min(sn_mva[a], sn_mva[b])  # per MVA
        pairs.append(z * (k_t(VK[k], VKR[k]) if case == "max" else 1.))
    hm, ml, hl = pairs
    per_mva = ((hm + hl - ml) / 2, (hm + ml - hl) / 2, (ml + hl - hm) / 2)
    return [z * vn ** 2 for z, vn in zip(per_mva, VN_KV)]


def by_hand(vector_group, case, neutral_ohm=(0j, 0j, 0j), **kwargs):
    """
    Z(0) at the hv, mv and lv buses in ohms, from the nodal admittances (per unit of 1 MVA on each bus's
    voltage) of the three buses and the star point: each external grid to earth, an earthed star's leg with
    3 Z_N between its bus and the star point, a delta's leg from the star point to earth.
    """
    roles = windings(vector_group)
    y = np.zeros((4, 4), dtype=complex)
    for k, s_sc in enumerate(GRID_S_SC_MVA):
        c, s = (C_MAX, s_sc) if case == "max" else (C_MIN, s_sc * 0.75)
        y[k, k] += VN_KV[k] ** 2 / grid_impedances(c, s_sc_mva=s, vn_kv=VN_KV[k])[1]
    if EARTHED in roles:
        for w, (role, leg) in enumerate(zip(roles, legs(case, **kwargs))):
            if role == EARTHED:
                admittance = VN_KV[w] ** 2 / (leg + 3 * neutral_ohm[w])
                y[[w, 3], [w, 3]] += admittance
                y[[w, 3], [3, w]] -= admittance
            elif role == DELTA:
                y[3, 3] += VN_KV[w] ** 2 / leg
    if y[3, 3] == 0:
        y[3, 3] = 1.  # a star point reached by no leg
    z = np.linalg.inv(y)
    return np.array([z[k, k] * VN_KV[k] ** 2 for k in range(3)])


def computed(net, case, fault="1ph"):
    calc_sc(net, fault=fault, case=case, inverse_y=False, sequence_results=True)
    return np.array([zero_impedance(net.res_bus_sc.loc[k]) for k in range(3)])


@pytest.mark.parametrize("case", ["max", "min"])
@pytest.mark.parametrize("vector_group", GROUPS)
def test_each_winding_takes_its_role_in_the_zero_sequence(vector_group, case):
    net = network(vector_group)
    assert np.allclose(computed(net, case), by_hand(vector_group, case), rtol=1e-9, atol=0)
    assert (net.res_bus_sc.note == "").all()


@pytest.mark.parametrize("vector_group", ["YNynd", "YNdyn"])
def test_two_phase_to_earth_takes_the_same_zero_sequence(vector_group):
    net = network(vector_group)
    assert np.allclose(computed(net, "max", fault="2ph-e"), by_hand(vector_group, "max"), rtol=1e-9, atol=0)


NEUTRALS = (complex(1., 5.), complex(0.2, 3.), complex(0.05, 0.4))


@pytest.mark.parametrize("case", ["max", "min"])
@pytest.mark.parametrize("vector_group", ["YNynyn", "YNdy", "Yynd", "Dyyn"])
def test_each_earthed_winding_has_three_times_its_neutral_impedance_in_series_without_k_t(vector_group, case):
    neutrals = {"%sn_%s_ohm" % (part, side): getattr(z, attribute)
                for side, z in zip(SIDES, NEUTRALS) for part, attribute in (("r", "real"), ("x", "imag"))}
    net = network(vector_group, **neutrals)
    # a neutral given on a delta or an unearthed star has no path: only the earthed windings' count
    earthed = [z if role == EARTHED else 0j for z, role in zip(NEUTRALS, windings(vector_group))]
    expected = by_hand(vector_group, case, neutral_ohm=earthed)
    assert np.allclose(computed(net, case), expected, rtol=1e-9, atol=0)
    assert not np.allclose(expected, by_hand(vector_group, case), rtol=1e-6, atol=0)


def test_a_neutral_impedance_not_given_is_a_solid_earthing():
    expected = computed(network("YNynyn"), "max")
    given_as_nan = network("YNynyn", rn_hv_ohm=1., xn_hv_ohm=2.)
    given_as_nan.trafo3w[["rn_hv_ohm", "xn_mv_ohm"]] = np.nan
    given_as_nan.trafo3w["xn_hv_ohm"] = 0.
    assert np.allclose(computed(given_as_nan, "max"), expected, rtol=1e-12, atol=0)


NOT_HELD_NOTE = SC_NOTES[ZERO_NOT_HELD] + ": "
ZERO_DATA_NOTE = SC_NOTES[ZERO_DATA] + ": "


@pytest.mark.parametrize("fault", ["1ph", "2ph-e"])
@pytest.mark.parametrize("vector_group", ["YNynzn", "ZNyd", "Yzd", "YNdz"])
def test_a_zigzag_winding_leaves_every_fault_to_earth_not_computed(vector_group, fault):
    net = network(vector_group)
    calc_sc(net, fault=fault, case="max", inverse_y=False, sequence_results=True)
    res = net.res_bus_sc
    assert res.ikss_ka.isna().all() and res.rk0_ohm.isna().all()
    assert (res.note == NOT_HELD_NOTE + "trafo3w 0 (vector_group: a zigzag winding)").all()


@pytest.mark.parametrize("fault", ["3ph", "2ph"])
def test_a_zigzag_winding_leaves_the_other_faults_as_they_were(fault):
    expected = network("YNynd")
    calc_sc(expected, fault=fault, case="max", inverse_y=False, sequence_results=True)
    net = network("YNynzn")
    calc_sc(net, fault=fault, case="max", inverse_y=False, sequence_results=True)
    pd.testing.assert_frame_equal(net.res_bus_sc, expected.res_bus_sc)


def test_a_zigzag_winding_out_of_service_is_not_checked():
    net = network("YNynzn", in_service=False)
    expected = network("YNynd", in_service=False)
    assert np.allclose(computed(net, "max"), computed(expected, "max"), rtol=1e-12, atol=0)
    assert (net.res_bus_sc.note == "").all()


def hv_side_dead(net, how):
    """The network fed from its mv and lv sides only, its hv bus out of service or behind an open switch."""
    net.ext_grid.loc[0, "in_service"] = False
    if how == "bus out of service":
        net.bus.loc[0, "in_service"] = False
    else:
        create_switch(net, 0, 0, et="t3", closed=False)
    return net


HV_SIDE_DEAD = ["bus out of service", "open switch"]


@pytest.mark.parametrize("how", HV_SIDE_DEAD)
@pytest.mark.parametrize("fault", ["1ph", "2ph-e"])
@pytest.mark.parametrize("vector_group", ["YNynzn", "YNznyn"])
def test_a_zigzag_winding_is_not_held_whichever_side_feeds_it(vector_group, fault, how):
    net = hv_side_dead(network(vector_group), how)
    calc_sc(net, fault=fault, case="max", inverse_y=False, sequence_results=True)
    res = net.res_bus_sc.loc[[1, 2]]
    assert res.ikss_ka.isna().all()
    assert (res.note == NOT_HELD_NOTE + "trafo3w 0 (vector_group: a zigzag winding)").all()


@pytest.mark.parametrize("how", HV_SIDE_DEAD)
@pytest.mark.parametrize("fault", ["1ph", "2ph-e"])
def test_missing_data_are_named_whichever_side_feeds_the_transformer(fault, how):
    net = hv_side_dead(network("YNynd"), how)
    absent = ["vk%s0_%s_percent" % (r, side) for r in ("", "r") for side in SIDES]
    net.trafo3w = net.trafo3w.drop(columns=absent)
    calc_sc(net, fault=fault, case="max", inverse_y=False, sequence_results=True)
    res = net.res_bus_sc.loc[[1, 2]]
    assert res.ikss_ka.isna().all()
    assert (res.note == ZERO_DATA_NOTE + "trafo3w 0 (%s: missing)" % ", ".join(absent)).all()


@pytest.mark.parametrize("how", HV_SIDE_DEAD)
@pytest.mark.parametrize("vector_group, as_open", [("YNynd", "Yynd"), ("YNynyn", "Yynyn"), ("Dynyn", "Dynyn")])
def test_with_the_hv_side_dead_its_earthed_star_carries_nothing_and_its_delta_still_earths_the_star_point(
        vector_group, as_open, how):
    net = hv_side_dead(network(vector_group), how)
    assert np.allclose(computed(net, "max")[1:], by_hand(as_open, "max")[1:], rtol=1e-9, atol=0)


@pytest.mark.parametrize("vector_group", ["YNynzn", None])
def test_a_transformer_whose_star_point_is_dead_is_not_checked(vector_group):
    net = network(vector_group)
    net.ext_grid.loc[[1, 2], "in_service"] = False
    create_switch(net, 0, 0, et="t3", closed=False)
    expected = grid_impedances(C_MAX, s_sc_mva=GRID_S_SC_MVA[0], vn_kv=VN_KV[0])[1]
    assert np.isclose(computed(net, "max")[0], expected, rtol=1e-9, atol=0)
    assert net.res_bus_sc.note.at[0] == ""


def test_a_transformer_out_of_service_needs_no_vector_group():
    net = network("YNynd", in_service=False)
    net.trafo3w = net.trafo3w.drop(columns="vector_group")
    assert np.allclose(computed(net, "max"), by_hand("Yyy", "max"), rtol=1e-9, atol=0)


def test_missing_data_and_a_zigzag_winding_are_both_named():
    net = network("YNynzn")
    line(net, 0, create_bus(net, VN_KV[0]), r0=0., x0=0.)
    calc_sc(net, fault="1ph", case="max", inverse_y=False, sequence_results=True)
    assert (net.res_bus_sc.note == ZERO_DATA_NOTE + "line 0 (r0_ohm_per_km, x0_ohm_per_km: zero); " +
            NOT_HELD_NOTE + "trafo3w 0 (vector_group: a zigzag winding)").all()


# the pairs hv-mv, mv-lv, hv-lv of a star equivalent whose hv leg is exactly 0: (5 + 7 - 12) / 2, purely reactive,
# on one rating, in the minimum case (where K_T is 1)
ZERO_HV_LEG = {"vk0": (5., 12., 7.), "vkr0": (0., 0., 0.), "sn_mva": (40., 40., 40.)}


@pytest.mark.parametrize("vector_group", ["YNynd", "Dynyn"])
def test_a_winding_of_zero_zero_sequence_impedance_with_a_path_leaves_every_fault_to_earth_not_computed(
        vector_group):
    net = network(vector_group, **ZERO_HV_LEG)
    calc_sc(net, fault="1ph", case="min", inverse_y=False, sequence_results=True)
    res = net.res_bus_sc
    assert res.ikss_ka.isna().all()
    assert (res.note == ZERO_DATA_NOTE + "trafo3w 0 (vk0 and vkr0 of the hv winding: zero)").all()


def test_a_winding_of_zero_zero_sequence_impedance_left_open_changes_nothing():
    net = network("Yynd", **ZERO_HV_LEG)
    assert np.allclose(computed(net, "min"), by_hand("Yynd", "min", **ZERO_HV_LEG), rtol=1e-9, atol=0)
    assert (net.res_bus_sc.note == "").all()


def test_a_transformer_without_an_earthed_winding_needs_no_zero_sequence_data():
    net = network("Yyd")
    net.trafo3w = net.trafo3w.drop(columns=[c for c in net.trafo3w.columns if c.startswith(("vk0", "vkr0"))])
    assert np.allclose(computed(net, "max"), by_hand("Yyd", "max"), rtol=1e-9, atol=0)
    assert (net.res_bus_sc.note == "").all()


def test_an_unknown_vector_group_still_raises():
    with pytest.raises(UserWarning, match="not supported yet for trafo3w"):
        calc_sc(network("YNyx"), fault="1ph", case="max")
