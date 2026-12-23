# -*- coding: utf-8 -*-

# Copyright (c) 2016-2026 by University of Kassel and Fraunhofer Institute for Energy Economics
# and Energy System Technology (IEE), Kassel. All rights reserved.

"""
The zero-sequence network of the faults to earth, against IEC 60909-0:2016 worked by hand:

- an unearthed machine has no zero-sequence path to earth, however many share a bus, and a part of
  the network behind a delta winding has none in any bus order;
- an earthed machine is K_G Z(0) + 3 Z_N to earth (eq. 20), an earthing impedance on a shunt is
  3 Z_N to earth, and both add to an external grid on the same bus;
- each transformer takes its own vk0_percent and vkr0_percent, or its own vk_percent and
  vkr_percent where they are 0, whatever the other transformers of its vector group have;
- the neutral impedance of each winding of a two-winding transformer is whole in its own leg, whatever share of the
  leakage si0_hv_partial gives it, and each winding's leakage on its own side off the rated ratio, in a power
  station unit or not;
- a transformer with a zigzag winding earths only the buses it is connected to, and no vector group's
  faults to earth depend on net.sn_mva;
- zero-sequence data missing, or a zero-sequence impedance of zero, leave every fault to earth of
  the calculation not computed with a note naming them, instead of raising; the three-phase and
  two-phase faults are as they were;
- a line, an impedance or a transformer fed from one end alone, whichever it is, is checked the same, and one
  that carries nothing needs no zero-sequence data, not even the columns;
- a two-winding transformer is its T model reduced by the connection of each winding, the same in the "pi" and
  the "t" model, K_T correcting its leakage, not 3 Z_N, and its magnetizing leg with trafo_zero_mag_correction alone;
  a transformer out of service is as none, whatever its vector group (one the zero sequence does not hold raises only
  in service), and the order of the transformers changes nothing;
- trafo_zero_leakage gives the leakage a YNy or a Yyn has in series with its magnetizing leg, all of it by default;
- a transformer's magnetizing data at their limits (mag0_percent 0, si0_hv_partial 0 or 1) are its T model with a
  leg of no impedance, not computed only where an earthed winding is left with no impedance to earth;
- earth_path tells whether equipment earths the part of the zero sequence a bus is in, the lines' capacitance
  alone, or nothing, by what is connected;
- PowerFactory's IEEE 9 and IEEE 14 as shipped (lines with r0 = x0 = 0) give no fault to earth and
  no error.
"""

from copy import deepcopy
import importlib
from itertools import product

import numpy as np
import pandas as pd
import pytest

from pandapower.create import create_bus, create_empty_network, create_ext_grid, create_gen, \
    create_impedance, create_line_from_parameters, create_load, create_shunt, create_switch, \
    create_transformer_from_parameters, create_ward
from pandapower.run import runpp
from pandapower.shortcircuit.calc_sc import calc_sc
from pandapower.shortcircuit.results import SC_NOTES
from pandapower.shortcircuit.currents import NO_EARTH_PATH, SOLVED_AS_2PH, ZERO_DATA
from pandapower.test.shortcircuit.reference_cases import load_network

SQRT3 = np.sqrt(3)
C_MAX = 1.1
ZERO_DATA_NOTE = SC_NOTES[ZERO_DATA] + ": "


def grid(net, bus, s_sc_mva=2000., rx=0.1, x0x=1.2, r0x0=0.1):
    return create_ext_grid(net, bus, s_sc_max_mva=s_sc_mva, s_sc_min_mva=s_sc_mva * 0.75, rx_max=rx, rx_min=rx,
                           x0x_max=x0x, r0x0_max=r0x0, x0x_min=x0x, r0x0_min=r0x0)


def grid_impedances(c, s_sc_mva=2000., rx=0.1, x0x=1.2, r0x0=0.1, vn_kv=110.):
    """Z(1) and Z(0) of an external grid in ohms, as pandapower writes it."""
    x1 = c * vn_kv ** 2 / s_sc_mva / np.sqrt(1 + rx ** 2)
    return complex(rx * x1, x1), complex(r0x0 * x0x * x1, x0x * x1)


def line(net, f, t, r0=0.36, x0=1.2, **kwargs):
    return create_line_from_parameters(net, f, t, 10, r_ohm_per_km=0.12, x_ohm_per_km=0.4, c_nf_per_km=0,
                                       max_i_ka=1, r0_ohm_per_km=r0, x0_ohm_per_km=x0, c0_nf_per_km=0,
                                       endtemp_degree=80, **kwargs)


def trafo(net, hv, lv, vector_group, vn_lv_kv=20., vk0_percent=11., vkr0_percent=0.5, **kwargs):
    return create_transformer_from_parameters(
        net, hv, lv, sn_mva=40, vn_hv_kv=110, vn_lv_kv=vn_lv_kv, vk_percent=12, vkr_percent=0.5, pfe_kw=0,
        i0_percent=0, shift_degree=150, vector_group=vector_group, vk0_percent=vk0_percent,
        vkr0_percent=vkr0_percent, mag0_percent=100, mag0_rx=0, si0_hv_partial=0.9, **kwargs)


def k_t(vk_percent=12., vkr_percent=0.5, c=C_MAX):
    """IEC 60909-0:2016, eq. (12a): K_T = 0.95 cmax / (1 + 0.6 x_T)."""
    x_t = np.sqrt(vk_percent ** 2 - vkr_percent ** 2) / 100
    return 0.95 * c / (1 + 0.6 * x_t)


def trafo_z0(vn_kv, vk0_percent=11., vkr0_percent=0.5, sn_mva=40., case="max"):
    """A transformer's Z(0) in ohms at vn_kv, with K_T in the maximum case."""
    z = complex(vkr0_percent, np.sqrt(vk0_percent ** 2 - vkr0_percent ** 2)) / 100 * vn_kv ** 2 / sn_mva
    return z * (k_t() if case == "max" else 1.)


def magnetizing_z0(vn_kv, mag0_percent=100., vk0_percent=11., sn_mva=40., k=1.):
    """A transformer's magnetizing leg in ohms at vn_kv (mag0_rx 0), without factor or with the factor k."""
    return k * 1j * mag0_percent / 100 * vk0_percent / 100 * vn_kv ** 2 / sn_mva


# the options of calc_sc that give the numbers of v3.5.6+go.5
GO5 = {"trafo_zero_leakage": "split", "trafo_zero_mag_correction": True}


def star_side_z0(vector_group, vn_kv, si0_hv_partial=0.9, mag0_percent=100., case="max", zn=0., k=None,
                 trafo_zero_leakage="whole", trafo_zero_mag_correction=False, vkr0_percent=0.5, **data):
    """
    The Z(0) in ohms at vn_kv of a Dyn, YNd, Yyn or YNy transformer seen from its earthed star, with the star's 3 Z_N,
    zn. A Dyn or a YNd: the star's leg, then the magnetizing leg in parallel with the delta's leg. A Yyn or a YNy: the
    part of the leakage trafo_zero_leakage gives, then the magnetizing leg. K_T, or the factor k, on the leakage, and
    on the magnetizing leg with trafo_zero_mag_correction.
    """
    k = k if k is not None else k_t() if case == "max" else 1.
    leakage = k * trafo_z0(vn_kv, vkr0_percent=vkr0_percent, case="min", **data)
    star = magnetizing_z0(vn_kv, mag0_percent, k=k if trafo_zero_mag_correction else 1., **data)
    hv_share = si0_hv_partial * leakage
    own, other = (hv_share, leakage - hv_share) if vector_group in ("YNd", "YNy") else (leakage - hv_share, hv_share)
    if vector_group in ("Dyn", "YNd"):
        return own + zn + (0. if other == 0 or star == 0 else parallel(other, star))
    return {"whole": leakage, "split": own, "bounds": 0. if case == "max" else leakage}[trafo_zero_leakage] + zn + star


def single_phase(res, c, vn_kv):
    """IEC 60909-0:2016, eq. (54), from the Z(1) and Z(0) the results give."""
    return SQRT3 * c * vn_kv / abs(2 * complex(res.rk_ohm, res.xk_ohm) + complex(res.rk0_ohm, res.xk0_ohm))


def zero_impedance(res):
    return complex(res.rk0_ohm, res.xk0_ohm)


def machine(net, bus, **kwargs):
    return create_gen(net, bus, p_mw=0, sn_mva=50, vn_kv=20, xdss_pu=0.2, rdss_ohm=0.08, cos_phi=0.8, **kwargs)


def k_g(c=C_MAX, xdss_pu=0.2, cos_phi=0.8):
    """IEC 60909-0:2016, eq. (18), with Un = UrG."""
    return c / (1 + xdss_pu * np.sqrt(1 - cos_phi ** 2))


def unearthed_machines(count):
    """A 110 kV grid and a YNd transformer whose 20 kV bus holds `count` unearthed machines."""
    net = create_empty_network(sn_mva=10)
    hv, lv = create_bus(net, 110), create_bus(net, 20)
    grid(net, hv)
    trafo(net, hv, lv, "YNd")
    for _ in range(count):
        machine(net, lv)
    return net, hv, lv


@pytest.mark.parametrize("count", [1, 2, 3])
@pytest.mark.parametrize("inverse_y", [True, False])
def test_unearthed_machines_on_one_bus_give_no_path_to_earth(count, inverse_y):
    net, hv, lv = unearthed_machines(count)
    calc_sc(net, fault="1ph", case="max", inverse_y=inverse_y, sequence_results=True)
    res = net.res_bus_sc.loc[lv]
    assert res.ikss_ka == 0.
    assert res.rk0_ohm == np.inf
    assert res.note == SC_NOTES[NO_EARTH_PATH]
    # the high-voltage side sees the grid and the YN winding, as without the machines
    z0 = 1 / (1 / grid_impedances(C_MAX)[1] + 1 / star_side_z0("YNd", 110.))
    assert np.isclose(zero_impedance(net.res_bus_sc.loc[hv]), z0, rtol=1e-10, atol=0)

    calc_sc(net, fault="2ph", case="max", inverse_y=inverse_y)
    two_phase = net.res_bus_sc.ikss_ka.copy()
    calc_sc(net, fault="2ph-e", case="max", inverse_y=inverse_y, sequence_results=True)
    assert np.isclose(net.res_bus_sc.ikss_ka.at[lv], two_phase.at[lv], rtol=1e-12, atol=0)


def delta_side_of_two_buses(order):
    """
    A 110 kV grid, a YNd transformer to a 20 kV side of two buses joined by a line, and a Dyn
    transformer from that side to 0.4 kV: the 20 kV side has no path to earth. The buses are
    numbered in `order`.
    """
    net = create_empty_network(sn_mva=10)
    hv, lv, mv2, lv2 = (create_bus(net, vn_kv, index=k) for vn_kv, k in zip((110, 20, 20, 0.4), order))
    grid(net, hv)
    trafo(net, hv, lv, "YNd")
    line(net, lv, mv2)
    create_transformer_from_parameters(net, mv2, lv2, sn_mva=0.63, vn_hv_kv=20, vn_lv_kv=0.4, vk_percent=6,
                                       vkr_percent=1, pfe_kw=0, i0_percent=0, vector_group="Dyn", vk0_percent=6,
                                       vkr0_percent=1, mag0_percent=100, mag0_rx=0, si0_hv_partial=0.9)
    return net, hv, lv, mv2, lv2


@pytest.mark.parametrize("order", [(0, 1, 2, 3), (3, 2, 1, 0), (1, 3, 0, 2), (2, 0, 3, 1), (0, 3, 1, 2), (3, 1, 2, 0)])
def test_a_delta_side_of_several_buses_has_no_path_to_earth_in_any_bus_order(order):
    net, hv, lv, mv2, lv2 = delta_side_of_two_buses(order)
    calc_sc(net, fault="1ph", case="max", inverse_y=False, sequence_results=True)
    res = net.res_bus_sc
    for bus in (lv, mv2):
        assert res.ikss_ka.at[bus] == 0. and res.note.at[bus] == SC_NOTES[NO_EARTH_PATH]
    z0_hv = 1 / (1 / grid_impedances(C_MAX)[1] + 1 / star_side_z0("YNd", 110.))
    assert np.isclose(zero_impedance(res.loc[hv]), z0_hv, rtol=1e-10, atol=0)
    assert np.isclose(res.ikss_ka.at[hv], single_phase(res.loc[hv], C_MAX, 110.), rtol=1e-12, atol=0)
    # the Dyn transformer earths the 0.4 kV bus alone, K_T with the cmax of its low-voltage side
    z0_lv2 = star_side_z0("Dyn", 0.4, vk0_percent=6., vkr0_percent=1., sn_mva=0.63, k=k_t(6, 1, c=1.1))
    assert np.isclose(zero_impedance(res.loc[lv2]), z0_lv2, rtol=1e-10, atol=0)
    assert np.isclose(res.ikss_ka.at[lv2], single_phase(res.loc[lv2], 1.1, 0.4), rtol=1e-12, atol=0)
    assert (res.note.loc[[hv, lv2]] == "").all()


def earthed_machine_network(rn_ohm=0., xn_ohm=0., with_grid=False):
    """A 20 kV bus fed by one machine earthed at its star point, and optionally by a 20 kV grid."""
    net = create_empty_network(sn_mva=10)
    b = create_bus(net, 20)
    machine(net, b, earthed=True, r0_ohm=0.05, x0_ohm=0.6, rn_ohm=rn_ohm, xn_ohm=xn_ohm)
    if with_grid:
        grid(net, b, s_sc_mva=300.)
    return net, b


@pytest.mark.parametrize("case", ["max", "min"])
@pytest.mark.parametrize("rn_ohm, xn_ohm", [(0., 0.), (2., 5.)])
def test_a_machine_earthed_at_its_star_point_feeds_a_fault_to_earth_as_k_g_corrects_it(case, rn_ohm, xn_ohm):
    net, b = earthed_machine_network(rn_ohm, xn_ohm)
    calc_sc(net, fault="1ph", case=case, inverse_y=False, sequence_results=True)
    res = net.res_bus_sc.loc[b]
    # eq. (20): Z(0)GK = K_G (R(0)G + j X(0)G), and 3 Z_N without K_G; K_G is 1 in the minimum
    z0 = (k_g() if case == "max" else 1.) * complex(0.05, 0.6) + 3 * complex(rn_ohm, xn_ohm)
    assert np.isclose(zero_impedance(res), z0, rtol=1e-12, atol=0)
    c = C_MAX if case == "max" else 1.
    assert np.isclose(res.ikss_ka, single_phase(res, c, 20.), rtol=1e-12, atol=0)
    assert res.note == ""


def test_an_external_grid_and_an_earthed_machine_on_one_bus_add_up():
    net, b = earthed_machine_network(2., 5., with_grid=True)
    calc_sc(net, fault="1ph", case="max", inverse_y=False)
    machine_z0 = k_g() * complex(0.05, 0.6) + 3 * complex(2., 5.)
    grid_z0 = grid_impedances(C_MAX, s_sc_mva=300., vn_kv=20.)[1]
    assert np.isclose(zero_impedance(net.res_bus_sc.loc[b]), 1 / (1 / machine_z0 + 1 / grid_z0), rtol=1e-12, atol=0)


def earthing_shunt_network(dead_island=False):
    """A 110 kV grid and a YNd transformer whose 20 kV bus is earthed by an earthing impedance alone."""
    net, hv, lv = unearthed_machines(0)
    create_shunt(net, lv, q_mvar=0, rn_ohm=4., xn_ohm=30.)
    if dead_island:
        dead = [create_bus(net, 20), create_bus(net, 20)]
        line(net, *dead)
        create_shunt(net, dead[0], q_mvar=0, rn_ohm=0., xn_ohm=0.)
    return net, hv, lv


@pytest.mark.parametrize("inverse_y", [True, False])
def test_an_earthing_impedance_earths_its_bus_with_three_times_its_impedance(inverse_y):
    net, hv, lv = earthing_shunt_network()
    calc_sc(net, fault="1ph", case="max", inverse_y=inverse_y, sequence_results=True)
    res = net.res_bus_sc.loc[lv]
    assert np.isclose(zero_impedance(res), 3 * complex(4., 30.), rtol=1e-12, atol=0)
    assert np.isclose(res.ikss_ka, single_phase(res, C_MAX, 20.), rtol=1e-12, atol=0)
    assert res.note == ""


def test_an_earthing_impedance_on_a_dead_island_changes_nothing():
    alone, _, _ = earthing_shunt_network()
    calc_sc(alone, fault="1ph", case="max", inverse_y=False)
    net, hv, lv = earthing_shunt_network(dead_island=True)
    calc_sc(net, fault="1ph", case="max", inverse_y=False)
    pd.testing.assert_frame_equal(net.res_bus_sc.loc[[hv, lv]], alone.res_bus_sc.loc[[hv, lv]])


def two_transformers(first, second):
    """A 110 kV grid and two Dyn transformers, each with its own 20 kV bus: (vk0, vkr0) of each."""
    net = create_empty_network(sn_mva=10)
    hv = create_bus(net, 110)
    grid(net, hv)
    buses = []
    for vk0_percent, vkr0_percent in (first, second):
        buses.append(create_bus(net, 20))
        trafo(net, hv, buses[-1], "Dyn", vk0_percent=vk0_percent, vkr0_percent=vkr0_percent)
    return net, buses


@pytest.mark.parametrize("first, second", [
    ((11., 0.), (11., 0.4)),
    ((11., 0.4), (11., 0.)),
    ((0., 0.4), (11., 0.4)),
    ((11., 0.4), (0., 0.)),
])
def test_each_transformer_takes_its_own_zero_sequence_or_its_own_positive_one(first, second):
    # pandapower's convention: a vk0_percent (vkr0_percent) of 0 takes vk_percent (vkr_percent), per transformer
    net, buses = two_transformers(first, second)
    calc_sc(net, fault="1ph", case="max", inverse_y=False)
    for bus, (vk0_percent, vkr0_percent) in zip(buses, (first, second)):
        expected = star_side_z0("Dyn", 20., vk0_percent=vk0_percent or 12., vkr0_percent=vkr0_percent or 0.5)
        assert np.isclose(zero_impedance(net.res_bus_sc.loc[bus]), expected, rtol=1e-10, atol=0)


# {vector group whose neutral impedance pandapower adds: the winding it sits on}
EARTHED_WINDING = {"Dyn": "lv", "Yyn": "lv", "Yzn": "lv", "YNd": "hv", "YNy": "hv", "ZNd": "hv", "ZNy": "hv",
                   "Zd": "hv", "ZNyn": "hv", "YNyn": "both"}
HV_NEUTRAL = {"rn_hv_ohm": 3., "xn_hv_ohm": 20.}
LV_NEUTRAL = {"rn_lv_ohm": 0.5, "xn_lv_ohm": 2.}


def neutral_impedances(neutral):
    """Z_N of the high-voltage and of the low-voltage winding, in ohms."""
    return (complex(neutral.get("rn_hv_ohm", 0.), neutral.get("xn_hv_ohm", 0.)),
            complex(neutral.get("rn_lv_ohm", 0.), neutral.get("xn_lv_ohm", 0.)))


def transformers_between_grids(vector_group, neutral):
    """
    A network of separate parts, each a transformer between a 110 kV and a 20 kV external grid with its own
    si0_hv_partial and rated voltages, and [(si0_hv_partial, vn_hv_kv, vn_lv_kv)] of each.
    """
    parts = [(si0, *vn_kv) for si0 in (0., 0.1, 0.5, 0.9, 1.) for vn_kv in ((110., 20.), (120., 21.))
             # a zigzag winding without leakage nor neutral impedance is not computed
             if si0 or not vector_group.startswith("Z") or "xn_hv_ohm" in neutral]
    net = create_empty_network(sn_mva=10)
    for _, _, vn_lv_kv in parts:
        hv, lv = create_bus(net, 110), create_bus(net, 20)
        grid(net, hv)
        grid(net, lv, s_sc_mva=300.)
        trafo(net, hv, lv, vector_group, vn_lv_kv=vn_lv_kv, **neutral)
    net.trafo["si0_hv_partial"] = [p[0] for p in parts]
    net.trafo["vn_hv_kv"] = [p[1] for p in parts]
    return net, parts


def by_hand(vector_group, neutral, case, si0_hv_partial, vn_hv_kv, vn_lv_kv):
    """
    One part of transformers_between_grids: for each side, in ohms there, Z(1) and Z(0) of its bus, Z(0) of its
    external grid, Z(0) of the transformer with the other grid behind it, and how much of the zero-sequence current
    that enters the transformer there leaves it at the other end.
    """
    c, s_sc = (C_MAX, 1.) if case == "max" else (1., 0.75)
    ratio = vn_hv_kv / vn_lv_kv
    # everything at the low-voltage side
    (grid1_hv, grid0_hv), (grid1_lv, grid0_lv) = (
        grid_impedances(c, s_sc_mva=s_sc * s, vn_kv=vn_kv) for s, vn_kv in ((2000., 110.), (300., 20.)))
    grid1_hv, grid0_hv = grid1_hv / ratio ** 2, grid0_hv / ratio ** 2
    z1 = trafo_z0(vn_lv_kv, vk0_percent=12., case=case)
    leakage = trafo_z0(vn_lv_kv, case=case)
    star = magnetizing_z0(vn_lv_kv)  # vk0_percent x mag0_percent, without K_T
    zn_hv, zn_lv = neutral_impedances(neutral)
    zn_hv, zn_lv = 3 * zn_hv / ratio ** 2, 3 * zn_lv
    hv_leg, lv_leg = si0_hv_partial * leakage + zn_hv, (1 - si0_hv_partial) * leakage + zn_lv
    through = {"hv": 0., "lv": 0.}
    if vector_group == "YNyn":
        at_hv = hv_leg + parallel(star, lv_leg + grid0_lv)
        at_lv = lv_leg + parallel(star, hv_leg + grid0_hv)
        through = {"hv": star / (star + lv_leg + grid0_lv) * ratio, "lv": star / (star + hv_leg + grid0_hv) / ratio}
    else:
        # the other winding's leg without its neutral impedance: a delta's closed to earth, an unearthed star's open
        other_hv, other_lv = si0_hv_partial * leakage, (1 - si0_hv_partial) * leakage
        at_hv = {"YNd": hv_leg + parallel(other_lv, star), "YNy": leakage + zn_hv + star}.get(
            vector_group, hv_leg if vector_group.startswith("Z") else np.inf)
        at_lv = {"Dyn": lv_leg + parallel(other_hv, star), "Yyn": leakage + zn_lv + star, "ZNyn": lv_leg + star,
                 "Yzn": ((1 - si0_hv_partial) * leakage + star) / 1.1547 + zn_lv}.get(vector_group, np.inf)
    found = {}
    for side, grid1, beyond1, grid0, at, scale in (("hv", grid1_hv, grid1_lv, grid0_hv, at_hv, ratio ** 2),
                                                   ("lv", grid1_lv, grid1_hv, grid0_lv, at_lv, 1.)):
        z0 = grid0 if at == np.inf else parallel(grid0, at)
        found[side] = (parallel(grid1, z1 + beyond1) * scale, z0 * scale, grid0 * scale,
                       at if at == np.inf else at * scale, through[side])
    return found


@pytest.mark.parametrize("inverse_y", [True, False])
@pytest.mark.parametrize("case", ["max", "min"])
@pytest.mark.parametrize("neutral", [HV_NEUTRAL, LV_NEUTRAL, {**HV_NEUTRAL, **LV_NEUTRAL}], ids=["hv", "lv", "both"])
@pytest.mark.parametrize("vector_group", list(EARTHED_WINDING))
def test_each_windings_neutral_impedance_is_whole_in_its_own_leg(vector_group, neutral, case, inverse_y):
    """
    Z(0) and the currents of the faults to earth at both sides. A neutral impedance given for a winding without an
    earthed neutral changes nothing.
    """
    net, parts = transformers_between_grids(vector_group, neutral)
    hand = [by_hand(vector_group, neutral, case, *part)[side] for part in parts for side in ("hv", "lv")]
    z1, z0 = (np.array([h[k] for h in hand]) for k in (0, 1))
    source = (C_MAX if case == "max" else 1.) * net.bus.vn_kv.values / SQRT3

    calc_sc(net, fault="1ph", case=case, inverse_y=inverse_y, sequence_results=True)
    np.testing.assert_allclose(net.res_bus_sc.rk0_ohm + 1j * net.res_bus_sc.xk0_ohm, z0, rtol=1e-9)
    np.testing.assert_allclose(net.res_bus_sc.ikss_ka, 3 * source / abs(2 * z1 + z0), rtol=1e-9)

    calc_sc(net, fault="2ph-e", case=case, inverse_y=inverse_y, sequence_results=True)
    i0, i1, i2 = (source * z / (z1 * (z1 + 2 * z0)) for z in (-z1, z1 + z0, -z0))
    a = np.exp(2j * np.pi / 3)
    np.testing.assert_allclose(net.res_bus_sc.ike_ka, abs(3 * i0), rtol=1e-9)
    np.testing.assert_allclose(net.res_bus_sc.ikss_b_ka, abs(i0 + a ** 2 * i1 + a * i2), rtol=1e-9)
    np.testing.assert_allclose(net.res_bus_sc.ikss_c_ka, abs(i0 + a * i1 + a ** 2 * i2), rtol=1e-9)


@pytest.mark.parametrize("inverse_y", [True, False])
@pytest.mark.parametrize("case", ["max", "min"])
@pytest.mark.parametrize("fault", ["1ph", "2ph-e"])
@pytest.mark.parametrize("vector_group", list(EARTHED_WINDING))
def test_the_branch_ends_hold_each_windings_neutral_impedance(vector_group, fault, case, inverse_y):
    # I(0) into the transformer and V(0) at both its ends, from the fault's I(0) by the current divider of the T model
    neutral = {**HV_NEUTRAL, **LV_NEUTRAL}
    net, parts = transformers_between_grids(vector_group, neutral)
    calc_sc(net, fault=fault, case=case, inverse_y=inverse_y, sequence_results=True, branch_results=True,
            return_all_currents=True)

    def phasor(row, magnitude, angle):
        return row[magnitude] * np.exp(1j * np.deg2rad(row[angle]))

    for k, part in enumerate(parts):
        hand = by_hand(vector_group, neutral, case, *part)
        for (near, vn_near), (far, vn_far) in ((("hv", 110.), ("lv", 20.)), (("lv", 20.), ("hv", 110.))):
            bus = net.trafo.at[k, near + "_bus"]
            _, z0, grid0, at, through = hand[near]
            fault_i0 = phasor(net.res_bus_sc.loc[bus], "ikss0_ka", "ikss0_degree")
            into = 0. if at == np.inf else -fault_i0 * grid0 / (grid0 + at)
            out = into * through
            row = net.res_trafo_sc.loc[(k, bus)]
            for side, vn_kv, i0, v0 in ((near, vn_near, into, -fault_i0 * z0), (far, vn_far, -out, out * hand[far][2])):
                assert abs(phasor(row, "ikss0_%s_ka" % side, "ikss0_%s_degree" % side) - i0) <= 1e-9 * abs(fault_i0)
                found = phasor(row, "vm0_%s_pu" % side, "va0_%s_degree" % side) * vn_kv / SQRT3
                assert abs(found - v0) <= 1e-9 * vn_kv


# a Yyn's in the "t" model is not whole: its formula there is not its T model, without a neutral impedance either
@pytest.mark.parametrize("vector_group, side, trafo_model", [
    (group, side, model) for group, winding in EARTHED_WINDING.items() for side in ("hv", "lv") for model in ("t", "pi")
    if (winding in (side, "both") or group == "ZNyn") and (group, model) != ("Yyn", "t")])
@pytest.mark.parametrize("si0_hv_partial", [0.1, 0.9])
def test_a_neutral_impedance_adds_three_times_itself_at_a_tap_in_both_transformer_models(
        vector_group, side, trafo_model, si0_hv_partial):
    """The superposition method, which takes the transformer model and the taps of the power flow."""
    to_earth = []
    for neutral in ({}, HV_NEUTRAL if side == "hv" else LV_NEUTRAL):
        net, buses = between_two_grids(vector_group, ("lv" if side == "hv" else "hv") + " switch open", **neutral)
        net.trafo["si0_hv_partial"] = si0_hv_partial
        net.trafo["tap_side"], net.trafo["tap_changer_type"] = "hv", "Ratio"
        net.trafo["tap_neutral"], net.trafo["tap_pos"], net.trafo["tap_step_percent"] = 0, 5, 1.5
        runpp(net, trafo_model=trafo_model)
        calc_sc(net, fault="1ph", case="max", use_pre_fault_voltage=True, sequence_results=True)
        z0_grid = grid_impedances(C_MAX, vn_kv=110. if side == "hv" else 20.)[1]
        to_earth.append(1 / (1 / zero_impedance(net.res_bus_sc.loc[buses[side]]) - 1 / z0_grid))
    expected = 3 * neutral_impedances(neutral)[0 if side == "hv" else 1]
    assert to_earth[1] - to_earth[0] == pytest.approx(expected, rel=1e-7)


@pytest.mark.parametrize("vector_group", list(EARTHED_WINDING))
def test_one_neutral_impedance_is_the_earthed_windings_and_the_high_voltage_ones_where_both_are(vector_group):
    # rn_ohm and xn_ohm, pandapower's own columns: with both neutrals earthed, the low-voltage one is so solidly
    side = "lv" if EARTHED_WINDING[vector_group] == "lv" else "hv"
    found = []
    for neutral in ({"rn_ohm": 3., "xn_ohm": 20.}, {"rn_%s_ohm" % side: 3., "xn_%s_ohm" % side: 20.}, {}):
        net, _ = between_two_grids(vector_group, **neutral)
        calc_sc(net, fault="1ph", case="max")
        found.append(net.res_bus_sc)
    pd.testing.assert_frame_equal(found[0], found[1])
    assert not np.allclose(found[0].ikss_ka, found[2].ikss_ka, rtol=1e-6, atol=0)


@pytest.mark.parametrize("mag_correction", [False, True])
@pytest.mark.parametrize("neutral", [False, True])
@pytest.mark.parametrize("vector_group", ["YNd", "Dyn", "YNy", "Yyn", "YNyn", "ZNd", "ZNy", "ZNyn", "Yzn"])
@pytest.mark.parametrize("unit", [False, True])
@pytest.mark.parametrize("case", ["max", "min"])
def test_a_transformers_z0_by_hand_off_its_rated_ratio(vector_group, case, unit, neutral, mag_correction):
    """
    A 120/21 kV transformer between networks of 110 and 20 kV: each winding's leakage and its 3 Z_N on its own side,
    the leakage with K_T or, in a power station unit, K_SO (IEC 60909-0:2016, eq. 24), the magnetizing leg with it
    where trafo_zero_mag_correction asks for it, 3 Z_N never.
    """
    net = create_empty_network(sn_mva=10)
    hv, lv = create_bus(net, 110), create_bus(net, 20)
    grid(net, hv)
    trafo(net, hv, lv, vector_group, vn_lv_kv=21, oltc=False, pt_percent=0., power_station_unit=unit,
          **({**HV_NEUTRAL, **LV_NEUTRAL} if neutral else {}))
    net.trafo["vn_hv_kv"] = 120.
    machine(net, lv, power_station_trafo=0 if unit else np.nan)
    calc_sc(net, fault="1ph", case=case, inverse_y=False, trafo_zero_mag_correction=mag_correction)

    c = C_MAX if case == "max" else 1.
    k = 1.
    if case == "max":
        k = 110. / 20. * 21. / 120. * k_g() if unit else k_t()
    z_hv, z_lv = (k * trafo_z0(vn_kv, case="min") for vn_kv in (120., 21.))
    z_mag = magnetizing_z0(120., k=k if mag_correction else 1.)  # vk0_percent x mag0_percent
    zn_hv, zn_lv = (3 * complex(*n.values()) if neutral else 0. for n in (HV_NEUTRAL, LV_NEUTRAL))
    z_grid = grid_impedances(c, s_sc_mva=2000. if case == "max" else 1500.)[1]
    ratio = (120. / 21.) ** 2

    def with_grid(z):
        return 1 / (1 / z_grid + 1 / z)

    star = (0.1 * z_hv + z_mag) / ratio
    at_hv = {"YNd": 0.9 * z_hv + zn_hv + parallel(0.1 * z_hv, z_mag), "YNyn": 0.9 * z_hv + zn_hv + z_mag,
             "YNy": z_hv + zn_hv + z_mag, "ZNd": 0.9 * z_hv + zn_hv, "ZNy": 0.9 * z_hv + zn_hv,
             "ZNyn": 0.9 * z_hv + zn_hv}
    at_lv = {"Dyn": 0.1 * z_lv + zn_lv + parallel(0.9 * z_lv, z_mag / ratio), "ZNyn": star + zn_lv,
             "Yyn": (z_hv + z_mag) / ratio + zn_lv,
             "Yzn": star / 1.1547 + zn_lv,
             "YNyn": (0.1 * z_hv + 1 / (1 / z_mag + 1 / (0.9 * z_hv + zn_hv + z_grid))) / ratio + zn_lv}
    for bus, expected in ((hv, with_grid(at_hv[vector_group]) if vector_group in at_hv else z_grid),
                          (lv, at_lv.get(vector_group))):
        if expected is None:
            assert net.res_bus_sc.rk0_ohm.at[bus] == np.inf
        else:
            assert np.isclose(zero_impedance(net.res_bus_sc.loc[bus]), expected, rtol=1e-10, atol=0)


def feeder():
    """
    A 110 kV grid, a line, a YNd transformer and an earthed 20 kV side (Dyn): every zero-sequence
    datum given.
    """
    net = create_empty_network(sn_mva=10)
    b = [create_bus(net, 110), create_bus(net, 110), create_bus(net, 20)]
    grid(net, b[0])
    line(net, b[0], b[1])
    trafo(net, b[1], b[2], "Dyn")
    return net


# {case: ({(table, column): value given, None for a column absent}, the element named in the note)}
CASES = {
    # a branch of a zero-sequence impedance of zero
    "line r0 = x0 = 0": ({("line", "r0_ohm_per_km"): 0., ("line", "x0_ohm_per_km"): 0.},
                         "line 0 (r0_ohm_per_km, x0_ohm_per_km: zero)"),
    "ext_grid x0x 0": ({("ext_grid", "x0x_max"): 0.}, "ext_grid 0 (x0x_max: zero)"),
    # data missing: NaN, or a column absent
    "line r0 NaN": ({("line", "r0_ohm_per_km"): np.nan}, "line 0 (r0_ohm_per_km: missing)"),
    "line x0 absent": ({("line", "x0_ohm_per_km"): None}, "line 0 (x0_ohm_per_km: missing)"),
    "ext_grid x0x absent": ({("ext_grid", "x0x_max"): None}, "ext_grid 0 (x0x_max: missing)"),
    "trafo vk0 NaN": ({("trafo", "vk0_percent"): np.nan}, "trafo 0 (vk0_percent: missing)"),
    "trafo vector group absent": ({("trafo", "vector_group"): None}, "trafo 0 (vector_group: missing)"),
}


def apply(net, case):
    for (table, column), value in CASES[case][0].items():
        if value is None:
            net[table] = net[table].drop(columns=column)
        else:
            net[table][column] = value


@pytest.mark.parametrize("case", list(CASES))
@pytest.mark.parametrize("fault", ["1ph", "2ph-e"])
def test_zero_sequence_data_missing_or_zero_leave_every_fault_to_earth_not_computed(case, fault):
    net = feeder()
    apply(net, case)
    calc_sc(net, fault=fault, case="max", inverse_y=False, sequence_results=True)
    res = net.res_bus_sc
    assert res.ikss_ka.isna().all()
    assert res.rk0_ohm.isna().all()
    assert (res.note == ZERO_DATA_NOTE + CASES[case][1]).all()


@pytest.mark.parametrize("case", list(CASES))
@pytest.mark.parametrize("fault", ["3ph", "2ph"])
def test_zero_sequence_data_missing_or_zero_leave_the_other_faults_as_they_were(case, fault):
    expected = feeder()
    calc_sc(expected, fault=fault, case="max", inverse_y=False, sequence_results=True)
    net = feeder()
    apply(net, case)
    calc_sc(net, fault=fault, case="max", inverse_y=False, sequence_results=True)
    pd.testing.assert_frame_equal(net.res_bus_sc, expected.res_bus_sc)


def test_zero_sequence_data_of_zero_in_other_elements_are_named():
    net = feeder()
    b = net.bus.index
    create_impedance(net, b[0], b[1], rft_pu=0.01, xft_pu=0.05, sn_mva=10, rft0_pu=0., xft0_pu=0., rtf0_pu=0.,
                     xtf0_pu=0., gf0_pu=0., bf0_pu=0., gt0_pu=0., bt0_pu=0.)
    create_shunt(net, b[2], q_mvar=0, rn_ohm=0., xn_ohm=0.)
    machine(net, b[2], earthed=True, r0_ohm=np.nan, x0_ohm=0.6)
    calc_sc(net, fault="1ph", case="max", inverse_y=False, sequence_results=True)
    assert net.res_bus_sc.ikss_ka.isna().all()
    assert (net.res_bus_sc.note == ZERO_DATA_NOTE + "impedance 0 (rft0_pu, xft0_pu: zero); gen 0 (r0_ohm: missing); "
            "shunt 0 (rn_ohm, xn_ohm: zero)").all()


def test_a_missing_datum_in_another_island_also_leaves_every_fault_to_earth_not_computed():
    # GO Studio's rule: the zero-sequence data of the whole calculation
    net = feeder()
    other = [create_bus(net, 110), create_bus(net, 110)]
    grid(net, other[0])
    line(net, *other, r0=0., x0=0.)
    calc_sc(net, fault="1ph", case="max", inverse_y=False, sequence_results=True)
    assert net.res_bus_sc.ikss_ka.isna().all()
    assert (net.res_bus_sc.note == ZERO_DATA_NOTE + "line 1 (r0_ohm_per_km, x0_ohm_per_km: zero)").all()


def test_elements_out_of_service_or_without_a_source_are_not_checked():
    expected = feeder()
    calc_sc(expected, fault="1ph", case="max", inverse_y=False, sequence_results=True)
    net = feeder()
    dead = [create_bus(net, 110), create_bus(net, 110)]
    line(net, *dead, r0=np.nan)
    line(net, net.bus.index[0], net.bus.index[1], r0=0., x0=0., in_service=False)
    calc_sc(net, fault="1ph", case="max", inverse_y=False, sequence_results=True)
    pd.testing.assert_frame_equal(net.res_bus_sc.loc[expected.bus.index], expected.res_bus_sc)


# {element: its two ends, its zero-sequence columns}
TWO_ENDS = {
    "line": (("from_bus", "to_bus"), ["r0_ohm_per_km", "x0_ohm_per_km", "c0_nf_per_km"]),
    "impedance": (("from_bus", "to_bus"), ["rft0_pu", "xft0_pu", "rtf0_pu", "xtf0_pu", "gf0_pu", "bf0_pu", "gt0_pu",
                                           "bt0_pu"]),
    "trafo": (("hv_bus", "lv_bus"), ["vk0_percent", "vkr0_percent", "mag0_percent", "mag0_rx", "si0_hv_partial"]),
}
BUS_OUT, OPEN_SWITCH, OWN_SWITCH = "bus out of service", "open switch", "open switch at the live end"


def fed_from_one_end(element, live, how, vector_group="YNyn"):
    """
    (The network, its live bus): an element between two buses, a grid at its end `live` (0: from or hv, 1: to or
    lv), the other end dead by `how`. An impedance has no switch of its own: its dead end is behind an open
    switch between buses.
    """
    net = create_empty_network(sn_mva=10)
    b = [create_bus(net, 110), create_bus(net, 20 if element == "trafo" else 110)]
    grid(net, b[live])
    if element == "line":
        line(net, *b)
    elif element == "trafo":
        trafo(net, *b, vector_group)
    else:
        create_impedance(net, *b, rft_pu=0.01, xft_pu=0.05, sn_mva=10, rft0_pu=0.02, xft0_pu=0.1, rtf0_pu=0.02,
                         xtf0_pu=0.1, gf0_pu=0., bf0_pu=0., gt0_pu=0., bt0_pu=0.)
    if how == BUS_OUT:
        net.bus.loc[b[1 - live], "in_service"] = False
    elif element == "impedance":
        create_switch(net, b[1 - live], create_bus(net, 110), et="b", closed=False)
    else:
        create_switch(net, b[live if how == OWN_SWITCH else 1 - live], 0, et=element[0], closed=False)
    return net, b[live]


def without_zero_sequence(net, element, absent):
    columns = TWO_ENDS[element][1]
    if absent:
        net[element] = net[element].drop(columns=columns)
    else:
        net[element][columns] = np.nan
    return net


def assert_not_computed(net, bus, fault, named, **options):
    calc_sc(net, fault=fault, case="max", inverse_y=False, sequence_results=True, **options)
    res = net.res_bus_sc.loc[bus]
    assert np.isnan(res.ikss_ka) and np.isnan(res.rk0_ohm)
    assert res.note == ZERO_DATA_NOTE + named


@pytest.mark.parametrize("element, how", [("line", BUS_OUT), ("line", OPEN_SWITCH), ("impedance", OPEN_SWITCH),
                                          ("trafo", OPEN_SWITCH)])
@pytest.mark.parametrize("live", [0, 1])
@pytest.mark.parametrize("fault", ["1ph", "2ph-e"])
def test_an_absent_column_is_named_whichever_end_feeds_the_element(fault, element, live, how):
    # still connected at that end: a branch of the calculation
    net, bus = fed_from_one_end(element, live, how)
    without_zero_sequence(net, element, absent=True)
    assert_not_computed(net, bus, fault, "%s 0 (%s: missing)" % (element, ", ".join(TWO_ENDS[element][1])))


@pytest.mark.parametrize("how", [BUS_OUT, OPEN_SWITCH])
@pytest.mark.parametrize("live", [0, 1])
@pytest.mark.parametrize("fault", ["1ph", "2ph-e"])
def test_a_line_of_missing_or_zero_data_is_named_whichever_end_feeds_it(fault, live, how):
    net, bus = fed_from_one_end("line", live, how)
    without_zero_sequence(net, "line", absent=False)
    assert_not_computed(net, bus, fault, "line 0 (r0_ohm_per_km, x0_ohm_per_km, c0_nf_per_km: missing)")
    net, bus = fed_from_one_end("line", live, how)
    net.line[["r0_ohm_per_km", "x0_ohm_per_km"]] = 0.
    assert_not_computed(net, bus, fault, "line 0 (r0_ohm_per_km, x0_ohm_per_km: zero)")


@pytest.mark.parametrize("live", [0, 1])
@pytest.mark.parametrize("vector_group", ["YNyn", "Dyn", "YNd", "Yyn", "YNy", "Yzn", "ZNyn"])
@pytest.mark.parametrize("fault", ["1ph", "2ph-e"])
def test_a_transformers_missing_data_are_named_whichever_end_feeds_it(fault, vector_group, live):
    net, bus = fed_from_one_end("trafo", live, OPEN_SWITCH, vector_group=vector_group)
    without_zero_sequence(net, "trafo", absent=False)
    assert_not_computed(net, bus, fault, "trafo 0 (%s: missing)" % ", ".join(TWO_ENDS["trafo"][1]))


@pytest.mark.parametrize("column", ["vector_group", "vk0_percent", "vkr0_percent", "mag0_percent"])
def test_one_datum_missing_in_a_transformer_fed_from_its_lv_end_is_named(column):
    # not taken from vk_percent or vkr_percent, nor the transformer taken as open
    net, bus = fed_from_one_end("trafo", 1, OPEN_SWITCH, vector_group="Dyn")
    net.trafo[column] = None if column == "vector_group" else np.nan
    assert_not_computed(net, bus, "1ph", "trafo 0 (%s: missing)" % column)


def test_a_transformer_fed_from_its_lv_end_still_takes_its_positive_sequence_where_the_zero_one_is_0():
    found = []
    for vk0_percent, vkr0_percent in ((0., 0.), (12., 0.5)):
        net, _ = fed_from_one_end("trafo", 1, OPEN_SWITCH, vector_group="Dyn")
        net.trafo["vk0_percent"], net.trafo["vkr0_percent"] = vk0_percent, vkr0_percent
        calc_sc(net, fault="1ph", case="max", inverse_y=False, sequence_results=True)
        found.append(net.res_bus_sc)
    pd.testing.assert_frame_equal(*found)
    assert found[0].ikss_ka.at[1] > 0 and found[0].note.at[1] == ""


@pytest.mark.parametrize("element, how, vector_group", [
    ("line", OWN_SWITCH, None), ("trafo", OWN_SWITCH, "YNyn"), ("trafo", BUS_OUT, "YNyn"),
    ("trafo", OWN_SWITCH, "ZNyn"), ("trafo", BUS_OUT, "ZNyn"), ("impedance", BUS_OUT, None)])
@pytest.mark.parametrize("absent", [True, False])
@pytest.mark.parametrize("live", [0, 1])
@pytest.mark.parametrize("fault", ["1ph", "2ph-e"])
def test_an_element_fed_from_one_end_that_carries_nothing_is_computed_whatever_its_data(
        fault, live, absent, element, how, vector_group):
    # behind its own open switch, or a trafo or impedance whose other bus is out of service
    expected, _ = fed_from_one_end(element, live, how, vector_group)
    calc_sc(expected, fault=fault, case="max", inverse_y=False, sequence_results=True)
    net, bus = fed_from_one_end(element, live, how, vector_group)
    without_zero_sequence(net, element, absent)
    calc_sc(net, fault=fault, case="max", inverse_y=False, sequence_results=True)
    pd.testing.assert_frame_equal(net.res_bus_sc, expected.res_bus_sc)
    assert net.res_bus_sc.ikss_ka.at[bus] > 0 and net.res_bus_sc.note.at[bus] == ""


# {state of a transformer: its ends connected to their bus}
CONNECTED_ENDS = {"connected": ("hv", "lv"), "hv switch open": ("lv",), "lv switch open": ("hv",),
                  "both switches open": (), "hv bus out of service": (), "lv bus out of service": (),
                  "out of service": ()}


def between_two_grids(vector_group, state="connected", sn_mva=10, **kwargs):
    """A transformer between a 110 kV and a 20 kV external grid, in one of the states of CONNECTED_ENDS."""
    net = create_empty_network(sn_mva=sn_mva)
    buses = {"hv": create_bus(net, 110), "lv": create_bus(net, 20)}
    for bus in buses.values():
        grid(net, bus)
    trafo(net, buses["hv"], buses["lv"], vector_group, **kwargs)
    for side, bus in buses.items():
        if state in (side + " switch open", "both switches open"):
            create_switch(net, bus, 0, et="t", closed=False)
        if state == side + " bus out of service":
            net.bus.loc[bus, "in_service"] = False
    net.trafo["in_service"] = state != "out of service"
    return net, buses


@pytest.mark.parametrize("state", list(CONNECTED_ENDS))
@pytest.mark.parametrize("vector_group", ["ZNyn", "ZNd", "ZNy", "Zd"])
@pytest.mark.parametrize("fault", ["1ph", "2ph-e"])
def test_a_zigzag_transformer_earths_only_the_buses_it_is_connected_to(fault, vector_group, state):
    """
    Against a Dd transformer, which has no zero sequence, and at each bus the zigzag transformer is connected to an
    earthing impedance of its Z(0) there: the zigzag's share si0_hv_partial = 0.9 of the leakage at the hv bus, and
    a ZNyn's star, the rest in series with the magnetising impedance (vk0_percent x mag0_percent), at the lv bus. A
    transformer with a bus out of service is taken out whole.
    """
    z0 = {"hv": 0.9 * trafo_z0(110.)}
    if vector_group == "ZNyn":
        z0["lv"] = 0.1 * trafo_z0(20.) + magnetizing_z0(20.)
    expected, buses = between_two_grids("Dd", state)
    for side in CONNECTED_ENDS[state]:
        if side in z0:
            create_shunt(expected, buses[side], q_mvar=0, rn_ohm=z0[side].real / 3, xn_ohm=z0[side].imag / 3)
    net, _ = between_two_grids(vector_group, state)
    for n in (expected, net):
        calc_sc(n, fault=fault, case="max", inverse_y=False, sequence_results=True)
    pd.testing.assert_frame_equal(net.res_bus_sc, expected.res_bus_sc, rtol=1e-9, atol=1e-9)


@pytest.mark.parametrize("side", ["hv", "lv"])
@pytest.mark.parametrize("vector_group", ["ZNyn", "ZNd", "ZNy", "Zd"])
@pytest.mark.parametrize("fault", ["1ph", "2ph-e"])
def test_a_zigzag_transformers_branch_ends_carry_its_current_to_earth(fault, vector_group, side):
    # Kirchhoff in the zero sequence at the faulted bus: the fault, the external grid and the transformer's end
    net, buses = between_two_grids(vector_group)
    calc_sc(net, bus=buses[side], fault=fault, case="max", branch_results=True, sequence_results=True)
    into_fault, into_grid, into_trafo = [
        res["ikss0%s_ka" % end] * np.exp(1j * np.deg2rad(res["ikss0%s_degree" % end])) for res, end in (
            (net.res_bus_sc.loc[buses[side]], ""), (net.res_ext_grid_sc.loc[0 if side == "hv" else 1], ""),
            (net.res_trafo_sc.loc[0], "_" + side))]
    assert abs(into_fault + into_grid + into_trafo) <= 1e-9 * abs(into_fault)
    assert (abs(into_trafo) > 0.1) == (side == "hv" or vector_group == "ZNyn")


@pytest.mark.parametrize("neutral", [{}, {"rn_ohm": 0.5, "xn_ohm": 2.}, {**HV_NEUTRAL, **LV_NEUTRAL}])
@pytest.mark.parametrize("vector_group", [*EARTHED_WINDING, "Dd"])
@pytest.mark.parametrize("fault", ["1ph", "2ph-e"])
def test_the_faults_to_earth_do_not_depend_on_the_networks_base(fault, vector_group, neutral):
    found = []
    for sn_mva in (1., 10., 100.):
        net, _ = between_two_grids(vector_group, sn_mva=sn_mva, **neutral)
        calc_sc(net, fault=fault, case="max", branch_results=True, sequence_results=True)
        # a current of none has the rounding's angle
        found.append([net[table].drop(columns=[c for c in net[table] if c.endswith("degree")])
                      for table in ("res_bus_sc", "res_trafo_sc", "res_ext_grid_sc")])
    for tables in found[1:]:
        for table, expected in zip(tables, found[0]):
            pd.testing.assert_frame_equal(table, expected, rtol=1e-9, atol=1e-9)


@pytest.mark.parametrize("vector_group", ["ZNyn", "ZNd", "YNyn"])
def test_a_transformer_out_of_service_is_computed_whatever_its_data(vector_group):
    expected, _ = between_two_grids(vector_group, "out of service")
    net = without_zero_sequence(deepcopy(expected), "trafo", absent=False)
    for n in (expected, net):
        calc_sc(n, fault="1ph", case="max", inverse_y=False, sequence_results=True)
    pd.testing.assert_frame_equal(net.res_bus_sc, expected.res_bus_sc)
    assert (net.res_bus_sc.ikss_ka > 0).all()


@pytest.mark.parametrize("case", ["max", "min"])
@pytest.mark.parametrize("fault", ["1ph", "2ph-e", "2ph"])
@pytest.mark.parametrize("vector_group", ["Dyn5", "YNzn", "Dzn", *EARTHED_WINDING, "Yy", "Dd"])
def test_a_transformer_out_of_service_is_as_none_whatever_its_vector_group(vector_group, fault, case):
    expected, buses = between_two_grids("YNyn")
    net = deepcopy(expected)
    trafo(net, buses["hv"], buses["lv"], vector_group, in_service=False)
    for n in (expected, net):
        calc_sc(n, fault=fault, case=case, branch_results=True, sequence_results=fault != "2ph")
    assert (net.res_bus_sc.ikss_ka > 0).all()
    pd.testing.assert_frame_equal(net.res_bus_sc, expected.res_bus_sc)
    for table in ("res_trafo_sc", "res_ext_grid_sc"):
        pd.testing.assert_frame_equal(net[table].loc[expected[table].index], expected[table])


@pytest.mark.parametrize("fault", ["1ph", "2ph-e"])
@pytest.mark.parametrize("vector_group", ["Dyn5", "YNzn", "Dzn"])
def test_a_vector_group_not_held_still_raises_on_a_transformer_in_service(vector_group, fault):
    net, _ = between_two_grids(vector_group)
    with pytest.raises(ValueError, match=vector_group):
        calc_sc(net, fault=fault, case="max")


@pytest.mark.parametrize("absent", [True, False])
@pytest.mark.parametrize("element", list(TWO_ENDS))
@pytest.mark.parametrize("fault", ["1ph", "2ph-e"])
def test_an_element_of_two_dead_ends_is_not_checked(fault, element, absent):
    ends = TWO_ENDS[element][0]
    expected, _ = fed_from_one_end(element, 1, OPEN_SWITCH)
    live = create_bus(expected, 110)
    expected.ext_grid["bus"] = live
    net = deepcopy(expected)
    without_zero_sequence(net, element, absent)
    for n in (expected, net):
        calc_sc(n, fault=fault, case="max", inverse_y=False, sequence_results=True)
    pd.testing.assert_frame_equal(net.res_bus_sc, expected.res_bus_sc)
    assert net.res_bus_sc.ikss_ka.at[live] > 0 and net.res_bus_sc.note.at[live] == ""
    assert net.res_bus_sc.ikss_ka.loc[net[element].loc[0, list(ends)]].isna().all()


@pytest.mark.parametrize("element", list(TWO_ENDS))
@pytest.mark.parametrize("fault", ["1ph", "2ph-e"])
def test_the_columns_absent_from_a_table_out_of_service_are_not_required(fault, element):
    expected, bus = fed_from_one_end(element, 1, OPEN_SWITCH)
    expected[element]["in_service"] = False
    net = without_zero_sequence(deepcopy(expected), element, absent=True)
    if element == "trafo":
        net.trafo = net.trafo.drop(columns="vector_group")
    for n in (expected, net):
        calc_sc(n, fault=fault, case="max", inverse_y=False, sequence_results=True)
    pd.testing.assert_frame_equal(net.res_bus_sc, expected.res_bus_sc)
    assert net.res_bus_sc.ikss_ka.at[bus] > 0 and net.res_bus_sc.note.at[bus] == ""
    # and the caller's table does not gain them
    assert not set(TWO_ENDS[element][1]) & set(net[element].columns)


def test_a_transformer_out_of_service_does_not_make_the_others_need_its_columns():
    # a Dd transformer needs its vector group alone
    expected, buses = between_two_grids("Dd")
    trafo(expected, buses["hv"], buses["lv"], "YNyn", in_service=False)
    net = without_zero_sequence(deepcopy(expected), "trafo", absent=True)
    for n in (expected, net):
        calc_sc(n, fault="1ph", case="max", inverse_y=False, sequence_results=True)
    pd.testing.assert_frame_equal(net.res_bus_sc, expected.res_bus_sc)
    net.trafo["in_service"] = True
    assert_not_computed(net, buses["hv"], "1ph", "trafo 1 (%s: missing)" % ", ".join(TWO_ENDS["trafo"][1]))


def parallel(a, b):
    return a * b / (a + b)


# mag0_percent and si0_hv_partial with a leg of the T model at no impedance
LIMITS = [(0., 0.9), (100., 0.), (100., 1.)]


# with mag0_percent of 0 too, the leg without leakage has to have a neutral impedance
@pytest.mark.parametrize("neutral, mag0_percent, si0_hv_partial", [
    *(({}, *limit) for limit in ((100., 0.9), *LIMITS)),
    *((HV_NEUTRAL, *limit) for limit in ((100., 0.9), *LIMITS, (0., 0.))),
    *((LV_NEUTRAL, *limit) for limit in ((100., 0.9), *LIMITS, (0., 1.))),
    *(({**HV_NEUTRAL, **LV_NEUTRAL}, *limit) for limit in ((100., 0.9), *LIMITS, (0., 0.), (0., 1.)))])
@pytest.mark.parametrize("state", ["connected", "hv switch open", "lv switch open"])
@pytest.mark.parametrize("fault", ["1ph", "2ph-e"])
def test_a_ynyn_transformer_at_the_limits_of_its_magnetizing_data_is_its_t_model(
        fault, state, mag0_percent, si0_hv_partial, neutral):
    net, buses = between_two_grids("YNyn", state, **neutral)
    net.trafo["mag0_percent"], net.trafo["si0_hv_partial"] = mag0_percent, si0_hv_partial
    calc_sc(net, fault=fault, case="max", inverse_y=False, sequence_results=True)
    # the T in ohms at 110 kV: the leakage with K_T between the two legs, each with its winding's 3 Z_N whole, and the
    # star's impedance without it
    to_lv = (20. / 110.) ** 2
    zn_hv, zn_lv = neutral_impedances(neutral)
    hv_leg = si0_hv_partial * trafo_z0(110.) + 3 * zn_hv
    lv_leg = (1 - si0_hv_partial) * trafo_z0(110.) + 3 * zn_lv / to_lv
    star = magnetizing_z0(110., mag0_percent)
    grids = {"hv": grid_impedances(C_MAX)[1], "lv": grid_impedances(C_MAX, vn_kv=20.)[1] / to_lv}
    if state == "connected":
        expected = {"hv": parallel(grids["hv"], hv_leg + parallel(star, lv_leg + grids["lv"])),
                    "lv": parallel(grids["lv"], lv_leg + parallel(star, hv_leg + grids["hv"]))}
    else:
        expected = {"hv": grids["hv"] if state == "hv switch open" else parallel(grids["hv"], hv_leg + star),
                    "lv": grids["lv"] if state == "lv switch open" else parallel(grids["lv"], lv_leg + star)}
    for side, scale, vn_kv in (("hv", 1., 110.), ("lv", to_lv, 20.)):
        res = net.res_bus_sc.loc[buses[side]]
        assert zero_impedance(res) == pytest.approx(expected[side] * scale, rel=1e-9)
        if fault == "1ph":
            assert res.ikss_ka == pytest.approx(single_phase(res, C_MAX, vn_kv), rel=1e-9)
        assert res.note == ""


@pytest.mark.parametrize("neutral, mag0_percent, si0_hv_partial", [
    (neutral, *limit) for neutral in ({}, LV_NEUTRAL)
    for limit in ((100., 0.9), *LIMITS, (0., 0.), *([(0., 1.)] if neutral else []))])
@pytest.mark.parametrize("fault", ["1ph", "2ph-e"])
def test_a_yzn_transformer_at_the_limits_of_its_magnetizing_data_is_its_t_model(
        fault, neutral, mag0_percent, si0_hv_partial):
    net, buses = between_two_grids("Yzn", **neutral)
    net.trafo["mag0_percent"], net.trafo["si0_hv_partial"] = mag0_percent, si0_hv_partial
    calc_sc(net, fault=fault, case="max", inverse_y=False, sequence_results=True)
    # its lv leg, with K_T, in series with the star's impedance, with pandapower's factor 1.1547 on the admittance of
    # both, and 3 Z_N without either
    to_earth = ((1 - si0_hv_partial) * trafo_z0(20.) + magnetizing_z0(20., mag0_percent)) / 1.1547 + \
        3 * neutral_impedances(neutral)[1]
    hv, lv = grid_impedances(C_MAX)[1], parallel(grid_impedances(C_MAX, vn_kv=20.)[1], to_earth)
    assert zero_impedance(net.res_bus_sc.loc[buses["hv"]]) == pytest.approx(hv, rel=1e-9)
    assert zero_impedance(net.res_bus_sc.loc[buses["lv"]]) == pytest.approx(lv, rel=1e-9)


BOTH, MAG0, SI0 = "mag0_percent, si0_hv_partial", "mag0_percent", "si0_hv_partial"


@pytest.mark.parametrize("vector_group, mag0_percent, si0_hv_partial, named", [
    ("YNyn", 0., 0., BOTH), ("YNyn", 0., 1., MAG0), ("Yzn", 0., 1., MAG0), ("Dyn", 0., 1., MAG0),
    ("Yyn", 0., 1., MAG0), ("YNd", 0., 0., BOTH), ("YNy", 0., 0., BOTH), ("ZNyn", 100., 0., SI0),
    ("ZNyn", 0., 0., SI0), ("ZNyn", 0., 1., MAG0), ("ZNd", 100., 0., SI0), ("ZNy", 100., 0., SI0),
    ("Zd", 0., 0., SI0)])
@pytest.mark.parametrize("other_neutral", [False, True])
@pytest.mark.parametrize("fault", ["1ph", "2ph-e"])
def test_a_transformer_left_with_no_impedance_to_earth_is_named(
        fault, other_neutral, vector_group, mag0_percent, si0_hv_partial, named):
    # the neutral impedance of the other winding is not in the leg of no impedance
    neutral = (HV_NEUTRAL if si0_hv_partial else LV_NEUTRAL) if other_neutral else {}
    net, buses = between_two_grids(vector_group, **neutral)
    net.trafo["mag0_percent"], net.trafo["si0_hv_partial"] = mag0_percent, si0_hv_partial
    # by default a YNy's or a Yyn's star has the whole leakage before its magnetizing leg
    options = {"trafo_zero_leakage": "split"} if vector_group in ("YNy", "Yyn") else {}
    for bus in buses.values():
        assert_not_computed(net, bus, fault, "trafo 0 (%s: zero)" % named, **options)
    # where it carries nothing, its data are not needed
    net.trafo["in_service"] = False
    calc_sc(net, fault=fault, case="max", inverse_y=False, sequence_results=True)
    assert (net.res_bus_sc.ikss_ka > 0).all() and (net.res_bus_sc.note == "").all()


@pytest.mark.parametrize("neutral", [False, True])
@pytest.mark.parametrize("si0_hv_partial", [0., 0.5, 1.])
@pytest.mark.parametrize("vector_group", ["YNy", "Yyn"])
@pytest.mark.parametrize("fault", ["1ph", "2ph-e"])
def test_bounds_with_no_magnetizing_impedance_names_mag0_percent_alone(fault, vector_group, si0_hv_partial, neutral):
    # in the maximum case "bounds" leaves the star's leg without leakage, whatever si0_hv_partial
    net, buses = between_two_grids(vector_group, **({**HV_NEUTRAL, **LV_NEUTRAL} if neutral else {}))
    net.trafo["mag0_percent"], net.trafo["si0_hv_partial"] = 0., si0_hv_partial
    if not neutral:
        for bus in buses.values():
            assert_not_computed(net, bus, fault, "trafo 0 (mag0_percent: zero)", trafo_zero_leakage="bounds")
    calc_sc(net, fault=fault, case="max" if neutral else "min", inverse_y=False, sequence_results=True,
            trafo_zero_leakage="bounds")
    assert (net.res_bus_sc.ikss_ka > 0).all() and (net.res_bus_sc.note == "").all()


def calculated_in(net, trafo_model, fault="1ph", case="max", **options):
    """calc_sc with the transformer model trafo_model: "t" takes the superposition method."""
    if trafo_model == "t":
        runpp(net, trafo_model="t")
        calc_sc(net, fault=fault, case=case, use_pre_fault_voltage=True, sequence_results=True, **options)
    else:
        calc_sc(net, fault=fault, case=case, inverse_y=False, sequence_results=True, **options)
    return net.res_bus_sc


# the side of the earthed star of the groups of one, whose T a delta or an unearthed star reduces
ONE_EARTHED_STAR = {"Dyn": "lv", "YNd": "hv", "Yyn": "lv", "YNy": "hv"}


@pytest.mark.parametrize("options", [{}, GO5], ids=["default", "go.5"])
@pytest.mark.parametrize("trafo_model", ["pi", "t"])
@pytest.mark.parametrize("vector_group, mag0_percent, si0_hv_partial", [
    (group, *limit) for group in (*ONE_EARTHED_STAR, "Dd") for limit in (*LIMITS, (0., 0.), (0., 1.))])
def test_the_groups_of_one_earthed_star_at_the_limits_of_their_magnetizing_data_are_their_t_model(
        vector_group, mag0_percent, si0_hv_partial, trafo_model, options):
    # not computed only where the star point is earthed (mag0_percent 0) and the earthed winding's own leg has no
    # impedance, in both models; by default a YNy's or a Yyn's has the whole leakage
    net, buses = between_two_grids(vector_group)
    net.trafo["mag0_percent"], net.trafo["si0_hv_partial"] = mag0_percent, si0_hv_partial
    res = calculated_in(net, trafo_model, **options)
    side = ONE_EARTHED_STAR.get(vector_group)
    whole = vector_group in ("YNy", "Yyn") and not options
    if side is not None and not whole and mag0_percent == 0 and si0_hv_partial == (0. if side == "hv" else 1.):
        assert res.ikss_ka.isna().all()
        assert (res.note == ZERO_DATA_NOTE + "trafo 0 (%s: zero)" % (MAG0 if si0_hv_partial else BOTH)).all()
        return
    for bus_side, vn_kv in (("hv", 110.), ("lv", 20.)):
        expected = grid_impedances(C_MAX, vn_kv=vn_kv)[1]
        if bus_side == side:
            expected = parallel(expected, star_side_z0(vector_group, vn_kv, si0_hv_partial, mag0_percent, **options))
        assert zero_impedance(res.loc[buses[bus_side]]) == pytest.approx(expected, rel=1e-9)
    assert (res.note == "").all()


@pytest.mark.parametrize("vector_group, side, mag0_percent, si0_hv_partial", [
    ("ZNd", "hv", 100., 0.), ("ZNyn", "hv", 100., 0.), ("ZNyn", "lv", 0., 1.)])
def test_a_zigzag_transformer_of_no_leakage_at_an_end_is_its_neutral_impedance(
        vector_group, side, mag0_percent, si0_hv_partial):
    net, buses = between_two_grids(vector_group, **HV_NEUTRAL, **LV_NEUTRAL)
    net.trafo["mag0_percent"], net.trafo["si0_hv_partial"] = mag0_percent, si0_hv_partial
    calc_sc(net, fault="1ph", case="max", inverse_y=False, sequence_results=True)
    neutral = 3 * complex(*(HV_NEUTRAL if side == "hv" else LV_NEUTRAL).values())
    expected = parallel(grid_impedances(C_MAX, vn_kv=110. if side == "hv" else 20.)[1], neutral)
    assert zero_impedance(net.res_bus_sc.loc[buses[side]]) == pytest.approx(expected, rel=1e-9)


@pytest.mark.parametrize("mag0_percent, si0_hv_partial", [*LIMITS, (0., 0.), (0., 1.)])
@pytest.mark.parametrize("vector_group", ["Dyn", "YNd", "Yyn", "YNy", "YNyn", "Yzn"])
def test_the_superposition_method_takes_the_limits_in_the_t_model(vector_group, mag0_percent, si0_hv_partial):
    def calculated(mag0_percent, si0_hv_partial):
        net, _ = between_two_grids(vector_group)
        net.trafo["mag0_percent"], net.trafo["si0_hv_partial"] = mag0_percent, si0_hv_partial
        runpp(net)
        calc_sc(net, fault="1ph", case="max", use_pre_fault_voltage=True, sequence_results=True)
        return net.res_bus_sc

    res = calculated(mag0_percent, si0_hv_partial)
    # the earthed winding's own leg without impedance: a YNyn's either, the others' that of their earthed star, but a
    # Yyn's or a YNy's, which has the whole leakage
    own_leg = {"YNyn": (0, 1), "Yzn": (1,), "Dyn": (1,), "Yyn": (), "YNd": (0,), "YNy": ()}[vector_group]
    if mag0_percent == 0 and si0_hv_partial in own_leg:
        assert res.ikss_ka.isna().all()
        assert (res.note == ZERO_DATA_NOTE + "trafo 0 (%s: zero)" % (MAG0 if si0_hv_partial else BOTH)).all()
    else:
        # the limit of the values beside it
        near = calculated(max(mag0_percent, 1e-6), min(max(si0_hv_partial, 1e-8), 1 - 1e-8))
        np.testing.assert_allclose(res.ikss_ka, near.ikss_ka, rtol=1e-6)


@pytest.mark.parametrize("vector_group, side", [
    ("Dyn", "lv"), ("YNd", "hv"), ("Yyn", "lv"), ("YNy", "hv"), ("YNyn", "hv"), ("YNyn", "lv"), ("Yzn", "lv")])
@pytest.mark.parametrize("trafo_model", ["pi", "t"])
def test_a_winding_of_no_leakage_nor_magnetizing_impedance_is_its_neutral_impedance(vector_group, side, trafo_model):
    net, buses = between_two_grids(vector_group, **HV_NEUTRAL, **LV_NEUTRAL)
    net.trafo["mag0_percent"], net.trafo["si0_hv_partial"] = 0., 0. if side == "hv" else 1.
    res = calculated_in(net, trafo_model, trafo_zero_leakage="split")
    z0_grid = grid_impedances(C_MAX, vn_kv=110. if side == "hv" else 20.)[1]
    zn = 3 * neutral_impedances({**HV_NEUTRAL, **LV_NEUTRAL})[0 if side == "hv" else 1]
    assert zero_impedance(res.loc[buses[side]]) == pytest.approx(parallel(z0_grid, zn), rel=1e-9)
    assert (res.note == "").all()


def transformer_z0(res, side, case="max"):
    """The Z(0) in ohms of the transformer of between_two_grids at the bus of `side`, without its grid."""
    c, s_sc_mva = (C_MAX, 2000.) if case == "max" else (1., 1500.)
    z0_grid = grid_impedances(c, s_sc_mva=s_sc_mva, vn_kv=110. if side == "hv" else 20.)[1]
    return 1 / (1 / zero_impedance(res) - 1 / z0_grid)


@pytest.mark.parametrize("mag_correction", [False, True])
@pytest.mark.parametrize("trafo_model", ["pi", "t"])
@pytest.mark.parametrize("mag0_percent", [100., 500., 10000.])
@pytest.mark.parametrize("si0_hv_partial", [0.1, 0.5, 0.9])
@pytest.mark.parametrize("vector_group, side", [
    ("Dyn", "lv"), ("YNd", "hv"), ("YNyn", "hv"), ("YNyn", "lv")])
def test_the_other_groups_of_star_and_delta_windings_are_their_t_model_in_both_transformer_models(
        vector_group, side, si0_hv_partial, mag0_percent, trafo_model, mag_correction):
    """
    The transformer's Z(0) seen from an earthed star, the other end open: its T by hand, split by si0_hv_partial, the
    same in the "pi" and the "t" model, K_T on its leakage, on its magnetizing leg where asked, and not on 3 Z_N.

    By default a Dyn's or a YNd's is its star's leg with K_T, then its delta's leg with K_T in parallel with its
    magnetizing leg without it. This is the T worked by hand and is compared with no program: upstream pandapower
    leaves a Dyn's and a YNd's magnetizing leg out in its "pi" model.
    """
    net, buses = between_two_grids(vector_group, ("lv" if side == "hv" else "hv") + " switch open",
                                   **HV_NEUTRAL, **LV_NEUTRAL)
    net.trafo["mag0_percent"], net.trafo["si0_hv_partial"] = mag0_percent, si0_hv_partial
    # trafo_zero_leakage is of a YNy and a Yyn alone
    res = calculated_in(net, trafo_model, trafo_zero_leakage="bounds", trafo_zero_mag_correction=mag_correction)
    vn_kv = 110. if side == "hv" else 20.
    zn = 3 * neutral_impedances({**HV_NEUTRAL, **LV_NEUTRAL})[0 if side == "hv" else 1]
    if vector_group == "YNyn":
        # its own leg and the star's impedance: the other winding's leg is open behind its switch
        own = (si0_hv_partial if side == "hv" else 1 - si0_hv_partial) * trafo_z0(vn_kv)
        expected = own + zn + magnetizing_z0(vn_kv, mag0_percent, k=k_t() if mag_correction else 1.)
    else:
        expected = star_side_z0(vector_group, vn_kv, si0_hv_partial, mag0_percent, zn=zn,
                                trafo_zero_mag_correction=mag_correction)
    assert transformer_z0(res.loc[buses[side]], side) == pytest.approx(expected, rel=1e-9)


@pytest.mark.parametrize("neutral", [False, True])
@pytest.mark.parametrize("mag_correction", [False, True])
@pytest.mark.parametrize("leakage", ["whole", "split", "bounds"])
@pytest.mark.parametrize("case, trafo_model", [("max", "pi"), ("max", "t"), ("min", "pi")])
@pytest.mark.parametrize("si0_hv_partial", [0., 0.1, 0.5, 0.9, 1.])
@pytest.mark.parametrize("vector_group", ["YNy", "Yyn"])
def test_a_yny_or_a_yyn_from_either_side_with_each_option(
        vector_group, si0_hv_partial, case, trafo_model, leakage, mag_correction, neutral):
    """
    Seen from the earthed star, the part of the leakage the option gives, the magnetizing leg and 3 Z_N; seen from the
    unearthed one, no path to earth. The leakage is written on either end (si0_hv_partial 0 and 1) and between.
    """
    given = {**HV_NEUTRAL, **LV_NEUTRAL} if neutral else {}
    net, buses = between_two_grids(vector_group, **given)
    net.trafo["mag0_percent"], net.trafo["si0_hv_partial"] = 500., si0_hv_partial
    options = {"trafo_zero_leakage": leakage, "trafo_zero_mag_correction": mag_correction}
    res = calculated_in(net, trafo_model, case=case, **options)
    star = ONE_EARTHED_STAR[vector_group]
    vn_kv = {"hv": 110., "lv": 20.}
    zn = 3 * neutral_impedances(given)[0 if star == "hv" else 1]
    expected = star_side_z0(vector_group, vn_kv[star], si0_hv_partial, 500., case, zn, **options)
    assert transformer_z0(res.loc[buses[star]], star, case) == pytest.approx(expected, rel=1e-9)
    other = "lv" if star == "hv" else "hv"
    c, s_sc_mva = (C_MAX, 2000.) if case == "max" else (1., 1500.)
    grid0 = grid_impedances(c, s_sc_mva=s_sc_mva, vn_kv=vn_kv[other])[1]
    assert zero_impedance(res.loc[buses[other]]) == pytest.approx(grid0, rel=1e-9)


@pytest.mark.parametrize("fault", ["1ph", "2ph-e"])
@pytest.mark.parametrize("case", ["max", "min"])
@pytest.mark.parametrize("vector_group", ["YNy", "Yyn"])
def test_whole_and_bounds_do_not_depend_on_the_split_and_bounds_holds_the_extremes(vector_group, case, fault):
    current = {}
    for leakage in ("whole", "split", "bounds"):
        for si0_hv_partial in (0., 0.1, 0.5, 0.9, 1.):
            net, buses = between_two_grids(vector_group)
            net.trafo["si0_hv_partial"] = si0_hv_partial
            calc_sc(net, fault=fault, case=case, inverse_y=False, sequence_results=True, trafo_zero_leakage=leakage)
            current[leakage, si0_hv_partial] = net.res_bus_sc.ike_ka.at[buses[ONE_EARTHED_STAR[vector_group]]]
    found = {leakage: np.array([i for (key, _), i in current.items() if key == leakage])
             for leakage in ("whole", "split", "bounds")}
    for leakage in ("whole", "bounds"):
        np.testing.assert_allclose(found[leakage], found[leakage][0], rtol=1e-12)
    assert np.ptp(found["split"]) > 1e-3 * found["split"].max()
    # the ends of the split are the extremes: the whole leakage the least current, none the most
    assert found["split"].min() == pytest.approx(found["whole"][0], rel=1e-12)
    extreme = found["split"].max() if case == "max" else found["split"].min()
    assert found["bounds"][0] == pytest.approx(extreme, rel=1e-12)


@pytest.mark.parametrize("vector_group", list(EARTHED_WINDING))
@pytest.mark.parametrize("case", ["max", "min"])
def test_the_defaults_are_the_whole_leakage_and_no_factor_on_the_magnetizing_leg(case, vector_group):
    neutral = {**HV_NEUTRAL, **LV_NEUTRAL}
    found = []
    for options in ({}, {"trafo_zero_leakage": "whole", "trafo_zero_mag_correction": False}, GO5):
        net, _ = between_two_grids(vector_group, **neutral)
        calc_sc(net, fault="1ph", case=case, inverse_y=False, sequence_results=True, **options)
        found.append(net.res_bus_sc)
    pd.testing.assert_frame_equal(found[0], found[1])
    # those of go.5 change a YNy and a Yyn, and in the maximum case every group with a magnetizing leg
    changed = vector_group in ("YNy", "Yyn") or (case == "max" and vector_group not in ("ZNd", "ZNy", "Zd"))
    assert np.allclose(found[0].ikss_ka, found[2].ikss_ka, rtol=1e-9, atol=0) != changed


def test_an_unknown_trafo_zero_leakage_raises():
    net, _ = between_two_grids("YNy")
    with pytest.raises(ValueError, match="trafo_zero_leakage"):
        calc_sc(net, fault="1ph", trafo_zero_leakage="half")


@pytest.mark.parametrize("vector_group", list(EARTHED_WINDING))
def test_the_correction_factor_scales_the_whole_t_where_asked_and_not_the_neutral_impedance(vector_group):
    # K_T of the maximum case, 1 in the minimum one (IEC 60909-0:2016, 6.3.3)
    side = "lv" if EARTHED_WINDING[vector_group] == "lv" else "hv"
    zn = 3 * neutral_impedances({**HV_NEUTRAL, **LV_NEUTRAL})[0 if side == "hv" else 1]
    found = {}
    for case in ("max", "min"):
        net, buses = between_two_grids(vector_group, ("lv" if side == "hv" else "hv") + " switch open",
                                       **HV_NEUTRAL, **LV_NEUTRAL)
        calc_sc(net, fault="1ph", case=case, inverse_y=False, sequence_results=True, trafo_zero_mag_correction=True)
        found[case] = transformer_z0(net.res_bus_sc.loc[buses[side]], side, case)
    assert found["max"] - zn == pytest.approx(k_t() * (found["min"] - zn), rel=1e-9)


@pytest.mark.parametrize("trafo_model", ["pi", "t"])
@pytest.mark.parametrize("vector_group", ["Dyn", "YNd"])
def test_a_magnetizing_leg_of_a_million_times_the_leakage_leaves_the_leakage(vector_group, trafo_model):
    side = ONE_EARTHED_STAR[vector_group]
    net, buses = between_two_grids(vector_group, ("lv" if side == "hv" else "hv") + " switch open")
    net.trafo["mag0_percent"] = 1e8
    res = calculated_in(net, trafo_model)
    expected = trafo_z0(110. if side == "hv" else 20.)
    assert transformer_z0(res.loc[buses[side]], side) == pytest.approx(expected, rel=1e-6)


@pytest.mark.parametrize("vector_group", list(EARTHED_WINDING))
def test_a_transformer_out_of_service_is_as_none(vector_group):
    expected, _ = between_two_grids(vector_group, "out of service")
    expected.trafo = expected.trafo.drop(index=0)
    net, _ = between_two_grids(vector_group, "out of service", **HV_NEUTRAL, **LV_NEUTRAL)
    for n in (expected, net):
        calc_sc(n, fault="1ph", case="max", inverse_y=False, sequence_results=True)
    pd.testing.assert_frame_equal(net.res_bus_sc, expected.res_bus_sc)


@pytest.mark.parametrize("vector_group", list(EARTHED_WINDING))
def test_the_faults_to_earth_do_not_depend_on_the_order_of_the_transformers(vector_group):
    neutral = {**HV_NEUTRAL, **LV_NEUTRAL}
    expected, _ = transformers_between_grids(vector_group, neutral)
    net = deepcopy(expected)
    net.trafo = net.trafo.iloc[::-1]
    for n in (expected, net):
        calc_sc(n, fault="1ph", case="max", inverse_y=False, sequence_results=True, branch_results=True)
    pd.testing.assert_frame_equal(net.res_bus_sc, expected.res_bus_sc, rtol=1e-12, atol=1e-12)
    pd.testing.assert_frame_equal(net.res_trafo_sc.sort_index(), expected.res_trafo_sc.sort_index(),
                                  rtol=1e-9, atol=1e-9)


@pytest.mark.parametrize("absent", [True, False])
@pytest.mark.parametrize("how", [BUS_OUT, OPEN_SWITCH])
@pytest.mark.parametrize("element", list(TWO_ENDS))
@pytest.mark.parametrize("fault", ["3ph", "2ph"])
def test_missing_data_in_an_element_fed_from_its_to_or_lv_end_leave_the_other_faults_as_they_were(
        fault, element, how, absent):
    expected, _ = fed_from_one_end(element, 1, how)
    calc_sc(expected, fault=fault, case="max", inverse_y=False, sequence_results=True)
    net, _ = fed_from_one_end(element, 1, how)
    calc_sc(without_zero_sequence(net, element, absent), fault=fault, case="max", inverse_y=False,
            sequence_results=True)
    pd.testing.assert_frame_equal(net.res_bus_sc, expected.res_bus_sc)


def test_every_named_element_is_listed_up_to_ten():
    net = feeder()
    for _ in range(11):
        line(net, net.bus.index[0], net.bus.index[1], r0=0., x0=0.)
    calc_sc(net, fault="1ph", case="max", inverse_y=False, sequence_results=True)
    note = net.res_bus_sc.note.iat[0]
    assert note.startswith(ZERO_DATA_NOTE + "line 1 (r0_ohm_per_km, x0_ohm_per_km: zero); line 2")
    assert note.endswith("line 10 (r0_ohm_per_km, x0_ohm_per_km: zero) and 1 more")


@pytest.mark.parametrize("case", ["ieee9", "ieee14"])
@pytest.mark.parametrize("fault", ["1ph", "2ph-e"])
def test_powerfactorys_ieee_networks_as_shipped_give_no_fault_to_earth_and_no_error(case, fault):
    """
    PowerFactory's IEEE 9 and IEEE 14 give every line r0 = x0 = 0; their transformers carry a
    zero sequence (IEEE 14's YNyn a zero one, which takes vk_percent), their machines are not
    earthed.
    """
    net = load_network(case, "max")
    for column in ("r0_ohm_per_km", "x0_ohm_per_km", "c0_nf_per_km"):
        net.line[column] = 0.
    net.trafo["vector_group"] = "YNd" if case == "ieee9" else "YNyn"
    net.trafo["vk0_percent"] = net.trafo.vk_percent if case == "ieee9" else 0.
    for column, value in (("vkr0_percent", 0.), ("mag0_percent", 100.), ("mag0_rx", 0.), ("si0_hv_partial", 0.5)):
        net.trafo[column] = value
    calc_sc(net, fault=fault, case="max", sequence_results=True)
    res = net.res_bus_sc
    assert res.ikss_ka.isna().all()
    named = ["line %d (r0_ohm_per_km, x0_ohm_per_km: zero)" % k for k in net.line.index[:10]]
    more = len(net.line) - 10
    assert (res.note == ZERO_DATA_NOTE + "; ".join(named) + (" and %d more" % more if more > 0 else "")).all()


def cable_network(vector_group="Dyn", rn_ohm=70., c0=250.):
    """
    A 220 kV grid, a transformer of `vector_group` to 110 kV, its neutral there earthed through `rn_ohm`, and 6.6 km
    of cable to a second 110 kV bus.
    """
    net = create_empty_network(sn_mva=10)
    hv, lv, end = create_bus(net, 220), create_bus(net, 110), create_bus(net, 110)
    grid(net, hv, s_sc_mva=10000.)
    create_transformer_from_parameters(
        net, hv, lv, sn_mva=200, vn_hv_kv=220, vn_lv_kv=110, vk_percent=12, vkr_percent=0.5, pfe_kw=0, i0_percent=0,
        vector_group=vector_group, vk0_percent=11, vkr0_percent=0.5, mag0_percent=100, mag0_rx=0, si0_hv_partial=0.5,
        rn_ohm=rn_ohm, xn_ohm=0.)
    cable(net, lv, end, c0)
    return net, hv, lv, end


def cable(net, f, t, c0=250.):
    return create_line_from_parameters(net, f, t, 6.6, r_ohm_per_km=0.05, x_ohm_per_km=0.12, c_nf_per_km=250,
                                       max_i_ka=1, r0_ohm_per_km=0.2, x0_ohm_per_km=0.1, c0_nf_per_km=c0,
                                       endtemp_degree=80)


def earth_paths(net, fault="1ph", **kwargs):
    calc_sc(net, fault=fault, sequence_results=True, **kwargs)
    return net.res_bus_sc.earth_path.to_dict()


@pytest.mark.parametrize("inverse_y", [True, False])
@pytest.mark.parametrize("case", ["max", "min"])
@pytest.mark.parametrize("fault", ["1ph", "2ph-e"])
def test_the_lines_capacitance_is_told_from_an_earthing_where_both_give_a_negative_x0(fault, case, inverse_y):
    options = {"fault": fault, "case": case, "inverse_y": inverse_y}
    net, hv, lv, end = cable_network()
    assert earth_paths(net, **options) == {hv: "equipment", lv: "equipment", end: "equipment"}
    assert (net.res_bus_sc.xk0_ohm.loc[[lv, end]] < 0).all()
    assert (net.res_bus_sc.rk0_ohm.loc[[lv, end]] > 200).all()

    net, *_ = cable_network("Dy")
    assert earth_paths(net, **options) == {hv: "equipment", lv: "line capacitance", end: "line capacitance"}
    assert (net.res_bus_sc.xk0_ohm.loc[[lv, end]] < 0).all() and (net.res_bus_sc.note == "").all()

    net, *_ = cable_network("Dy", c0=0.)
    assert earth_paths(net, **options) == {hv: "equipment", lv: "none", end: "none"}
    assert (net.res_bus_sc.note.loc[[lv, end]] == SC_NOTES[NO_EARTH_PATH if fault == "1ph" else SOLVED_AS_2PH]).all()


def earthed_by(equipment):
    """The network of cable_network with its neutral open and `equipment` the only path to earth at the cable's end."""
    net, _, lv, end = cable_network("Dy")
    if equipment == "gen":
        create_gen(net, end, p_mw=0, sn_mva=50, vn_kv=110, xdss_pu=0.2, rdss_ohm=1., cos_phi=0.8, earthed=True,
                   r0_ohm=1., x0_ohm=10.)
    elif equipment == "shunt":
        create_shunt(net, end, q_mvar=0, rn_ohm=70.)
    elif equipment == "ext_grid":
        grid(net, end)
    elif equipment == "impedance":
        create_impedance(net, end, create_bus(net, 110), rft_pu=0.01, xft_pu=0.01, sn_mva=10, rft0_pu=0.01,
                         xft0_pu=0.01, gf0_pu=0., bf0_pu=0.01)
    else:
        trafo(net, end, create_bus(net, 20), equipment)
    return net, lv, end


# YNd: solidly earthed; YNy: its magnetisation; ZNd: a zigzag earthing transformer
@pytest.mark.parametrize("equipment", ["YNd", "YNy", "ZNd", "gen", "shunt", "ext_grid", "impedance"])
def test_each_equipment_that_earths_a_network_of_cables_is_told(equipment):
    net, lv, end = earthed_by(equipment)
    found = earth_paths(net)
    assert found[lv] == found[end] == "equipment"


def test_shunts_wards_and_loads_without_a_zero_sequence_earth_nothing():
    net, _, lv, end = cable_network("Dy")
    create_shunt(net, end, q_mvar=10)
    create_ward(net, end, 1, 1, 1, 1)
    create_load(net, end, 1, 1)
    found = earth_paths(net)
    assert found[lv] == found[end] == "line capacitance"


@pytest.mark.parametrize("c0, left", [(250., "line capacitance"), (0., "none")])
def test_a_zigzag_earthing_transformer_behind_its_open_switch_leaves_what_is_left(c0, left):
    net, lv, end = earthed_by("ZNd")
    net.line["c0_nf_per_km"] = c0
    switch = create_switch(net, end, net.trafo.index[-1], et="t", closed=True)
    found = earth_paths(net)
    assert found[lv] == found[end] == "equipment"
    net.switch.loc[switch, "closed"] = False
    found = earth_paths(net)
    assert found[lv] == found[end] == left


def test_the_parts_at_both_sides_of_a_delta_winding_each_tell_their_own_path():
    net, hv, lv, end = cable_network()
    mv, mv_end = create_bus(net, 20), create_bus(net, 20)
    trafo(net, end, mv, "Dd")
    cable(net, mv, mv_end)
    assert earth_paths(net) == {hv: "equipment", lv: "equipment", end: "equipment", mv: "line capacitance",
                                mv_end: "line capacitance"}


@pytest.mark.parametrize("how", ["open switch", "bus out of service"])
def test_a_cable_open_at_its_end_is_capacitance_alone(how):
    net, hv, lv, end = cable_network("Dy")
    if how == "open switch":
        create_switch(net, end, 0, et="l", closed=False)
    else:
        net.bus.loc[end, "in_service"] = False
    assert earth_paths(net) == {hv: "equipment", lv: "line capacitance", end: ""}


@pytest.mark.parametrize("rn_ohm, c0, expected", [
    (1e6, 250., "equipment"), (1e6, 0., "equipment"), (1e12, 250., "line capacitance"), (1e12, 0., "none")])
def test_a_weak_earthing_is_equipment_down_to_the_limit_of_no_path(rn_ohm, c0, expected):
    net, _, lv, _ = cable_network(rn_ohm=rn_ohm, c0=c0)
    assert earth_paths(net)[lv] == expected


@pytest.mark.parametrize("fault, note", [("1ph", NO_EARTH_PATH), ("2ph-e", SOLVED_AS_2PH)])
def test_the_earth_path_never_contradicts_the_note(fault, note):
    # an earthing alone on its part is all of its admittance, and its Z(0) is above what the note takes as no path
    net, _, _, end = cable_network()
    alone = create_bus(net, 20)
    trafo(net, end, alone, "Dd")
    create_shunt(net, alone, q_mvar=0, rn_ohm=1e12)
    assert earth_paths(net, fault=fault)[alone] == "none"
    assert net.res_bus_sc.note.at[alone] == SC_NOTES[note]


def test_the_earth_path_is_empty_where_no_zero_sequence_is_solved(monkeypatch):
    net, hv, lv, end = cable_network()
    create_bus(net, 110)
    for fault in ("3ph", "2ph"):
        assert set(earth_paths(net, fault=fault).values()) == {""}
    assert earth_paths(net) == {hv: "equipment", lv: "equipment", end: "equipment", 3: ""}
    # one fault alone tells what it tells among all
    assert earth_paths(net, bus=end) == {end: "equipment"}

    missing = deepcopy(net)
    missing.line["r0_ohm_per_km"] = np.nan
    assert set(earth_paths(missing).values()) == {""}
    net.ext_grid["in_service"] = False
    assert set(earth_paths(net).values()) == {""}

    net, *_ = cable_network()
    calc_sc(net, fault="1ph")
    assert "earth_path" not in net.res_bus_sc
    monkeypatch.setattr(importlib.import_module("pandapower.shortcircuit.calc_sc"), "_solve_sequence",
                        lambda net, ppci: False)
    assert set(earth_paths(net).values()) == {""}
