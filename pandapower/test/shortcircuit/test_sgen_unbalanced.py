# -*- coding: utf-8 -*-

# Copyright (c) 2016-2026 by University of Kassel and Fraunhofer Institute for Energy Economics
# and Energy System Technology (IEE), Kassel. All rights reserved.

"""
Full size converters and doubly fed units in the unbalanced faults: IEC 60909-0:2016, formulas (47), (51) to (53) and
(55), with the source current of each fault (sgen.k_2ph, sgen.k_1ph) and the units' Z(2) (sgen.r2_ohm, sgen.x2_ohm).
"""

import logging

import numpy as np
import pandas as pd
import pytest

from pandapower.create import create_bus, create_buses, create_empty_network, create_ext_grid, create_gen, \
    create_line_from_parameters, create_sgen, create_sgens, create_transformer_from_parameters
from pandapower.shortcircuit import calc_sc
from pandapower.test.shortcircuit.test_power_station_unit import G, T_R2, k_unit, one_unit, parallel, z_gen, z_grid, \
    z_trafo

A = np.exp(2j * np.pi / 3)
SQRT3 = np.sqrt(3)
UNBALANCED = ("2ph", "1ph", "2ph-e")
S_BASE = 100.
C = 1.1
DOUBLY_FED = {"generator_type": "async_doubly_fed", "current_source": False, "max_ik_ka": 0.8, "kappa": 1.7, "rx": 0.1}
ASYNC = {"generator_type": "async", "current_source": False, "lrc_pu": 5., "rx": 0.1}
CONVERTER = {"generator_type": "current_source", "k": 1.2}


def currents(fault, voltage, z1, z2, z0=None):
    """
    I''k and the current to earth of the voltage given, in place of c Un / sqrt(3): (45), (54) and the larger of (48) and
    (49), with (50).
    """
    if fault == "2ph" or (fault == "2ph-e" and np.isinf(z0)):
        return SQRT3 * voltage / abs(z1 + z2), 0.
    if fault == "1ph":
        i = 0. if np.isinf(z0) else 3 * voltage / abs(z1 + z2 + z0)
        return i, i
    d = z1 * z2 + z1 * z0 + z2 * z0
    return max(abs(SQRT3 * (z0 - a * z2) / d) for a in (A, A ** 2)) * voltage, abs(3 * z2 / d) * voltage


# N1: a grid and units at one bus

def one_bus(*units):
    """20 kV: a grid of Z(1) = Z(2) = 0.1 + j 1 ohm and Z(0) = 0.2 + j 2 ohm in case "max", and the units."""
    net = create_empty_network(sn_mva=7.)
    create_ext_grid(net, create_bus(net, 20.), s_sc_max_mva=C * 20. ** 2 / np.sqrt(1.01), rx_max=0.1, x0x_max=2.,
                    r0x0_max=0.1, s_sc_min_mva=300., rx_min=0.1, x0x_min=2., r0x0_min=0.1)
    for unit in units:
        create_sgen(net, 0, p_mw=0., sn_mva=50., **unit)
    return net


Z1, Z0 = 0.1 + 1j, 0.2 + 2j
I_RATED = 50. / (SQRT3 * 20.)


@pytest.mark.parametrize("inverse_y", (True, False))
@pytest.mark.parametrize("fault, by_hand, column", (
    ("2ph", SQRT3 / 2, "k_2ph"),  # (47): sqrt(3) |Z1| / |Z1 + Z2|
    ("1ph", 3 / 4, "k_1ph"),  # (55): 3 |Z1| / |Z1 + Z2 + Z0|
    ("2ph-e", np.sqrt(21) / 5, "k_2ph")))  # (51): sqrt(3) |2 - a| / 5 with |2 - a| = sqrt(7)
def test_one_converter_at_the_faulted_bus(fault, by_hand, column, inverse_y):
    """With Z(2) = Z(1) and Z(0) = 2 Z(1), on paper: the converter adds its source current times a number."""
    without, three_phase, own = one_bus(), one_bus(CONVERTER), one_bus({**CONVERTER, column: 0.7})
    for net in (without, three_phase, own):
        calc_sc(net, fault=fault, inverse_y=inverse_y)
    for net, k in ((three_phase, 1.2), (own, 0.7)):
        added = net.res_bus_sc.ikss_ka.at[0] - without.res_bus_sc.ikss_ka.at[0]
        assert np.isclose(added, by_hand * k * I_RATED, rtol=1e-9, atol=0)


# N2 and N3: a meshed 110 kV network, with a 20 kV part that has no path to earth

LINES = [(0, 1, 100., 0.120 + 0.393j), (0, 2, 50., 0.120 + 0.393j), (1, 2, 50., 0.206 + 0.122j),
         (2, 3, 25., 0.120 + 0.393j)]


def meshed(own_data=True):
    """
    Converters at buses 1, 2, 3 (two) and 4, a doubly fed unit at 1, an asynchronous one at 2 and a generator at 3; with
    own_data, some give k_2ph, k_1ph and Z(2).
    """
    net = create_empty_network(sn_mva=8.)
    create_buses(net, 4, 110.)
    create_bus(net, 20.)
    create_ext_grid(net, 0, s_sc_max_mva=3000., rx_max=0.1, x0x_max=2.5, r0x0_max=0.3, s_sc_min_mva=2000., rx_min=0.1,
                    x0x_min=2.5, r0x0_min=0.3)
    for f, t, length_km, z in LINES:
        create_line_from_parameters(net, f, t, length_km, r_ohm_per_km=z.real, x_ohm_per_km=z.imag, c_nf_per_km=0.,
                                    max_i_ka=1., r0_ohm_per_km=0.3, x0_ohm_per_km=1.2, c0_nf_per_km=0.,
                                    endtemp_degree=20.)
    create_transformer_from_parameters(
        net, 3, 4, sn_mva=40., vn_hv_kv=110., vn_lv_kv=20., vk_percent=12., vkr_percent=0.5, pfe_kw=0., i0_percent=0.,
        vector_group="Dy", vk0_percent=12., vkr0_percent=0.5, mag0_percent=100., mag0_rx=0., si0_hv_partial=0.9)
    create_gen(net, 3, p_mw=0., vn_kv=110., sn_mva=60., xdss_pu=0.2, rdss_ohm=0.5, cos_phi=0.85, r2_ohm=0.7, x2_ohm=55.)
    for bus, sn_mva, unit, data in (
            (1, 100., CONVERTER, {"k_2ph": 1.1, "k_1ph": 0.8}), (2, 50., CONVERTER, {"r2_ohm": 6., "x2_ohm": 90.}),
            (3, 50., CONVERTER, {}), (3, 20., CONVERTER, {"k_2ph": 0., "r2_ohm": 300.}),
            (4, 30., CONVERTER, {"k_1ph": 0.9, "x2_ohm": 25.}),
            (1, 80., DOUBLY_FED, {"r2_ohm": 4., "x2_ohm": 60.}), (2, 25., ASYNC, {"x2_ohm": 70.})):
        create_sgen(net, bus, p_mw=0., sn_mva=sn_mva, **unit, **(data if own_data else {}))
    return net


def z1_of(sgen, vn_kv):
    """Formulas (25) and (28) in ohm; None for a converter."""
    direction = (0.1 + 1j) / np.sqrt(1.01)
    if sgen.generator_type == "async_doubly_fed":
        return np.sqrt(2) * sgen.kappa * vn_kv / (SQRT3 * sgen.max_ik_ka) * direction
    if sgen.generator_type == "async":
        return vn_kv ** 2 / sgen.sn_mva / sgen.lrc_pu * direction
    return None


def nodal_impedances(net):
    """Z(1), Z(2) and Z(0) of meshed() in case "max", per unit of S_BASE, from its tables; Z(0) infinite at bus 4."""
    y = {s: np.zeros((5, 5), dtype=np.complex128) for s in (1, 2, 0)}

    def branch(sequences, f, t, z):
        for s in sequences:
            y[s][[f, t], [f, t]] += 1 / z
            y[s][[f, t], [t, f]] -= 1 / z

    grid = C * S_BASE / 3000. / np.sqrt(1.01) * (0.1 + 1j)
    y[1][0, 0] += 1 / grid
    y[2][0, 0] += 1 / grid
    y[0][0, 0] += 1 / (2.5 * grid.imag * (0.3 + 1j))
    for f, t, length_km, z in LINES:
        branch((1, 2), f, t, length_km * z * S_BASE / 110. ** 2)
        branch((0,), f, t, length_km * (0.3 + 1.2j) * S_BASE / 110. ** 2)
    x_t = np.sqrt(0.12 ** 2 - 0.005 ** 2)
    branch((1, 2), 3, 4, 0.95 * C / (1 + 0.6 * x_t) * (0.005 + 1j * x_t) * S_BASE / 40.)
    k_g = C / (1 + 0.2 * np.sqrt(1 - 0.85 ** 2))
    for s, z in ((1, 0.5 + 1j * 0.2 * 110. ** 2 / 60.), (2, 0.7 + 55j)):
        y[s][3, 3] += 110. ** 2 / S_BASE / (k_g * z)
    for sgen in net.sgen.itertuples():
        vn_kv = net.bus.vn_kv.at[sgen.bus]
        z1 = z1_of(sgen, vn_kv)
        r2, x2 = getattr(sgen, "r2_ohm", np.nan), getattr(sgen, "x2_ohm", np.nan)
        if z1 is not None:
            y[1][sgen.bus, sgen.bus] += vn_kv ** 2 / S_BASE / z1
            z2 = complex(z1.real if np.isnan(r2) else r2, z1.imag if np.isnan(x2) else x2)
        else:
            z2 = np.nan if np.isnan(r2) and np.isnan(x2) else complex(np.nan_to_num(r2), np.nan_to_num(x2))
        if not np.isnan(z2):
            y[2][sgen.bus, sgen.bus] += vn_kv ** 2 / S_BASE / z2
    z0 = np.full(5, np.inf, dtype=np.complex128)
    z0[:4] = np.diag(np.linalg.inv(y[0][:4, :4]))
    return np.linalg.inv(y[1]), np.diag(np.linalg.inv(y[2])), z0


def by_hand(net, fault, z_fault_ohm=0.):
    """I''k and the current to earth in kA at every bus, those of the equivalent voltage source and the converters'."""
    z1, z2, z0 = nodal_impedances(net)
    column = {"2ph": "k_2ph", "2ph-e": "k_2ph", "1ph": "k_1ph"}[fault]
    source = np.zeros(5, dtype=np.complex128)
    angled = "current_angle_degree" in net.sgen
    for sgen in net.sgen[net.sgen.generator_type == "current_source"].itertuples():
        k = getattr(sgen, column, np.nan)
        angle = sgen.current_angle_degree if angled else 0.
        source[sgen.bus] += sgen.sn_mva / S_BASE * (sgen.k if np.isnan(k) else k) * np.exp(1j * np.deg2rad(angle))
    raised = np.abs(z1 @ source) if angled else np.abs(z1) @ source.real
    kv = net.bus.vn_kv.values
    z_fault = z_fault_ohm * S_BASE / kv ** 2
    found = np.array([[currents(fault, v, z1[i, i] + z_fault[i], z2[i] + z_fault[i], z0[i] + z_fault[i])
                       for v in (C, raised[i])] for i in range(5)])
    return found * (S_BASE / (SQRT3 * kv))[:, None, None]


@pytest.mark.parametrize("inverse_y", (True, False))
@pytest.mark.parametrize("z_fault", (0., 3. + 2j))
@pytest.mark.parametrize("angles", (False, True))
@pytest.mark.parametrize("own_data", (True, False))
@pytest.mark.parametrize("fault", UNBALANCED)
def test_a_meshed_network_by_hand(fault, own_data, angles, z_fault, inverse_y):
    """Faults at the units' buses and away from them, and at bus 4, which has no path to earth."""
    if fault == "2ph-e" and z_fault:
        pytest.skip("2ph-e takes no fault impedance")
    net = meshed(own_data)
    if angles:
        net.sgen["current_angle_degree"] = [-90., -60., -90., 30., -75., 0., 0.]
    calc_sc(net, fault=fault, inverse_y=inverse_y, sequence_results=True, r_fault_ohm=np.real(z_fault),
            x_fault_ohm=np.imag(z_fault))
    expected = by_hand(net, fault, z_fault).sum(axis=1)
    assert np.allclose(net.res_bus_sc.ikss_ka, expected[:, 0], rtol=1e-9, atol=1e-9)
    if fault != "2ph":
        assert np.allclose(net.res_bus_sc.ike_ka, expected[:, 1], rtol=1e-9, atol=1e-9)
    if not z_fault:
        z2 = nodal_impedances(net)[1] * net.bus.vn_kv.values ** 2 / S_BASE
        assert np.allclose(net.res_bus_sc.rk2_ohm + 1j * net.res_bus_sc.xk2_ohm, z2, rtol=1e-9, atol=0)


def test_the_peak_of_a_line_to_line_fault():
    """(63): kappa on the current of the equivalent voltage source alone."""
    net = meshed()
    calc_sc(net, fault="2ph", ip=True, topology="radial")
    source, converters = by_hand(net, "2ph")[:, :, 0].T
    kappa = 1.02 + 0.98 * np.exp(-3 * net.res_bus_sc.rk_ohm / net.res_bus_sc.xk_ohm)
    assert np.allclose(net.res_bus_sc.ip_ka, np.sqrt(2) * (kappa * source + converters), rtol=1e-9, atol=0)
    assert np.allclose(net.res_bus_sc.skss_mw, net.bus.vn_kv / SQRT3 * (source + converters), rtol=1e-9, atol=0)


def test_no_path_to_earth_no_current():
    """(55) and (51) with Z(0) infinite: "1ph" draws nothing of the converters, and "2ph-e" is "2ph"."""
    found = {}
    for fault in UNBALANCED:
        net = meshed()
        calc_sc(net, fault=fault, bus=4, sequence_results=True)
        found[fault] = net.res_bus_sc.ikss_ka.at[4]
        assert fault == "2ph" or net.res_bus_sc.ike_ka.at[4] == 0
    assert found["1ph"] == 0 and np.isclose(found["2ph-e"], found["2ph"], rtol=1e-9, atol=0)


def with_new_data(net):
    net.sgen["k_2ph"], net.sgen["k_1ph"], net.sgen["r2_ohm"], net.sgen["x2_ohm"] = 0.3, 0.4, -5., 40.
    return net


@pytest.mark.parametrize("fault, case", [("3ph", "max")] + [(fault, "min") for fault in ("3ph",) + UNBALANCED])
def test_what_does_not_take_the_data(fault, case, caplog):
    """The three-phase fault, and case "min", whose sgens contribute nothing (7.1.2): not even a negative value."""
    peak = fault == "3ph"
    nets = [meshed(False), with_new_data(meshed(False))]
    with caplog.at_level(logging.WARNING):
        for net in nets:
            calc_sc(net, fault=fault, case=case, ip=peak, ith=peak, sequence_results=True, branch_results=True)
    for table in ("res_bus_sc", "res_line_sc", "res_trafo_sc", "res_sgen_sc", "res_gen_sc", "res_ext_grid_sc"):
        pd.testing.assert_frame_equal(nets[0][table], nets[1][table], check_exact=True)
    assert (nets[1].res_sgen_sc.note == "").all()
    assert not [r for r in caplog.records if "sgen" in r.getMessage()]


# N4: units beside generators

@pytest.mark.parametrize("oltc", (True, False))
@pytest.mark.parametrize("fault", UNBALANCED)
def test_beside_a_power_station_unit(fault, oltc):
    """K_S or K_SO is of the generator and its transformer, and leaves the doubly fed unit's Z(2) as given."""
    g = {**G, "r2_ohm": 0.02, "x2_ohm": 0.3}
    net = one_unit([g], oltc=oltc)
    create_sgen(net, 0, p_mw=0., sn_mva=50., r2_ohm=5., x2_ohm=40., **DOUBLY_FED)
    z1_wd = z1_of(net.sgen.loc[0], 110.)
    k = k_unit([g], oltc, "max")
    calc_sc(net, fault=fault, sequence_results=True)
    res = net.res_bus_sc.loc[0]
    z1 = parallel(z_grid("max"), k * (T_R2 * z_gen(g) + z_trafo()), z1_wd)
    z2 = parallel(z_grid("max"), k * (T_R2 * (0.02 + 0.3j) + z_trafo()), 5. + 40j)
    assert np.isclose(complex(res.rk_ohm, res.xk_ohm), z1, rtol=1e-9, atol=0)
    assert np.isclose(complex(res.rk2_ohm, res.xk2_ohm), z2, rtol=1e-9, atol=0)
    z0 = None if fault == "2ph" else complex(res.rk0_ohm, res.xk0_ohm)
    assert np.isclose(res.ikss_ka, currents(fault, C * 110. / SQRT3, z1, z2, z0)[0], rtol=1e-9, atol=0)


# the data given, missing, zero, infinite and negative

SAID_K = {"2ph": "source current with the three-phase k: k_2ph missing",
          "1ph": "source current with the three-phase k: k_1ph missing"}
SAID_K["2ph-e"] = SAID_K["2ph"]
OPEN, ZERO, SAME = "Z(2) infinite: ", "Z(2) with zero: ", "Z(2) with the positive-sequence value: "
R2, X2 = "r2_ohm missing", "x2_ohm missing"
Z_WD = np.sqrt(2) * 1.7 * 20. / (SQRT3 * 0.8) * (0.1 + 1j) / np.sqrt(1.01)
Z_WA = 20. ** 2 / 50. / 5. * (0.1 + 1j) / np.sqrt(1.01)
# the unit, its r2_ohm and x2_ohm, the Z(2) taken, and the note of it
TAKEN = (
    (CONVERTER, 0.5, 6., 0.5 + 6j, ""),
    (CONVERTER, 0., 6., 6j, ""),
    (CONVERTER, 0., 0., 0., ""),
    (CONVERTER, np.inf, 6., np.inf, ""),
    (CONVERTER, np.nan, np.nan, np.inf, OPEN + R2 + ", " + X2),
    (CONVERTER, np.nan, 6., 6j, ZERO + R2),
    (CONVERTER, 0.5, np.nan, 0.5, ZERO + X2),
    (CONVERTER, np.nan, 0., 0., ZERO + R2),
    (CONVERTER, np.nan, np.inf, np.inf, ZERO + R2),
    (DOUBLY_FED, 0.5, 6., 0.5 + 6j, ""),
    (DOUBLY_FED, 0., 0., 0., ""),
    (DOUBLY_FED, 0.5, np.inf, np.inf, ""),
    (DOUBLY_FED, np.nan, np.nan, Z_WD, SAME + R2 + ", " + X2),
    (DOUBLY_FED, np.nan, 6., Z_WD.real + 6j, SAME + R2),
    (DOUBLY_FED, 0.5, np.nan, 0.5 + 1j * Z_WD.imag, SAME + X2),
    (ASYNC, 0.5, 6., 0.5 + 6j, ""),
    (ASYNC, np.nan, np.nan, Z_WA, ""),  # "Z(2)WA/ZWA = 1 can be used" (6.8.2)
    (ASYNC, np.nan, 6., Z_WA.real + 6j, SAME + R2),
)


@pytest.mark.parametrize("fault", UNBALANCED)
@pytest.mark.parametrize("unit, r2_ohm, x2_ohm, z2_unit, said", TAKEN)
def test_what_is_taken_and_said(unit, r2_ohm, x2_ohm, z2_unit, said, fault):
    net = one_bus({**unit, "r2_ohm": r2_ohm, "x2_ohm": x2_ohm})
    calc_sc(net, fault=fault, sequence_results=True)
    z1_unit = {"async": Z_WA, "async_doubly_fed": Z_WD}.get(unit["generator_type"], np.inf)
    z1 = parallel(Z1, z1_unit)
    z2 = 0. if z2_unit == 0 else parallel(Z1, z2_unit)
    res = net.res_bus_sc.loc[0]
    assert np.isclose(complex(res.rk2_ohm, res.xk2_ohm), z2, rtol=1e-9, atol=1e-12)
    voltage = C * 20. / SQRT3
    if unit is CONVERTER:
        voltage += abs(z1) * 1.2 * I_RATED
        said = "; ".join(filter(None, (SAID_K[fault], said)))
    assert np.isclose(res.ikss_ka, currents(fault, voltage, z1, z2, Z0)[0], rtol=1e-9, atol=0)
    assert net.res_sgen_sc.note.at[0] == said


@pytest.mark.parametrize("inverse_y", (True, False))
@pytest.mark.parametrize("fault", UNBALANCED)
@pytest.mark.parametrize("given, near", ((np.inf, 1e9), (0., 1e-7)))
def test_zero_and_infinite_are_the_limits(given, near, fault, inverse_y):
    """Not nearer to zero: the admittances of the other buses would lose digits in the sum with one that large."""
    found = []
    for value in (given, near):
        net = meshed()
        net.sgen.loc[[1, 5], ["r2_ohm", "x2_ohm"]] = value
        calc_sc(net, fault=fault, inverse_y=inverse_y, sequence_results=True)
        found.append(net.res_bus_sc[["ikss_ka", "ikss1_ka", "ikss2_ka", "rk2_ohm", "xk2_ohm"]].values)
    assert np.isfinite(found[0]).all()
    assert np.allclose(*found, rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize("inverse_y", (True, False))
def test_a_part_whose_only_source_is_open_in_the_negative_sequence(inverse_y):
    """No I(2) can flow: "2ph" and "1ph" draw no current, and the converter beside adds none."""
    for fault in UNBALANCED:
        net = one_bus({**DOUBLY_FED, "r2_ohm": np.inf, "x2_ohm": np.inf}, CONVERTER)
        net.ext_grid["s_sc_max_mva"] = 1e-12
        net.ext_grid["x0x_max"] = 1e-13
        calc_sc(net, fault=fault, inverse_y=inverse_y, sequence_results=True)
        assert np.isinf(net.res_bus_sc.rk2_ohm.at[0])
        if fault != "2ph-e":
            assert np.isclose(net.res_bus_sc.ikss_ka.at[0], 0., rtol=0, atol=1e-9)


@pytest.mark.parametrize("fault", UNBALANCED)
@pytest.mark.parametrize("sgen", (0, 5, 6))
def test_a_negative_value_leaves_the_sgen_out(sgen, fault, caplog):
    """Its impedance and its source current, as if out of service, with a warning naming it."""
    said = "left out of the calculation, negative x2_ohm -0.3"
    negative, out_of_service = meshed(), meshed()
    negative.sgen.loc[sgen, "x2_ohm"] = -0.3
    out_of_service.sgen.loc[sgen, "in_service"] = False
    with caplog.at_level(logging.WARNING):
        for net in (negative, out_of_service):
            calc_sc(net, fault=fault, sequence_results=True, branch_results=True)
    assert [r.getMessage() for r in caplog.records if "sgen" in r.getMessage()] == ["sgen %d: %s" % (sgen, said)]
    assert negative.res_sgen_sc.note.at[sgen] == said and out_of_service.res_sgen_sc.note.at[sgen] == ""
    for table in ("res_bus_sc", "res_line_sc", "res_trafo_sc", "res_gen_sc"):
        pd.testing.assert_frame_equal(negative[table], out_of_service[table], check_exact=True)


def test_a_negative_value_needs_no_other_data():
    net = one_bus({"generator_type": "async_doubly_fed", "current_source": False, "x2_ohm": -1.})
    without = one_bus()
    for n in (net, without):
        calc_sc(n, fault="1ph")
    assert net.res_bus_sc.ikss_ka.at[0] == without.res_bus_sc.ikss_ka.at[0]


@pytest.mark.parametrize("fault, own", (("2ph", "k_2ph"), ("2ph-e", "k_2ph"), ("1ph", "k_1ph"), ("3ph", None)))
def test_which_source_current_a_fault_needs(fault, own):
    """k only where the fault's own is missing; with neither, the fault is not computed and names k."""
    for data in ({"k_2ph": 0.9}, {"k_1ph": 0.9}, {"k": 0.9}, {}):
        net = one_bus({"generator_type": "current_source", **data})
        calc_sc(net, fault=fault, sequence_results=True)
        if own in data or "k" in data:
            assert np.isfinite(net.res_bus_sc.ikss_ka.at[0])
            assert ("three-phase k" in net.res_sgen_sc.note.at[0]) == ("k" in data and fault != "3ph")
        else:
            assert np.isnan(net.res_bus_sc.ikss_ka.at[0])
            assert net.res_bus_sc.note.at[0] == "sgen data missing or zero: sgen 0 (k: missing)"


@pytest.mark.parametrize("own_data", (True, False))
@pytest.mark.parametrize("fault", UNBALANCED)
@pytest.mark.parametrize("no_type", (pd.NA, None, np.nan))
def test_a_current_source_without_generator_type(no_type, fault, own_data):
    """It is a converter as one of generator_type "current_source" is, beside units of the other types."""
    net, typed = meshed(own_data), meshed(own_data)
    net.sgen["generator_type"] = net.sgen.generator_type.astype(object)
    net.sgen.loc[[0, 2, 4], "generator_type"] = no_type
    for n in (net, typed):
        calc_sc(n, fault=fault, sequence_results=True)
    assert np.isfinite(net.res_bus_sc.ikss_ka).all()
    for table in ("res_bus_sc", "res_sgen_sc"):
        pd.testing.assert_frame_equal(net[table], typed[table], check_exact=True)


def test_the_columns_are_written_where_given():
    net = one_bus(CONVERTER)
    columns = ["k_2ph", "k_1ph", "r2_ohm", "x2_ohm"]
    assert not set(columns) & set(net.sgen.columns)
    create_sgen(net, 0, p_mw=0., sn_mva=1., k=1.1, k_2ph=1., k_1ph=0.9, r2_ohm=0.1, x2_ohm=2.)
    create_sgens(net, [0, 0], p_mw=0., sn_mva=1., k=1.1, k_2ph=[1., 0.8], k_1ph=0.9, r2_ohm=0.1, x2_ohm=[2., 3.])
    assert net.sgen.loc[0, columns].isna().all()
    assert np.array_equal(net.sgen.loc[1:, columns].values.astype(float),
                          [[1., 0.9, 0.1, 2.], [1., 0.9, 0.1, 2.], [0.8, 0.9, 0.1, 3.]])


if __name__ == "__main__":
    pytest.main([__file__, "-xq"])
