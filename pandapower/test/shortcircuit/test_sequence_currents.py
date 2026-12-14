# -*- coding: utf-8 -*-

# Copyright (c) 2016-2026 by University of Kassel and Fraunhofer Institute for Energy Economics
# and Energy System Technology (IEE), Kassel. All rights reserved.

"""
The unbalanced faults by symmetrical components with Z(2) = Z(1): the current into the fault per
phase and per sequence, against the equations of IEC 60909-0:2001, 4.2.1 to 4.2.4.
"""

import importlib

import numpy as np
import pytest

from pandapower.create import create_bus, create_empty_network, create_ext_grid, create_line_from_parameters, \
    create_sgen, create_transformer_from_parameters
from pandapower.shortcircuit.calc_sc import calc_sc
from pandapower.shortcircuit.currents import _sequence_currents, IMPEDANCES_CANCEL

A = np.exp(2j * np.pi / 3)
SQRT3 = np.sqrt(3)
PHASES = ("a", "b", "c")
SEQUENCES = ("0", "1", "2")
FAULTS = ("3ph", "2ph", "1ph", "2ph-e")


def phasor(res, name):
    return res["ikss%s_ka" % name] * np.exp(1j * np.deg2rad(res["ikss%s_degree" % name]))


def phases(res):
    return [phasor(res, "_" + p) for p in PHASES]


def sequences(res):
    return [phasor(res, s) for s in SEQUENCES]


def ext_grid_network(s_sc_mva=1000., rx=0.1, x0x=1.5, r0x0=0.2, vn_kv=110.):
    net = create_empty_network(sn_mva=10)
    b = create_bus(net, vn_kv)
    create_ext_grid(net, b, s_sc_max_mva=s_sc_mva, s_sc_min_mva=s_sc_mva / 2, rx_max=rx, rx_min=rx,
                    x0x_max=x0x, r0x0_max=r0x0, x0x_min=x0x, r0x0_min=r0x0)
    return net


def ext_grid_impedances(c, s_sc_mva=1000., rx=0.1, x0x=1.5, r0x0=0.2, vn_kv=110.):
    """Z(1) and Z(0) of an external grid in ohms, as pandapower writes it."""
    x1 = c * vn_kv ** 2 / s_sc_mva / np.sqrt(1 + rx ** 2)
    x0 = x0x * x1
    return complex(rx * x1, x1), complex(r0x0 * x0, x0)


def network():
    """
    110 kV feeder and line, a Dyn transformer earthing a 20 kV bus, and a YNd transformer whose
    20 kV bus has no zero-sequence path to earth.
    """
    net = create_empty_network(sn_mva=10)
    b0 = create_bus(net, 110)
    b1 = create_bus(net, 110)
    b2 = create_bus(net, 20)
    b3 = create_bus(net, 20)
    create_ext_grid(net, b0, s_sc_max_mva=2000, s_sc_min_mva=1500, rx_max=0.1, rx_min=0.1, x0x_max=1.2,
                    r0x0_max=0.1, x0x_min=1.2, r0x0_min=0.1)
    create_line_from_parameters(net, b0, b1, 20, r_ohm_per_km=0.12, x_ohm_per_km=0.4, c_nf_per_km=0,
                                max_i_ka=1, r0_ohm_per_km=0.36, x0_ohm_per_km=1.2, c0_nf_per_km=0,
                                endtemp_degree=80)
    for lv, vector_group in ((b2, "Dyn"), (b3, "YNd")):
        create_transformer_from_parameters(
            net, b1, lv, sn_mva=40, vn_hv_kv=110, vn_lv_kv=20, vk_percent=12, vkr_percent=0.5, pfe_kw=0,
            i0_percent=0, shift_degree=150, vector_group=vector_group, vk0_percent=11, vkr0_percent=0.5,
            mag0_percent=100, mag0_rx=0, si0_hv_partial=0.9)
    return net


@pytest.mark.parametrize("inverse_y", [True, False])
@pytest.mark.parametrize("case, c, s_sc_mva", [("max", 1.1, 1000.), ("min", 1.0, 500.)])
def test_iec60909_equations_at_an_external_grid(inverse_y, case, c, s_sc_mva):
    un = 110.
    z1, z0 = ext_grid_impedances(c, s_sc_mva)
    d = z1 * z1 + 2 * z1 * z0  # Z(1)Z(2) + Z(1)Z(0) + Z(2)Z(0) with Z(2) = Z(1)
    expected = {
        # eq. (29): phase a of the three-phase fault, at c Un / sqrt(3)
        "3ph": (c * un / SQRT3 / z1, None),
        # eq. (45): Ib = -j c Un / (Z(1) + Z(2))
        "2ph": (-1j * c * un / (2 * z1), None),
        # eq. (52): Ia = sqrt(3) c Un / (Z(1) + Z(2) + Z(0))
        "1ph": (SQRT3 * c * un / (2 * z1 + z0), SQRT3 * c * un / (2 * z1 + z0)),
        # eq. (46) to (48)
        "2ph-e": (-1j * c * un * (z0 - A * z1) / d, -SQRT3 * c * un * z1 / d),
    }
    for fault, (current, earth) in expected.items():
        net = ext_grid_network()
        calc_sc(net, fault=fault, case=case, inverse_y=inverse_y, sequence_results=True)
        res = net.res_bus_sc.loc[0]
        i_a, i_b, i_c = phases(res)
        if fault in ("3ph", "1ph"):
            assert np.isclose(i_a, current, rtol=1e-12, atol=0)
        else:
            assert np.isclose(i_b, current, rtol=1e-12, atol=0)
        if fault == "2ph-e":
            # eq. (47): Ic = j c Un (Z(0) - a^2 Z(2)) / D
            assert np.isclose(i_c, 1j * c * un * (z0 - A ** 2 * z1) / d, rtol=1e-12, atol=0)
            assert np.isclose(res.ikss_ka, max(abs(i_b), abs(i_c)), rtol=1e-12, atol=0)
        else:
            assert np.isclose(res.ikss_ka, abs(current), rtol=1e-12, atol=0)
        if earth is None:
            assert np.isnan(res.ike_ka)
        else:
            assert np.isclose(res.ike_ka, abs(earth), rtol=1e-12, atol=0)
            assert np.isclose(complex(res.rk0_ohm, res.xk0_ohm), z0, rtol=1e-12, atol=0)
        assert np.isclose(complex(res.rk_ohm, res.xk_ohm), z1, rtol=1e-12, atol=0)
        assert res.note == ""


@pytest.mark.parametrize("inverse_y", [True, False])
def test_phases_of_each_fault(inverse_y):
    for fault in FAULTS:
        net = network()
        calc_sc(net, fault=fault, case="max", inverse_y=inverse_y, bus=[0, 1, 2], sequence_results=True)
        for _, res in net.res_bus_sc.iterrows():
            i_a, i_b, i_c = phases(res)
            i_0, i_1, i_2 = sequences(res)
            assert np.allclose([i_0 + i_1 + i_2, i_0 + A ** 2 * i_1 + A * i_2, i_0 + A * i_1 + A ** 2 * i_2],
                               [i_a, i_b, i_c], rtol=1e-12, atol=1e-12)
            if fault == "3ph":
                assert np.allclose([abs(i_0), abs(i_2)], 0, rtol=0, atol=0)
                assert np.isclose(abs(i_1), res.ikss_ka, rtol=1e-12, atol=0)
                assert np.isclose(res.ikss1_degree, -np.angle(complex(res.rk_ohm, res.xk_ohm), deg=True),
                                  rtol=0, atol=1e-9)
            elif fault == "2ph":
                assert i_a == 0 and i_0 == 0
                assert np.isclose(i_b, -i_c, rtol=1e-12, atol=0)
                assert np.isclose(abs(i_b), res.ikss_ka, rtol=1e-12, atol=0)
            elif fault == "1ph":
                assert i_b == 0 and i_c == 0
                assert np.allclose([i_0, i_1], i_2, rtol=1e-12, atol=0)
                assert np.isclose(abs(i_a), res.ikss_ka, rtol=1e-12, atol=0)
                assert np.isclose(abs(i_a), res.ike_ka, rtol=1e-12, atol=0)
            else:
                assert i_a == 0
                assert np.isclose(abs(i_b + i_c), res.ike_ka, rtol=1e-12, atol=0)
                assert np.isclose(max(abs(i_b), abs(i_c)), res.ikss_ka, rtol=1e-12, atol=0)
            assert res.note == ""


def test_inverse_and_factorization_agree():
    for fault in FAULTS:
        found = []
        for inverse_y in (True, False):
            net = network()
            calc_sc(net, fault=fault, case="max", inverse_y=inverse_y, sequence_results=True)
            found.append(net.res_bus_sc.drop(columns="note").values)
        assert np.allclose(found[0], found[1], rtol=1e-12, atol=1e-12, equal_nan=True)


def test_without_sequence_results_the_columns_are_pandapower_own():
    columns = {
        "3ph": ["ikss_ka", "skss_mw", "rk_ohm", "xk_ohm"],
        "2ph": ["ikss_ka", "skss_mw", "rk_ohm", "xk_ohm"],
        "1ph": ["ikss_ka", "rk0_ohm", "xk0_ohm", "rk_ohm", "xk_ohm"],
        "2ph-e": ["ikss_ka", "rk0_ohm", "xk0_ohm", "rk_ohm", "xk_ohm"],
    }
    for fault, expected in columns.items():
        net = network()
        calc_sc(net, fault=fault, case="max")
        assert list(net.res_bus_sc.columns) == expected, fault
        with_sequences = network()
        calc_sc(with_sequences, fault=fault, case="max", sequence_results=True)
        assert np.allclose(net.res_bus_sc.values, with_sequences.res_bus_sc[expected].values, rtol=0, atol=0,
                           equal_nan=True), fault


@pytest.mark.parametrize("inverse_y", [True, False])
def test_no_zero_sequence_path_to_earth(inverse_y):
    net = network()
    calc_sc(net, fault="1ph", case="max", inverse_y=inverse_y)
    default = net.res_bus_sc.loc[3]
    calc_sc(net, fault="1ph", case="max", inverse_y=inverse_y, sequence_results=True)
    res = net.res_bus_sc.loc[3]
    # (next to) no current, as pandapower gives it without the option
    assert res.ikss_ka == default.ikss_ka
    assert res.ikss_ka < 1e-9 and res.ike_ka < 1e-9
    assert np.allclose([res["ikss%s_ka" % s] for s in SEQUENCES], res.ikss_ka / 3, rtol=1e-9, atol=0)
    assert res.xk0_ohm == np.inf
    assert res.note == "no zero-sequence path to earth"
    assert net.res_bus_sc.loc[2].note == ""

    two_phase = network()
    calc_sc(two_phase, fault="2ph", case="max", inverse_y=inverse_y, sequence_results=True)
    calc_sc(net, fault="2ph-e", case="max", inverse_y=inverse_y, sequence_results=True)
    res = net.res_bus_sc.loc[3]
    expected = two_phase.res_bus_sc.loc[3]
    for column in ["ikss_ka"] + ["ikss_%s_ka" % p for p in PHASES] + ["ikss%s_ka" % s for s in SEQUENCES]:
        assert np.isclose(res[column], expected[column], rtol=1e-12, atol=0), column
    assert res.ike_ka == 0
    assert res.note == "no zero-sequence path to earth: solved as a line-to-line fault"


@pytest.mark.parametrize("inverse_y", [True, False])
def test_no_source_in_service(inverse_y):
    for fault in FAULTS:
        net = network()
        net.ext_grid["in_service"] = False
        calc_sc(net, fault=fault, case="max", inverse_y=inverse_y, sequence_results=True)
        assert np.all(np.isnan(net.res_bus_sc.ikss_ka))
        assert np.all(np.isnan(net.res_bus_sc.ikss_a_ka))
        assert list(net.res_bus_sc.note) == ["no source in service"] * len(net.bus)


def test_buses_without_a_source():
    for fault in FAULTS:
        net = network()
        net.bus.loc[3, "in_service"] = False
        isolated = create_bus(net, 20)
        calc_sc(net, fault=fault, case="max", sequence_results=True)
        assert net.res_bus_sc.at[3, "note"] == "out of service"
        assert net.res_bus_sc.at[isolated, "note"] == "not connected to a source"
        assert np.isnan(net.res_bus_sc.at[isolated, "ikss_ka"])
        assert net.res_bus_sc.at[2, "note"] == ""


def test_zero_sequence_not_solved(monkeypatch):
    module = importlib.import_module("pandapower.shortcircuit.calc_sc")  # the package names the function

    def singular(_):
        raise np.linalg.LinAlgError("Singular matrix")

    monkeypatch.setattr(module, "_inverse", singular)
    for fault in ("1ph", "2ph-e"):
        net = network()
        calc_sc(net, fault=fault, case="max", inverse_y=True, sequence_results=True)
        assert np.all(np.isnan(net.res_bus_sc.ikss_ka))
        assert np.all(np.isnan(net.res_bus_sc.ikss1_ka))
        assert list(net.res_bus_sc.note) == ["the zero-sequence network could not be solved"] * len(net.bus)
        assert np.all(np.isfinite(net.res_bus_sc.xk_ohm))


def test_sequence_impedances_cancel():
    z1 = np.array([1 + 2j, 1 + 2j])
    z0 = np.array([-2 * z1[0], 3 + 4j])
    i0, i1, i2, note = _sequence_currents("1ph", np.array([1.1, 1.1]), z1, z0)
    assert list(note) == [IMPEDANCES_CANCEL, 0]
    assert np.isnan(i1[0]) and np.isfinite(i1[1])


def test_current_sources_add_to_ikss_only():
    without = network()
    calc_sc(without, fault="2ph", case="max", bus=2, sequence_results=True)
    net = network()
    create_sgen(net, 2, p_mw=5, sn_mva=10, k=1.2)
    calc_sc(net, fault="2ph", case="max", bus=2, sequence_results=True)
    res, expected = net.res_bus_sc.loc[2], without.res_bus_sc.loc[2]
    assert res.ikss_ka > expected.ikss_ka
    for column in ["ikss_%s_ka" % p for p in PHASES] + ["ikss%s_ka" % s for s in SEQUENCES]:
        assert np.isclose(res[column], expected[column], rtol=1e-12, atol=0), column


@pytest.mark.parametrize("option", [{"r_fault_ohm": 1.}, {"x_fault_ohm": 1.}, {"use_pre_fault_voltage": True},
                                    {"branch_results": True}, {"ip": True}, {"ith": True}])
def test_2ph_e_options_not_implemented(option):
    net = network()
    with pytest.raises(NotImplementedError):
        calc_sc(net, fault="2ph-e", **option)


if __name__ == '__main__':
    pytest.main([__file__])
