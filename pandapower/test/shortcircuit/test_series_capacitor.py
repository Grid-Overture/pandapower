# -*- coding: utf-8 -*-

# Copyright (c) 2016-2026 by University of Kassel and Fraunhofer Institute for Energy Economics
# and Energy System Technology (IEE), Kassel. All rights reserved.

"""
Series capacitors in the short circuit: an impedance marked series_capacitor. With a voltage limiter it is neglected
(IEC 60909-0:2016, 6.12) where limited_series_capacitors is "neglected". Included, it is R - jXC in Ik'' and every
result at f, and -XC f/fc in method C's network at fc. kappa is formula (57) on whatever R/X results, and one warning
names the buses where the formula gives above 2 or the X behind kappa is not positive.
"""

import copy
import logging
import re
import warnings

import numpy as np
import pandas as pd
import pytest

import pandapower.networks as pn
import pandapower.shortcircuit.currents as currents
from pandapower.create import create_empty_network, create_bus, create_ext_grid, create_line_from_parameters, \
    create_impedance, create_switch, create_transformer_from_parameters, create_transformer3w_from_parameters, \
    create_sgen
from pandapower.pypower.idx_bus import bus_cols
from pandapower.pypower.idx_bus_sc import KAPPA, RX_KAPPA, X_KAPPA, bus_cols_sc
from pandapower.shortcircuit.calc_sc import calc_sc
from pandapower.shortcircuit.kappa import _kappa, _rx
from pandapower.shortcircuit.results import _warn_kappa_beyond_formula

C_MAX = 1.1
FC = 0.4  # fc / f
F, TK = 50., 1.


def capacitor(net, f, t, xc, r=0., **marks):
    """A series capacitor of R - jXC ohm (a marked impedance unless series_capacitor=False is given)."""
    z_base = net.bus.vn_kv.at[f] ** 2 / net.sn_mva
    marks.setdefault("series_capacitor", True)
    return create_impedance(net, f, t, r / z_base, -xc / z_base, net.sn_mva, rft0_pu=r / z_base,
                            xft0_pu=-xc / z_base, **marks)


# the radial network: a 220 kV grid of 5000 MVA (R/X 0.1), a line of 4 + j40 ohm, and a capacitor behind it
VN = 220.
X_Q = C_MAX * VN ** 2 / 5000. / np.sqrt(1.01)
R_Q = 0.1 * X_Q
# the impedance at f before the capacitor, seen in a fault at its far bus: the line and the grid
X_P = X_Q + 40.
R_P = R_Q + 4.


def radial(xc, **marks):
    net = create_empty_network(sn_mva=100.)
    a, b, c = (create_bus(net, VN) for _ in range(3))
    create_ext_grid(net, a, s_sc_max_mva=5000., rx_max=0.1, x0x_max=1., r0x0_max=0.1)
    create_line_from_parameters(net, a, b, 1., 4., 40., 0., 1., r0_ohm_per_km=12., x0_ohm_per_km=120.,
                                c0_nf_per_km=0.)
    capacitor(net, b, c, xc, **marks)
    return net


def rx_c(xc):
    """Method C's R/X in a fault at the radial network's far bus: Rc/Xc fc/f, Xc = X_P fc/f - XC f/fc."""
    return R_P / (X_P * FC - xc / FC) * FC


def kappa(rx):
    """Formula (57)."""
    with np.errstate(over="ignore"):
        return 1.02 + 0.98 * np.exp(-3 * rx)


def m_factor(k, f=F):
    """IEC 60909-0:2016, annex A, with Tk = 1 s."""
    ln = np.log(k - 1)
    return np.expm1(4 * f * TK * ln) / (2 * f * TK * ln)


def kappa_of(res):
    return (res.ip_ka / (np.sqrt(2) * res.ikss_ka)).values


def solve(net, **options):
    options = {"case": "max", "ip": True, "ith": True, "kappa_method": "C", "topology": "meshed", **options}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        calc_sc(net, **options)
    return net.res_bus_sc


def kappa_warnings(caplog):
    return [record.getMessage() for record in caplog.records if record.getMessage().startswith("kappa (")]


def warned(message):
    """{bus: (kappa, R/X)} of a kappa warning; (nan, nan) for a bus named with X = 0."""
    said = {int(bus): (float(k), float(rx)) for bus, k, rx in re.findall(r"(\d+) \(kappa (\S+), R/X ([^)]+)\)",
                                                                       message)}
    said.update({int(bus): (np.nan, np.nan) for bus in re.findall(r"(\d+) \(X = 0, kappa nan\)", message)})
    return said


# go.3's Ik'' of the radial network, which the capacitor does not change
IKSS_GO3 = {20.: [13.121597027036945, 2.7477999570682057, 4.505504733277516], 60.: 13.08300465849433}


# XC: below the reactance at fc; at f below it but at fc above it; at the reactance at f; above it
@pytest.mark.parametrize("xc", [2., 20., X_P, 60.])
def test_method_c_by_hand(xc, caplog):
    with caplog.at_level(logging.WARNING):
        res = solve(radial(xc))
    k = kappa(rx_c(xc))
    assert (k > 2) == (xc != 2.)
    if xc == 20.:
        assert np.allclose(res.ikss_ka.values, IKSS_GO3[xc], rtol=1e-12, atol=0)
    elif xc == 60.:
        assert np.isclose(res.ikss_ka.at[2], IKSS_GO3[xc], rtol=1e-12, atol=0)
    # before the capacitor, nothing of it: it leads to a bus without a source
    assert np.allclose(kappa_of(res), [kappa(R_Q / X_Q), kappa(R_P / X_P), k], rtol=1e-10, atol=0)
    assert np.allclose(res.ith_ka, res.ikss_ka * np.sqrt(m_factor(kappa_of(res)) + 1), rtol=1e-9, atol=0)
    messages = kappa_warnings(caplog)
    if k > 2:
        assert len(messages) == 1 and messages[0].startswith("kappa (method C) above 2 or from X <= 0 at bus 2 (")
        (k_said, rx_said), = warned(messages[0]).values()
        assert np.isclose(k_said, k, rtol=1e-5) and np.isclose(rx_said, rx_c(xc), rtol=1e-5)
    else:
        assert messages == []


@pytest.mark.parametrize("topology", ["meshed", "radial"])
@pytest.mark.parametrize("xc", [20., 60.])
def test_method_b_by_hand(xc, topology, caplog):
    with caplog.at_level(logging.WARNING):
        res = solve(radial(xc), kappa_method="B", topology=topology)
    rx = R_P / (X_P - xc)
    by_hand = kappa(rx)
    if topology == "meshed":
        # 8.1.2 b): "It is also not necessary for the product 1,15⋅κ ... to exceed 2,0 in high-voltage networks."
        by_hand = min(1.15 * by_hand, 2.)
    assert np.isclose(kappa_of(res)[2], by_hand, rtol=1e-10, atol=0)
    m = 2. if by_hand == 2. else m_factor(by_hand)
    assert np.isclose(res.ith_ka.at[2], res.ikss_ka.at[2] * np.sqrt(m + 1), rtol=1e-9, atol=0)
    messages = kappa_warnings(caplog)
    if xc == 60.:
        how = "method B" if topology == "meshed" else "topology radial"
        assert len(messages) == 1 and messages[0].startswith("kappa (%s) above 2 or from X <= 0 at bus 2 (" % how)
        assert np.isclose(warned(messages[0])[2][1], rx, rtol=1e-5)
    else:
        assert messages == []


def test_overflow_is_inf(caplog):
    # Xc at fc of -R_P fc/f / 300: R/X = -300, e^900 beyond float64
    net = radial(FC ** 2 * (X_P + R_P / 300.))
    with caplog.at_level(logging.WARNING), warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        calc_sc(net, case="max", ip=True, ith=True, kappa_method="C", topology="meshed", branch_results=True)
    res = net.res_bus_sc
    assert np.isposinf(res.ip_ka.at[2]) and np.isposinf(res.ith_ka.at[2])
    assert np.all(np.isfinite(res.ip_ka.values[:2])) and np.isfinite(res.ikss_ka.at[2])
    assert np.isposinf(net.res_line_sc.ip_ka.at[0]) and np.isposinf(net.res_line_sc.ith_ka.at[0])
    k_said, rx_said = warned(kappa_warnings(caplog)[0])[2]
    assert np.isposinf(k_said) and np.isclose(rx_said, -300., rtol=1e-5)
    net = radial(FC ** 2 * (X_P + R_P / 300.))
    solve(net, branch_results=True, return_all_currents=True)
    assert np.isposinf(net.res_line_sc.ip_ka.loc[(0, 2)]) and np.isposinf(net.res_line_sc.ith_ka.loc[(0, 2)])
    assert np.all(np.isfinite(net.res_line_sc.ip_ka.loc[[(0, 0), (0, 1)]]))


def test_x_zero_has_no_kappa():
    # R/X has no value at X = 0: formula (57) tends to 1.02 from X > 0 and to inf from X < 0
    k = _kappa(_rx(np.array([0.1, 0.1, 0., 0.1, -0.1]), np.array([0., -0., 0., 1., 1.])))
    assert np.all(np.isnan(k[:3]))
    assert np.allclose(k[3:], [kappa(0.1), kappa(-0.1)], rtol=1e-15, atol=0)


def test_warning_names_x_zero(caplog):
    net = create_empty_network()
    for _ in range(4):
        create_bus(net, 110.)
    net._options = {"topology": "meshed", "kappa_method": "C"}
    ppc = {"bus": np.full((4, bus_cols + bus_cols_sc), np.nan)}
    # bus 0: X = 0; bus 1: R = 0 and X < 0; bus 2: inside formula (57); bus 3: not computed
    ppc["bus"][:3, KAPPA] = np.nan, 2., 1.5
    ppc["bus"][:3, RX_KAPPA] = np.nan, -0., 0.2
    ppc["bus"][:3, X_KAPPA] = 0., -1., 1.
    with caplog.at_level(logging.WARNING), warnings.catch_warnings():
        warnings.simplefilter("error")
        _warn_kappa_beyond_formula(net, ppc, np.arange(4), net.bus.index)
    assert kappa_warnings(caplog) == \
        ["kappa (method C) above 2 or from X <= 0 at bus 0 (X = 0, kappa nan), 1 (kappa 2, R/X -0)"]


def test_one_warning_per_calculation(monkeypatch, caplog):
    # every fault in a group of its own
    monkeypatch.setattr(currents, "BRANCH_RESULTS_ENTRIES", 1)
    net = radial(60.)
    create_line_from_parameters(net, 2, create_bus(net, VN), 1., 4., 40., 0., 1., r0_ohm_per_km=12.,
                                x0_ohm_per_km=120., c0_nf_per_km=0.)
    with caplog.at_level(logging.WARNING):
        res = solve(net, branch_results=True, return_all_currents=True)
    messages = kappa_warnings(caplog)
    assert len(messages) == 1 and sorted(warned(messages[0])) == [2, 3]
    assert np.all(kappa_of(res)[2:] > 2)


@pytest.mark.parametrize("fault", ["2ph", "1ph"])
def test_warning_with_other_faults(fault, caplog):
    # the faults to earth give no ip nor ith: nothing to warn of
    net = radial(60.)
    net.impedance[["gf0_pu", "bf0_pu", "gt0_pu", "bt0_pu"]] = 0.
    with caplog.at_level(logging.WARNING):
        res = solve(net, fault=fault)
    assert np.all(np.isfinite(res.ikss_ka))
    messages = kappa_warnings(caplog)
    if fault == "2ph":
        assert np.isclose(kappa_of(res)[2], kappa(rx_c(60.)), rtol=1e-10, atol=0)
        assert len(messages) == 1 and sorted(warned(messages[0])) == [2]
    else:
        assert res.ip_ka.isna().all() and messages == []


def test_warning_names_the_buses_asked(caplog):
    with caplog.at_level(logging.WARNING):
        solve(radial(60.), bus=[0, 1])
    assert kappa_warnings(caplog) == []


@pytest.mark.parametrize("alone", [True, False])
def test_given_kappa_is_not_warned(alone, caplog):
    # a doubly fed sgen gives the kappa of its bus where it alone feeds the fault (the grid of no current energizes the
    # network); its R/X < 0 makes formula (57) exceed 2, in this network at every bus
    net = radial(60.)
    create_sgen(net, 2, p_mw=0., sn_mva=2.5, generator_type="async_doubly_fed", current_source=False, rx=-0.1,
                max_ik_ka=0.05, kappa=1.7)
    if alone:
        net.ext_grid["s_sc_max_mva"] = 1e-12
    with caplog.at_level(logging.WARNING):
        res = solve(net)
    messages = kappa_warnings(caplog)
    assert len(messages) == 1
    if alone:
        assert np.isclose(kappa_of(res)[2], 1.7, rtol=1e-12, atol=0)
        assert sorted(warned(messages[0])) == [0, 1]
    else:
        assert kappa_of(res)[2] > 2 and 2 in warned(messages[0])


# networks with several capacitors (110 kV): buses, sources {bus: X ohm}, lines (from, to, X ohm), capacitors
# (from, to, XC ohm)
NETWORKS = {
    "two in series": (5, {0: 20.}, [(0, 1, 20.), (2, 3, 20.)], [(1, 2, 25.), (3, 4, 15.)]),
    "one in each of two parallel lines": (5, {0: 20.}, [(0, 1, 20.), (0, 2, 30.), (3, 4, 10.)],
                                          [(1, 3, 25.), (2, 3, 35.)]),
    "two sources, not in a ring": (5, {0: 20., 4: 30.}, [(0, 1, 20.), (2, 3, 20.)], [(1, 2, 25.), (3, 4, 15.)]),
    "two in parallel": (4, {0: 20.}, [(0, 1, 20.), (2, 3, 10.)], [(1, 2, 25.), (1, 2, 40.)]),
    "a ring and two sources": (6, {0: 20., 5: 25.}, [(0, 1, 15.), (0, 2, 20.), (3, 4, 10.), (4, 5, 15.)],
                               [(1, 3, 30.), (2, 3, 20.), (2, 5, 40.)]),
}
# the capacitors' reactances times these (none tunes a loop to f or fc exactly)
SCALES = [0.23, 0.7, 1.2, 1.9, 3.1]


def network(spec, scale, rx=0.1):
    """A network of NETWORKS; R/X rx in the sources and lines."""
    n, sources, lines, capacitors = spec
    net = create_empty_network(sn_mva=100.)
    for _ in range(n):
        create_bus(net, 110.)
    for bus, x in sources.items():
        create_ext_grid(net, bus, s_sc_max_mva=C_MAX * 110. ** 2 / x * np.sqrt(1 + rx ** 2), rx_max=rx)
    for f, t, x in lines:
        create_line_from_parameters(net, f, t, 1., rx * x, x, 0., 1.)
    for f, t, xc in capacitors:
        capacitor(net, f, t, scale * xc)
    return net


def z_at_fc(spec, scale, rx=0.1):
    """
    The diagonal of the bus impedance matrix at fc built from the data, in ohm: a source of |Z| = X / sqrt(1 + rx^2)
    and the lines of rx X + jX with their reactances times fc/f, the capacitors' times f/fc.
    """
    n, sources, lines, capacitors = spec
    y = np.zeros((n, n), dtype=complex)

    def branch(f, t, z):
        y[[f, t], [f, t]] += 1 / z
        y[f, t] -= 1 / z
        y[t, f] -= 1 / z

    for bus, x in sources.items():
        x_q = x / (1 + rx ** 2)
        y[bus, bus] += 1 / (rx * x_q + 1j * x_q * FC)
    for f, t, x in lines:
        branch(f, t, rx * x + 1j * x * FC)
    for f, t, xc in capacitors:
        branch(f, t, -1j * scale * xc / FC)
    return np.diag(np.linalg.inv(y))


def as_inductances(net):
    """The network with each marked capacitor an unmarked impedance of XC (f/fc)^2: fc/f takes it to XC f/fc."""
    net = copy.deepcopy(net)
    marked = net.impedance.series_capacitor.eq(True)
    net.impedance.loc[marked, ["xft_pu", "xtf_pu"]] /= FC ** 2
    net.impedance.loc[marked, "series_capacitor"] = False
    return net


@pytest.mark.parametrize("name", NETWORKS)
def test_several_capacitors_method_c(name):
    spec = NETWORKS[name]
    above = set()
    for scale in SCALES:
        net = network(spec, scale)
        res = solve(net).copy()
        z_c = z_at_fc(spec, scale)
        by_hand = kappa(z_c.real / z_c.imag * FC)
        assert np.allclose(kappa_of(res), by_hand, rtol=1e-9, atol=0), scale
        assert np.allclose(kappa_of(res), kappa_of(solve(as_inductances(net))), rtol=1e-9, atol=0), scale
        above |= set(by_hand > 2)
    assert above == {True, False}


@pytest.mark.parametrize("name", NETWORKS)
def test_several_capacitors_method_b(name):
    spec = NETWORKS[name]
    for scale in SCALES:
        res = solve(network(spec, scale), kappa_method="B")
        by_hand = np.minimum(1.15 * kappa(res.rk_ohm.values / res.xk_ohm.values), 2.)
        assert np.allclose(kappa_of(res), by_hand, rtol=1e-10, atol=0), scale


@pytest.mark.parametrize("name", NETWORKS)
def test_lossless_beyond_resonance_is_warned(name, caplog):
    # R = 0: R/X = 0 and kappa 2 at every bus, warned where the X behind it is negative
    spec = NETWORKS[name]
    some = []
    for scale in SCALES:
        caplog.clear()
        with caplog.at_level(logging.WARNING):
            res = solve(network(spec, scale, rx=0.))
        assert np.allclose(kappa_of(res), 2., rtol=1e-12, atol=0)
        negative = np.flatnonzero(z_at_fc(spec, scale, rx=0.).imag < 0).tolist()
        messages = kappa_warnings(caplog)
        assert len(messages) <= 1
        assert (sorted(warned(messages[0])) if messages else []) == negative, scale
        some.append(len(negative))
    assert any(some)


@pytest.mark.parametrize("kappa_method", ["C", "B"])
@pytest.mark.parametrize("name", NETWORKS)
def test_inverse_y_false(name, kappa_method):
    spec = NETWORKS[name]
    for scale in (0.6, 1.5):
        net = network(spec, scale)
        inverse = solve(copy.deepcopy(net), kappa_method=kappa_method).copy()
        factorized = solve(net, kappa_method=kappa_method, inverse_y=False)
        for column in ("ikss_ka", "ip_ka", "ith_ka"):
            assert np.allclose(inverse[column], factorized[column], rtol=1e-9, atol=0, equal_nan=True)


@pytest.mark.parametrize("xc", [20., 60.])
def test_unmarked_negative_impedance_scaled_as_an_inductance(xc):
    # not a series capacitor: -XC fc/f at fc, as go.3
    res = solve(radial(xc, series_capacitor=False))
    assert np.isclose(kappa_of(res)[2], kappa(R_P / (X_P - xc)), rtol=1e-10, atol=0)


# the voltage limiter: neglected, the capacitor is a closed bus-bus switch

def switched(net):
    """The network with each series capacitor replaced by a closed bus-bus switch."""
    net = copy.deepcopy(net)
    for f, t in net.impedance.loc[net.impedance.series_capacitor.eq(True), ["from_bus", "to_bus"]].values:
        create_switch(net, f, t, et="b")
    net.impedance.drop(net.impedance.index[net.impedance.series_capacitor.eq(True)], inplace=True)
    return net


@pytest.mark.parametrize("fault", ["3ph", "1ph"])
def test_neglected_is_a_closed_switch(fault):
    options = {"fault": fault, "ip": fault == "3ph", "ith": fault == "3ph"}
    net = radial(60., voltage_limiter=True)
    res = solve(net, limited_series_capacitors="neglected", **options).copy()
    expected = solve(switched(net), **options)
    columns = ["ikss_ka", "rk_ohm", "xk_ohm"] + (["ip_ka", "ith_ka"] if fault == "3ph" else ["rk0_ohm", "xk0_ohm"])
    assert np.allclose(res[columns].values, expected[columns].values, rtol=1e-12, atol=0)


def test_neglected_needs_no_zero_sequence_data():
    net = radial(60., voltage_limiter=True)
    net.impedance[["rft0_pu", "xft0_pu", "rtf0_pu", "xtf0_pu"]] = np.nan
    res = solve(net, fault="1ph", ip=False, ith=False, limited_series_capacitors="neglected")
    assert np.all(np.isfinite(res.ikss_ka))


def test_neglected_branch_results():
    net = radial(60., voltage_limiter=True)
    solve(net, limited_series_capacitors="neglected", branch_results=True, sequence_results=True)
    assert net.res_impedance_sc.isna().all(axis=None)
    assert np.all(np.isfinite(net.res_line_sc.ikss_ka))


@pytest.mark.parametrize("option", ["included", "neglected"])
def test_limiter_included_or_absent(option):
    # included by default; without a limiter "neglected" does not apply
    with_limiter = solve(radial(20., voltage_limiter=option == "included"), limited_series_capacitors=option,
                         sequence_results=True).copy()
    without = solve(radial(20., voltage_limiter=False), sequence_results=True)
    pd.testing.assert_frame_equal(with_limiter, without, check_exact=True)


def test_neglected_says_nothing(caplog):
    # the option is the user's choice: no note and no warning
    with caplog.at_level(logging.WARNING):
        res = solve(radial(20., voltage_limiter=True), limited_series_capacitors="neglected", sequence_results=True)
    assert res.note.tolist() == ["", "", ""]
    assert not [record for record in caplog.records if "capacitor" in record.getMessage()]


# networks without a series capacitor: go.3's values

def trafo3w_negative_leg():
    net = create_empty_network(sn_mva=100.)
    hv, mv, lv = create_bus(net, 220.), create_bus(net, 66.), create_bus(net, 20.)
    create_ext_grid(net, hv, s_sc_max_mva=5000., rx_max=0.1)
    # star legs: hv 13, mv -3, lv 7 percent
    create_transformer3w_from_parameters(net, hv, mv, lv, 220., 66., 20., 100., 100., 100., 10., 4., 20., 0.3, 0.2,
                                         0.4, 0., 0.)
    far = create_bus(net, 66.)
    create_line_from_parameters(net, mv, far, 10., 0.1, 0.4, 0., 1.)
    return net


def unmarked_negative_impedance():
    net = create_empty_network(sn_mva=100.)
    a, b, c, d = (create_bus(net, 110.) for _ in range(4))
    create_ext_grid(net, a, s_sc_max_mva=3000., rx_max=0.1)
    create_ext_grid(net, d, s_sc_max_mva=2000., rx_max=0.15)
    create_line_from_parameters(net, a, b, 20., 0.06, 0.4, 0., 1.)
    create_line_from_parameters(net, b, d, 30., 0.06, 0.4, 0., 1.)
    create_line_from_parameters(net, a, c, 10., 0.06, 0.4, 0., 1.)
    # an equivalent of -j2 ohm, not a series capacitor
    create_impedance(net, c, b, 0.001, -2. / 110. ** 2 * 100., 100.)
    return net


GO3 = {
    ("trafo3w", "C"): ([13.121597027036945, 7.98258050673739, 15.226305827253917, 4.494111590057631],
                       [32.40010331673529, 21.246943685389613, 41.34276538501281, 10.669545891675577],
                       [13.343615993779359, 8.29458482198354, 16.112948439204274, 4.551731294474107]),
    ("trafo3w", "B"): ([13.121597027036945, 7.98258050673739, 15.226305827253917, 4.494111590057631],
                       [37.113480951260264, 22.578147230726223, 43.06649641148596, 12.269977775426918],
                       [22.72727272727272, 13.826235013178074, 26.37273530438585, 4.796217581862792]),
    ("impedance", "C"): ([19.155064812148996, 15.170651175169501, 15.420790736787895, 14.32854539912502],
                         [46.69702351249665, 35.14634261024034, 35.438504095320894, 33.314909045995556],
                         [19.44912400035744, 15.338607350124871, 15.58397777306912, 14.49047672239431]),
    ("impedance", "B"): ([19.155064812148996, 15.170651175169501, 15.420790736787895, 14.32854539912502],
                         [53.64677305127883, 40.32525699526999, 40.563117297522766, 38.30170924330609],
                         [23.418545548497907, 15.750666180410958, 15.923755160396318, 14.93164750227733]),
}


@pytest.mark.parametrize("name, kappa_method", list(GO3))
def test_negative_reactances_that_are_no_capacitor_unchanged(name, kappa_method, caplog):
    net = trafo3w_negative_leg() if name == "trafo3w" else unmarked_negative_impedance()
    with caplog.at_level(logging.WARNING):
        res = solve(net, kappa_method=kappa_method)
    for column, values in zip(("ikss_ka", "ip_ka", "ith_ka"), GO3[(name, kappa_method)]):
        assert np.allclose(res[column].values, values, rtol=1e-12, atol=0), column
    assert kappa_warnings(caplog) == []


def case300():
    net = pn.case300()
    net.sgen.drop(net.sgen.index, inplace=True)
    net.ext_grid["s_sc_max_mva"], net.ext_grid["rx_max"] = 5000., 0.1
    net.gen["sn_mva"] = np.maximum(net.gen.p_mw.abs() * 1.2, 50.)
    net.gen["vn_kv"] = net.bus.vn_kv.loc[net.gen.bus].values
    net.gen["xdss_pu"], net.gen["cos_phi"] = 0.2, 0.85
    net.gen["rdss_ohm"] = 0.05 * 0.2 * net.gen.vn_kv ** 2 / net.gen.sn_mva
    return net


# go.3 (v3.5.6+go.3) on case300(): at bus 1201 Ik'', ip and Ith, and the sums over every bus of Ik'', ip and Ith
GO3_300 = {
    "C": ((0.74347367497614, 2.112632183695572, 1.2877341791486243),
          (19160.784998171697, 46031.406568449376, 19485.3352054688)),
    "B": ((0.74347367497614, 2.1028611088372475, 1.2877341791486243),
          (19160.784998171697, 51125.06563130682, 26317.749323156542)),
}


@pytest.mark.parametrize("kappa_method", ["C", "B"])
def test_ieee_300_negative_line(kappa_method, caplog):
    # the line 1201-120 of x -48.89 ohm, a series capacitor MATPOWER writes as a line: not marked, so scaled to fc
    # as an inductance, as go.3; R/X is negative at bus 1201 alone
    net = case300()
    with caplog.at_level(logging.WARNING):
        res = solve(net, kappa_method=kappa_method)
    at = net.bus.index[net.bus.name.astype(str) == "1201"][0]
    (ikss, ip, ith), sums = GO3_300[kappa_method]
    assert np.allclose([res.ikss_ka.at[at], res.ip_ka.at[at]], [ikss, ip], rtol=1e-12, atol=0)
    assert np.allclose([res.ikss_ka.sum(), res.ip_ka.sum()], sums[:2], rtol=1e-12, atol=0)
    k = kappa_of(res)
    if kappa_method == "C":
        # above 2: Ith by annex A, no longer with m = 2
        assert k[at] > 2
        assert np.isclose(res.ith_ka.at[at], ikss * np.sqrt(m_factor(k[at], net.f_hz) + 1), rtol=1e-9, atol=0)
        assert np.isclose(res.ith_ka.sum() - res.ith_ka.at[at], sums[2] - ith, rtol=1e-12, atol=0)
    else:
        assert np.isclose(res.ith_ka.at[at], ith, rtol=1e-12, atol=0)
        assert np.isclose(res.ith_ka.sum(), sums[2], rtol=1e-12, atol=0)
    assert np.all((np.delete(k, at) >= 1.02) & (np.delete(k, at) <= 2.))
    messages = kappa_warnings(caplog)
    assert len(messages) == 1 and list(warned(messages[0])) == [at]


def test_ieee_300_marked_capacitor():
    # the line 1201-120 as a marked impedance: at fc a capacitor's -XC f/fc, as an unmarked one of XC (f/fc)^2
    net = case300()
    line = net.line.index[net.line.x_ohm_per_km * net.line.length_km < 0][0]
    f, t = net.line.from_bus.at[line], net.line.to_bus.at[line]
    z = net.line.r_ohm_per_km.at[line] + 1j * net.line.x_ohm_per_km.at[line]
    z *= net.line.length_km.at[line]
    net.line.drop(line, inplace=True)
    capacitor(net, f, t, -z.imag, r=z.real)
    marked = solve(copy.deepcopy(net)).copy()
    assert np.allclose(kappa_of(marked), kappa_of(solve(as_inductances(net))), rtol=1e-9, atol=0)


# the marks

@pytest.mark.parametrize("change", ["positive", "directions", "resistances", "voltages"])
def test_invalid_series_capacitor(change):
    net = radial(20.)
    if change == "positive":
        net.impedance[["xft_pu", "xtf_pu"]] *= -1
    elif change == "directions":
        net.impedance["xtf_pu"] *= 2
    elif change == "resistances":
        net.impedance["rtf_pu"] = 0.001
    else:
        net.bus.loc[2, "vn_kv"] = 110.
    with pytest.raises(ValueError, match="series_capacitor"):
        solve(net)


def test_invalid_option():
    with pytest.raises(ValueError, match="limited_series_capacitors"):
        solve(radial(20.), limited_series_capacitors="ignored")


def test_power_station_unit_marks_without_future_warning():
    net = create_empty_network(sn_mva=100.)
    hv, lv = create_bus(net, 110.), create_bus(net, 20.)
    create_ext_grid(net, hv, s_sc_max_mva=3000., rx_max=0.1)
    create_transformer_from_parameters(net, hv, lv, 40., 110., 20., 0.3, 12., 0., 0.)
    net.trafo["power_station_unit"] = pd.Series([np.nan], index=net.trafo.index, dtype=object)
    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        calc_sc(net, case="max")
    assert np.all(np.isfinite(net.res_bus_sc.ikss_ka))


if __name__ == "__main__":
    pytest.main([__file__, "-xs"])
