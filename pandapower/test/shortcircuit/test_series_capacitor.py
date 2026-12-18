# -*- coding: utf-8 -*-

# Copyright (c) 2016-2026 by University of Kassel and Fraunhofer Institute for Energy Economics
# and Energy System Technology (IEE), Kassel. All rights reserved.

"""
Series capacitors in the short circuit: an impedance marked series_capacitor. With a voltage limiter it is neglected
(IEC 60909-0:2016, 6.12) where limited_series_capacitors is "neglected". Included, it stays in Ik''; kappa's network
at fc bypasses it where its reactance is below the one it sees from its terminals, and ip and ith are not computed
where it is at or above it.
"""

import copy
import warnings

import numpy as np
import pandas as pd
import pytest
from scipy.linalg import eig

import pandapower.networks as pn
from pandapower.create import create_empty_network, create_bus, create_ext_grid, create_line_from_parameters, \
    create_impedance, create_switch, create_transformer_from_parameters, create_transformer3w_from_parameters
from pandapower.shortcircuit.calc_sc import calc_sc

C_MAX = 1.1
FC = 0.4  # fc / f

BYPASSED = "kappa with the series capacitors bypassed at fc: IEC 60909-0:2016 gives no rule for them"
KEPT = "kappa with the series capacitors in Rk/Xk: IEC 60909-0:2016 gives no rule for them"
RESONANT = "ip and ith not computed: a series capacitor at or above the reactance it sees from its terminals " \
           "(a natural frequency at or above f)"
NEGATIVE = "ip and ith not computed: the equivalent impedance for kappa has a negative resistance or a reactance " \
           "of zero or less"
NEGLECTED = "series capacitors with a voltage limiter neglected (IEC 60909-0:2016, 6.12): Ik'' can come out low: " \
            "impedance %s"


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
# the reactance the capacitor sees in a fault at its far bus: the line and the grid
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


def kappa(rx):
    return 1.02 + 0.98 * np.exp(-3 * rx)


def kappa_of(res):
    return (res.ip_ka / (np.sqrt(2) * res.ikss_ka)).values


def solve(net, **options):
    options = {"case": "max", "ip": True, "ith": True, "kappa_method": "C", "topology": "meshed", **options}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        calc_sc(net, **options)
    return net.res_bus_sc


# go.3's Ik'' of the radial network, which the capacitor does not change
IKSS_GO3 = {20.: [13.121597027036945, 2.7477999570682057, 4.505504733277516], 49.: 26.33709315180304,
            60.: 13.08300465849433}


@pytest.mark.parametrize("xc", [20., 49.])
def test_bypassed_at_fc_by_hand(xc):
    res = solve(radial(xc))
    if xc == 20.:
        assert np.allclose(res.ikss_ka.values, IKSS_GO3[xc], rtol=1e-12, atol=0)
    else:
        assert np.isclose(res.ikss_ka.at[2], IKSS_GO3[xc], rtol=1e-12, atol=0)
    # bypassed at fc, the fault behind it sees the line and the grid; before it, the capacitor leads nowhere
    assert np.allclose(kappa_of(res), [kappa(R_Q / X_Q), kappa(R_P / X_P), kappa(R_P / X_P)], rtol=1e-10, atol=0)
    assert np.all(np.isfinite(res.ith_ka))
    assert res.kappa_note.tolist() == ["", "", BYPASSED]


def test_dead_end_capacitor_changes_nothing_before_it():
    with_capacitor = solve(radial(20.))
    without = radial(20.)
    without.impedance.drop(without.impedance.index, inplace=True)
    res = solve(without)
    assert np.array_equal(kappa_of(with_capacitor)[:2], kappa_of(res)[:2])
    assert np.allclose(with_capacitor.ikss_ka.values[:2], res.ikss_ka.values[:2], rtol=1e-12, atol=0)


@pytest.mark.parametrize("kappa_method", ["C", "B"])
@pytest.mark.parametrize("xc", [60., X_P * (1 + 1e-6)])
def test_resonant_not_computed(xc, kappa_method):
    res = solve(radial(xc), kappa_method=kappa_method)
    if xc == 60.:
        assert np.isclose(res.ikss_ka.at[2], IKSS_GO3[xc], rtol=1e-12, atol=0)
    assert np.isnan(res.ip_ka.at[2]) and np.isnan(res.ith_ka.at[2])
    assert np.all(np.isfinite(res.ip_ka.values[:2])) and np.all(np.isfinite(res.ith_ka.values[:2]))
    assert res.kappa_note.tolist() == ["", "", RESONANT]


def test_boundary_just_below():
    res = solve(radial(X_P * (1 - 1e-6)))
    assert np.isclose(kappa_of(res)[2], kappa(R_P / X_P), rtol=1e-10, atol=0)
    assert res.kappa_note.at[2] == BYPASSED


@pytest.mark.parametrize("topology", ["meshed", "radial"])
def test_method_b_keeps_the_capacitor_in_rk_xk(topology):
    xc = 20.
    res = solve(radial(xc), kappa_method="B", topology=topology)
    by_hand = kappa(R_P / (X_P - xc))
    if topology == "meshed":
        by_hand = min(1.15 * by_hand, 2.)
    assert np.isclose(kappa_of(res)[2], by_hand, rtol=1e-10, atol=0)
    assert res.kappa_note.tolist() == ["", "", KEPT]


@pytest.mark.parametrize("kappa_method, topology", [("C", "meshed"), ("B", "meshed"), ("B", "radial")])
def test_unmarked_negative_impedance_not_computed(kappa_method, topology):
    # not a series capacitor: scaled by fc / f as an inductance; X at fc (C) or at f (B) is negative behind it
    res = solve(radial(60., series_capacitor=False), kappa_method=kappa_method, topology=topology)
    assert np.isnan(res.ip_ka.at[2]) and np.isnan(res.ith_ka.at[2])
    assert np.all(np.isfinite(res.ip_ka.values[:2]))
    assert res.kappa_note.tolist() == ["", "", NEGATIVE]


def test_unmarked_negative_impedance_unchanged():
    # go.3's kappa with the impedance scaled by fc / f: 0.4 (X_P - 20) at fc
    res = solve(radial(20., series_capacitor=False))
    assert np.isclose(kappa_of(res)[2], kappa(R_P / (X_P - 20.)), rtol=1e-10, atol=0)
    assert res.kappa_note.tolist() == ["", "", ""]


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
    if fault == "3ph":
        assert res.kappa_note.tolist() == ["", "", ""]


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


def test_neglected_notes():
    net = radial(20., voltage_limiter=True)
    isolated = create_bus(net, VN)
    out = create_bus(net, VN, in_service=False)
    res = solve(net, limited_series_capacitors="neglected", sequence_results=True)
    assert res.note.tolist() == [NEGLECTED % 0] * 3 + ["not connected to a source", "out of service"]
    assert res.kappa_note.tolist() == ["", "", "", "", ""]
    assert np.isnan(res.ikss_ka.at[isolated]) and np.isnan(res.ikss_ka.at[out])


def test_neglected_note_after_an_ik_note():
    # a line without zero-sequence data: no fault to earth is computed, its note comes first
    net = radial(20., voltage_limiter=True)
    net.line[["r0_ohm_per_km", "x0_ohm_per_km"]] = np.nan
    net.impedance[["gf0_pu", "bf0_pu", "gt0_pu", "bt0_pu"]] = 0.
    included =solve(copy.deepcopy(net), fault="1ph", ip=False, ith=False, sequence_results=True).note.tolist()
    assert included[0].startswith("zero-sequence data missing or zero: line 0")
    neglected = solve(net, fault="1ph", ip=False, ith=False, sequence_results=True,
                      limited_series_capacitors="neglected").note.tolist()
    assert neglected == [note + "; " + NEGLECTED % 0 for note in included]


def test_neglected_note_keeps_the_ik_notes():
    # a 20 kV part behind a delta winding: no zero-sequence path to earth there, its note unchanged
    net = radial(20., voltage_limiter=True)
    lv = create_bus(net, 20.)
    create_transformer_from_parameters(net, 0, lv, 100., 220., 20., 0.3, 12., 0., 0., vector_group="YNd",
                                       vk0_percent=12., vkr0_percent=0.3, mag0_percent=100., mag0_rx=0.,
                                       si0_hv_partial=0.9)
    res = solve(net, fault="1ph", ip=True, ith=False, limited_series_capacitors="neglected",
                sequence_results=True)
    assert res.note.tolist() == [NEGLECTED % 0] * 3 + ["no zero-sequence path to earth"]
    assert res.kappa_note.at[lv] == ""


def test_no_note_without_capacitor():
    res = solve(radial(20., series_capacitor=False), sequence_results=True)
    assert res.note.tolist() == ["", "", ""]
    assert "kappa_note" not in solve(radial(20.), ip=False, ith=False).columns


# several capacitors: the cases against the natural frequencies of the lossless network

# 110 kV networks: buses, sources {bus: X ohm}, lines (from, to, X ohm), capacitors (from, to, XC ohm)
NETWORKS = {
    "two in series": (5, {0: 20.}, [(0, 1, 20.), (2, 3, 20.)], [(1, 2, 25.), (3, 4, 15.)]),
    "one in each of two parallel lines": (5, {0: 20.}, [(0, 1, 20.), (0, 2, 30.), (3, 4, 10.)],
                                          [(1, 3, 25.), (2, 3, 35.)]),
    "two sources, not in a ring": (5, {0: 20., 4: 30.}, [(0, 1, 20.), (2, 3, 20.)], [(1, 2, 25.), (3, 4, 15.)]),
    "two in parallel": (4, {0: 20.}, [(0, 1, 20.), (2, 3, 10.)], [(1, 2, 25.), (1, 2, 40.)]),
    "a ring and two sources": (6, {0: 20., 5: 25.}, [(0, 1, 15.), (0, 2, 20.), (3, 4, 10.), (4, 5, 15.)],
                               [(1, 3, 30.), (2, 3, 20.), (2, 5, 40.)]),
}


def network(spec, scale, lossy=False, inverse_y=True):
    n, sources, lines, capacitors = spec
    net = create_empty_network(sn_mva=100.)
    for _ in range(n):
        create_bus(net, 110.)
    rx = 0.1 if lossy else 0.
    for bus, x in sources.items():
        create_ext_grid(net, bus, s_sc_max_mva=C_MAX * 110. ** 2 / x * np.sqrt(1 + rx ** 2), rx_max=rx)
    for f, t, x in lines:
        create_line_from_parameters(net, f, t, 1., rx * x, x, 0., 1.)
    for f, t, xc in capacitors:
        capacitor(net, f, t, scale * xc)
    return net


def natural_frequencies_below_f(spec, scale, fault):
    """
    Whether every natural frequency of the lossless network, the sources and the faulted bus shorted, is below f:
    G v = (w / w0)^2 C v, G the nodal matrix of 1 / X of the inductances and C that of 1 / XC.
    """
    n, sources, lines, capacitors = spec
    g, c = np.zeros((n, n)), np.zeros((n, n))
    for f, t, x in lines:
        v = np.zeros(n)
        v[[f, t]] = 1., -1.
        g += np.outer(v, v) / x
    for bus, x in sources.items():
        g[bus, bus] += 1. / x
    for f, t, xc in capacitors:
        v = np.zeros(n)
        v[[f, t]] = 1., -1.
        c += np.outer(v, v) / (scale * xc)
    keep = [i for i in range(n) if i != fault]
    w2 = eig(g[np.ix_(keep, keep)], c[np.ix_(keep, keep)], right=False)
    # C is singular: its infinite eigenvalues are no mode
    w2 = w2[np.isfinite(w2)]
    w2 = w2[np.abs(w2) < 1e8].real
    return bool(np.all(w2 < 1.))


# the capacitors' reactances times these (none tunes a loop to f exactly)
SCALES = [0.2, 0.7, 1.2, 1.9, 3.1]


@pytest.mark.parametrize("kappa_method", ["C", "B"])
@pytest.mark.parametrize("name", NETWORKS)
def test_several_capacitors_against_natural_frequencies(name, kappa_method):
    spec = NETWORKS[name]
    seen = set()
    for scale in SCALES:
        res = solve(network(spec, scale), kappa_method=kappa_method)
        for bus in range(spec[0]):
            below = natural_frequencies_below_f(spec, scale, bus)
            seen.add(below)
            assert np.isnan(res.ip_ka.at[bus]) != below, (scale, bus)
            assert np.isfinite(res.ikss_ka.at[bus])
            if below:
                assert res.kappa_note.at[bus] in ("", BYPASSED if kappa_method == "C" else KEPT)
                assert 1.02 <= kappa_of(res)[bus] <= 2.
            else:
                assert res.kappa_note.at[bus] == RESONANT
    assert seen == {True, False}


@pytest.mark.parametrize("name", NETWORKS)
def test_several_capacitors_bypassed_as_switches(name):
    # where the capacitors are below the reactance they see; with others in a capacitor's port that is not where
    # they are smallest
    spec = NETWORKS[name]
    net = network(spec, 0.2, lossy=True)
    res = solve(net).copy()
    computed = np.isfinite(res.ip_ka.values)
    assert (res.kappa_note[computed] == BYPASSED).sum() >= 2
    expected = solve(switched(net))
    assert np.allclose(kappa_of(res)[computed], kappa_of(expected)[computed], rtol=1e-10, atol=0)


@pytest.mark.parametrize("kappa_method", ["C", "B"])
@pytest.mark.parametrize("name", NETWORKS)
def test_inverse_y_false(name, kappa_method):
    spec = NETWORKS[name]
    for scale in (0.6, 1.5):
        net = network(spec, scale, lossy=True)
        inverse = solve(copy.deepcopy(net), kappa_method=kappa_method).copy()
        factorized = solve(net, kappa_method=kappa_method, inverse_y=False)
        for column in ("ikss_ka", "ip_ka", "ith_ka"):
            assert np.allclose(inverse[column], factorized[column], rtol=1e-9, atol=0, equal_nan=True)
        assert inverse.kappa_note.tolist() == factorized.kappa_note.tolist()


def test_lossy_ring_by_hand():
    # a grid at a, lines a-b and a-c, the capacitor b-c: in a fault at c it sees the line a-b in series with the
    # grid and the line a-c in parallel
    z_s = C_MAX * 110. ** 2 / 3000. * (0.1 + 1j) / np.sqrt(1.01)
    z_ab, z_ac = 3. + 30j, 5. + 40j
    z_p = z_ab + z_s * z_ac / (z_s + z_ac)
    for factor, computed in ((1 - 1e-6, True), (1 + 1e-6, False)):
        net = create_empty_network(sn_mva=100.)
        a, b, c = (create_bus(net, 110.) for _ in range(3))
        create_ext_grid(net, a, s_sc_max_mva=3000., rx_max=0.1)
        create_line_from_parameters(net, a, b, 1., z_ab.real, z_ab.imag, 0., 1.)
        create_line_from_parameters(net, a, c, 1., z_ac.real, z_ac.imag, 0., 1.)
        capacitor(net, b, c, z_p.imag * factor, r=1.)
        res = solve(net)
        assert np.isfinite(res.ip_ka.at[c]) == computed
        assert res.kappa_note.at[c] == (BYPASSED if computed else RESONANT)


def test_branch_results():
    net = radial(60.)
    solve(net, branch_results=True, return_all_currents=True)
    every = net.res_line_sc.ip_ka
    assert np.isnan(every.loc[(0, 2)])
    assert np.all(np.isfinite(every.loc[[(0, 0), (0, 1)]]))
    net = radial(60.)
    solve(net, branch_results=True)
    assert np.isclose(net.res_line_sc.ip_ka.at[0], every.loc[[(0, 0), (0, 1)]].max(), rtol=1e-12, atol=0)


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
def test_negative_reactances_that_are_no_capacitor_unchanged(name, kappa_method):
    net = trafo3w_negative_leg() if name == "trafo3w" else unmarked_negative_impedance()
    res = solve(net, kappa_method=kappa_method)
    for column, values in zip(("ikss_ka", "ip_ka", "ith_ka"), GO3[(name, kappa_method)]):
        assert np.allclose(res[column].values, values, rtol=1e-12, atol=0), column
    assert (res.kappa_note == "").all()


@pytest.mark.parametrize("kappa_method", ["C", "B"])
def test_ieee_300_negative_line(kappa_method):
    # the line 1201-120 of x -48.89 ohm, a series capacitor MATPOWER writes as a line: not marked, ip and ith are
    # not computed at bus 1201 alone, where the equivalent impedance's R/X is negative
    net = pn.case300()
    net.sgen.drop(net.sgen.index, inplace=True)
    net.ext_grid["s_sc_max_mva"], net.ext_grid["rx_max"] = 5000., 0.1
    net.gen["sn_mva"] = np.maximum(net.gen.p_mw.abs() * 1.2, 50.)
    net.gen["vn_kv"] = net.bus.vn_kv.loc[net.gen.bus].values
    net.gen["xdss_pu"], net.gen["cos_phi"] = 0.2, 0.85
    net.gen["rdss_ohm"] = 0.05 * 0.2 * net.gen.vn_kv ** 2 / net.gen.sn_mva
    ikss = solve(copy.deepcopy(net), ip=False, ith=False).ikss_ka.values
    res = solve(net, kappa_method=kappa_method)
    assert np.array_equal(res.ikss_ka.values, ikss, equal_nan=True)
    not_computed = net.bus.name[res.ip_ka.isna() & res.ikss_ka.notna()].astype(str).tolist()
    assert not_computed == ["1201"]
    assert res.kappa_note[net.bus.name.astype(str) == "1201"].tolist() == [NEGATIVE]
    k = kappa_of(res)
    k = k[np.isfinite(k)]
    assert np.all((k >= 1.02) & (k <= 2.))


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
