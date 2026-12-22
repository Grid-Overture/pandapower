# -*- coding: utf-8 -*-

"""
The current of each source (gen, ext_grid, motor) for the fault at its bus, per phase and per sequence
(calc_sc(sequence_results=True)): Kirchhoff at the faulted bus with the branch ends, the values of IEC 60909-0:2016
for a source alone and for the generator of a power station unit, and what is not computed.
"""

import numpy as np
import pandas as pd
import pytest

from pandapower.create import create_empty_network, create_bus, create_ext_grid, create_gen, create_motor, \
    create_line_from_parameters, create_sgen
from pandapower.shortcircuit import calc_sc
from pandapower.shortcircuit.currents import SOLVED_AS_2PH
from pandapower.shortcircuit.results import SC_NOTES
from pandapower.test.shortcircuit.test_iec60909_4 import iec_60909_4

FAULTS = ("3ph", "2ph", "1ph", "2ph-e")
SOURCE_TABLES = ("gen", "ext_grid", "motor")
# each branch table's ends: (end, the column of its bus)
ENDS = {
    "line": (("from", "from_bus"), ("to", "to_bus")),
    "trafo": (("hv", "hv_bus"), ("lv", "lv_bus")),
    "trafo3w": (("hv", "hv_bus"), ("mv", "mv_bus"), ("lv", "lv_bus")),
}
SOURCE_COLUMNS = ["ikss_%s_%s" % (phase, unit) for phase in "abc" for unit in ("ka", "degree")] + \
    ["ikss%s_%s" % (sequence, unit) for sequence in "012" for unit in ("ka", "degree")]


def _radial():
    """
    20 kV, three buses in a row: an ext_grid at bus 0, a gen at bus 1, a gen and a motor at bus 2; every bus with
    lines and sources only, so that the sources and the line ends carry the whole fault current.
    """
    net = create_empty_network(sn_mva=10.)
    for _ in range(3):
        create_bus(net, vn_kv=20.)
    create_ext_grid(net, 0, s_sc_max_mva=500., rx_max=0.1, s_sc_min_mva=300., rx_min=0.15, x0x_max=1.2,
                    r0x0_max=0.1, x0x_min=1.5, r0x0_min=0.1)
    for f, t, km in ((0, 1, 5.), (1, 2, 3.)):
        create_line_from_parameters(net, f, t, length_km=km, r_ohm_per_km=0.12, x_ohm_per_km=0.39, c_nf_per_km=0.,
                                    max_i_ka=1., r0_ohm_per_km=0.32, x0_ohm_per_km=1.26, c0_nf_per_km=0.,
                                    endtemp_degree=80.)
    create_gen(net, 1, p_mw=10., vn_kv=21., sn_mva=25., xdss_pu=0.15, rdss_ohm=0.05, cos_phi=0.85)
    create_gen(net, 2, p_mw=5., vn_kv=20.5, sn_mva=12., xdss_pu=0.12, rdss_ohm=0.08, cos_phi=0.8)
    create_motor(net, 2, pn_mech_mw=2., cos_phi=0.9, cos_phi_n=0.9, efficiency_n_percent=95., vn_kv=20., rx=0.1,
                 lrc_pu=6.)
    return net


def _phasor(res, magnitude, angle):
    return res[magnitude] * np.exp(1j * np.deg2rad(res[angle]))


def _sources_at(net, bus):
    """[(table, element)] of the sources at a bus."""
    return [(table, k) for table in SOURCE_TABLES for k in net[table].index[net[table].bus == bus]]


def _residual(net, bus, sequences="012"):
    """
    {sequence: (the sum of the currents into the fault, the sources and the branch ends at the faulted bus, the
    current into the fault)}: by Kirchhoff the sum is none.
    """
    out = {}
    for s in sequences:
        fault = _phasor(net.res_bus_sc.loc[bus], "ikss%s_ka" % s, "ikss%s_degree" % s)
        total = fault
        for table, k in _sources_at(net, bus):
            res = net["res_%s_sc" % table].loc[k]
            if not np.isnan(res["ikss1_ka"]):
                total += _phasor(res, "ikss%s_ka" % s, "ikss%s_degree" % s)
        for table, ends in ENDS.items():
            for k, row in net[table].iterrows():
                for end, column in ends:
                    if row[column] == bus:
                        res = net["res_%s_sc" % table].loc[k]
                        total += _phasor(res, "ikss%s_%s_ka" % (s, end), "ikss%s_%s_degree" % (s, end))
        out[s] = (total, fault)
    return out


def _assert_kirchhoff(net, bus, sequences="012"):
    for s, (total, fault) in _residual(net, bus, sequences).items():
        assert np.isfinite(total), "sequence %s at bus %s not computed" % (s, bus)
        assert abs(total) <= 1e-9 * max(abs(fault), 1.), "sequence %s at bus %s: %g kA left" % (s, bus, abs(total))


@pytest.mark.parametrize("case", ["max", "min"])
@pytest.mark.parametrize("fault", FAULTS)
@pytest.mark.parametrize("bus", [0, 1, 2])
def test_sources_and_branch_ends_carry_the_fault_current(bus, fault, case):
    net = _radial()
    calc_sc(net, bus=bus, fault=fault, case=case, branch_results=True, sequence_results=True)
    _assert_kirchhoff(net, bus)


@pytest.mark.parametrize("earthed", [False, True])
@pytest.mark.parametrize("fault", FAULTS)
def test_kirchhoff_on_iec_tr_60909_4(fault, earthed):
    """
    The network of IEC TR 60909-4, clause 6 (pandapower's), with power station units and three-winding
    transformers: at every bus with a source, in the positive and the negative sequence (a transformer's earthed
    star is an admittance to earth of its bus in the zero sequence, not a branch current). With the generators
    not earthed, a fault to earth at a unit's generator bus, behind the unit transformer's delta, has no
    zero-sequence path: "1ph" is not computed there, and its sources neither.
    """
    net = iec_60909_4()
    if earthed:
        net.gen["earthed"] = True
        net.gen["r0_ohm"] = 0.01
        net.gen["x0_ohm"] = 0.1
    buses = sorted({b for table in SOURCE_TABLES for b in net[table].bus})
    computed = 0
    for bus in buses:
        calc_sc(net, bus=bus, fault=fault, case="max", branch_results=True, sequence_results=True)
        note = net.res_bus_sc.at[bus, "note"]
        if note in ("", SC_NOTES[SOLVED_AS_2PH]):
            _assert_kirchhoff(net, bus, "12")
            computed += 1
        else:
            for table, k in _sources_at(net, bus):
                assert net["res_%s_sc" % table].loc[k].drop("note", errors="ignore").isna().all()
    assert computed == len(buses) if earthed or fault != "1ph" else computed == len(buses) - 2


@pytest.mark.parametrize("fault", ["3ph", "1ph"])
def test_kirchhoff_with_a_fault_impedance(fault):
    net = _radial()
    calc_sc(net, bus=2, fault=fault, case="max", branch_results=True, sequence_results=True, r_fault_ohm=2.,
            x_fault_ohm=1.)
    _assert_kirchhoff(net, 2)


@pytest.mark.parametrize("case", ["max", "min"])
@pytest.mark.parametrize("fault", FAULTS)
@pytest.mark.parametrize("bus", [0, 1, 2])
def test_kirchhoff_with_asynchronous_sgens(bus, fault, case):
    """
    Asynchronous sgens have no source results: what the other sources and the branch ends leave of the fault
    current is the sgens' share, their admittance times the bus's voltage change -Z(1) I, none in the zero sequence
    nor in the minimum case.
    """
    net = _radial()
    create_sgen(net, bus, p_mw=0., sn_mva=2.5, generator_type="async", current_source=False, rx=0.1, lrc_pu=5.)
    create_sgen(net, bus, p_mw=0., sn_mva=2.5, generator_type="async_doubly_fed", current_source=False, rx=0.1,
                max_ik_ka=0.388, kappa=1.7)
    calc_sc(net, bus=bus, fault=fault, case=case, branch_results=True, sequence_results=True)
    z_sgens = np.array([20. ** 2 / (5. * 2.5), np.sqrt(2) * 1.7 * 20. / (np.sqrt(3) * 0.388)])
    y = np.sum(np.sqrt(1 + 0.1 ** 2) / ((0.1 + 1j) * z_sgens))
    res = net.res_bus_sc.loc[bus]
    for s, (left, into_fault) in _residual(net, bus).items():
        share = 0. if s == "0" or case == "min" else -complex(res.rk_ohm, res.xk_ohm) * into_fault * y
        assert abs(left + share) <= 1e-9 * max(abs(into_fault), 1.)


@pytest.mark.parametrize("case", ["max", "min"])
def test_a_source_alone_gives_its_own_current(case):
    """
    A three-phase fault at a source's bus: the source alone gives c Un / (sqrt(3) Z), into the source, at 180
    degrees from its contribution: an ext_grid its Sk''Q / (sqrt(3) Un), a gen c Un / (sqrt(3) K_G Z_G)
    (IEC 60909-0:2016, eq. 17 and 18; K_G = 1 in the minimum), a motor c Un / (sqrt(3) Z_M) with
    Z_M = UrM^2 / (ILR/IrM SrM).
    """
    c = 1.1 if case == "max" else 1.
    un = 20.
    net = _radial()
    calc_sc(net, fault="3ph", case=case, sequence_results=True)

    grid = net.ext_grid.loc[0]
    rx = grid["rx_%s" % case]
    res = net.res_ext_grid_sc.loc[0]
    assert np.isclose(res.ikss1_ka, grid["s_sc_%s_mva" % case] / (np.sqrt(3) * un), rtol=1e-9)
    assert np.isclose(res.ikss1_degree, 180. - np.degrees(np.arctan2(1., rx)), atol=1e-9)

    for k, gen in net.gen.iterrows():
        sin_phi = np.sqrt(1 - gen.cos_phi ** 2)
        k_g = un / gen.vn_kv * 1.1 / (1 + gen.xdss_pu * sin_phi) if case == "max" else 1.
        z_gk = k_g * (gen.rdss_ohm + 1j * gen.xdss_pu * gen.vn_kv ** 2 / gen.sn_mva)
        into = -c * un / (np.sqrt(3) * z_gk)
        res = net.res_gen_sc.loc[k]
        assert np.isclose(res.ikss1_ka, abs(into), rtol=1e-9)
        assert np.isclose(res.ikss1_degree, np.angle(into, deg=True), atol=1e-9)

    if case == "max":
        motor = net.motor.loc[0]
        s_rm = motor.pn_mech_mw / (motor.efficiency_n_percent / 100 * motor.cos_phi_n)
        z_m = motor.vn_kv ** 2 / (motor.lrc_pu * s_rm)
        assert np.isclose(net.res_motor_sc.at[0, "ikss1_ka"], c * un / (np.sqrt(3) * z_m), rtol=1e-9)
    else:
        assert net.res_motor_sc.loc[0].isna().all()


def test_phases_of_a_three_phase_fault():
    """A three-phase fault's source currents are its positive sequence in phase a, turned by 120 degrees in b, c."""
    net = _radial()
    calc_sc(net, fault="3ph", sequence_results=True)
    res = net.res_gen_sc
    assert np.allclose(res.ikss_a_ka, res.ikss1_ka, rtol=1e-12)
    assert np.allclose(res.ikss_b_ka, res.ikss1_ka, rtol=1e-12)
    assert np.allclose((res.ikss_b_degree - res.ikss_a_degree) % 360, 240., atol=1e-9)
    assert np.allclose(res[["ikss0_ka", "ikss2_ka"]].values, 0.)


def test_power_station_unit_generators_at_their_terminals():
    """
    A three-phase fault at the generator bus of a power station unit: the generator gives
    I''kG = c U_rG / (sqrt(3) K_G,S Z_G), K_G,S = c_max / (1 + x''d sin phi_rG) with an on-load tap changer
    (IEC 60909-0:2016, eq. 35 and 36), and K_G,SO = 1 / (1 + p_G) c_max / (1 + x''d sin phi_rG) without one
    (eq. 40 and 41).
    """
    net = iec_60909_4()
    units = net.gen[net.gen.power_station_trafo.notna()]
    calc_sc(net, bus=units.bus.values, fault="3ph", case="max", sequence_results=True)
    for k, gen in units.iterrows():
        sin_phi = np.sqrt(1 - gen.cos_phi ** 2)
        oltc = bool(net.trafo.at[int(gen.power_station_trafo), "oltc"])
        k_g = 1.1 / (1 + gen.xdss_pu * sin_phi) / (1. if oltc else 1 + gen.pg_percent / 100)
        z_g = gen.rdss_ohm + 1j * gen.xdss_pu * gen.vn_kv ** 2 / gen.sn_mva
        expected = 1.1 * gen.vn_kv / (np.sqrt(3) * abs(k_g * z_g))
        assert np.isclose(net.res_gen_sc.at[k, "ikss1_ka"], expected, rtol=1e-9)


def test_several_faults_give_each_source_its_own_bus():
    """One fault, every bus faulted, and per-fault branch results of chosen branches give the same values."""
    alone = {}
    for bus in range(3):
        net = _radial()
        calc_sc(net, bus=bus, fault="1ph", sequence_results=True)
        for table, k in _sources_at(net, bus):
            alone[(table, k)] = net["res_%s_sc" % table].loc[k, SOURCE_COLUMNS].values.astype(float)
    for options in ({}, {"branch_results": True, "return_all_currents": True, "branches": {"line": [0]}}):
        net = _radial()
        calc_sc(net, fault="1ph", sequence_results=True, **options)
        for (table, k), values in alone.items():
            assert np.allclose(net["res_%s_sc" % table].loc[k, SOURCE_COLUMNS].values.astype(float), values,
                               rtol=1e-9, atol=1e-12)


def test_not_computed():
    net = _radial()
    net.gen.loc[1, "in_service"] = False
    calc_sc(net, bus=[0, 2], fault="3ph", case="min", sequence_results=True)
    assert net.res_gen_sc.loc[0].drop("note").isna().all()  # its bus is not faulted
    assert net.res_gen_sc.loc[1].drop("note").isna().all()  # out of service
    assert net.res_motor_sc.loc[0].isna().all()  # no source in case "min"
    assert net.res_ext_grid_sc.loc[0].notna().all()
    assert set(SOURCE_COLUMNS) <= set(net.res_gen_sc.columns)

    net = _radial()
    net.bus.loc[2, "in_service"] = False
    calc_sc(net, fault="2ph", sequence_results=True)
    assert net.res_gen_sc.loc[1].drop("note").isna().all()
    assert net.res_motor_sc.loc[0].isna().all()
    assert net.res_gen_sc.loc[0].notna().all()


def test_no_path_to_earth_is_not_computed():
    """A "1ph" fault where the zero sequence has no path to earth: noted at the bus, its sources NaN."""
    net = create_empty_network()
    create_bus(net, vn_kv=20.)
    create_ext_grid(net, 0, s_sc_max_mva=500., rx_max=0.1, x0x_max=1e12, r0x0_max=0.1)
    calc_sc(net, fault="1ph", sequence_results=True)
    assert net.res_bus_sc.at[0, "note"]
    assert net.res_ext_grid_sc.loc[0].isna().all()


def test_without_sequence_results_the_tables_are_pandapowers():
    net = _radial()
    create_sgen(net, 1, p_mw=1., sn_mva=2., k=1.2)
    calc_sc(net, fault="1ph", branch_results=True)
    for table in ("gen", "ext_grid", "sgen"):
        assert list(net["res_%s_sc" % table].columns) == []
        assert list(net["res_%s_sc" % table].index) == list(net[table].index)
    assert "res_motor_sc" not in net
    plain = net.res_bus_sc.copy()

    calc_sc(net, fault="1ph", branch_results=True, sequence_results=True)
    assert list(net.res_sgen_sc.columns) == ["note"]
    pd.testing.assert_frame_equal(net.res_bus_sc[plain.columns], plain)
    for table in SOURCE_TABLES:
        assert list(net["res_%s_sc" % table].columns) == SOURCE_COLUMNS + (["note"] if table == "gen" else [])
