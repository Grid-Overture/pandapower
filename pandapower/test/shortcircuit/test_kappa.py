# -*- coding: utf-8 -*-

# Copyright (c) 2016-2026 by University of Kassel and Fraunhofer Institute for Energy Economics
# and Energy System Technology (IEE), Kassel. All rights reserved.

"""kappa of method C (IEC 60909-0:2016, 8.1.2 c) and m of Ith (14, annex A), worked by hand."""

import warnings

import numpy as np
import pytest

from pandapower.create import create_empty_network, create_bus, create_ext_grid, create_gen, create_motor, \
    create_sgen, create_ward, create_line_from_parameters, create_transformer_from_parameters
from pandapower.shortcircuit.calc_sc import calc_sc

FC = 0.4  # fc / f: 20 Hz / 50 Hz and 24 Hz / 60 Hz
Z_LINE = 0.2 + 0.35j
XDSS, COS_PHI = 0.2, 0.8


def add(net, bus, element, case="max"):
    """
    Adds an element (name, MVA, R/X) to a bus, and returns its R + jX in ohm in kappa's network, by hand: a
    generator's with K_G (equations 17 and 18; 1 in the minimum) and R_Gf (8.1.1) whatever its R/X, None where the
    case leaves it out.
    """
    name, s, rx = element
    vn = net.bus.vn_kv.at[bus]
    c = 1.1 if case == "max" else 0.9 if vn <= 1 else 1.
    if name == "gen":
        x = XDSS * vn ** 2 / s
        create_gen(net, bus, p_mw=0., vn_kv=vn, sn_mva=s, xdss_pu=XDSS, rdss_ohm=rx * x, cos_phi=COS_PHI)
        r_gf = 0.15 if vn <= 1 else 0.07 if s < 100 else 0.05
        k_g = 1.1 / (1 + XDSS * np.sqrt(1 - COS_PHI ** 2)) if case == "max" else 1.
        return k_g * x * (r_gf + 1j)
    if name == "ext_grid":
        create_ext_grid(net, bus, s_sc_max_mva=s, s_sc_min_mva=s, rx_max=rx, rx_min=rx)
        z = c * vn ** 2 / s
    elif name == "motor":
        create_motor(net, bus, pn_mech_mw=s, cos_phi=1., cos_phi_n=1., efficiency_n_percent=100., vn_kv=vn, rx=rx,
                     lrc_pu=5.)
        z = vn ** 2 / (5. * s)
    elif name == "async":
        create_sgen(net, bus, p_mw=0., sn_mva=s, generator_type="async", current_source=False, rx=rx, lrc_pu=5.)
        z = vn ** 2 / (5. * s)
    else:  # a ward's admittance is pz_mw + j qz_mvar at 1 pu
        z = vn ** 2 / s
        y = vn ** 2 * np.sqrt(1 + rx ** 2) / (z * (rx + 1j))
        create_ward(net, bus, 0., 0., pz_mw=y.real, qz_mvar=y.imag)
    return None if name in ("motor", "async") and case == "min" else z * (rx + 1j) / np.sqrt(1 + rx ** 2)


def at_fc(z):
    return z.real + 1j * FC * z.imag


def parallel(*z):
    return 1 / sum(1 / z_i for z_i in z)


def kappa_by_hand(z_c):
    return 1.02 + 0.98 * np.exp(-3 * z_c.real / z_c.imag * FC)


def kappa_of(res):
    return (res.ip_ka / (np.sqrt(2) * res.ikss_ka)).values


SOURCES = {
    "gen, grid": (10., [("gen", 20., 0.001), ("ext_grid", 60., 0.6)]),
    "gen, motor": (10., [("gen", 20., 0.001), ("motor", 5., 0.42)]),
    "low voltage gen, grid": (0.4, [("gen", 1., 0.001), ("ext_grid", 20., 0.08)]),
    "gen, grid, motor, async": (10., [("gen", 20., 0.001), ("ext_grid", 60., 0.6), ("motor", 5., 0.42),
                                      ("async", 4., 0.1)]),
    "gen, ward": (10., [("gen", 20., 0.001), ("ward", 5., 0.5)]),
    "gen": (10., [("gen", 150., 0.001)]),
    "grid, motor": (10., [("ext_grid", 60., 0.1), ("motor", 5., 0.42)]),
    "grid, grid": (10., [("ext_grid", 60., 0.1), ("ext_grid", 60., 0.6)]),
}


@pytest.mark.parametrize("inverse_y", (True, False))
@pytest.mark.parametrize("f_hz", (50., 60.))
@pytest.mark.parametrize("case", ("max", "min"))
@pytest.mark.parametrize("sources", SOURCES)
def test_method_c_takes_every_element_of_a_bus_to_fc(sources, case, f_hz, inverse_y):
    vn_kv, elements = SOURCES[sources]
    net = create_empty_network(sn_mva=7., f_hz=f_hz)
    bus = create_bus(net, vn_kv)
    z = [add(net, bus, element, case) for element in elements]
    calc_sc(net, case=case, ip=True, inverse_y=inverse_y)
    expected = kappa_by_hand(parallel(*[at_fc(z_i) for z_i in z if z_i is not None]))
    assert np.allclose(kappa_of(net.res_bus_sc), expected, rtol=1e-9, atol=0)


@pytest.mark.parametrize("oltc", (True, False))
@pytest.mark.parametrize("motor", (True, False))
def test_method_c_at_a_power_station_unit(motor, oltc):
    # only the generator and its trafo are corrected by K_S or K_SO (K_G for a fault inside the unit), not a motor
    net = create_empty_network(sn_mva=7.)
    hv, lv = create_bus(net, 110.), create_bus(net, 10.)
    z_q = at_fc(add(net, hv, ("ext_grid", 2000., 0.1)))
    trafo = create_transformer_from_parameters(net, hv, lv, sn_mva=100., vn_hv_kv=120., vn_lv_kv=10.5, vk_percent=12.,
                                               vkr_percent=0.5, pfe_kw=0., i0_percent=0., oltc=oltc,
                                               power_station_unit=True)
    create_gen(net, lv, p_mw=90., vn_kv=10.5, xdss_pu=0.16, rdss_ohm=0.005, cos_phi=0.9, sn_mva=100., pg_percent=0.,
               power_station_trafo=trafo)
    # on the high-voltage side
    t_r2 = (120. / 10.5) ** 2
    z_m = [at_fc(add(net, lv, ("motor", 20., 0.42))) * t_r2] if motor else []
    calc_sc(net, ip=True)

    x_t, sin_phi = np.sqrt(0.12 ** 2 - 0.005 ** 2), np.sqrt(1 - 0.9 ** 2)
    z_t = at_fc((0.005 + 1j * x_t) * 120. ** 2 / 100.)
    z_g = at_fc((0.05 + 1j) * 0.16 * 10.5 ** 2 / 100.) * t_r2
    k_g = 1.1 / (1 + 0.16 * sin_phi)
    if oltc:
        k_s = (110. / 10.5) ** 2 / t_r2 * 1.1 / (1 + abs(0.16 - x_t) * sin_phi)
    else:
        k_s = 110. / 120. * k_g
    expected = [kappa_by_hand(parallel(z_q, k_s * z_t + parallel(k_s * z_g, *z_m))),
                kappa_by_hand(parallel(k_g * z_g, z_t + z_q, *z_m))]
    assert np.allclose(kappa_of(net.res_bus_sc), expected, rtol=1e-9, atol=0)


@pytest.mark.parametrize("fault", ("3ph", "2ph"))
@pytest.mark.parametrize("f_hz", (50., 60.))
@pytest.mark.parametrize("source", ("ext_grid", "gen", "motor", "ward"))
def test_method_c_with_no_resistance(source, f_hz, fault):
    # the reactance of an element without resistance is taken to fc too, at its bus and behind a line
    found = []
    for rx in (0., 1e-6):
        net = create_empty_network(sn_mva=7., f_hz=f_hz)
        near, far = create_bus(net, 10.), create_bus(net, 10.)
        create_line_from_parameters(net, near, far, 1., r_ohm_per_km=Z_LINE.real, x_ohm_per_km=Z_LINE.imag,
                                    c_nf_per_km=0., max_i_ka=1.)
        z = [add(net, near, (source, 20., rx))]
        if source in ("motor", "ward"):  # no source for the connectivity check
            z.append(add(net, near, ("ext_grid", 60., 0.1)))
        calc_sc(net, fault=fault, ip=True, ith=True, bus=far, branch_results=True)
        z_c = parallel(*[at_fc(z_i) for z_i in z]) + at_fc(Z_LINE)
        assert np.allclose(kappa_of(net.res_bus_sc.loc[[far]]), kappa_by_hand(z_c), rtol=1e-9, atol=0)
        # the branches take the kappa and the m of the faulted bus
        for column in ("ip_ka", "ith_ka"):
            assert np.isclose(net.res_line_sc[column].at[0] / net.res_line_sc.ikss_ka.at[0],
                              net.res_bus_sc[column].at[far] / net.res_bus_sc.ikss_ka.at[far], rtol=1e-9, atol=0)
        found.append(net.res_bus_sc.loc[far, ["ip_ka", "ith_ka"]].values.astype(float))
    assert np.allclose(found[0], found[1], rtol=1e-5, atol=0)


@pytest.mark.parametrize("f_hz", (50., 60.))
@pytest.mark.parametrize("tk_s", (0.1, 1.))
def test_m_follows_its_formula_up_to_kappa_2(tk_s, f_hz):
    rx = np.array([0., 1e-12, 1e-6, 1e-3, 3.4e-3, 3.42e-3, 0.1, 5.])  # kappa passes 1.99 between 3.4e-3 and 3.42e-3
    net = create_empty_network(f_hz=f_hz)
    for rx_i in rx:
        create_ext_grid(net, create_bus(net, 10.), s_sc_max_mva=100., rx_max=rx_i)
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        calc_sc(net, ip=True, ith=True, tk_s=tk_s)
    m = (net.res_bus_sc.ith_ka / net.res_bus_sc.ikss_ka).values ** 2 - 1
    ln_kappa = np.log(0.02 + 0.98 * np.exp(-3 * rx[2:]))
    expected = (np.exp(4 * f_hz * tk_s * ln_kappa) - 1) / (2 * f_hz * tk_s * ln_kappa)
    assert np.allclose(m[:2], 2., rtol=1e-9, atol=0)
    assert np.allclose(m[2:], expected, rtol=1e-8, atol=1e-12)


@pytest.mark.parametrize("cos_phi", ([np.nan], [np.nan, 0.8], [0.8, np.nan]))
def test_method_b_marks_a_generator_without_k_g(cos_phi):
    """
    A generator without cos_phi has no K_G and is not corrected. Its bus is a generator's all the same: method B takes
    R_Gf (8.1.1) and not R_G there, as with the data that make K_G 1, whatever the order of the generators.
    """
    def ring(cos_phi):
        net = create_empty_network()
        buses = [create_bus(net, 10.) for _ in range(3)]
        create_ext_grid(net, buses[0], s_sc_max_mva=200., rx_max=0.6)
        for f, t in ((0, 1), (1, 2), (0, 2)):
            create_line_from_parameters(net, f, t, 1., r_ohm_per_km=0.3, x_ohm_per_km=0.3, c_nf_per_km=0., max_i_ka=1.)
        for value in cos_phi:
            # cos_phi 1 and vn_kv = c_max Un make K_G 1
            create_gen(net, buses[2], p_mw=0., vn_kv=11., sn_mva=20., xdss_pu=0.2, rdss_ohm=0.8, cos_phi=value)
        net.gen["cos_phi"] = cos_phi
        calc_sc(net, ip=True, kappa_method="B")
        return net.res_bus_sc.ip_ka.values

    assert np.allclose(ring(cos_phi), ring(np.nan_to_num(cos_phi, nan=1.)), rtol=1e-9, atol=0)


if __name__ == '__main__':
    pytest.main([__file__, "-xs"])
