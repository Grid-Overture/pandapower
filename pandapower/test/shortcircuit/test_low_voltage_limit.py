# -*- coding: utf-8 -*-

# Copyright (c) 2016-2026 by University of Kassel and Fraunhofer Institute for Energy Economics
# and Energy System Technology (IEE), Kassel. All rights reserved.

"""
1 kV is low voltage: "Low voltage 100 V to 1 000 V", "High voltage >1 kV to 230 kV" (IEC 60909-0:2016, Table 1). What
depends on it, worked by hand below, at and above 1 kV: c max and c min, K_T, K_G, K_S, K_SO, R_Gf and the limit of
kappa in method B.
"""

import numpy as np
import pytest

from pandapower.create import create_bus, create_empty_network, create_ext_grid, create_gen, \
    create_line_from_parameters, create_switch, create_transformer3w_from_parameters, \
    create_transformer_from_parameters
from pandapower.shortcircuit.calc_sc import calc_sc

SQRT3 = np.sqrt(3)
ROUNDED = 1.0000000000000002  # 2.2 - 1.2
LOW, HIGH = (0.4, 1., ROUNDED), (1.05,)
VOLTAGES = [(vn_kv, True) for vn_kv in LOW] + [(vn_kv, False) for vn_kv in HIGH]
C_LOW = {(6, "max"): 1.05, (6, "min"): 0.95, (10, "max"): 1.1, (10, "min"): 0.9}
C_HIGH = {"max": 1.1, "min": 1.}

S_Q, S_T = 200., 2.  # MVA
VK, VKR = 6., 1.  # percent
X_T = np.sqrt(VK ** 2 - VKR ** 2) / 100
Z_LINE = 0.5 + 0.8j


def voltage_factor(low, lv_tol_percent, case):
    return C_LOW[lv_tol_percent, case] if low else C_HIGH[case]


def k_t(low, lv_tol_percent, case):
    # formula (12a), with the c max of the low-voltage side; no correction in the minimum
    return 0.95 * voltage_factor(low, lv_tol_percent, "max") / (1 + 0.6 * X_T) if case == "max" else 1.


def grid(vn_kv=10.):
    """A network with an external grid of 200 MVA and R/X 0.1, Z(0) = Z(1), at a high-voltage bus."""
    net = create_empty_network(sn_mva=7.)
    bus = create_bus(net, vn_kv)
    create_ext_grid(net, bus, s_sc_max_mva=S_Q, s_sc_min_mva=S_Q, rx_max=0.1, rx_min=0.1, x0x_max=1., x0x_min=1.,
                    r0x0_max=0.1, r0x0_min=0.1)
    return net, bus


def z_grid(case, vn_kv):
    """Z of the external grid in ohm, referred to vn_kv."""
    return C_HIGH[case] * vn_kv ** 2 / S_Q * (0.1 + 1j) / np.sqrt(1 + 0.1 ** 2)


def trafo(net, hv, lv, **kwargs):
    """A transformer of the rated voltages of its buses, 2 MVA, vk 6 % and vkr 1 %."""
    return create_transformer_from_parameters(
        net, hv, lv, sn_mva=S_T, vn_hv_kv=net.bus.vn_kv.at[hv], vn_lv_kv=net.bus.vn_kv.at[lv], vk_percent=VK,
        vkr_percent=VKR, pfe_kw=0., i0_percent=0., **kwargs)


def z_trafo(vn_kv):
    """Z of that transformer in ohm, referred to vn_kv, without K_T."""
    return (VKR / 100 + 1j * X_T) * vn_kv ** 2 / S_T


def kappa_of(net):
    return (net.res_bus_sc.ip_ka / (np.sqrt(2) * net.res_bus_sc.ikss_ka)).values


@pytest.mark.parametrize("case", ("max", "min"))
@pytest.mark.parametrize("lv_tol_percent", (6, 10))
@pytest.mark.parametrize("vn_kv, low", VOLTAGES)
def test_c_and_k_t_behind_a_trafo(vn_kv, low, lv_tol_percent, case):
    net, hv = grid()
    lv = create_bus(net, vn_kv)
    trafo(net, hv, lv)
    calc_sc(net, case=case, lv_tol_percent=lv_tol_percent)
    c = voltage_factor(low, lv_tol_percent, case)
    z = z_grid(case, vn_kv) + k_t(low, lv_tol_percent, case) * z_trafo(vn_kv)
    assert np.isclose(net.res_bus_sc.ikss_ka.at[lv], c * vn_kv / SQRT3 / abs(z), rtol=1e-9, atol=0)
    assert np.isclose(net.res_bus_sc.ikss_ka.at[hv], S_Q / SQRT3 / 10., rtol=1e-9, atol=0)


@pytest.mark.parametrize("inverse_y", (True, False))
@pytest.mark.parametrize("fault", ("3ph", "2ph", "1ph", "2ph-e"))
@pytest.mark.parametrize("case", ("max", "min"))
@pytest.mark.parametrize("lv_tol_percent", (6, 10))
def test_every_fault_in_a_meshed_network(lv_tol_percent, case, fault, inverse_y):
    """
    A ring: the grid's 10 kV bus, a line to another 10 kV bus, and a Dyn transformer from each to one bus of 1 kV. The
    second 10 kV bus keeps c of high voltage, and changes by K_T alone.
    """
    net, near = grid()
    far, lv = create_bus(net, 10.), create_bus(net, 1.)
    create_line_from_parameters(net, near, far, 1., r_ohm_per_km=Z_LINE.real, x_ohm_per_km=Z_LINE.imag, c_nf_per_km=0.,
                                max_i_ka=1., r0_ohm_per_km=3 * Z_LINE.real, x0_ohm_per_km=3 * Z_LINE.imag,
                                c0_nf_per_km=0., endtemp_degree=20.)
    for hv in (near, far):
        trafo(net, hv, lv, vector_group="Dyn", shift_degree=150., vk0_percent=VK, vkr0_percent=VKR, mag0_percent=100.,
              mag0_rx=0., si0_hv_partial=0.9)
    calc_sc(net, fault=fault, case=case, lv_tol_percent=lv_tol_percent, inverse_y=inverse_y, sequence_results=True)

    # in ohm at 10 kV; the Dyn transformers earth the 1 kV side alone
    z_q, z_t = z_grid(case, 10.), k_t(True, lv_tol_percent, case) * z_trafo(10.)
    z_1 = {far: z_q + 1 / (1 / Z_LINE + 1 / (2 * z_t)), lv: z_q + 1 / (1 / z_t + 1 / (Z_LINE + z_t))}
    # each Dyn's T from its star: its leg, then the delta's leg in parallel with the magnetizing leg, all with K_T
    z_mag = k_t(True, lv_tol_percent, case) * 1j * VK / 100 * 10. ** 2 / S_T
    z_t0 = 0.1 * z_t + 1 / (1 / (0.9 * z_t) + 1 / z_mag)
    z_0 = {far: z_q + 3 * Z_LINE, lv: z_t0 / 2}
    for bus, vn_kv, low in ((far, 10., False), (lv, 1., True)):
        z1, z0 = (z[bus] * (vn_kv / 10.) ** 2 for z in (z_1, z_0))
        # the current of the fault; of "2ph-e", its current to earth (formulas (33), (45), (54) and (50))
        divisor = {"3ph": SQRT3 * z1, "2ph": 2 * z1, "1ph": (2 * z1 + z0) / SQRT3, "2ph-e": (z1 + 2 * z0) / SQRT3}
        expected = voltage_factor(low, lv_tol_percent, case) * vn_kv / abs(divisor[fault])
        found = net.res_bus_sc.at[bus, "ike_ka" if fault == "2ph-e" else "ikss_ka"]
        assert np.isclose(found, expected, rtol=1e-9, atol=0)


@pytest.mark.parametrize("lv_tol_percent", (6, 10))
@pytest.mark.parametrize("vn_kv, low", VOLTAGES)
def test_k_g(vn_kv, low, lv_tol_percent):
    # the fault on the other side of the transformer: at the generator's own bus c max and K_G cancel
    net = create_empty_network(sn_mva=7.)
    hv, lv = create_bus(net, 10.), create_bus(net, vn_kv)
    trafo(net, hv, lv)
    create_gen(net, lv, p_mw=0., vn_kv=vn_kv, sn_mva=2., xdss_pu=0.2, rdss_ohm=0., cos_phi=0.8)
    calc_sc(net, lv_tol_percent=lv_tol_percent)
    k_g = voltage_factor(low, lv_tol_percent, "max") / (1 + 0.2 * 0.6)  # formula (18), sin(phi) = 0.6
    z = k_t(low, lv_tol_percent, "max") * z_trafo(10.) + k_g * 0.2j * 10. ** 2 / 2.
    assert np.isclose(net.res_bus_sc.ikss_ka.at[hv], 1.1 * 10. / SQRT3 / abs(z), rtol=1e-9, atol=0)


@pytest.mark.parametrize("oltc", (True, False))
@pytest.mark.parametrize("lv_tol_percent", (6, 10))
@pytest.mark.parametrize("vn_kv, low", VOLTAGES)
def test_k_s_and_k_so(vn_kv, low, lv_tol_percent, oltc):
    net = create_empty_network(sn_mva=7.)
    hv, lv = create_bus(net, 10.), create_bus(net, vn_kv)
    unit = trafo(net, hv, lv, oltc=oltc, pt_percent=0., power_station_unit=True)
    create_gen(net, lv, p_mw=0., vn_kv=vn_kv, sn_mva=2., xdss_pu=0.2, rdss_ohm=0., cos_phi=0.8, pg_percent=0.,
               power_station_trafo=unit)
    calc_sc(net, lv_tol_percent=lv_tol_percent, bus=hv)
    # K_S (6.7.1) with an on-load tap changer, K_SO (6.7.2) without; the rated voltages are the nominal ones
    k = voltage_factor(low, lv_tol_percent, "max") / (1 + (0.2 - X_T if oltc else 0.2) * 0.6)
    z = k * (z_trafo(10.) + 0.2j * 10. ** 2 / 2.)
    assert np.isclose(net.res_bus_sc.ikss_ka.at[hv], 1.1 * 10. / SQRT3 / abs(z), rtol=1e-9, atol=0)


@pytest.mark.parametrize("case", ("max", "min"))
@pytest.mark.parametrize("lv_tol_percent", (6, 10))
def test_trafo3w_with_a_winding_at_1_kv(lv_tol_percent, case):
    # each of its buses has its own c, whatever its star point has
    net, hv = grid(20.)
    mv, lv = create_bus(net, 10.), create_bus(net, 1.)
    create_transformer3w_from_parameters(
        net, hv, mv, lv, vn_hv_kv=20., vn_mv_kv=10., vn_lv_kv=1., sn_hv_mva=S_T, sn_mv_mva=S_T, sn_lv_mva=S_T,
        vk_hv_percent=VK, vk_mv_percent=VK, vk_lv_percent=VK, vkr_hv_percent=VKR, vkr_mv_percent=VKR,
        vkr_lv_percent=VKR, pfe_kw=0., i0_percent=0.)
    calc_sc(net, case=case, lv_tol_percent=lv_tol_percent)
    res = net.res_bus_sc
    c = np.array([C_HIGH[case], C_HIGH[case], C_LOW[lv_tol_percent, case]])
    vn_kv = np.array([20., 10., 1.])
    assert np.allclose(SQRT3 * res.ikss_ka * np.hypot(res.rk_ohm, res.xk_ohm) / vn_kv, c, rtol=1e-9, atol=0)
    if case == "min":
        z = [z_grid(case, 20.), z_grid(case, 10.) + z_trafo(10.), z_grid(case, 1.) + z_trafo(1.)]
        assert np.allclose(res.rk_ohm + 1j * res.xk_ohm, z, rtol=1e-9, atol=0)


@pytest.mark.parametrize("case", ("max", "min"))
@pytest.mark.parametrize("lv_tol_percent", (6, 10))
def test_open_switches_at_1_kv(lv_tol_percent, case):
    # a line and transformers with one end open, on auxiliary buses, change nothing
    net, hv = grid()
    lv, dead = create_bus(net, 1.), create_bus(net, 1.)
    trafo(net, hv, lv)
    for bus in (hv, lv):
        create_switch(net, bus, trafo(net, hv, lv), et="t", closed=False)
    line = create_line_from_parameters(net, lv, dead, 1., r_ohm_per_km=0.1, x_ohm_per_km=0.1, c_nf_per_km=0.,
                                       max_i_ka=1., endtemp_degree=20.)
    create_switch(net, dead, line, et="l", closed=False)
    calc_sc(net, case=case, lv_tol_percent=lv_tol_percent)
    z = z_grid(case, 1.) + k_t(True, lv_tol_percent, case) * z_trafo(1.)
    expected = [S_Q / SQRT3 / 10., C_LOW[lv_tol_percent, case] / SQRT3 / abs(z), np.nan]
    assert np.allclose(net.res_bus_sc.ikss_ka, expected, rtol=1e-9, atol=0, equal_nan=True)


@pytest.mark.parametrize("rx, kappa_low, kappa_high", [
    (0.1, 1.8, 2.),  # 1.15 kappa = 2.008
    (0.15, 1.8, 1.15 * (1.02 + 0.98 * np.exp(-0.45))),  # 1.892
    (0.6, 1.15 * (1.02 + 0.98 * np.exp(-1.8)), 1.15 * (1.02 + 0.98 * np.exp(-1.8)))])  # 1.359
@pytest.mark.parametrize("vn_kv, low", VOLTAGES)
def test_limit_of_kappa_b(vn_kv, low, rx, kappa_low, kappa_high):
    """
    "It is also not necessary for the product 1,15⋅κ to exceed 1,8 in low-voltage networks or to exceed 2,0 in
    high-voltage networks." (8.1, method b))
    """
    net = create_empty_network()
    create_ext_grid(net, create_bus(net, vn_kv), s_sc_max_mva=20., rx_max=rx)
    calc_sc(net, ip=True, topology="meshed", kappa_method="B")
    assert np.allclose(kappa_of(net), kappa_low if low else kappa_high, rtol=1e-9, atol=0)


@pytest.mark.parametrize("vn_kv, low", VOLTAGES)
def test_fictitious_resistance_of_a_generator(vn_kv, low):
    # R_Gf = 0.15 X''d "for generators with UrG ≤ 1000 V", 0.07 X''d above, below 100 MVA
    net = create_empty_network()
    create_gen(net, create_bus(net, vn_kv), p_mw=0., vn_kv=vn_kv, sn_mva=2., xdss_pu=0.2, rdss_ohm=0., cos_phi=0.8)
    calc_sc(net, ip=True)
    assert np.allclose(kappa_of(net), 1.02 + 0.98 * np.exp(-3 * (0.15 if low else 0.07)), rtol=1e-9, atol=0)


@pytest.mark.parametrize("lv_tol_percent", (5, None))
def test_another_tolerance_raises(lv_tol_percent):
    net, _ = grid()
    with pytest.raises(ValueError, match="either 6% or 10%"):
        calc_sc(net, lv_tol_percent=lv_tol_percent)


if __name__ == '__main__':
    pytest.main([__file__, "-xs"])
