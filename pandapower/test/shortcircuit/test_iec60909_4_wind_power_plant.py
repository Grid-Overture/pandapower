# -*- coding: utf-8 -*-

# Copyright (c) 2016-2026 by University of Kassel and Fraunhofer Institute for Energy Economics
# and Energy System Technology (IEE), Kassel. All rights reserved.

"""
The wind power plant of IEC TR 60909-4:2021, clause 8, "Calculation of three-phase short-circuit currents in a wind
power plant", in its three variants: ten units with doubly fed asynchronous generators WD (8.5), ten with full size
converters WF (8.6), and five of each (8.7). Bus i is the short-circuit location Fi. Every result is compared to half
of the last digit the TR prints.
"""

import numpy as np
import pytest

from pandapower.create import create_empty_network, create_bus, create_buses, create_ext_grid, create_sgens, \
    create_transformer_from_parameters, create_line_from_parameters, create_lines_from_parameters
from pandapower.shortcircuit.calc_sc import calc_sc

# Figure 16: the buses of the units W1 to W10
UNITS = np.array([4, 5, 6, 8, 9, 10, 12, 13, 3, 14])
# how many of them, from W1 on, are WD in each variant (8.2)
N_WD = {"WD": 10, "WF": 0, "WD and WF": 5}
VARIANTS = list(N_WD)


def wind_power_plant(variant, cables=True):
    """
    Figure 16 with the data of Table 10; without the internal cables L2 to L12, every unit at bus 3 (Figures 17 to 19).
    """
    net = create_empty_network(sn_mva=7)
    create_bus(net, 110, index=1)
    create_buses(net, 13 if cables else 2, 20)

    # network feeder Q: UnQ = 110 kV, I''kQ = 10,5 kA, RQ = 0,1 XQ
    create_ext_grid(net, 1, 1, s_sc_max_mva=10.5 * 110 * np.sqrt(3), rx_max=0.1)
    # transformer TWP: SrTWP = 31,5 MVA, UrTWPHV = 110 kV, UrTWPLV = 20 kV, ukr = 12 %, uRr = 0,6 %
    create_transformer_from_parameters(net, 1, 2, 31.5, 110, 20, 0.6, 12, 0, 0)
    # cable L1, two in parallel: R' = 0,0681 Ohm/km, X' = 0,102 Ohm/km; 13 100 m (Figure 16)
    create_line_from_parameters(net, 2, 3, 13.1, 0.0681, 0.102, 0, 1e3, 'L1', parallel=2)
    if cables:
        # cables L2 to L12: R' = 0,211 Ohm/km, X' = 0,122 Ohm/km; lengths of Figure 16
        from_buses = np.array([3, 4, 3, 6, 7, 7, 3, 10, 11, 12, 11])
        to_buses = np.array([4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14])
        length_km = [1.1, 0.55, 0.79, 0.17, 0.4, 0.55, 0.95, 0.24, 0.29, 0.495, 0.15]
        create_lines_from_parameters(net, from_buses, to_buses, length_km, 0.211, 0.122, 0, 1e3,
                                     [f"L{i}" for i in range(2, 13)])

    buses = UNITS if cables else np.full(10, 3)
    wd, wf = np.split(buses, [N_WD[variant]])
    if len(wd):
        # units WD: SrWD = 2,5 MVA, iWDmax = 388 A, kappaWD = 1,7, RWD = 0,1 XWD
        create_sgens(net, wd, 0, 0, 2.5, rx=0.1, current_source=False, generator_type="async_doubly_fed",
                     max_ik_ka=0.388, kappa=1.7)
    if len(wf):
        # units WF: SrWF = 2,5 MVA, IskWF = 1,3 IrWF; note b: "In this case, a factor of 1,3 is used."
        create_sgens(net, wf, 0, 0, 2.5, k=1.3, current_source=True, generator_type="current_source")
    return net


# Tables 12, 15 and 18, F1 to F14
ZK_OHM = {
    "WD": [0.6527 + 6.4685j, 0.1038 + 1.4004j, 0.3537 + 1.7856j, 0.5594 + 1.9091j, 0.6682 + 1.9738j, 0.4926 + 1.8702j,
           0.5242 + 1.8894j, 0.6035 + 1.9364j, 0.6332 + 1.9540j, 0.5095 + 1.8826j, 0.5511 + 1.9086j, 0.6048 + 1.9413j,
           0.7025 + 1.9996j, 0.5808 + 1.9262j],
    "WF": [0.6620 + 6.6203j, 0.0962 + 1.7025j, 0.5422 + 2.3706j, 0.7743 + 2.5048j, 0.8904 + 2.5719j, 0.7089 + 2.4670j,
           0.7448 + 2.4878j, 0.8292 + 2.5366j, 0.8608 + 2.5549j, 0.7427 + 2.4865j, 0.7933 + 2.5158j, 0.8545 + 2.5512j,
           0.9589 + 2.6116j, 0.8250 + 2.5341j],
    "WD and WF": [0.6501 + 6.5010j, 0.0981 + 1.5295j, 0.4297 + 2.0372j, 0.6317 + 2.1594j, 0.7396 + 2.2238j,
                  0.5646 + 2.1204j, 0.5957 + 2.1394j, 0.6743 + 2.1861j, 0.7037 + 2.2037j, 0.6301 + 2.1531j,
                  0.6808 + 2.1824j, 0.7420 + 2.2178j, 0.8464 + 2.2782j, 0.7124 + 2.2007j]}
RX = {
    "WD": [0.1009, 0.0741, 0.1981, 0.293, 0.3385, 0.2634, 0.2775, 0.3117, 0.324, 0.2706, 0.2887, 0.3115, 0.3513,
           0.3015],
    "WF": [0.1000, 0.0565, 0.2287, 0.3091, 0.3462, 0.2874, 0.2994, 0.3269, 0.3369, 0.2987, 0.3153, 0.3349, 0.3672,
           0.3255],
    "WD and WF": [0.1003, 0.0642, 0.2109, 0.2925, 0.3326, 0.2663, 0.2784, 0.3084, 0.3193, 0.2927, 0.3119, 0.3345,
                  0.3715, 0.3237]}
IKSS_KA = {
    "WD": [10.745, 9.045, 6.978, 6.385, 6.095, 6.568, 6.478, 6.262, 6.184, 6.513, 6.394, 6.247, 5.993, 6.313],
    "WF": [10.671, 8.387, 6.161, 5.728, 5.522, 5.852, 5.787, 5.633, 5.577, 5.797, 5.708, 5.600, 5.419, 5.651],
    "WD and WF": [10.713, 8.734, 6.570, 6.078, 5.834, 6.232, 6.157, 5.976, 5.910, 6.124, 6.015, 5.884, 5.666, 5.946]}
IP50_KA = {
    "WD": [26.503, 23.085, 15.403, 12.883, 11.852, 13.604, 13.25, 12.441, 12.162, 13.402, 12.95, 12.411, 11.540,
           12.648],
    "WF": [26.168, 20.785, 12.506, 10.894, 10.230, 11.312, 11.083, 10.576, 10.397, 11.106, 10.799, 10.448, 9.895,
           10.614],
    "WD and WF": [26.364, 22.061, 13.954, 12.008, 11.174, 12.585, 12.307, 11.659, 11.433, 12.082, 11.684, 11.234,
                  10.536, 11.446]}
IP20_KA = {
    "WD": [26.504, 23.129, 15.469, 12.974, 11.945, 13.698, 13.348, 12.540, 12.262, 13.517, 13.075, 12.542, 11.670,
           12.773],
    "WF": IP50_KA["WF"],
    "WD and WF": [26.365, 22.075, 13.992, 12.073, 11.244, 12.654, 12.380, 11.734, 11.510, 12.115, 11.715, 11.264,
                  10.563, 11.476]}
# Tables 13, 16 and 19, F1 to F3 without the internal cables
ZK_OHM_WITHOUT_CABLES = {
    "WD": [0.6516 + 6.4677j, 0.1018 + 1.3988j, 0.3489 + 1.7839j],
    "WF": [0.6620 + 6.6203j, 0.0962 + 1.7025j, 0.5422 + 2.3706j],
    "WD and WF": [0.6549 + 6.5331j, 0.0970 + 1.5287j, 0.4270 + 2.0363j]}
IKSS_KA_WITHOUT_CABLES = {"WD": [10.747, 9.056, 6.988], "WF": [10.671, 8.387, 6.161],
                          "WD and WF": [10.714, 8.739, 6.574]}


def assert_printed(values, printed, last_digit):
    """The values round to the printed ones."""
    assert np.allclose(values, printed, rtol=0, atol=0.5 * last_digit + 1e-9)


@pytest.mark.parametrize("variant", VARIANTS)
def test_short_circuit_impedances(variant):
    net = wind_power_plant(variant)
    calc_sc(net)
    r, x = net.res_bus_sc.rk_ohm.values, net.res_bus_sc.xk_ohm.values
    zk = np.array(ZK_OHM[variant])
    first = 0
    if variant == "WD and WF":
        # Table 18, F1, contradicts itself: 0,650 1 + j6,501 0 (6,533 4) gives I''kWFO = 1,1 * 110 / (sqrt(3) * 6,533 4)
        # = 10,693 kA, and the TR prints 10,639 kA, that of 6,566 (Table 19, without cables: 6,565 8). The impedance
        # taken here is that of the TR's I''kWFO and Rk/Xk.
        first = 1
        z = 1.1 * 110 / (np.sqrt(3) * np.array([10.6395, 10.6385]))
        assert z[0] <= np.hypot(r[0], x[0]) <= z[1]
    assert_printed(r[first:], zk.real[first:], 1e-4)
    assert_printed(x[first:], zk.imag[first:], 1e-4)
    assert_printed(r / x, RX[variant], 1e-4)


@pytest.mark.parametrize("inverse_y", [True, False])
@pytest.mark.parametrize("variant", VARIANTS)
def test_initial_and_peak_short_circuit_currents(variant, inverse_y):
    """
    ip50 is that "with the ratio Rk/Xk from 8.1.2 b) of IEC 60909-0:2016 without the factor 1,15", which topology
    "radial" gives, and ip20 that "with the ratio R/X for 20 Hz accordingly 8.1.2 c)", method C (IEC TR 60909-4:2021,
    8.5).
    """
    net = wind_power_plant(variant)
    calc_sc(net, ip=True, topology="radial", inverse_y=inverse_y)
    assert_printed(net.res_bus_sc.ikss_ka, IKSS_KA[variant], 1e-3)
    assert_printed(net.res_bus_sc.ip_ka, IP50_KA[variant], 1e-3)
    calc_sc(net, ip=True, kappa_method="C", inverse_y=inverse_y)
    assert_printed(net.res_bus_sc.ikss_ka, IKSS_KA[variant], 1e-3)
    assert_printed(net.res_bus_sc.ip_ka, IP20_KA[variant], 1e-3)


@pytest.mark.parametrize("variant", VARIANTS)
def test_without_the_internal_cables(variant):
    net = wind_power_plant(variant, cables=False)
    calc_sc(net)
    zk = np.array(ZK_OHM_WITHOUT_CABLES[variant])
    assert_printed(net.res_bus_sc.rk_ohm, zk.real, 1e-4)
    assert_printed(net.res_bus_sc.xk_ohm, zk.imag, 1e-4)
    assert_printed(net.res_bus_sc.ikss_ka, IKSS_KA_WITHOUT_CABLES[variant], 1e-3)


if __name__ == '__main__':
    pytest.main([__file__, "-xs"])
