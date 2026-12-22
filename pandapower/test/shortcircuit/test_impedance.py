# -*- coding: utf-8 -*-

# Copyright (c) 2016-2026 by University of Kassel and Fraunhofer Institute for Energy Economics
# and Energy System Technology (IEE), Kassel. All rights reserved.

import numpy as np
import pytest

from pandapower.create import create_empty_network, create_bus, create_ext_grid, create_impedance
from pandapower.shortcircuit.calc_sc import calc_sc


@pytest.fixture
def impedance_net():
    net = create_empty_network(sn_mva=78)
    b1 = create_bus(net, 220)
    b2 = create_bus(net, 30)
    create_ext_grid(net, b1, s_sc_max_mva=100., s_sc_min_mva=40., rx_min=0.1, rx_max=0.1)
    create_ext_grid(net, b2, s_sc_max_mva=100., s_sc_min_mva=40., rx_min=0.1, rx_max=0.1)
    create_impedance(net, b1, b2, rft_pu=0.01, xft_pu=0.02, rtf_pu=0.05, xtf_pu=0.01, sn_mva=1)
    return net


def test_impedance_max(impedance_net):
    net = impedance_net
    calc_sc(net, case="max", ip=True, ith=True, kappa_method="B")
    assert np.allclose(net.res_bus_sc.ikss_ka.values, [0.38042409891, 2.0550304761])
    # the impedance and the grid behind it are a branch of R/X 0.359, not "smaller than 0,3 in all branches which carry
    # a short-circuit current" (IEC 60909-0:2016, 8.1.2 b): kappa has the factor 1.15. In the minimum it is 0.278
    assert np.allclose(net.res_bus_sc.ip_ka.values, [1.01233635588, 5.0539271234])
    assert np.allclose(net.res_bus_sc.ith_ka.values, [0.395238369338, 2.08872404282])


def test_impedance_min(impedance_net):
    net = impedance_net
    calc_sc(net, case="min", ip=True, ith=True, kappa_method="B")
    assert np.allclose(net.res_bus_sc.ikss_ka.values, [0.19991981619, 0.86978512768])
    assert np.allclose(net.res_bus_sc.ip_ka.values, [0.50118698745, 1.755888097])
    assert np.allclose(net.res_bus_sc.ith_ka.values, [0.20375890703, 0.87488745362])


if __name__ == '__main__':
    pytest.main([__file__, "-xs"])
