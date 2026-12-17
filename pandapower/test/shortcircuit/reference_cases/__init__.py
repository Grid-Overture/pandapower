# -*- coding: utf-8 -*-

"""
GO Studio's short-circuit reference cases: networks, and the results GO Studio gives on them.

Each folder ``<case>/`` holds:

- ``go-studio-pandapower.csv``: the set ``go-studio-pandapower`` of GO Studio's short-circuit
  reference cases, copied unchanged from ``testdata/short-circuit/cases/<case>/expected/`` of
  Grid-Overture/go-studio@1e52fa557a4cf584f2b109fd1893a9a2c4397f03. It holds the results of GO
  Studio's short circuit on pandapower 3.5.6, with lv_tol_percent 6 and Tk = 1 s: every fault type
  at every bus, in the maximum and the minimum case (columns and conventions in the header of the
  set; angles referred to the equivalent voltage source of phase a at the faulted bus, at 0 degrees).
- ``max.json`` and ``min.json``: the pandapower network GO Studio hands to pandapower for that case,
  at the same commit, written by a run of its reference test that saved the network of each case
  and fault type: after its sources are converted, with the rows that only feed the maximum case
  out of service in the minimum case. The generators carry each machine's own data (sn_mva = SrG,
  vn_kv = UrG, xdss_pu, rdss_ohm, cos_phi, pg_percent), not the data GO Studio writes so that
  pandapower's K_G is 1 (see ``with_unit_kg``). In tr60909-4-clause-6 they also hold the
  zero-sequence data GO Studio writes into the network for a fault to earth, every trafo3w as Yyy (their
  windings are in ``WINDINGS``). The table
  ``reference_location`` maps each location name of the set to its bus (several names can share
  a bus).

Cases: ieee9 and ieee14 (PowerFactory's benchmarks of the IEEE 9 and 14 bus systems) and the
networks of IEC TR 60909-4:2000, clauses 3, 4 and 6.
"""

import copy
import io
import os

import numpy as np
import pandas as pd

from pandapower.file_io import from_json

CASES = ("ieee9", "ieee14", "tr60909-4-clause-3", "tr60909-4-clause-4", "tr60909-4-clause-6")
STUDY_CASES = ("max", "min")
SOURCE = "go-studio-pandapower"

# the calculation parameters GO Studio used for the set
LV_TOL_PERCENT = 6
TK_S = 1.

# the set's own tolerance: 1e-5 relative or 1e-5 kA (kV), and 1e-3 degree where both magnitudes
# reach 1e-4
RTOL = 1e-5
ATOL = 1e-5
DEGREE_TOL = 1e-3
ANGLE_FLOOR = 1e-4

# the windings of each case's three-winding transformers, by name: the vector group of their ends'
# PowerTransformerEnd.connectionKind (Yn with TransformerEnd.grounded true as YN, Yn not grounded as Y) and the
# neutral impedance (TransformerEnd.rground, xground) of each earthed winding, in the case's CGMES files at the
# same commit. The networks GO Studio hands to pandapower write every trafo3w as Yyy: GO Studio wires their legs
# in the zero sequence by these roles itself
WINDINGS = {
    "tr60909-4-clause-6": {
        "T3": ("YNyd", {"rn_hv_ohm": 0., "xn_hv_ohm": 0.}),
        "T4": ("Yynd", {"rn_mv_ohm": 0., "xn_mv_ohm": 0.}),
        "T5": ("Yyd", {}),
        "T6": ("Yynd", {"rn_mv_ohm": 0., "xn_mv_ohm": 100.}),
    },
}

PATH =os.path.dirname(os.path.abspath(__file__))

# the transformers' clocks of each case, by name: PowerTransformerEnd.phaseAngleClock x 30 degrees of each end in
# the case's CGMES files at the same commit (end 1 the reference), as shift_degree of a trafo and (shift_mv_degree,
# shift_lv_degree) of a trafo3w. The networks GO Studio hands to pandapower carry none: GO Studio turns its
# unbalanced results by them itself, and its three-phase results not at all
CLOCKS = {
    "ieee9": {"trafo": {"T1": 150., "T2": 150., "T3": 150.}},
    "ieee14": {"trafo": {"Trf_0004_0007": 0., "Trf_0004_0009": 0., "Trf_0005_0006": 0., "Trf_0007_0008": 0.,
                         "Trf_0007_0009": 0.}},
    "tr60909-4-clause-3": {"trafo": {"T1": 150., "T2": 150.}},
    "tr60909-4-clause-4": {"trafo": {"T1": 150., "T2": 150.}},
    "tr60909-4-clause-6": {"trafo": {"T1": 150., "T2": 150.},
                           "trafo3w": {"T3": (0., 150.), "T4": (0., 150.), "T5": (0., 150.), "T6": (0., 150.)}},
}


def read_set(case):
    """The rows of a case's set, without its header lines; empty fields are NaN."""
    path = os.path.join(PATH, case, SOURCE + ".csv")
    with open(path, encoding="utf-8") as f:
        lines = [line for line in f if not line.startswith("#")]
    rows = pd.read_csv(io.StringIO("".join(lines)), sep=";", keep_default_na=False,
                       na_values=[""], dtype={"location": str, "element": str, "bus": str})
    # the comparisons below use the set's own tolerance; a row with a tolerance of its own would need its own
    assert rows["tolerance"].isna().all()
    return rows


def load_network(case, study_case):
    """The network GO Studio hands to pandapower for a case, in the maximum or the minimum case."""
    return from_json(os.path.join(PATH, case, study_case + ".json"))


def locations(net):
    """{location name of the set: bus} of a reference network, as a Series."""
    return net.reference_location.set_index("name")["bus"]


def three_phase_angle(res_bus_sc):
    """
    The angle of a three-phase I''k as the set gives it, in degrees, referred to the equivalent
    voltage source at 0 degrees: -phase(rk + j xk), with rk_ohm and xk_ohm rounded to 6 decimals as
    GO Studio rounds its results.
    """
    return -np.degrees(np.arctan2(np.round(res_bus_sc.xk_ohm.values, 6), np.round(res_bus_sc.rk_ohm.values, 6)))


def three_phase_turn(res_bus_sc):
    """
    The degrees by which the set's three-phase angles at a faulted bus differ from pandapower's exact ones: the
    rounding of rk_ohm and xk_ohm in three_phase_angle, which GO Studio's branch angles of the fault carry too.
    """
    return three_phase_angle(res_bus_sc) + np.degrees(np.arctan2(res_bus_sc.xk_ohm.values, res_bus_sc.rk_ohm.values))


def with_clocks(net, case):
    """The network with its transformers' clocks (CLOCKS) written into shift_degree, shift_mv_degree and
    shift_lv_degree."""
    for name, shift in CLOCKS[case].get("trafo", {}).items():
        net.trafo.loc[net.trafo.name == name, "shift_degree"] = shift
    for name, (mv, lv) in CLOCKS[case].get("trafo3w", {}).items():
        net.trafo3w.loc[net.trafo3w.name == name, ["shift_mv_degree", "shift_lv_degree"]] = mv, lv
    return net


def with_windings(net, case):
    """The network with its three-winding transformers' windings (WINDINGS): vector_group and neutral impedances."""
    for name, (vector_group, neutrals) in WINDINGS.get(case, {}).items():
        rows = net.trafo3w.name == name
        net.trafo3w.loc[rows, "vector_group"] = vector_group
        for column, value in neutrals.items():
            net.trafo3w.loc[rows, column] = value
    return net


def with_unit_kg(net, lv_tol_percent=LV_TOL_PERCENT):
    """
    A copy of the network with the data GO Studio gives each generator so that pandapower's K_G is 1:
    Z_GK = K_G * Z_G written whole (IEC 60909-0:2016 equations 17 and 18), with vn_kv = c_max * Un,
    cos_phi 1 and pg_percent 0. Generators of a power station unit are left as they are (no case has one).

    The minimum case uses it to compare with the set: the set holds the minimum GO Studio computed with K_G, and
    pandapower's has none (IEC 60909-0:2016, 6.6.1), until GO Studio renews the set.
    """
    net = copy.deepcopy(net)
    gen = net.gen[net.gen.power_station_trafo.isnull()] if "power_station_trafo" in net.gen else net.gen
    if not len(gen):
        return net
    vn_net = net.bus.loc[gen.bus.values, "vn_kv"].values
    c_max = np.where(vn_net <= 1., 1.05 if lv_tol_percent == 6 else 1.1, 1.1)
    sin_phi = np.sqrt(np.clip(1 - gen.cos_phi.values ** 2, 0, None))
    pg = np.nan_to_num(gen.pg_percent.values)
    kg = vn_net / (gen.vn_kv.values * (1 + pg / 100)) * c_max / (1 + gen.xdss_pu.values * sin_phi)
    z_gk = kg * (gen.rdss_ohm.values + 1j * gen.xdss_pu.values * gen.vn_kv.values ** 2 / gen.sn_mva.values)
    held_kv = c_max * vn_net
    net.gen.loc[gen.index, "vn_kv"] = held_kv
    net.gen.loc[gen.index, "xdss_pu"] = z_gk.imag * gen.sn_mva.values / held_kv ** 2
    net.gen.loc[gen.index, "rdss_ohm"] = z_gk.real
    net.gen.loc[gen.index, "cos_phi"] = 1.
    net.gen.loc[gen.index, "pg_percent"] = 0.
    return net


def with_1_kv_as_high_voltage(net):
    """
    The network with its buses of 1 kV just above it, at 1.000001 kV (within the set's tolerance), where the voltage
    factor c is that of high voltage: the set holds 1 kV as high voltage, and it is low voltage (IEC 60909-0:2016,
    Table 1), until GO Studio renews the set.
    """
    net.bus.loc[net.bus.vn_kv == 1., "vn_kv"] = 1.000001
    return net


def network_of_the_set(case, study_case):
    """
    The network that gives the set's values: GO Studio's, its three-winding transformers with their windings
    (with_windings), its buses of 1 kV as high voltage (with_1_kv_as_high_voltage), and in the minimum case K_G in
    the generators' data (with_unit_kg).
    """
    net = with_1_kv_as_high_voltage(with_windings(load_network(case, study_case), case))
    return with_unit_kg(net) if study_case == "min" else net


def mismatches(expected, found):
    """
    The rows where a result differs from a set beyond the set's tolerance, as strings.

    expected: rows of a set. found: a DataFrame with the same index and some of the set's value
    columns (``value``, ``*_mag``, ``*_deg``, an angle with its magnitude), NaN where the result
    computes nothing. A row the set does not compute has to be NaN in every column given, and a row
    it computes, finite where the set gives a value. An angle is compared where both magnitudes
    reach ANGLE_FLOOR.
    """
    out = []
    computed = expected["status"].isna()
    for k in expected.index:
        where = "%s %s %s %s" % tuple(expected.loc[k, ["case", "fault", "location", "quantity"]])
        if not computed[k]:
            if np.isfinite(found.loc[k].values.astype(float)).any():
                out.append("%s: computed, the set has '%s'" % (where, expected.at[k, "status"]))
            continue
        for column in found.columns:
            want, got = expected.at[k, column], found.at[k, column]
            if pd.isna(want):
                continue
            if not np.isfinite(got):
                out.append("%s %s: not computed, the set has %g" % (where, column, want))
            elif column.endswith("_deg"):
                magnitude = column[:-len("_deg")] + "_mag"
                if min(abs(expected.at[k, magnitude]), abs(found.at[k, magnitude])) < ANGLE_FLOOR:
                    continue
                if abs((got - want + 180.) % 360. - 180.) > DEGREE_TOL:
                    out.append("%s %s: %.6g, the set has %.6g" % (where, column, got, want))
            elif abs(got - want) > max(RTOL * abs(want), ATOL):
                out.append("%s %s: %.6g, the set has %.6g" % (where, column, got, want))
    return out
