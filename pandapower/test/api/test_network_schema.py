# -*- coding: utf-8 -*-

# Copyright (c) 2016-2026 by University of Kassel and Fraunhofer Institute for Energy Economics
# and Energy System Technology (IEE), Kassel. All rights reserved.

"""
The pandera schemas of pandapower.network_schema against the tables pandapower writes: every check of a schema is a
check, and each short-circuit result table validates against its schema for every option of calc_sc, a column the
schema requires being written in every run and a column written only with an option being optional.
"""

import importlib
import itertools
import pkgutil
import warnings

import pandera.pandas as pa
import pytest

import pandapower.network_schema
from pandapower.create import create_bus, create_empty_network
from pandapower.network_schema import bus_schema
from pandapower.network_schema.bus import res_bus_sc_schema
from pandapower.network_schema.line import res_line_sc_schema
from pandapower.network_schema.trafo import res_trafo_sc_schema
from pandapower.network_schema.trafo3w import res_trafo3w_sc_schema
from pandapower.shortcircuit.calc_sc import calc_sc
from pandapower.test.shortcircuit.test_breaking_current import iec_60909_4_breaking
from pandapower.test.shortcircuit.test_series_capacitor import case300

SC_RESULT_SCHEMAS = {
    "res_bus_sc": res_bus_sc_schema,
    "res_line_sc": res_line_sc_schema,
    "res_trafo_sc": res_trafo_sc_schema,
    "res_trafo3w_sc": res_trafo3w_sc_schema,
}
BRANCH_RESULT_TABLES = {"res_line_sc": "line", "res_trafo_sc": "trafo", "res_trafo3w_sc": "trafo3w"}
# calc_sc's result options in two groups, each run in every combination: those of the branch results, and those of
# the breaking and steady-state currents, which write only res_bus_sc
RESULT_FLAGS = ("ip", "ith", "branch_results", "return_all_currents", "sequence_results")
BREAKING_FLAGS = ("ib", "ik", "ith")
TRAFO_PER_RUN_COLUMNS = ("ikss_hv_degree", "ikss_lv_degree", "p_hv_mw", "q_hv_mvar", "p_lv_mw", "q_lv_mvar",
                         "vm_hv_pu", "va_hv_degree", "vm_lv_pu", "va_lv_degree")


def schemas():
    """Every pandera DataFrameSchema defined in the modules of pandapower.network_schema."""
    found = {}
    for module in pkgutil.iter_modules(pandapower.network_schema.__path__, "pandapower.network_schema."):
        if module.ispkg:
            continue
        for name, value in vars(importlib.import_module(module.name)).items():
            if isinstance(value, pa.DataFrameSchema):
                found[f"{module.name.rsplit('.', 1)[1]}.{name}"] = value
    return found


def test_every_schema_check_is_a_check():
    found = schemas()
    assert "bus.bus_schema" in found and "trafo3w.res_trafo3w_sc_schema" in found
    for name, schema in found.items():
        for check in schema.checks:
            assert isinstance(check, pa.Check), f"{name}: {check!r}"
        for column, col in schema.columns.items():
            for check in col.checks:
                assert isinstance(check, pa.Check), f"{name}.{column}: {check!r}"


def test_bus_schema_validates_plain_buses():
    net = create_empty_network()
    create_bus(net, 110.)
    create_bus(net, 20.)
    bus_schema.validate(net.bus)
    net.bus["min_vm_pu"], net.bus["max_vm_pu"] = 0.9, 1.1
    bus_schema.validate(net.bus)
    # the checks are live: min above max, and an opf limit without its pair
    net.bus.loc[0, "min_vm_pu"] = 1.2
    with pytest.raises(pa.errors.SchemaError):
        bus_schema.validate(net.bus)
    with pytest.raises(pa.errors.SchemaError):
        bus_schema.validate(net.bus.drop(columns="min_vm_pu"))


def option_runs(fault, case, flags):
    """The combinations of the options flags that calc_sc accepts for fault and case."""
    for values in itertools.product((False, True), repeat=len(flags)):
        options = dict(zip(flags, values))
        if options.get("return_all_currents") and not options.get("branch_results"):
            continue  # return_all_currents applies to the branch results
        if fault == "2ph-e" and (options.get("ip") or options.get("ith")):
            continue  # 2ph-e gives no ip nor ith
        if options.get("ib") and case != "max":
            continue  # ib is of the maximum short-circuit current
        if options.get("ib") or options.get("ik"):
            options["tmin_s"] = 0.1
        yield options


def written_only_with(table, column, fault, options):
    """Whether calc_sc writes an optional column of a short-circuit result table, as its description says."""
    if table == "res_bus_sc":
        return {
            "ip_ka": options.get("ip", False),
            "ith_ka": options.get("ith", False),
            "ib_ka": options.get("ib", False),
            "ik_ka": options.get("ik", False),
            "skss_mw": fault in ("3ph", "2ph"),
            "rk0_ohm": fault in ("1ph", "2ph-e"),
            "xk0_ohm": fault in ("1ph", "2ph-e"),
        }.get(column)
    if table == "res_line_sc":
        return {"ip_ka": options.get("ip", False), "ith_ka": options.get("ith", False)}.get(column)
    if table == "res_trafo_sc" and column in TRAFO_PER_RUN_COLUMNS:
        return not options.get("return_all_currents", False)
    return None


def check_results(net, fault, options):
    label = f"{fault}, {options}"
    for table, schema in SC_RESULT_SCHEMAS.items():
        branch = BRANCH_RESULT_TABLES.get(table)
        if branch and not (options.get("branch_results") and len(net[branch])):
            continue  # calc_sc writes a branch table with branch_results, where the network has such branches
        df = net[table]
        required = [column for column, col in schema.columns.items() if col.required]
        missing = [column for column in required if column not in df.columns]
        assert not missing, f"{table} lacks the required {missing} with {label}"
        for column, col in schema.columns.items():
            if col.required:
                continue
            expected = written_only_with(table, column, fault, options)
            if expected is not None:
                assert (column in df.columns) == expected, f"{table}.{column} with {label}"
        schema.validate(df)


def run(net, fault, case, options):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        calc_sc(net, fault=fault, case=case, **options)


@pytest.mark.parametrize("fault", ["3ph", "2ph", "1ph", "2ph-e"])
def test_sc_result_schemas_iec_60909_4(fault):
    # every result option on and off, in every combination calc_sc accepts within each group, case max and min
    net = iec_60909_4_breaking()
    # the data of case "min": the network's maximum data, as the minimum
    net.line["endtemp_degree"] = 80.
    for column in ("s_sc_%s_mva", "rx_%s", "x0x_%s", "r0x0_%s"):
        if column % "max" in net.ext_grid:
            net.ext_grid[column % "min"] = net.ext_grid[column % "max"]
    for case, flags in itertools.product(("max", "min"), (RESULT_FLAGS, BREAKING_FLAGS)):
        for options in option_runs(fault, case, flags):
            run(net, fault, case, options)
            check_results(net, fault, options)


def test_sc_result_schemas_case300():
    # pandapower.networks' case300, as the short-circuit tests take it, with each result option on and off
    net = case300()
    # the faults at the series capacitor's buses and at four others: on all 300 buses the runs take half a minute
    bus = [*net.line.loc[net.line.x_ohm_per_km < 0, ["from_bus", "to_bus"]].values[0], *net.bus.index[:4]]
    for options in option_runs("3ph", "max", ("ip", "ith", "branch_results")):
        run(net, "3ph", "max", {**options, "bus": bus})
        check_results(net, "3ph", options)


if __name__ == "__main__":
    pytest.main([__file__, "-xs"])
