import pandas as pd
import pandera.pandas as pa

from pandapower.network_schema.tools.validation.group_dependency import create_column_dependency_checks_from_metadata
from pandapower.network_schema.tools.validation.column_condition import create_lower_equals_column_check

_bus_columns = {
    "name": pa.Column(pd.StringDtype, nullable=True, required=True, description="name of the bus"),
    "vn_kv": pa.Column(float, pa.Check.gt(0), description="rated voltage of the bus [kV]"),
    "type": pa.Column(pd.StringDtype, nullable=True, required=False, description="type variable to classify buses"),
    "zone": pa.Column(
        pd.StringDtype,
        nullable=True,
        required=False,
        description="can be used to group buses, for example network groups / regions",
    ),
    "max_vm_pu": pa.Column(
        float, pa.Check.gt(0), nullable=True, required=False, description="Maximum voltage", metadata={"opf": True}
    ),
    "min_vm_pu": pa.Column(
        float, pa.Check.gt(0), nullable=True, required=False, description="Minimum voltage", metadata={"opf": True}
    ),
    "in_service": pa.Column(bool, description="specifies if the bus is in service."),
    "geo": pa.Column(pd.StringDtype, nullable=True, required=False, description="geojson.Point as object or string"),
}
bus_schema = pa.DataFrameSchema(
    _bus_columns,
    checks=[
        create_lower_equals_column_check(first_element="min_vm_pu", second_element="max_vm_pu"),
        *create_column_dependency_checks_from_metadata(["opf"], _bus_columns),
    ],
    strict=False,
)


res_bus_schema = res_bus_est_schema = pa.DataFrameSchema(
    {
        "vm_pu": pa.Column(float, nullable=True, description="voltage magnitude [p.u]"),
        "va_degree": pa.Column(float, nullable=True, description="voltage angle [degree]"),
        "p_mw": pa.Column(float, nullable=True, description="resulting active power demand [MW]"),
        "q_mvar": pa.Column(float, nullable=True, description="resulting reactive power demand [Mvar]"),
    },
    strict=False,
)

res_bus_3ph_schema = pa.DataFrameSchema(
    {
        "vm_a_pu": pa.Column(float, nullable=True, description="voltage magnitude:Phase A [p.u]"),
        "va_a_degree": pa.Column(float, nullable=True, description="voltage angle:Phase A [degree]"),
        "vm_b_pu": pa.Column(float, nullable=True, description="voltage magnitude:Phase B [p.u]"),
        "va_b_degree": pa.Column(float, nullable=True, description="voltage angle:Phase B [degree]"),
        "vm_c_pu": pa.Column(float, nullable=True, description="voltage magnitude:Phase C [p.u]"),
        "va_c_degree": pa.Column(float, nullable=True, description="voltage angle:Phase C [degree]"),
        "p_a_mw": pa.Column(float, nullable=True, description="resulting active power demand:Phase A [MW]"),
        "q_a_mvar": pa.Column(float, nullable=True, description="resulting reactive power demand:Phase A [Mvar]"),
        "p_b_mw": pa.Column(float, nullable=True, description="resulting active power demand:Phase B [MW]"),
        "q_b_mvar": pa.Column(float, nullable=True, description="resulting reactive power demand:Phase B [Mvar]"),
        "p_c_mw": pa.Column(float, nullable=True, description="resulting active power demand:Phase C [MW]"),
        "q_c_mvar": pa.Column(float, nullable=True, description="resulting reactive power demand:Phase C [Mvar]"),
        "unbalance_percent": pa.Column(
            float,
            nullable=True,
            description="unbalance in percent defined as the ratio of V2 and V1 according to IEC 62749",
        ),
    },
    strict=False,
)


res_bus_sc_schema = pa.DataFrameSchema(
    {
        "ikss_ka": pa.Column(float, nullable=True, description="initial short-circuit current value [kA]"),
        "skss_mw": pa.Column(
            float, nullable=True, required=False, description="initial short-circuit power [MW]; 3ph and 2ph only"
        ),
        "ip_ka": pa.Column(
            float, nullable=True, required=False, description="peak value of the short-circuit current [kA]; with ip"
        ),
        "ith_ka": pa.Column(
            float, nullable=True, required=False,
            description="equivalent thermal short-circuit current [kA]; with ith"
        ),
        "ib_ka": pa.Column(
            float, nullable=True, required=False,
            description="symmetrical short-circuit breaking current [kA]; with ib"
        ),
        "ik_ka": pa.Column(
            float, nullable=True, required=False, description="steady-state short-circuit current [kA]; with ik"
        ),
        "rk_ohm": pa.Column(
            float, nullable=True, description="resistive part of equiv. (positive/negative sequence) SC impedance [Ohm]"
        ),
        "xk_ohm": pa.Column(
            float, nullable=True, description="reactive part of equiv. (positive/negative sequence) SC impedance [Ohm]"
        ),
        "rk0_ohm": pa.Column(
            float, nullable=True, required=False,
            description="resistive part of equiv. (zero sequence) SC impedance [Ohm]; 1ph and 2ph-e only"
        ),
        "xk0_ohm": pa.Column(
            float, nullable=True, required=False,
            description="reactive part of equiv. (zero sequence) SC impedance [Ohm]; 1ph and 2ph-e only"
        ),
        **{
            f"ikss{part}_{unit}": pa.Column(
                float, nullable=True, required=False,
                description=f"initial short-circuit current into the fault, {what}, with sequence_results [{label}]"
            )
            for part, what in (("_a", "phase a"), ("_b", "phase b"), ("_c", "phase c"), ("0", "zero sequence"),
                               ("1", "positive sequence"), ("2", "negative sequence"))
            for unit, label in (("ka", "kA"), ("degree", "degree, from c Un / sqrt(3) of phase a"))
        },
        "ike_ka": pa.Column(
            float, nullable=True, required=False,
            description="initial short-circuit current to earth, with sequence_results [kA]"
        ),
        "note": pa.Column(
            pd.StringDtype, nullable=True, required=False,
            description="why the fault is not computed at the bus or solved otherwise, empty if neither; "
                        "with sequence_results"
        ),
        "earth_path": pa.Column(
            pd.StringDtype, nullable=True, required=False,
            description="what earths the part of the zero-sequence network the bus is in, faults to earth only: "
                        "equipment, line capacitance or none; with sequence_results"
        ),
    },
    strict=False,
)
