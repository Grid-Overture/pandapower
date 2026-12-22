=======================
Short-Circuit Currents
=======================

The short-circuit currents are calculated according to the **IEC 60909** international standard. `pandapower` supports
two different calculation methods, in accordance with the IEC 60909 standard:

1. equivalent voltage source method (i.e. by introducing the Thevenin's voltage source) at the fault location and 
2. superposition method that considers the pre-fault voltage vector.

For both methods, the possibility to use LU factorization is implemented (option inverse_y=False). This improves the
performance of the short-circuit calculation and reduces the required RAM, especially for large grid models, if the
number of fault buses is low.

For a detailed explanation of the theory behind short-circuit calculations according to IEC 60909
please refer to the mentioned normative document or secondary literature:

.. seealso::

    `IEC 60909-0:2016 <https://webstore.iec.ch/publication/24100>`__ Short-circuit currents in three-phase a.c. systems

Note: `pandapower` currently implements three-phase (fault="3ph"), two-phase (fault="2ph", phases b and c),
single-phase (Line-to-Ground, fault="1ph", phase a) and two-phase-to-ground (fault="2ph-e", phases b and c) faults.
The unbalanced faults are solved by symmetrical components. The negative-sequence network is the positive-sequence one
with the own negative-sequence impedance of each generator and static generator ("r2_ohm" and "x2_ohm" of `gen` and
`sgen`), where it is given; every other element has the same impedance in both (IEC 60909-0:2016, 6.1, 6.6.1, 6.8.3, 6.9
and 7.1.1). Where the zero
sequence has no path to earth, a two-phase-to-ground fault is solved as a two-phase fault. The two-phase-to-ground
fault takes no fault impedance, pre-fault voltage, ip or ith. With "sequence_results=True", the
results give at each fault bus the current into the fault per phase and per sequence, with angles referred to the
equivalent voltage source of phase a, the current to earth, and a column "note" saying why a bus is not computed or
a fault is solved otherwise (a fault to earth where the zero sequence has no path to earth). Each gen, ext_grid and
motor then gives, for the fault at its bus, the current from the bus into it per phase and per sequence: with the
equivalent voltage source as the only active voltage, a source is its admittance at its bus, and its current is the
bus's voltage change times that admittance. With branch results as
well, every end of a line, trafo, trafo3w, impedance and switch gives the current into the element and the bus
voltage, per phase and per sequence, with the pre-fault voltage c at every bus. In a three-phase fault of the maximum
case they hold the equivalent voltage source and the current source elements, added as phasors; in the other faults,
in the minimum case and with "use_pre_fault_voltage=True", the equivalent voltage source only. Their angles are turned by the
transformers' clocks between the faulted bus and the end (the positive sequence by them, the negative one against
them, the zero one not), while pandapower's own branch columns keep no clocks. In two-phase and single-phase
faults, pandapower's own "ikss_ka" of the branches is a simplification, the whole fault current spread by the
positive-sequence network: the exact currents are those per phase and per sequence. The option "branches" names the
elements whose branch results are wanted, so that a sweep over every bus with "return_all_currents=True" keeps its
memory bounded. Faults in a part of the network without a source are not computed (NaN).

Where the zero sequence has no path to earth, the branches of a two-phase-to-ground fault carry no zero-sequence current
in the faulted part, and its zero-sequence voltage is that of the fault through the transformers' rated ratios. Where
transformers in parallel, earthed at both windings, have rated ratios that differ by more than 1e-5, no voltage leaves
them without current: the part is still reported as without a path to earth, and the zero sequence and the phases at its
branch ends, with pandapower's own "ikss_ka" there, are not computed (NaN).

**Ad 1)** The pandapower short-circuit calculation supports following elements:

* `sgen` (as motor, or as full converter generator, or as asynchronous machine, or as doubly-fed asynchronous machine),
* `gen` (as synchronous generator),
* `ext_grid` (external network equivalent),
* `line` (transmission line or cable),
* `trafo` (two-winding transformer),
* `trafo3w` (three-winding transformer),
* `impedance` (arbitrary impedance),

with the associated correction factors as defined in IEC 60909. Loads and shunts are neglected as per standard. The
pandapower switch model is fully integrated into the short-circuit calculation. The calculation, furthermore, enables
computing maximum (case="max") and minimum (case="min") short-circuit currents by furnishing the appropriate value for
the "case" argument in the "calc_sc" function call.

Calculations are available for the meshed as well as for the radial networks. pandapower includes a meshing detection
that automatically detects the meshing (topology="auto") for each short-circuit location during the "calc_sc" function
call. Alternatively, the topology can be set to "radial" or "meshed" in order to circumvent the check and shorten the
computation time (for large networks). This is achieved by appropriately setting the "topology" argument in the
"calc_sc" function call.

It is also possible to specify a fault impedance in the short-circuit calculation, by providing the values for
parameters "r_fault_ohm" and/or "x_fault_ohm" in the "calc_sc" function call, which, respectively, define resistance and
reactance parts of the impedance at the point of the short-circuit. For the phase-to-phase (i.e. three-phase and
two-phase) short-circuits this will be the arc resistance.

The power station units can be considered by setting "power_station_trafo" of the generators (:code:`net.gen`) or
"power_station_unit" of the transformer (:code:`net.trafo`), and "oltc" of the transformer. What forms a unit is described
with the :ref:`synchronous generator <power_station_unit_sc>`.

Note that the short-circuit currents are calculated in the complex domain, which allows obtaining the branch-related
values for current magnitude and phase angle. In the case of transformers with rated voltage values unequal to the bus
rated voltage values, only the current results are available because the voltage results are not valid in this case.
For such configurations, only the superposition method can be used to obtain voltage, active and reactive power results
(see below).

**Ad 2)** The superposition method (per IEC 60909) considers the pre-fault voltage vector. This method is activated by
passing the argument "use_pre_fault_voltage" as True to the "calc_sc" function call. The superposition method is only
implemented for three-phase symmetric fault (fault="3ph").

Note that the user needs to explicitly carry out the power flow calculation (i.e. by invoking the "runpp" function call)
on the network, before proceeding to the short-circuit calculation with the superposition method. We rely on the user to
execute this step explicitly so that the user is fully aware that a power flow calculation is executed, and also has
control over all the relevant options for the power flow calculation. Results provide branch currents magnitude and
angle, along with active and reactive power flows, and bus voltages magnitude and angle values.

In the case of the superposition method, the values of shunt impedance of inverter-based generators and loads are
considered, which are calculated based on their pre-fault current values. The following differences to the worst-case
scenario calculation apply:

- transformer correction factor is not applied,
- load, sgen are additionally modelled as shunt admittances (calculated based on their pre-fault currents),
- the grid must contain the results of a successful power flow calculation.

The results for all elements and different short-circuit currents have been tested against commercial software to ensure
that correction factors are correctly applied.

Both methods allow following short-circuit currents to be calculated:

* ikss (i.e. Initial symmetrical short-circuit current),
* ip (i.e. Peak short-circuit current),
* ith (i.e. Equivalent thermal short-circuit current),

either as:

- symmetrical three-phase or
- asymmetrical two-phase

short-circuit currents. Currents "ip" and "ith" are only implemented for short-circuits far from the synchronous
generators.

With the equivalent voltage source, the bus results can also give:

* ib (i.e. Symmetrical short-circuit breaking current), with "ib=True" and "tmin_s",
* ik (i.e. Steady-state short-circuit current), with "ik=True".

.. toctree::
    :maxdepth: 1

    ikss
    ip
    ith
    ib_ik

Kindly follow the tutorial on the basics of the Short-Circuit Analysis for more details:
https://github.com/e2nIEE/pandapower/blob/develop/tutorials/shortcircuit/shortcircuit.ipynb


**Results**

The results of the short-circuit calculations are stored in the dedicated results tables:

:code:`net.res_bus_sc` for the results for fault buses, :code:`net.res_line_sc` for line results,
:code:`net.res_trafo_sc` and :code:`net.res_trafo3w_sc` for transformer results, :code:`net.res_switch_sc` for
switch results and, with "sequence_results=True", :code:`net.res_impedance_sc` for impedance results.
The branch results include, in addition to the short-circuit current, the voltage magnitude and angle at the connected
buses, and the active and reactive power flowing in and out of the branch.
Only the currents are shown for three-winding transformers at the moment.
