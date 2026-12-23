Current Source Elements
================================

Full converter elements, such as PV plants or wind parks, are modeled as current sources:

.. image:: bus_current.png
	:width: 8em
	:align: center

All static generator elements are assumed to be full converter elements except if the type is specified as "motor", in which case they are treated as asynchronous machines.
Furthermore, their type can be specified as "async" in which case they are considered as asynchronous machines. Finally, the type can be specified as "async doubly fed",
in which case they are considered as Doubly-Fed Asynchronous Generators (DFIG).

When calculating minimum short-circuit currents, the asynchronous machines and the DFIG contribute nothing, as the motors
(IEC 60909-0:2016, 7.1.2); the transformer that connects them stays in the zero sequence.
    
The inductive short circuit current is calculated from the parameters given in the sgen table as:

.. math::
    \underline{I}_k = \cdot \frac{k \cdot s\_n\_kva}{\sqrt{3} \cdot vn\_kv} \cdot \exp(1j \cdot -\phi_i)

where :math:`s\_n\_kva` is the rated power of the generator and :math:`k` is the ratio of nominal to short circuit current. :math:`vn\_kv` is the rated voltage of the bus the generator is connected to. :math:`\phi_i` is the current angle of the current injection (default value is the impedance angle at the connection bus plus the pre-fault voltage angle, if applicable).

In a three-phase fault of the maximum case, the current sources add to :math:`I''_k` the sum of the magnitudes
:math:`\frac{1}{Z_{ii}} \sum_j Z_{ij} \cdot I_{skPFj}` (IEC 60909-0:2016, formula (34)), unless the column
``current_angle_degree`` of the sgen table gives their angles: they are then added as phasors, as with
``use_pre_fault_voltage=True``. The branch currents are always those of the phasors, with the default
angles above where none are given.

In the unbalanced faults of the maximum case they add to each current of the equivalent voltage source, the one to earth
too, its share

.. math::
    \frac{\sum_j Z_{(1)ij} \cdot I_{(1)skj}}{c_{max} \cdot U_n / \sqrt{3}}

which is what formulas (47), "2ph", (51) to (53), "2ph-e", and (55), "1ph", of IEC 60909-0:2016 add. The sum is of
magnitudes, or of phasors with ``current_angle_degree``. "The source current depends on the type of short circuit and has
to be provided by the manufacturer." (6.9): it is :math:`k\_2ph` times the rated current in "2ph" and "2ph-e",
:math:`k\_1ph` times in "1ph", and :math:`k` times, as in "3ph", where these are not given.

In the negative sequence, a full converter element and a DFIG have the impedance ``r2_ohm`` + j ``x2_ohm`` their
manufacturer gives, in ohm at their bus (6.8.3 and 6.9). A value not given for a DFIG is that of its positive sequence
(7.1.1). A full converter with neither value is open in the negative sequence: "The positive-sequence shunt impedance ZPC
and the negative-sequence impedance Z(2)PC are assumed to be infinite." (IEC 60909-0:2026, 6.11.5). With one of them the
other is zero, an interpretation: ``x2_ohm`` alone is a pure reactance and ``r2_ohm`` alone a pure resistance. Zero and
infinite values are taken as given; an sgen with a negative one is left out of the unbalanced faults, with a warning.
With ``sequence_results=True``, the column "note" of ``res_sgen_sc`` tells for each sgen which data are missing and what
is taken instead.
