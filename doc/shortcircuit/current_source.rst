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
``current_angle_degree`` of the sgen table gives their angles: they are then added as phasors, as in the other faults
and with ``use_pre_fault_voltage=True``. The branch currents are always those of the phasors, with the default
angles above where none are given.
