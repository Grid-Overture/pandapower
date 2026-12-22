Voltage Source Elements
================================

Voltage source elements are represented by their internal voltage source with an internal resistance :math:`Z_k`:

.. image:: bus_voltage.png
	:width: 8em
	:align: center
    
since the voltage source is moved to the fault location for with methodology of the equivalent voltage source, the bus elements
can be reduced to a single shunt impedance:
 
.. image:: bus_equivalent.png
	:width: 10em
	:align: center

The contribution of loads and shunts are negligible according to the standard and therefore neglected in the short-circuit calculation.
    
External Grid
-----------------

When calculating maximum short-circuit currents, the impedance of an external grid connection is given as:

.. math::

  z_{k, eg} =& \frac{c_{max}}{s\_sc\_max\_mva} \\[1em]
  x_{k, eg} =& \frac{z_{sg}}{\sqrt{1 + rx\_max^2}} \\[1em]
  r_{k, eg} =& rx\_max \cdot x_{sg} 
  
where :math:`rx\_max` and :math:`s\_sc\_max\_mva` are parameters in the ext_grid table and :math:`c_{max}` is the :ref:`voltage correction factor <c>` of the
external grid bus.

In case of minimal short-circuit currents, the impedance is calculated accordingly:

.. math::

  z_{k, eg} =& \frac{c_{min}}{s\_sc\_min\_mva} \\[1em]
  x_{k, eg} =& \frac{z_{sg}}{\sqrt{1 + rx\_min^2}} \\[1em]
  r_{k, eg} =& rx\_min \cdot x_{sg} 

Asynchronous Motor
-----------------------
Asynchronous motors can be considered by setting the type variable of an sgen element to "motor". The internal impedance is then calculated as:

.. math::

    Z_{k, m} = \frac{1}{k} \cdot \frac{vn\_kv^2 \cdot 1000}{sn\_kva} \\
    X_{k, m} = \frac{Z_{sg}}{\sqrt{1 + rx^2}} \\
    R_{k, m} = rx \cdot X_{sg}

where :math:`sn\_kva` is the rated power of the motor, :math:`k` is the ratio of nominal to short circuit current and :math:`rx` is the R/X ratio of the motor.
:math:`vn\_kv` is the rated voltage of the bus the motor is connected to.

    
Synchronous Generator
-----------------------
Synchronous generators are considered with the short-circuit impedance of:

.. math::
    \underline{Z}_{k, gen} = K_G \cdot (R''_d + jX''_d)

The short-circuit impedance is calculated as:

.. math::

    z_k = xdss  
    
The generator correction factor :math:`K_G` is given as:

.. math::

    K_G = \frac{V_{N, bus}}{V_{N, gen}} \cdot \frac{c_{max}}{1 + x_{dss} \cdot sin(\varphi)}
    
where :math:`V_{N, bus}` is the rated voltage of the bus the generator is connected to and :math:`V_{N, gen}` is the rated voltage of the 
generator which is defined by the parameter :math:`\text{sn\_kva}` in the gen table. The rated phasor angle :math:`\varphi` is given as:

.. math::

    \varphi = arcos(cos\_phi)

Each generator is corrected with its own :math:`K_G`, also when several generators are connected to the same bus.

where :math:`cos\_phi` is defined in the gen table.

In the negative sequence of the unbalanced faults, the short-circuit impedance is (IEC 60909-0:2016, 6.6.1, formula (19)):

.. math::
    \underline{Z}_{(2)k, gen} = K_G \cdot (r2\_ohm + j \cdot x2\_ohm)

with the same :math:`K_G`, whatever the negative-sequence reactance is. Where :code:`r2_ohm` is not given,
:code:`rdss_ohm` is taken, and where :code:`x2_ohm` is not given, the reactance of :code:`xdss_pu`; with
"sequence_results=True", the column "note" of res_gen_sc names what was taken from the positive sequence. Zero and infinite
values are taken as given: where either is infinite the generator is open in the negative sequence, and where both are
zero it holds its bus at no negative-sequence voltage. (A network saved as JSON does not keep an infinite value: it is
read as not given.) A generator with a negative value is left out of the unbalanced faults, as if out of service, with a
warning and a note; the three-phase fault keeps it.

When calculating minimum short-circuit currents, the correction factors are 1 in the positive, the negative and the zero
sequence: :math:`K_G`, and also :math:`K_S` and :math:`K_{SO}` of the power station units with and without an on-load tap changer
(IEC 60909-0:2016, 6.6.1, 6.7.1, 6.7.2 and 7.1.2). The parameters :math:`cos\_phi` and :math:`pg\_percent` are not needed there.

.. _power_station_unit_sc:

**Power station units**

In a power station unit, :math:`K_S` (with an on-load tap changer, :code:`oltc`) or :math:`K_{SO}` (without) corrects the
generator and its unit transformer as a whole, instead of :math:`K_G` and :math:`K_T` (IEC 60909-0:2016, 6.7). For a
three-phase or a line-to-line fault at the generator's terminals, the generator is corrected with :math:`K_{G,S}` or
:math:`K_{G,SO}` and the transformer is not (7.2.2 and 7.2.3).

A unit is a two-winding transformer in service, with its buses in service, and all the generators in service at its low-voltage
bus; buses joined by closed bus-bus switches count as one. A unit whose transformer is only switched off at its high-voltage side
is still one. Either of the two marks is enough:

- a generator there names the transformer in :code:`gen.power_station_trafo`, or
- the transformer is marked :code:`trafo.power_station_unit`, and no generator there names a transformer.

The standard gives the factors for one generator. Several generators of one unit take those of the equivalent generator, which
is not a rule of the standard:

.. math::

    S_{rG} = \sum_i S_{rG,i} \qquad
    x''_d = \frac{S_{rG}}{\sum_i S_{rG,i} / x''_{d,i}} \qquad
    sin(\varphi_{rG}) = \frac{\sum_i S_{rG,i} \cdot sin(\varphi_{rG,i})}{S_{rG}}

For a three-phase or a line-to-line fault at the terminals, each of them is corrected with its own :math:`K_{G,S}` or
:math:`K_{G,SO}`.

The marks form no unit, and :math:`K_G` and :math:`K_T` are applied apart, where

- the transformer named does not exist,
- the transformer named or marked is out of service, has its high-voltage bus out of service or is not joined to the generator's
  bus at its low-voltage side,
- the generators at the bus name different transformers, or generators at different buses name the same one,
- two transformers at the bus are marked and no generator names one of them,
- the generators have different :math:`vn\_kv`,
- for the maximum short-circuit currents, they have different :math:`pg\_percent` or one has no :math:`cos\_phi`, or
- the transformer has three windings.

A warning says so, and with :code:`sequence_results=True` the column :code:`note` of :code:`net.res_gen_sc`. A transformer
marked :code:`power_station_unit` with no synchronous generator at its low-voltage bus is the unit transformer of a wind power
station, without :math:`K_T` (6.8.1).


