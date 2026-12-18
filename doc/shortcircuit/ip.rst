Peak Short-Circuit Current
===============================

Current Calculation
---------------------------

The peak short-circuit current is calculated as:

.. math::

    \begin{bmatrix}
    i_{p, 1}  \\
    \vdots  \\
    i_{p, n}  \\
    \end{bmatrix}
    = \sqrt{2} \left(
    \begin{bmatrix}
    \kappa_{1}  \\
    \vdots  \\
    \kappa_{1}   \\
    \end{bmatrix}
    \begin{bmatrix}
    \underline{I}''_{kI, 1} \\
    \vdots  \\
    \underline{I}''_{kI, n} \\
    \end{bmatrix} +
    \begin{bmatrix}
    \underline{I}''_{kII, 1} \\
    \vdots  \\
    \underline{I}''_{kII, n} \\
    \end{bmatrix} \right)

where :math:`\kappa` is the peak factor.

.. _kappa:

Peak Factor :math:`\kappa`
-------------------------------

In radial networks, :math:`\kappa` is given as:

.. math::

    \kappa = 1.02 + 0.98 e^{-{3}{R/X}}
    
where :math:`R/X` is the R/X ratio of the equivalent short-circuit impedance :math:`Z_k` at the fault location.

In meshed networks, the standard defines three possibilities for the calculation of :math:`\kappa`:

- Method A: Uniform Ratio R/X
- Method B: R/X ratio at short-circuit location
- Method C: Equivalent frequency 

The user can chose between Methods B and C when running a short circuit calculation. Method C yields the most accurate results according to the standard and is therefore the default option.
Method A is only suited for estimated manual calculations with low accuracy and therefore not implemented in pandapower.

**Method C: Equivalent frequency**

For method C, the same formula for :math:`\kappa` is used as for radial grids. The R/X value that is inserted is however not the
one of :math:`Z_k`, but :math:`R_c/X_c \cdot f_c/f` of the impedance :math:`Z_c` at the fault location with every reactance taken to
:math:`f_c` = 20 Hz (24 Hz in a 60 Hz network) and the fictitious resistance :math:`R_{Gf}` for the generators.


**Method B: R/X Ratio at short-circuit location**

For method B, :math:`\kappa` is given as:

.. math::

    \kappa = [1.02 + 0.98 e^{-{3}{R/X}}] \cdot 1.15

   
while being limited with :math:`\kappa_{min} < \kappa < \kappa_{max}` depending on the voltage level:

.. |kmin| replace:: :math:`\kappa_{min}`
.. |kmax| replace:: :math:`\kappa_{max}`

+-------------+--------+--------+
|Voltage Level| |kmin| | |kmax| |
+=============+========+========+
| <= 1 kV     |        | 1.8    |
+-------------+  1.0   +--------+
| > 1 kV      |        | 2.0    |
+-------------+--------+--------+

kappa, and so :math:`i_p` and :math:`I_{th}`, is not computed (NaN) where the equivalent impedance it is taken from
(:math:`Z_c` at :math:`f_c` in method C, :math:`Z_k` at :math:`f` in method B and in radial networks) has a negative
resistance or a reactance of zero or less: the formula holds for neither. ``res_bus_sc.kappa_note`` says so.

.. _series_capacitors:

Series Capacitors
-------------------------------

A series capacitor is an ``impedance`` marked ``series_capacitor`` (True), with ``xft_pu`` < 0, ``rtf_pu`` =
``rft_pu`` and ``xtf_pu`` = ``xft_pu``, between buses of the same ``vn_kv``. Nothing else is one: a ``line`` or an
unmarked ``impedance`` of negative reactance (an equivalent, or a transformer written in pieces), and a negative star
leg of a ``trafo3w``, are scaled to :math:`f_c` as inductances. ``voltage_limiter`` (True) marks one equipped with a
voltage limiter in parallel.

IEC 60909-0:2016, 6.12: "The effect of series capacitors can be neglected in the calculation of short-circuit
currents, if they are equipped with voltage-limiting devices in parallel, acting if a short circuit occurs."
``calc_sc(limited_series_capacitors="neglected")`` takes those out of every calculation, their buses joined as by a
closed bus-bus switch, and the ``note`` of the buses of the connected part that holds one says that Ik'' can come
out low, since the limiter does not act in every fault. With "included", the default, they are computed as the
others.

An included series capacitor stays as :math:`R - jX_C` in :math:`I''_k` and every other result. The standard gives no
rule for it in :math:`\kappa`: its reactance at :math:`f_c` is :math:`-X_C f/f_c`, not :math:`-X_C f_c/f`, and a
network holding it can oscillate at a natural frequency of its own. So, for each fault:

- where the reactance of every series capacitor is below the reactance it sees from its terminals, with the sources
  and the fault shorted at :math:`f` (with several, where every natural frequency of that network is below
  :math:`f`), method C bypasses them in its network at :math:`f_c`, and method B and radial networks keep them in
  :math:`R_k/X_k`, as method b) reads it. ``kappa_note`` says which;
- where one is at or above it, the first peak is not that of a decaying aperiodic component, and :math:`\kappa` is
  not computed, with its ``kappa_note``.

A capacitor that leads only to a part without a source or the fault is in neither: it carries nothing in that fault.
With several capacitors, the reactance condition is that :math:`\mathrm{Im}(Z_p + Z_C)` be positive definite, with
:math:`Z_p` the port impedance matrix of the network without the capacitors at their independent voltages and
:math:`Z_C` theirs; it is computed from the bus impedance matrix the calculation already has.
