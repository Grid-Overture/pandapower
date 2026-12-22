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

The ``kappa`` of a doubly fed asynchronous ``sgen`` ("async_doubly_fed"), given by its manufacturer, is a datum of its
impedance (IEC 60909-0:2016, formula (28)). It is the :math:`\kappa` of a fault only at the bus of such units, where they
alone feed it; the standard gives no formula for that case.

**Method C: Equivalent frequency**

For method C, the same formula for :math:`\kappa` is used as for radial grids. The R/X value that is inserted is however not the
one of :math:`Z_k`, but :math:`R_c/X_c \cdot f_c/f` of the impedance :math:`Z_c` at the fault location with every reactance taken to
:math:`f_c` = 20 Hz (24 Hz in a 60 Hz network) and the fictitious resistance :math:`R_{Gf}` for the generators.


**Method B: R/X Ratio at short-circuit location**

For method B, :math:`\kappa` is given as:

.. math::

    \kappa = [1.02 + 0.98 e^{-{3}{R/X}}] \cdot 1.15

where :math:`R/X` is that of :math:`Z_k` and the product is limited to :math:`\kappa_{max}` depending on the voltage level:

.. |kmax| replace:: :math:`\kappa_{max}`

+-------------+--------+
|Voltage Level| |kmax| |
+=============+========+
| <= 1 kV     | 1.8    |
+-------------+--------+
| > 1 kV      | 2.0    |
+-------------+--------+

The factor 1.15 is not always applied. IEC 60909-0:2016, 8.1.2 b): "As long as R/X remains smaller than 0,3 in all
branches which carry a short-circuit current, it is not necessary to use the factor 1,15." With ``topology="meshed"``
it is applied at every bus. With ``topology="auto"`` it is applied at a bus fed over more than one branch, one of them at least
with :math:`R/X \geq 0.3`. A branch is everything in series between two nodes where the current of the fault divides, the
faulted bus being one of them; the sources of a bus count as one impedance (a ``ward`` or ``xward`` is one, the loads and
``sgen`` power of ``use_pre_fault_voltage=True`` are not), and the three windings of a
``trafo3w`` by pairs. Without the factor, :math:`\kappa` is the formula of radial networks, with no limit.

A product at the limit of 2.0 is a direct current that does not decay: :math:`I_{th}` has there m = 2.

The formula is applied to whatever :math:`R/X` the network gives. Where it is negative, a series capacitor or another
negative reactance beyond the inductances, :math:`\kappa` exceeds 2 (with method B's factor up to its limit), and is inf where its
value is beyond float64; :math:`I_{th}` takes the factor m of IEC 60909-0:2016, Annex A, on that :math:`\kappa`. Where
:math:`X` is 0, :math:`R/X` has no value and neither have :math:`\kappa`, :math:`i_p` and :math:`I_{th}` (NaN). One
warning in the log names the buses where the formula gives above 2 or :math:`X` is 0 or below, with :math:`\kappa`
and :math:`R/X`.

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
closed bus-bus switch. With "included", the default, they are computed as the others.

An included series capacitor is :math:`R - jX_C` in :math:`I''_k` and every other result. In method C's network at
:math:`f_c` its reactance is that of a capacitor there, :math:`-X_C f/f_c`, where an inductance's is taken to
:math:`X f_c/f`. :math:`\kappa` is then the formula above on the :math:`R/X` that results, also where it is negative
(see the peak factor).
