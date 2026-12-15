=============
Motor
=============

Create Function
=====================

.. autofunction:: pandapower.create.create_motor

Input Parameters
=====================

*net.motor*

.. tabularcolumns:: |p{0.10\linewidth}|p{0.10\linewidth}|p{0.25\linewidth}|p{0.40\linewidth}|

.. csv-table::
   :file: motor_par.csv
   :delim: ;
   :widths: 10, 10, 25, 40

\*necessary for executing a power flow calculation.

Electric Model
=================

.. math::
    P_{motor, n} &= \frac{pn\_mech\_mw}{\mathit{efficiency}\_percent/100} \\
    P_{motor} &= P_{motor, n} * (loading\_percent / 100) * scaling \\
    S_{motor} &= \frac{P_{motor}}{cos\_phi} \\
    Q_{motor} &= \sqrt{S_{motor}^2 - P_{motor}^2}


Result Parameters
==========================    
*net.res_motor*

.. tabularcolumns:: |p{0.10\linewidth}|p{0.10\linewidth}|p{0.45\linewidth}|
.. csv-table:: 
   :file: motor_res.csv
   :delim: ;
   :widths: 10, 10, 45
   
The power values in the net.res_motor table are equivalent to :math:`P_{motor}` and :math:`Q_{motor}`.

*net.res_motor_sc*

With ``calc_sc(sequence_results=True)``, the short-circuit (SC) results of each motor, for the fault at its bus (NaN in
case "min", which leaves the motors out):

.. tabularcolumns:: |p{0.15\linewidth}|p{0.10\linewidth}|p{0.55\linewidth}|
.. csv-table::
    :file: motor_res_sc.csv
    :delim: ;
    :widths: 15, 10, 55
