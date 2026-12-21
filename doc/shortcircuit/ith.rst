Thermal Short-Circuit Current
==================================

Current Calculation
---------------------------

The equivalent thermal current is calculated as:

.. math::

    \begin{bmatrix}
    \underline{I}_{th, 1} \\
    \vdots  \\
    \underline{I}_{th, n} \\
    \end{bmatrix} =   
    \begin{bmatrix}
    \sqrt{m_1 + n_1} \\
    \vdots  \\
    \sqrt{m_n + n_n} \\
    \end{bmatrix}
    \begin{bmatrix}
    \underline{I}''_{k, 1} \\
    \vdots  \\
    \underline{I}''_{k, n} \\
    \end{bmatrix}

where m and n represent the dc and ac part of the thermal load.

Correction Factors m and n
----------------------------

For short-circuit currents far from synchronous generators, the factors are given as:

.. math::

    n = 1
    m = \frac{1}{2 \cdot f \cdot T_k \cdot ln(\kappa - 1)} [e^{4 \cdot f \cdot T_k \cdot ln(\kappa - 1)} - 1]
    
where :math:`\kappa` is the peak factor defined :ref:`here <kappa>`, :math:`f` is the network frequency net.f_hz and :math:`T_k` is the duration of the short-circuit current that can be defined as a parameter when
running the short-circuit calculation.

With "ik=True" in a three-phase fault, n is that of annex A of IEC 60909-0:2016 (Figure 19), from the ratio
:math:`I''_k / I_k` of the faulted bus and :math:`T_k`, :ref:`the steady-state current <ib_ik>` computed with it:

.. math::

    n = \frac{1}{(I''_k / I_k)^2} \left[ 1 + \frac{T'_d}{20 T_k} \left(1 - e^{-20 T_k / T'_d}\right)
        \left(\frac{I''_k}{I_k} - \frac{I'_k}{I_k}\right)^2
        + \frac{T'_d}{2 T_k} \left(1 - e^{-2 T_k / T'_d}\right) \left(\frac{I'_k}{I_k} - 1\right)^2
        + \frac{T'_d}{5 T_k} \left(1 - e^{-10 T_k / T'_d}\right) \left(\frac{I''_k}{I_k} - \frac{I'_k}{I_k}\right)
        + \frac{2 T'_d}{T_k} \left(1 - e^{-T_k / T'_d}\right) \left(\frac{I'_k}{I_k} - 1\right)
        + \frac{T'_d}{5.5 T_k} \left(1 - e^{-11 T_k / T'_d}\right) \left(\frac{I''_k}{I_k} - \frac{I'_k}{I_k}\right)
        \left(\frac{I'_k}{I_k} - 1\right) \right]

with :math:`\frac{I'_k}{I_k} = \frac{I''_k / I_k}{0.88 + 0.17 I''_k / I_k}` and :math:`T'_d = \frac{3.1 s}{I'_k / I_k}`,
the fourth term without a square as in IEC 60909-0:2001 and IEC 60909-0:2026 (B.2), and n = 1 for
:math:`1 \leq I''_k / I_k \leq 1.25` (IEC 60909-0:2026, (B.5)). Where :math:`I_k` is not computed (NaN), n is 1;
where it is 0 (a terminal-fed static exciter at its terminals), Ith is not computed and one log warning names the
buses. The branch results take the n of the faulted bus. Without "ik", n is 1.
