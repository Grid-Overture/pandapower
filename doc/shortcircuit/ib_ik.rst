.. _ib_ik:

Breaking and Steady-State Short-Circuit Currents
=================================================

With the equivalent voltage source at the short-circuit location, the bus results give the symmetrical
short-circuit breaking current Ib (IEC 60909-0:2016, clause 9) in "ib_ka" with "ib=True", and the steady-state
short-circuit current Ik (clause 11) in "ik_ka" with "ik=True":

.. code:: python

    calc_sc(net, case="max", ib=True, ik=True, tmin_s=0.1)

"tmin_s" is the minimum time delay tmin in seconds, at least 0.02 s; it is needed with "ib", and with "ik" in a
three-phase fault of case "max". Ib is the breaking current of the maximum short-circuit current, so "ib" needs
case "max". Neither option is implemented with "use_pre_fault_voltage=True".

In the unbalanced faults (fault "2ph", "2ph-e" and "1ph"), Ib = Ik = I''k (Formulas (78) to (80) and (92) to (95)).

Single-fed and multiple single-fed faults
-----------------------------------------

A three-phase fault is single-fed, or multiple single-fed, where every part of the network without the faulted bus
holds one source at most; the sources at the faulted bus count apart. A source is the generators outside power
station units at one bus, one power station unit, the motors at one bus, the asynchronous wind units at one bus or the
feeders (ext_grid, ward, xward) at one bus. Each part feeds the fault with the current of its branches into the
faulted bus, and:

.. math::

    I_b = \left| \sum_i \mu_i q_i \underline{I}''_{k,i} \right| \qquad
    I_k = \left| \sum_i \frac{I_{k,i}}{I''_{k,i}} \underline{I}''_{k,i} \right|

The standard adds the parts' magnitudes (Formulas (74) and (88)); here they are added as phasors, as I''k is, so that
Ib = Ik = I''k where every factor is 1 (a fault far from generators and motors).

- **Synchronous generators** (Formula (67)): :math:`\mu = 0.84 + 0.26 e^{-0.26 I''_{kG}/I_{rG}}` for tmin = 0.02 s,
  :math:`0.71 + 0.51 e^{-0.30 I''_{kG}/I_{rG}}` for 0.05 s, :math:`0.62 + 0.72 e^{-0.32 I''_{kG}/I_{rG}}` for 0.1 s and
  :math:`0.56 + 0.94 e^{-0.38 I''_{kG}/I_{rG}}` from 0.25 s on, linearly between them, and µ = 1 where
  :math:`I''_{kG}/I_{rG} \leq 2`. A power station unit's partial current at its high-voltage side is transferred by the
  rated transformation ratio to the generator's terminals. A low-voltage generator has no µ after 0.1 s.
- **Static exciters:** with "static_exciter" True, µ is that of Formula (67) only below 0.25 s and with
  "rotor_type" "turbo_series1" (a maximum excitation of 1.3 times the rated one, below the 1.6 of 9.1.1), and 1
  otherwise.
- **Asynchronous motors** (Formulas (68), (69)): µq, with
  :math:`q = 1.03 + 0.12 \ln m` for 0.02 s, :math:`0.79 + 0.12 \ln m` for 0.05 s, :math:`0.57 + 0.12 \ln m` for 0.1 s
  and :math:`0.26 + 0.10 \ln m` from 0.25 s on, at most 1, m the rated power per pair of poles in MW
  (pn_mech_mw / pole_pairs). Where µ = 1, µq = 1.
- **Asynchronous wind units** (sgen with generator_type "async"): µ of Formula (67).
- **Feeders:** 1.

For Ik:

- **Synchronous generators:** :math:`I_{kmax} = \lambda_{max} I_{rG}` (Formula (83)), with
  :math:`\lambda_{max} = \min\left(u_{fmax} \frac{\sqrt{1 + x_{dsat}^2 + 2 x_{dsat} \sin\varphi_{rG}}}{x_{dsat} - x''_d +
  (1 + x''_d \sin\varphi_{rG}) I_{rG} / I''_{kG}}, \frac{I''_{kG}}{I_{rG}}\right)` (IEC TR 60909-1:2002, Formula (88)),
  :math:`u_{fmax}` 1.3 ("turbo_series1"), 1.6 ("turbo_series2", "salient_pole1") or 2.0 ("salient_pole2");
  :math:`I_{kmin} = \lambda_{min} I_{rG}` (Formula (84)), with
  :math:`\lambda_{min} = 1 / (x_{dsat} - x''_d + (1 + x''_d \sin\varphi_{rG}) I_{rG} / I''_{kG})`, constant no-load
  excitation, :math:`x_{dsat}` 2.0 for a cylindrical rotor and 1.0 for a salient-pole one, the values that match the
  single :math:`\lambda_{min}` curves of Figures 15 and 16. A power station unit's :math:`I_{rG}` is transferred to its
  high-voltage side (Formula (89)). A generator with compound excitation ("ikp_ka") takes Formula (85) in case "min",
  its reactance :math:`X_{dP} = U_{rG} / (\sqrt{3} I_{kP})` (86).
- **Static exciters:** a generator with "static_exciter" True gives no Ik at its terminals, and the curves behind an
  impedance or at its unit's high-voltage side (11.2.1.1).
- **Asynchronous machines:** 0 (11.2.2). **Feeders:** :math:`I_k = I''_k` (Formula (87)).

Multiple-fed faults
-------------------

Ib by Formula (77), as printed in IEC 60909-0:2016, with phasors and complex impedances:

.. math::

    I_b = \left| \underline{I}''_k - \sum_i \frac{\Delta \underline{U}_i}{c U_n / \sqrt{3}} (1 - \mu_i q_i)
    \underline{I}''_{k,i} \right|

:math:`\Delta \underline{U}_i` the voltage change at the bus of machine i, and at a power station unit's high-voltage
side (:math:`\underline{Z}_{SK} \underline{I}''_{kS}`). :math:`I_{kmax} = I_{bM0}`, Ib without the asynchronous motors
and wind units (Formula (90)), and :math:`I_{kmin} = I''_{kmin}` (Formula (91)).

IEC TR 60909-4:2021, Table 22, prints the results of the 2001 edition's rules (each power station unit through its
generator, the voltage changes by reactances, and :math:`I_k = I''_{kM0}`), so its Ib and Ik differ from these at the
buses fed by more than one source.

Data and missing data
---------------------

The generators take "xdsat_pu", "rotor_type", "ikp_ka" (only for compound excitation) and "static_exciter", and the
motors "pole_pairs". Where a value the result needs is missing, Ib or Ik is NaN at that fault, and one log warning per
calculation names the elements and what they lack: "static_exciter" is needed for Ib only where
:math:`I''_{kG}/I_{rG} > 2` and the generator is not "turbo_series1" with tmin below 0.25 s, and for Ik at its
terminals. In case "max", Ib and Ik are not computed in a part of the network with a doubly fed or full size
converter unit (sgen), named in one warning.
