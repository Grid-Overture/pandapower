Branch Elements
=================

Branches are represented by a single short circuit impedance:

.. image:: branch2.png
	:width: 15em
	:align: center
    
Shunt admittances are neglected for all branch elements. 

Line
-----------------------

.. math::
   :nowrap:

   \begin{align*}
    \underline{R}_k &= r\_ohm\_per\_km \cdot \frac{length\_km}{parallel} \cdot K_L\\
    \underline{X}_k &= x\_ohm\_per\_km \cdot \frac{length\_km}{parallel} 
   \end{align*}
   
where the correction factor for the short-circuit resistance  :math:`K_L` is defined as:

.. math::

  K_L=\left\{
  \begin{array}{@{}ll@{}}
            1 & \text{ for maximum short-circuit calculations} \\
            1 + 0.04 K^{-1} (endtemp\_degree - 20°C) & \text{ for minimum short-circuit calculations} 
  \end{array}\right.

The end temperature in degree after a fault has to be defined with the parameter endtemp\_degree in the line table.

Two-Winding Transformer
-------------------------

The short-circuit impedance is calculated as:

.. math::
   :nowrap:

   \begin{align*}
   z_k &= \frac{vk\_percent}{100} \cdot \frac{1000}{sn\_kva} \cdot K_T \\
   r_k &= \frac{vkr\_percent}{100} \cdot \frac{1000}{sn\_kva} \cdot K_T \\
   x_k &= \sqrt{z^2 - r^2} \\
   \end{align*}    

where the correction factor :math:`K_T` is defined in the standard as:

.. math::

    K_{T} = 0.95 \frac{c_{max}}{1 + 0.6 x_T}

where :math:`c_{max}` is the :ref:`voltage correction factor <c>` on the low voltage side of the transformer and :math:`x_T` is the transformer impedance relative to the
rated values of the transformer.

The ratio of the transformer is considered to be the nominal ratio, the tap changer positions are not considered according to the standard.
When the superposition method is used, the impedance correction factor is not applied to transformers.

In the zero sequence, the transformer is its T model: the leakage (vk0_percent, vkr0_percent) split into a high- and a
low-voltage leg by si0_hv_partial, the magnetising leg (mag0_percent, mag0_rx) from the star point of the T to earth,
and the neutral impedance of each earthed winding, three times, in series with its own leg. The correction factor
:math:`K_T` (or :math:`K_S`, :math:`K_{SO}` in a power station unit) corrects the leakage and not the neutral
impedances (IEC 60909-0:2016, 6.3.3). The standard does not say whether it corrects the magnetising leg:
``calc_sc(trafo_zero_mag_correction=True)`` does so, and by default that leg has no factor. The T is reduced by the
connection of each winding, in both transformer models: an earthed star connects its leg to its bus, a delta closes its
leg to earth inside the transformer, an unearthed star leaves its leg open. Seen from the earthed star of a Dyn or a
YNd, the zero-sequence impedance is the star's leg in series with the delta's leg and the magnetising leg in parallel;
of a Yyn or a YNy, a part of the leakage in series with the magnetising leg. That part is arbitrary (IEC 60076-8:1997,
4.3), and ``trafo_zero_leakage`` chooses it: "whole", the default, all the leakage, whatever si0_hv_partial; "split",
the star's leg by si0_hv_partial; "bounds", none in the maximum case and all of it in the minimum one.

Three-Winding Transformer
--------------------------
Three Winding Transformers are modelled by three two-winding transformers:

.. image:: branch3.png
	:width: 15em
	:alt: alternate Text
	:align: center

The conversion from one two to three two winding transformer parameter is described :ref:`here<trafo3w_model>`.
    
For the short-circuit calculation, the loss parameters are neglected and the transformer correction factor is
applied for the equivalent two-winding transformers as follows:

.. math::
   :nowrap:

   \begin{align*}
    v'_{k, t1} &= \frac{1}{2} (v'_{k, h} \cdot K_{T, h} + v'_{k, l} \cdot K_{T, l} - v'_{k, m} \cdot K_{T, m}) \\
    v'_{k, t2} &= \frac{1}{2} (v'_{k, m} \cdot K_{T, m} + v'_{k, h} \cdot K_{T, h} - v'_{k, l} \cdot K_{T, l}) \\
    v'_{k, t3} &= \frac{1}{2} (v'_{k, m} \cdot K_{T, m} + v'_{k, l} \cdot K_{T, l} - v'_{k, h} \cdot K_{T, h})
    \end{align*}
    
Note that the correction factor has to be applied to the transformers before the wye-delta and not on the resulting 
two-winding transformers. 


Impedance
--------------------------
The impedance element is a generic element that is not described in the standard. It is considered in the short-circuit calculation just as in the power flow as described :ref:`here <impedance_model>`.



