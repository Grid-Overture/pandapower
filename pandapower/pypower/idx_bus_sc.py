# -*- coding: utf-8 -*-

# Copyright (c) 2016-2026 by University of Kassel and Fraunhofer Institute for Energy Economics
# and Energy System Technology (IEE), Kassel. All rights reserved.


# define the indices
from pandapower.pypower.idx_bus import bus_cols as start

R_EQUIV     = start + 0
X_EQUIV     = start + 1
KAPPA       = start + 2
M           = start + 3
C_MIN       = start + 4
C_MAX       = start + 5
IKSS1       = start + 6
IKSS2       = start + 7
IKCV        = start + 8
IP          = start + 9
IB          = start + 10
ITH         = start + 11
IK          = start + 12
R_EQUIV_OHM = start + 13
X_EQUIV_OHM = start + 14
K_G         = start + 15
K_SG        = start + 16
V_G         = start + 17
PS_TRAFO_IX = start + 18
GS_P        = start + 19
BS_P        = start + 20
GS_GEN      = start + 21
BS_GEN      = start + 22
SKSS        = start + 23

PHI_IKSS1_DEGREE = start + 24
PHI_IKSS2_DEGREE = start + 25
PHI_IKCV_DEGREE  = start + 26

# symmetrical components of the current into the fault (kA, degrees), referred to the equivalent
# voltage source c Un / sqrt(3) of phase a at the faulted bus, and why a fault is not computed or
# solved otherwise (SC_NOTE, a code of results.SC_NOTES)
IKSS_SEQ0            = start + 27
PHI_IKSS_SEQ0_DEGREE = start + 28
IKSS_SEQ1            = start + 29
PHI_IKSS_SEQ1_DEGREE = start + 30
IKSS_SEQ2            = start + 31
PHI_IKSS_SEQ2_DEGREE = start + 32
SC_NOTE              = start + 33

# kappa method C: the admittance to earth at the equivalent frequency fc of the bus's elements other
# than generators (theirs is GS_P, BS_P at the network frequency)
GS_C = start + 34
BS_C = start + 35

# what earths the part of the zero-sequence network a faulted bus is in (impedance.EQUIPMENT,
# impedance.LINE_CAPACITANCE), in the zero-sequence ppc
EARTH_PATH = start + 36

# the generators of a power station unit in a fault at its generator bus, each corrected with its own K_G,S or
# K_G,SO: what GS, BS and GS_P, BS_P hold of them there
GS_IN = start + 37
BS_IN = start + 38
GS_P_IN = start + 39
BS_P_IN = start + 40

# the R/X kappa is computed from at a faulted bus, and its X: Rk/Xk and Xk (method B, topology "radial"), or
# Rc/Xc * fc/f and Xc (method C); NaN where kappa is given (an sgen's)
RX_KAPPA = start + 41
X_KAPPA = start + 42

# the factor n of the thermal equivalent short-circuit current (IEC 60909-0:2016, annex A), of I''k / Ik
N = start + 43

# the part of GS, BS that is the power before the fault of the loads and sgen (use_pre_fault_voltage), which feeds no
# fault
GS_L = start + 44
BS_L = start + 45

# the negative sequence: what GS_GEN, BS_GEN and GS_IN, BS_IN hold, of the generators' Z(2), and Z(2) at a faulted bus
# (per unit, the fault impedance in, as R_EQUIV and X_EQUIV)
GS_GEN2 = start + 46
BS_GEN2 = start + 47
GS_IN2 = start + 48
BS_IN2 = start + 49
R_EQUIV2 = start + 50
X_EQUIV2 = start + 51

# the part of GS, BS that is the doubly fed asynchronous sgen of the bus, and the kappa their manufacturers give,
# of a fault they alone feed
GS_WD = start + 52
BS_WD = start + 53
KAPPA_WD = start + 54

# the magnitude of the phasor sum of the current sources' currents into a fault (angle PHI_IKSS2_DEGREE), that of
# the branch currents; IKSS2 is the sum of their magnitudes where formula (34) gives it
IKSS2_PHASOR = start + 55

# what the negative-sequence network adds to GS, BS for the sgen of the bus: their Y(2) - Y(1)
GS_SGEN2 = start + 56
BS_SGEN2 = start + 57

# by how much the current sources raise the voltage of the equivalent source at a faulted bus, relative to it, and so
# every current of an unbalanced fault: sum(Z(1)ij I(1)skj) / (c Un / sqrt(3)) (currents._current_source_current)
SOURCE_RISE = start + 58

bus_cols_sc = 59
