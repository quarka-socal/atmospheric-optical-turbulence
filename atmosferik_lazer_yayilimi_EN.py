# -*- coding: utf-8 -*-
"""
Atmospheric Laser Propagation — Target-Plane Power Density Analysis (Rev. 3.2)
==============================================================================

PURPOSE
    For an M² > 1 laser beam on a horizontal path through homogeneous turbulence, computes the
    spot sizes, the mean power density, the irradiance scintillation and the instantaneous
    "hot-spot" value in the target plane, for CW and PWM drive. It also gives the coherence
    (r0, ρ0) and adaptive optics (f_G, τ0, θ0) parameters for plane and spherical waves and the
    tracking parameters (beam wander, tracked peak).

REFERENCES (equation numbers are in "chapter.equation" form)
    [AP]  L. C. Andrews, R. L. Phillips, "Laser Beam Propagation through Random
          Media", 2nd ed., SPIE Press, 2005.
    [FH]  A. A. Farid, S. Hranilovic, "Outage capacity optimization for free-space
          optical links with pointing errors", J. Lightwave Technol. 25(7), 2007.
    [FR]  D. L. Fried, "Optical resolution through a randomly inhomogeneous medium for
          very long and very short exposures", J. Opt. Soc. Am. 56(10), 1966.
    [GW]  D. P. Greenwood, "Bandwidth specification for adaptive optics systems",
          J. Opt. Soc. Am. 67(3), 1977.
    [ISO] ISO 11146: second-moment (D4σ) beam radius and M².

MODEL CHAIN (details of each step in the corresponding function)
    1. Free space   : W_fs² = W0²·[1 + ((L − z0)/z_R)²],  z_R = π·W0²/(M²·λ)       [ISO]
    2. Turbulence   : W_LT² = W_fs² + W_turb²,  W_turb² = 1.63·σ_R^(12/5)·2L/k       [AP 7.45, 16.68]
    3. Jitter       : W_top² = W_LT² + 2·(σ_r·L)²    (σ_r: total radial RMS)        [Gaussian convolution]
    4. Power        : P = P0·T_1km^(L/1000)                                         [Beer–Lambert]
    5. Scintillation: GSM effective parameters (N_S = M⁴)                           [AP 16.61–16.62]
                      Kolmogorov: σ_B² (exact ₂F₁) → log-variances                  [AP 16.64–16.65]
                      Inner/outer scale: σ_G² exact integral, modified spectrum     [AP 8.17, 3.22]
                                         + large/small scale, Θ→Θ_ed, Λ→Λ_ed        [AP 9.106–9.112]
                      Validity    : receiver plane, 1−c ≤ Θ_ed ≤ c, Λ_ed ≤ c·M², c = 1.207; else NaN [Assumption 7]
    6. Hot spot     : I = I_LT,0 · h_p · h_a ;  h_a ~ gamma-gamma(α, β)             [AP 9.134–9.138]
                      h_p = exp(−2r²/W_LT²),  r ~ Rayleigh                          [FH]
                      radial component: α(r) = 1/(1/α + σ²_I,r(r))                  [AP 9.88, 9.113, 12.80]
                      I_hot: P(I > I_hot) = p
    7. Coherence, AO: wave structure function D(ρ), plane/spherical, with inner scale [AP 6.58, 6.67; App. III]
                      ρ0: D(ρ0) = 2,  r0: D(r0) = 6.88 rad²                          [AP p. 193; FR]
                      f_G = 0.427·V/r0,  τ0 = 0.314·r0/V,  θ0 = 0.314·r0,sp/L         [GW; AP 14.37–14.39]
    8. Tracking (FSM): ⟨r_c²⟩ all regimes (upper) and full diffractive filter (lower) [AP 7.62–7.63]
                      W_ST² = W_LT² − ⟨r_c²⟩,  I_ST = 2P/(π·W_ST²)                    [AP 6.87]

UNIT ANALYSIS (internally entirely SI: m, W, s, rad; cm and W/cm² in the report)
    k       = 2π/λ                        [m⁻¹]
    σ_R²    = 1.23·Cn²·k^(7/6)·L^(11/6)   [m^(−2/3)]·[m^(−7/6)]·[m^(11/6)] = [1]
    z_R     = π·W0²/(M²·λ)                [m²]/[m] = [m]
    W_turb² = 1.63·σ_R^(12/5)·2L/k        [1]·[m]/[m⁻¹] = [m²]
    Λ0      = 2L/(k·W²)                   [m]/([m⁻¹]·[m²]) = [1]
    Q_l     = 10.89·L/(k·l0²),  Q0 = 64π²·L/(k·L0²)            [1]
    β_p     = W_LT²/(2·σ_r²·L²)           [m²]/([rad²]·[m²]) = [1]
    I       = 2P/(π·W²)                   [W]/[m²]  (×1e-4 in the report → W/cm²)
    τ_c     = ρ/V                         [m]/[m/s] = [s];   H = I·t_on  [J/m²]
    D(ρ)    = 8π²k²L·∫κ·Φn·[1 − J0] dκ    [m⁻²]·[m]·([m⁻¹]·[m³]·[m⁻¹]) = [1] (rad²)
    f_G     = 0.427·V/r0                  [m/s]/[m] = [s⁻¹];   τ0 = 0.314·r0/V  [s];   θ0 = 0.314·r0/L  [rad]
    ⟨r_c²⟩  = 7.25·Cn²·L³·W^(−1/3)        [m^(−2/3)]·[m³]·[m^(−1/3)] = [m²]
    Programmatic check: the "dimensional scaling" test in dogrulama_testleri().

USAGE
    1) Change the inputs in the "INPUTS" block at the end of the file and run:
           python atmosferik_lazer_yayilimi.py        (in Jupyter: %run atmosferik_lazer_yayilimi.py)
    2) Or import the module and pass the inputs directly:
           import atmosferik_lazer_yayilimi as m
           m.main(m.Girdiler(W0=3e-3, z0=-20.0, pwm_D=0.2, pwm_f=2000.0))
       Note: CLASS attribute assignments such as Girdiler.W0 = ... have no effect (dataclass defaults are
       fixed at definition); always create a new Girdiler(...) object. After editing the file, Jupyter
       needs importlib.reload(m) because of the import cache.
    python atmosferik_lazer_yayilimi.py --test   → verification tests (with fixed reference inputs)

VERSION NOTE — Rev. 3.2 (numerical robustness; model, formulas and assumptions as in Rev. 3.1)
    Four quantities that Rev. 3.1 computed as the difference of two nearly equal numbers were rewritten in
    cancellation-free forms; a check was added to the hot-spot grouping:
    • isin_gezinmesi: the difference W^(−1/3) − (W² + κ0⁻²)^(−1/6) lost digits when the beam was much larger than
      the outer scale; when the beam grew more than a thousandfold along the path, the QUADPACK extrapolation also
      broke down (the integral came out negative: "math domain error"). Now a cancellation-free kernel; if QUADPACK
      does not converge, a fallback path in the variable s = 1 − ξ with scale breakpoints (test 17).
    • yapi_fonksiyonu: 1 − ₁F₁(s; 1; −x) at small x → bir_eksi_hyp1f1 (the IntegrationWarning of Rev. 3.1; test 18).
    • sigma_G2_kesin: the difference p^(−s) − Re((p + ia)^(−s)) at Q_l ≪ 1 (test 19).
    • log_varyanslar_ic_dis_olcek: the difference σ²_lnX = F(η_X) − F(η_X·Q0/(η_X + Q0)) at Q0 ≫ η_X (test 19).
    • sicak_nokta_carpani: a check was added to the shortcut that lumps the ln h_p < −4 cells into one α group. With
      jitter much larger than the beam and large p (roughly β_p ≲ p; e.g. β_p ≲ 0.006 at p = 10⁻²) the quantile fell
      into this group and q was up to 98% too low (non-conservative). Now, if an upper bound on the group's contribution
      to the quantile exceeds 10⁻⁴·p, the calculation is repeated without it (test 21). In 240 random parameter sets
      (β_p 10⁻³–300, p 10⁻²–10⁻⁶): error −88% … +2.3% → −1.7% … +2.1%; in 220 the check passes, result bit-identical.
    In addition, hesapla() no longer stops when the hot-spot quantile falls outside the FFT grid: that model's hot spot
    becomes NaN and a warning is issued (as outside the validity box; test 20). In Rev. 3.1 this RuntimeError stopped
    main()'s whole report and plots; it happened in 12 of 2 400 random calls. The condition is roughly β_p ≲ p/30:
    jitter so much larger than the beam that the beam rarely falls on the aim point and q is practically zero (< e⁻³⁰).
    Effect — 800 random input sets, 2 400 hesapla() calls (λ 0.3–12 µm, M² 1–100, W0 0.1–200 mm,
    Cn² 0 and 10⁻²⁰–10⁻⁹, L 1 m–50 km); reference: 50-digit mpmath integral:
      ⟨r_c²⟩       Rev. 3.1 was wrong in 81 calls: relative error > 10⁻⁸ in 75 (25–93% in 11); in 6 the integral came
                   out negative and the calculation stopped with "math domain error". Error of Rev. 3.2 ≤ 9·10⁻¹².
      IntegrationWarning count 376 → 0.
      σ²_lnX, σ_G², ρ0/r0: relative corrections of at most 6·10⁻⁵, 10⁻⁸, 1.3·10⁻¹⁰; the larger ones only in very weak
                   fluctuations with σ²_lnX ≲ 10⁻⁶ (no practical effect).
      Hot spot     In 16 calls (32 values; β_p 0.0004–0.45, p 0.001–0.3) the single-group check triggered the second
                   pass and q changed by > 10⁻⁴. All are corrections: vs. the ungrouped semi-analytic quantile, the error
                   was up to −82% in Rev. 3.1 and is ≤ 0.4% in Rev. 3.2. The other changes in q are ≤ 6·10⁻⁵; small
                   corrections in σ_X² can move a radial group boundary (within the algorithm's own step amplitude). The
                   12 calls that Rev. 3.1 stopped with a RuntimeError now complete with NaN and a warning.
      All other outputs are bit-for-bit identical. The printed tables of the default inputs, the PWM example and two
      scenarios with W0 = 1 mm, Cn² = 10⁻¹² (1 015 cells) are identical character for character. The run time is
      unchanged for ordinary inputs; the second pass runs only for β_p ≪ 1, where the hot spot takes 2–3 times longer.
    The accuracy note of sicak_nokta_carpani was corrected with measured values; the radial group ratio was moved to
    the constant SICAK_GRUP_ORANI (same value, 1.10).
"""

import math
import os
import warnings
from dataclasses import dataclass, replace

import numpy as np
from scipy import integrate, optimize
from scipy.special import gammainc, hyp1f1, hyp2f1, polygamma


VARSAYIMLAR = """\
 1. Horizontal path; Cn², l0, L0 and crosswind are constant along the path (homogeneous, isotropic turbulence).
 2. Circular beam (M²x = M²y). W0, z0 and M² are ISO 11146 (D4σ) measurements of the collimator OUTPUT beam;
    P0 is the CW power measured at the output. Aperture clipping is included in these measurements.
 3. A Gaussian profile is assumed at the target; peak = 2P/(πW²). M² alone does not determine the profile
    shape (e.g. the LG01 ring has M² = 2 but an empty axis); confirm with a profile measurement.
 4. The M² > 1 beam is represented as a partially coherent Gaussian Schell-model beam (N_S = M⁴). This representation
    and the source-aperture averaging in the scintillation hold only under the "slow detector" condition: source
    coherence time ≪ detection/exposure time ≪ atmospheric time (AP p. 680). M² > 1 must come from mutually incoherent
    modes (multimode / multi-emitter source); M² > 1 from static aberration is coherent. Compared with the coherent case
    (N_S = 1), σ_I² differs by < 4% at ≥ 1 km and 14–56% at 100–500 m in the default scenario (bagimsiz_dogrulama.py C1).
 5. Spot broadening is computed with the Gaussian approximation (AP 7.45, Kolmogorov); the effect of l0 and L0 on the
    spot size is neglected. Relative to the full EHF integral (AP 7.38, modified spectrum), their combined effect on
    the peak density is −5%…+3% in the default scenario (test 10, bagimsiz_dogrulama.py B); check for other inputs.
 6. The inner-scale scintillation model (AP 9.106–9.112) is given for a coherent beam; here it is formally extended
    to GSM via Θ_ed, Λ_ed (not in the book). The weak-fluctuation component σ_G² is computed exactly from the AP (8.17)
    integral with the modified spectrum (AP 3.22, κ0 = 0) instead of the AP (9.104) approximation, which deviates by 13%
    to 7 times for Λ ≳ 0.5 and Q_l ≲ 10. The model does not converge to Kolmogorov as l0 → 0, L0 → ∞. In strong
    fluctuations the σ_R²·Q_l^(1/6) term in η_X drives σ²_lnX to zero (Kolmogorov is the reference if ρ0,pl/l0 > 1.5–2).
    In weak fluctuations σ²_lnX sees the beam only through Θ (σ_G² also depends on Λ), so σ_I² does not reduce to the
    first-order value σ_G²: σ_I²/σ_G² = 1.27–1.71 at 50–500 m in the default scenario; even with l0 = 1 µm, L0 = 10⁸ m it
    is 27% above Kolmogorov at 100 m. Here σ_G² is the reference. Kolmogorov and l0,L0 results form an uncertainty range.
 7. The scintillation models have been validated for collimated or divergent beams (AP p. 356). The criterion is
    applied at each range in the receiver plane: X = Θ_ed, Y = Λ_ed/M². For a given beam the point moves on the
    circle (X − ½)² + (Y − s/2)² = (1 + s²)/4, s = z0/z_R (test 11).
    – X² + Y² ≤ X (collimated/divergent disc, s ≤ 0): validated region.
    – Outside the disc but inside the box 1 − c ≤ X ≤ c, Y ≤ c, c = (1 + √2)/2 ≈ 1.207: the bounding box of the book's
      region of convergent beams whose initial diameter is not too large (s ≤ 1); computed by extrapolation, with a
      warning. Inside the box the bases in (9.97) and (9.109) are positive.
    – Outside the box: scintillation and hot spot NaN; the mean power densities are still computed.
 8. Platform jitter is isotropic and Gaussian (σ_r: total radial RMS) and independent of the turbulence. If a
    dominant mechanical resonance is present, the distribution is not Gaussian (~20% deviation).
 9. Hot spot: the value exceeded with probability p by the INSTANTANEOUS (frozen-turbulence) on-state intensity at
    the aim point; for averaging windows longer than τ_c the true value is lower (upper bound).
    For a beam displaced by jitter, the off-axis (radial) scintillation is added to the large-scale variance as in
    AP (12.80): α(r) = 1/(1/α + σ²_I,r), σ²_I,r = 4.42·σ_R²·Λ_e^(5/6)·r²/W_LT² (AP 9.88; in the l0,L0 model with
    the outer-scale factor of AP 9.113), Λ_e = 2L/(k·W_LT²). The book gives the formula for r < W_LT; it is
    extended beyond. The τ_c = min(ρ0, √(L/k))/V in the table is small-scale; large-scale fluctuations last
    max(√(L/k), L/(kρ0))/V: (√(L/k)/ρ0)² times τ_c when ρ0 < √(L/k) (~17 ms at 6 km in the default scenario), otherwise
    equal to τ_c. p/τ_c is only an order-of-magnitude estimate of the exceedance rate; the expected number of
    surges requires AP (11.37)–(11.38) and the quasi-frequency ν0 (not computed in this code).
10. With PWM the on-state power equals the CW power (the driver does not exceed the CW current); the time average
    scales with D. Energy density per pulse: mean H_pulse = ⟨I⟩·t_on; H_hot = I_hot·t_on is exceeded with probability p
    (one pulse in a thousand). The latter is exact for t_on ≤ τ_c (turbulence and jitter frozen during the pulse); for
    t_on > τ_c it is an upper bound, as small-scale fluctuations in the pulse partly average out (marked * in the table).
11. Thermal blooming and nonlinear effects are not modelled (low-power assumption; assess separately at high power);
    the transmittance is for the single wavelength of the laser line (not a band average).
12. The coherence and AO parameters are computed from the wave structure function: D = 2 for ρ0 (AP p. 193),
    D = 6.88 rad² for the Fried r0 (Fried 1966). The spectrum is the same modified spectrum as in the scintillation
    (inner scale and Hill bump included); L0 = ∞ is taken (the standard definition of r0). The Kolmogorov form
    [(0.423 | 0.159)·Cn²k²L]^(−3/5) gives r0 2–7% larger in the default scenario; the book's inner-scale form (6.64)
    comes from another spectrum (von Kármán, κm = 5.92/l0). f_G = 0.427·V/r0, τ0 = 0.314·r0/V and
    θ0 = 0.314·r0,sp/L are Kolmogorov relations; V is constant along the path (a moving target or platform needs
    an integral over V(z)). On a horizontal path the wave returning from a point source (beacon) on the target to
    the transmitter is spherical: the spherical values apply to AO/FSM, and the plane wave is given as a reference.
13. Beam wander is computed with AP (7.63) (upper value) and with free-space diffraction added to the filter (lower
    value; first line of AP 7.62, N_S = M⁴ for GSM); the book drops the diffraction term (p. 203), which overestimates
    the wander in the far field. κ0 = 2π/L0 (AP 6.90). The tracked peak I_ST is for ideal tracking (turbulence-induced
    wander and platform jitter removed completely); tracking requires feedback from the target, and the bandwidth of
    tilt tracking is sized by the Tyler frequency, not the Greenwood frequency.
"""


# =============================================================================
# 0. INPUTS AND VALIDATION
# =============================================================================
@dataclass
class Girdiler:
    # --- Source (measured at the collimator output) ---
    dalga_boyu: float = 455e-9   # λ [m]
    P0: float = 20.0             # CW output power [W] (mean power measured at D = 1)
    M2: float = 2.0              # beam quality factor [-] (measured, x = y)
    W0: float = 5e-3             # waist radius, D4σ/2 [m]   ← PLACEHOLDER: enter from the M² report
    z0: float = 0.0              # waist position from the output, + in the propagation direction [m] ← PLACEHOLDER
    # --- Drive ---
    pwm_D: float = 1.0           # duty cycle [0–1]; 1 for CW
    pwm_f: float = 0.0           # PWM frequency [Hz], 0–2000; 0 = CW
    # --- Atmosphere ---
    Cn2: float = 1e-14           # refractive-index structure parameter [m^(−2/3)]
    l0: float = 5e-3             # inner scale [m]
    L0: float = 10.0             # outer scale [m]
    V_dik: float = 5.0           # wind speed perpendicular to the beam [m/s]
    T_1km: float = 0.85          # single-wavelength transmittance of a 1 km path (MODTRAN) [-]
    # --- Platform ---
    sigma_jit: float = 50e-6     # pointing jitter, total radial RMS [rad]
    # --- Statistics ---
    p_asim: float = 1e-3         # hot-spot exceedance probability [-]
    # --- Output ---
    mesafeler: tuple = (100, 1000, 2000, 3000, 4000, 5000, 6000)   # table ranges [m]


def girdileri_dogrula(g):
    """Rejects physically meaningless inputs before the calculation."""
    kurallar = [
        (g.dalga_boyu > 0, "λ must be > 0"),
        (g.P0 > 0, "P0 must be > 0"),
        (g.M2 >= 1, "M² must be ≥ 1 (physical lower bound)"),
        (g.W0 > 0, "W0 must be > 0"),
        (0 <= g.pwm_D <= 1, "D must satisfy 0 ≤ D ≤ 1"),
        (0 <= g.pwm_f <= 2000, "f must satisfy 0 ≤ f ≤ 2000 Hz"),
        (g.pwm_f > 0 or g.pwm_D == 1, "In CW mode (f = 0), D must be 1"),
        (g.Cn2 >= 0, "Cn² must be ≥ 0"),
        (0 < g.l0 < g.L0, "l0 must satisfy 0 < l0 < L0"),
        (g.V_dik > 0, "V_dik must be > 0"),
        (0 < g.T_1km <= 1, "T_1km must satisfy 0 < T_1km ≤ 1"),
        (g.sigma_jit >= 0, "σ_jit must be ≥ 0"),
        (0 < g.p_asim < 0.5, "p must satisfy 0 < p < 0.5"),
        (len(g.mesafeler) > 0 and min(g.mesafeler) > 0, "mesafeler must be non-empty and > 0"),
    ]
    for kosul, mesaj in kurallar:
        if not kosul:
            raise ValueError(mesaj)


# =============================================================================
# 1. CONSTANTS AND FREE SPACE (M²)
# =============================================================================
def dalga_sayisi(g):
    """Physical wavenumber k = 2π/λ [m⁻¹]. All turbulence calculations use it."""
    return 2 * math.pi / g.dalga_boyu


def rayleigh_menzili(g):
    """Rayleigh range of the M² beam, z_R = π·W0²/(M²·λ) [m]."""
    return math.pi * g.W0**2 / (g.M2 * g.dalga_boyu)


def serbest_uzay_yaricapi2(L, g):
    """Square of the free-space second-moment radius [m²] (ISO 11146):
        W_fs² = W0²·[1 + ((L − z0)/z_R)²]
    Exact for every M² beam; it describes diffraction (free space) only."""
    return g.W0**2 * (1 + ((L - g.z0) / rayleigh_menzili(g))**2)


# =============================================================================
# 2. TURBULENCE STRENGTH AND SPOT BROADENING
# =============================================================================
def rytov_varyansi(L, g):
    """Plane-wave Rytov variance σ_R² = 1.23·Cn²·k^(7/6)·L^(11/6) [dimensionless] (AP 8.20)."""
    return 1.23 * g.Cn2 * dalga_sayisi(g)**(7 / 6) * L**(11 / 6)


def turbulans_genislemesi2(L, g):
    """Term added by turbulence to the long-term spot radius [m²] (AP 7.45, 16.68):
        W_turb² = 1.63·σ_R^(12/5)·(2L/k)
    In the extended Huygens–Fresnel framework the mean irradiance is the convolution of the free-space
    irradiance with the turbulence PSF; this term does not depend on the size, focus or coherence of the
    beam. The book (p. 238) states that the formula can be used under almost all turbulence
    conditions. M² does not enter here; the physical k is used."""
    return 1.63 * rytov_varyansi(L, g)**1.2 * 2 * L / dalga_sayisi(g)


# =============================================================================
# 3. SCINTILLATION (IRRADIANCE FLUCTUATIONS)
# =============================================================================
def cikis_parametreleri(L, g):
    """Beam parameters in the exit plane (z = 0), with the PHYSICAL k (AP Chapter 4; 16.61 for GSM):
        W_c² = W0²·[1 + (z0/z_R)²],   Θ0 = 1 − L/F0,   F0 = z0 + z_R²/z0,   Λ0 = 2L/(k·W_c²)
    W_c: radius at the exit; F0: phase curvature at the exit (book sign convention: F0 > 0 convergent;
    F0 = ∞, Θ0 = 1 at z0 = 0). Returns: (W_c², Θ0, Λ0)."""
    zR = rayleigh_menzili(g)
    Wc2 = g.W0**2 * (1 + (g.z0 / zR)**2)
    Theta0 = 1.0 if g.z0 == 0 else 1 - L / (g.z0 + zR**2 / g.z0)
    return Wc2, Theta0, 2 * L / (dalga_sayisi(g) * Wc2)


def gsm_etkin_parametreler(L, g):
    """Effective parameters of the partially coherent (Gaussian Schell-model) beam for scintillation
    (AP 16.61–16.62), with the mapping N_S = (M²)²:
        Θ_ed = Θ0 / (Θ0² + N_S·Λ0²),   Λ_ed = N_S·Λ0 / (Θ0² + N_S·Λ0²)
    Θ0 and Λ0 in the exit plane (cikis_parametreleri). The third return value, W_c²·(Θ0² + N_S·Λ0²),
    must equal the square of the ISO free-space radius (consistency test)."""
    Wc2, Theta0, Lambda0 = cikis_parametreleri(L, g)
    NS = g.M2**2
    payda = Theta0**2 + NS * Lambda0**2
    return Theta0 / payda, NS * Lambda0 / payda, Wc2 * payda


C_ALAN = (1 + math.sqrt(2)) / 2      # ≈ 1.2071: bounding box of the s = z0/z_R ≤ 1 region (Assumption 7)


def calkanti_alani(Theta, Lambda, M2):
    """Status of the receiver-plane effective parameters with respect to the scintillation models (Assumption 7).
    X = Θ_ed, Y = Λ_ed/M². For a given beam, with s = z0/z_R, (X, Y) moves on the circle
        X² + Y² − X − s·Y = 0     (centre (½, s/2), radius √(1+s²)/2; independent of M²)
    (test 11). Hence:
        "dogrulanmis"    : X² + Y² ≤ X  ⇔ s ≤ 0 (collimated/divergent; AP p. 356)
        "ekstrapolasyon" : outside the disc, 1 − c ≤ X ≤ c and Y ≤ c (c = (1+√2)/2): bounding box of the
                           s ≤ 1 region; the bases in (9.97) and (9.109) stay positive (1 + 2.20·Θ̄ ≥ 0.54)
        "disinda"        : outside the box → scintillation and hot spot are not computed"""
    X, Y = Theta, Lambda / M2
    if X * X + Y * Y <= X + 1e-12:
        return "dogrulanmis"
    if 1 - C_ALAN <= X <= C_ALAN and Y <= C_ALAN:
        return "ekstrapolasyon"
    return "disinda"


def huzme_rytov_varyansi(Theta, Lambda, sR2):
    """Weak-fluctuation longitudinal scintillation of a Gaussian beam, exact form (AP 8.19, 16.64):
        σ_B² = 3.86·σ_R²·{ Re[ i^(5/6)·₂F₁(−5/6, 11/6; 17/6; Θ̄ + iΛ) ] − (11/16)·Λ^(5/6) },
        Θ̄ = 1 − Θ
    Limits: plane wave (Θ = 1, Λ = 0) → σ_R²;  spherical wave (Θ = Λ = 0) → 0.40·σ_R².
    The exact form also holds for convergent beams; the algebraic approximation (AP 8.23, exponent +5/12)
    is used only as a cross-check in the tests."""
    F = hyp2f1(-5 / 6, 11 / 6, 17 / 6, complex(1 - Theta, Lambda))
    return 3.86 * sR2 * ((1j**(5 / 6) * F).real - 11 / 16 * Lambda**(5 / 6))


def log_varyanslar_kolmogorov(sB2, Theta):
    """Large-scale (X) and small-scale (Y) log-irradiance variances, all regimes, l0 = 0, L0 = ∞
    (AP 9.97, 9.101; 16.65 for a partially coherent beam):
        σ²_lnX = 0.49·σ_B² / [1 + 0.56·(1 + Θ)·σ_B^(12/5)]^(7/6)
        σ²_lnY = 0.51·σ_B² / [1 + 0.69·σ_B^(12/5)]^(5/6)"""
    sB_125 = sB2**1.2
    lnX = 0.49 * sB2 / (1 + 0.56 * (1 + Theta) * sB_125)**(7 / 6)
    lnY = 0.51 * sB2 / (1 + 0.69 * sB_125)**(5 / 6)
    return lnX, lnY


C_AP817 = 8 * math.pi**2 * 0.033 / (2 * 1.23)    # = 1.0592: coefficient of AP (8.17) in units of σ_R²


def sigma_G2_kesin(Theta, Lambda, sR2, Ql):
    """Weak-fluctuation longitudinal scintillation with inner scale, σ_G², EXACT: the AP (8.17) integral
    with the modified atmospheric spectrum (AP 3.22, κ_l = 3.3/l0, κ0 = 0 — same definition as AP 9.104):
        σ_G² = 1.0592·σ_R² ∫₀¹ dξ ∫₀^∞ η^(−11/6)·g(η/Q_l)·e^(−Λξ²η)·[1 − cos(aη)] dη
        g(x) = [1 + 1.802·x^(1/2) − 0.254·x^(7/12)]·e^(−x),   a = ξ(1 − Θ̄ξ),  η = Lκ²/k
    For each term of g the η-integral has a closed form (−2 < s < 0; analytic continuation):
        ∫₀^∞ η^(s−1)·e^(−pη)·[1 − cos(aη)] dη = Γ(s)·[p^(−s) − Re((p + ia)^(−s))],  p = Λξ² + 1/Q_l
        s = −5/6 (Kolmogorov), −1/3 (1.802 term), −1/4 (−0.254 term)
    The remaining smooth ξ-integral is taken by adaptive quadrature (the substitution ξ = t⁶ fixes the end behaviour).
    For a ≪ p (Q_l ≪ 1) the square bracket nearly cancels; it is computed in cancellation-free form (Rev. 3.2, test 19):
        p^(−s) − Re((p + ia)^(−s)) = p^(−s)·[2·sin²(sθ/2) − cos(sθ)·expm1(−(s/2)·ln(1 + u²))],  u = a/p, θ = atan u
    Replaces the AP (9.104) approximation, which deviates by 13% to 7 times for Λ ≳ 0.5 and Q_l ≲ 10 and, as Q_l → ∞,
    reduces to the algebraic approximation (AP 8.23) instead of the exact ₂F₁. This function reduces to σ_B² (₂F₁)
    as Q_l → ∞ (test 3) and is verified against an independent double integral (test 9)."""
    Tb = 1 - Theta
    katsayilar = [(s, c * math.gamma(s)) for s, c in
                  ((-5 / 6, 1.0), (-1 / 3, 1.802 * Ql**-0.5), (-1 / 4, -0.254 * Ql**(-7 / 12)))]

    def integrand(t):
        xi = t**6
        p, a = Lambda * xi**2 + 1 / Ql, xi * (1 - Tb * xi)
        teta, ln1u2 = math.atan(a / p), math.log1p((a / p)**2)
        return 6 * t**5 * sum(c * p**-s * (2 * math.sin(s * teta / 2)**2 - math.cos(s * teta) * math.expm1(-s / 2 * ln1u2))
                              for s, c in katsayilar)

    return C_AP817 * sR2 * integrate.quad(integrand, 0, 1, limit=200, epsabs=0, epsrel=1e-10)[0]


def log_varyanslar_ic_dis_olcek(Theta, Lambda, sR2, L, g):
    """Log-irradiance variances with inner and outer scale. σ_G²: AP (8.17) + (3.22) exact (sigma_G2_kesin);
    large/small scale: AP (9.106)–(9.112) (κ_l = 3.3/l0, κ0 = 8π/L0). The GSM effective parameters are
    substituted for Θ, Λ. Returns: (σ²_lnX, σ²_lnY, σ_G², Q_l)."""
    k = dalga_sayisi(g)
    Ql = 10.89 * L / (k * g.l0**2)                 # inner-scale parameter (AP 9.104)
    Q0 = 64 * math.pi**2 * L / (k * g.L0**2)       # outer-scale parameter (AP 9.110)
    Tb = 1 - Theta                                 # Θ̄
    sG2 = sigma_G2_kesin(Theta, Lambda, sR2, Ql)   # weak-fluctuation longitudinal component

    # (9.109): large-scale spatial-frequency cut-off η_X
    c = 1 / 3 - Tb / 2 + Tb**2 / 5
    etaX = 1 / (0.38 / (1 - 3.21 * Tb + 5.29 * Tb**2)
                + 0.47 * sR2 * Ql**(1 / 6) * (c / (1 + 2.20 * Tb))**(6 / 7))

    # (9.106), (9.108), (9.110): σ²_lnX = F(η_X) − F(η_X·Q0/(η_X + Q0))   (l0 effect − L0 effect)
    #   F(η) = 0.49·σ_R²·c·u^(7/6)·(1 + 1.75·r^(1/2) − 0.25·r^(7/12)),  u = η·Q_l/(η + Q_l),  r = u/Q_l
    # F is a sum of powers of u, and since 1/u₂ = 1/u₁ + 1/Q0 in the second term, the difference is written
    # cancellation-free (Rev. 3.2; for Q0 ≫ η_X the direct difference loses digits, test 19):
    #   σ²_lnX = 0.49·σ_R²·c·Σ_j a_j·u₁^(p_j)·[−expm1(−p_j·ln(1 + u₁/Q0))]
    #   (a_j, p_j) = (1, 7/6), (1.75·Q_l^(−1/2), 5/3), (−0.25·Q_l^(−7/12), 7/4)
    u1 = etaX * Ql / (etaX + Ql)
    ln_oran = math.log1p(u1 / Q0)
    lnX = 0.49 * sR2 * c * sum(a_ * u1**p_ * -math.expm1(-p_ * ln_oran)
                               for a_, p_ in ((1.0, 7 / 6), (1.75 * Ql**-0.5, 5 / 3), (-0.25 * Ql**(-7 / 12), 7 / 4)))
    lnY = 0.51 * sG2 / (1 + 0.69 * sG2**1.2)**(5 / 6)                # (9.112)
    return lnX, lnY, sG2, Ql


# =============================================================================
# 4. HOT-SPOT STATISTICS
# =============================================================================
def gamma_gamma_parametreleri(lnX, lnY):
    """α = 1/(exp(σ²_lnX) − 1),  β = 1/(exp(σ²_lnY) − 1)   (AP 9.138). ∞ if there are no fluctuations."""
    return tuple(math.inf if s2 <= 0 else 1 / math.expm1(s2) for s2 in (lnX, lnY))


SICAK_GRUP_ORANI = 1.10   # largest ratio of σ_X² within a radial group (sicak_nokta_carpani; accuracy note there)
SICAK_TEK_GRUP_ESIGI = 1e-4      # upper limit on the single group's (ln h_p < −4) possible tail-probability contribution / p


def sicak_nokta_carpani(alfa, beta, beta_p, p, Cr=0.0):
    """Returns the q that satisfies P(h > q) = p for h = h_p·X·Y (q: factor relative to I_LT,0).
        X ~ Gamma(α, scale 1/α),  Y ~ Gamma(β, scale 1/β)  → gamma-gamma with mean 1 (AP 9.134–9.138)
        h_p = exp(−2r²/W_LT²), r ~ Rayleigh             → P(h_p ≤ u) = u^β_p  (FH)
    Method: ln h = ln X + ln Y + ln h_p. The probability mass of each term is distributed over equal-width cells
    in log space as differences of the cumulative distribution (mass is conserved, and the discontinuity of h_p
    at z = 0 is represented correctly); the masses are convolved by FFT, and the point where the upper-tail
    probability equals p is found by linear interpolation between cell edges.
    Radial component (Cr > 0): when the beam centre is displaced by r from the aim point, the off-axis scintillation
    σ²_I,r = Cr·r²/W_LT² is added to the large-scale variance as in AP (12.80): α(r) = 1/(1/α + σ²_I,r).
    Since ln h_p = −2r²/W_LT², r²/W_LT² = −ln h_p/2; X and h_p are therefore dependent. The ln h_p axis is divided
    into groups within which σ_X² changes by at most a factor SICAK_GRUP_ORANI (1.10, i.e. 10%) (ln h_p < −4,
    i.e. h_p < 0.02, is a single group); in each group α is taken from the mass-weighted mean σ_X², and the sum
    Σ_group [ln X_α ⊛ (ln h_p | group)] is convolved with ln Y.
    Single-group check (Rev. 3.2): if the upper bound on the single group's contribution to the quantile found
    (_tek_grup_katki_ln) exceeds SICAK_TEK_GRUP_ESIGI (10⁻⁴) times p, the single group is removed and the calculation
    is repeated with all cells grouped by the ratio rule. Rev. 3.1 had no such check: with jitter much larger than
    the beam and large p (roughly β_p ≲ p; e.g. β_p ≲ 0.006 at p = 10⁻²) the quantile fell into this group and q was
    up to 98% too low (non-conservative; test 21). Where the check passes, the result is bit-identical to Rev. 3.1.
    Accuracy (vs. the ungrouped semi-analytic tail integral): < 10⁻⁵ in q without the radial term. With the radial
    term, since α within a group is taken from the mass-weighted mean, the cells near the aim point that contribute
    most to the tail are represented by an α smaller than their own, and q mostly shifts up (conservative direction):
    < 0.1% in q (< 1% in p) in the three cases of test 13; −1.7% … +2.1% in 240 random parameter sets (β_p 10⁻³–300,
    p 10⁻²–10⁻⁶) (Rev. 3.1: −88% … +2.3%). Large differences occur when the jitter is large compared with the beam
    (β_p ≲ a few). With SICAK_GRUP_ORANI = 1.01 the difference falls below 0.25% (−0.004% … +0.25% in 120 sets),
    but the calculation takes about seven times longer. The linear interpolation within cells and the change of the
    groups with range also add steps of amplitude 10⁻⁶–10⁻⁴ to q along the range; when the q curves of the two models
    are nearly parallel, this can shift the crossing range by several metres.
    Components with a standard deviation below 5e-4 are taken as constant (1) (effect < 0.2%).
    Raises RuntimeError if the quantile is outside the log-space grid (hesapla() makes that model NaN with a warning)."""
    z_min, z_max = -30.0, 8.0

    # Standard deviation of each component in log space: √ψ₁(·) for ln X, ln Y; 1/β_p for ln h_p
    ss = {"X": math.sqrt(polygamma(1, alfa)) if math.isfinite(alfa) else 0.0,
          "Y": math.sqrt(polygamma(1, beta)) if math.isfinite(beta) else 0.0,
          "H": 1 / beta_p if math.isfinite(beta_p) else 0.0}
    etkin = [ad for ad, s in ss.items() if s >= 5e-4]
    if not etkin:
        return 1.0

    dz = min(2e-3, min(ss[ad] for ad in etkin) / 10)
    kenar = z_min + dz * np.arange(round((z_max - z_min) / dz) + 1)   # cell edges
    n = len(kenar) - 1

    def gamma_kutle(a):      # P(ln X ≤ z) = P(X ≤ e^z) = regularised incomplete gamma γ(a, a·e^z)/Γ(a)
        return np.diff(gammainc(a, a * np.exp(kenar)))

    mH = np.diff(np.exp(beta_p * np.minimum(kenar, 0.0))) if "H" in etkin else None   # mass below z_min is discarded
    N = 1 << math.ceil(math.log2(len(etkin) * n))     # for linear (non-circular) convolution
    m = len(etkin)
    alt_kenar = m * z_min + (np.arange(N) + (m - 1) / 2) * dz   # lower edges of the sum's cells
    radyal = Cr > 0 and "X" in etkin and "H" in etkin  # radial: α varies together with h_p
    if radyal:
        zH = kenar[:-1] + dz / 2                      # cell centre (ln h_p)
        s2X = 1 / alfa + Cr * np.maximum(-zH, 0.0) / 2
        grup_ince = np.floor(np.log(s2X * alfa) / math.log(SICAK_GRUP_ORANI)).astype(int)
        grup_tek = np.where(zH < -4.0, int(math.log((1 / alfa + 2 * Cr) * alfa) / math.log(SICAK_GRUP_ORANI)) + 1,
                            grup_ince)               # ln h_p < −4 (h_p < 0.02): single group

    def nicelik(grup):                                # ln q; grup: radial grouping array (None if not radial)
        spektrum = np.ones(N // 2 + 1, dtype=complex)
        if "Y" in etkin:
            spektrum *= np.fft.rfft(gamma_kutle(beta), N)
        if grup is not None:
            XH = np.zeros(N // 2 + 1, dtype=complex)
            for gi in np.unique(grup[mH > 0]):
                w = np.where(grup == gi, mH, 0.0)
                if w.sum() < 1e-16:                   # negligible mass; also prevents an underflowing 0/0
                    continue
                XH += np.fft.rfft(gamma_kutle(w.sum() / (w * s2X).sum()), N) * np.fft.rfft(w, N)
            spektrum *= XH
        else:
            if "X" in etkin:
                spektrum *= np.fft.rfft(gamma_kutle(alfa), N)
            if "H" in etkin:
                spektrum *= np.fft.rfft(mH, N)
        toplam = np.fft.irfft(spektrum, N)            # cell masses of ln h
        kuyruk = np.cumsum(toplam[::-1])[::-1]        # P(ln h ≥ alt_kenar_i)
        if not np.any(kuyruk <= p) or kuyruk[0] <= p:
            raise RuntimeError("Hot-spot quantile outside the computation range")
        i = int(np.argmax(kuyruk <= p))
        return alt_kenar[i - 1] + dz * (kuyruk[i - 1] - p) / (kuyruk[i - 1] - kuyruk[i])

    if not radyal:
        return float(math.exp(nicelik(None)))
    z_p = nicelik(grup_tek)
    # Single-group check (Rev. 3.2): if the upper bound on the contribution of the ln h_p < −4 cells to P(h > e^z_p)
    # exceeds SICAK_TEK_GRUP_ESIGI times p (jitter much larger than the beam; the quantile may rest on these cells),
    # the single group is removed and all cells are regrouped by the ratio rule and recomputed (test 21).
    if _tek_grup_katki_ln(z_p, alfa, beta, beta_p, Cr, dz) > math.log(SICAK_TEK_GRUP_ESIGI * p):
        z_p = nicelik(grup_ince)
    return float(math.exp(z_p))


def _tek_grup_katki_ln(z_p, alfa, beta, beta_p, Cr, dz):
    """Log of an upper bound on the true contribution to P(h > q) of the single group in sicak_nokta_carpani (ln h_p < −4
    cells), q = e^z_p. Generalised Markov inequality per cell: P(X·Y > c) ≤ E[(X·Y)^k]/c^k, c = q·e^(−z), k = 1…16. For
    Gamma(α, 1/α), E[X^k] = Π_{i<k}(1 + i/α) grows as α decreases; in each 1-neper interval the α of the heaviest-tailed
    cell (lower end, α = 1/(1/α + Cr·|z|/2)) and, for the mass, Σ mass·e^(k·z) ≤ β_p/(β_p + k)·e^((β_p + k)·z_ust) are
    used; the tightest k is chosen per interval and the intervals are summed (safety factor 2). Valid for the true α
    of the cells: if the check passes, the single group can lower q only negligibly. Its representative α is below
    that of cells near −4, so it may raise q slightly (conservative; ≤ 0.1% in the 1 807 of 2 000 random sets passing)."""
    terimler = []
    for j in range(26):                               # [−5 − j, −4 − j], down to z_min = −30
        z_ust, z_alt = -4.0 - j + (dz if j == 0 else 0.0), -5.0 - j
        a_alt = 1 / (1 / alfa - Cr * z_alt / 2)       # heaviest-tailed cell of the interval
        lnE, en_iyi = 0.0, math.inf
        for k in range(1, 17):
            if k > 1:
                lnE += math.log1p((k - 1) / a_alt) + (math.log1p((k - 1) / beta) if math.isfinite(beta) else 0.0)
            en_iyi = min(en_iyi, math.log(beta_p / (beta_p + k)) + (beta_p + k) * z_ust - k * z_p + lnE)
        terimler.append(en_iyi)
    t0 = max(terimler)
    return math.log(2.0) + t0 + math.log(sum(math.exp(t - t0) for t in terimler))


# =============================================================================
# 5. COHERENCE, ADAPTIVE OPTICS (AO) AND TRACKING
# =============================================================================
# Terms of the modified spectrum (AP 3.22): Φn ∝ Σ c_j·(κ/κ_l)^p_j·κ^(−11/3)·exp(−κ²/κ_l²);
# in the κ-integral each term gives the exponent s_j = (p_j − 5/3)/2 (the same s values as in sigma_G2_kesin).
SPEKTRUM_TERIMLERI = ((-5 / 6, 1.0), (-1 / 3, 1.802), (-1 / 4, -0.254))    # (s_j, c_j)
# Kolmogorov limit: D = D_KOLM·Cn²k²L·ρ^(5/3) (plane; 3/8 of it for a spherical wave). AP (6.63): 2.91
D_KOLM = 4 * math.pi**2 * 0.033 * -math.gamma(-5 / 6) / math.gamma(11 / 6) / 2**(5 / 3)   # = 2.914


def bir_eksi_hyp1f1(s, x):
    """1 − ₁F₁(s; 1; −x), x ≥ 0 (the square bracket of yapi_fonksiyonu). At small x, ₁F₁ ≈ 1 and the direct difference
    loses digits; in Rev. 3.1 this was the source of the IntegrationWarning in the spherical-wave ξ-integral. For x < 0.5
    the difference is summed directly as a series: 1 − ₁F₁ = −Σ_{n≥1} (s)_n·(−x)^n/(n!)², ratio of successive terms
    |s + n − 1|·x/n² < x/n (at most ~20 terms). For x ≥ 0.5 the direct difference loses at most one digit (test 18)."""
    if x >= 0.5:
        return 1.0 - hyp1f1(s, 1.0, -x)
    terim, toplam = 1.0, 0.0
    for n in range(1, 60):
        terim *= (s + n - 1) * -x / (n * n)
        toplam -= terim
        if abs(terim) <= 1e-17 * abs(toplam):
            break
    return toplam


def yapi_fonksiyonu(rho, L, g, dalga):
    """Wave structure function D(ρ) [rad²] (Markov approximation; valid in weak and strong fluctuations):
        plane     (AP 6.58): D(ρ) = 8π²k²L ∫₀^∞ κ·Φn(κ)·[1 − J0(κρ)] dκ
        spherical (AP 6.67): the same, with ∫₀¹ J0(κρξ) dξ in place of J0(κρ)
    Φn: modified spectrum (κ_l = 3.3/l0, Hill bump included), L0 = ∞. For each spectrum term the
    κ-integral has a closed form (same approach as AP App. III, Tables I–II):
        D(ρ) = 4π²·0.033·Cn²·k²·L·κ_l^(−5/3)·Σ_j c_j·Γ(s_j)·[1 − ₁F₁(s_j; 1; −x)],   x = (κ_l·ρ/2)²
    For the spherical wave the square bracket is averaged over ξ (x → x·ξ²). Limits (test 14):
        ρ ≫ l0 → D_KOLM·Cn²k²L·ρ^(5/3) (Kolmogorov);   ρ ≪ l0 → D ∝ ρ² (inner-scale region)."""
    if g.Cn2 == 0:
        return 0.0
    kl = 3.3 / g.l0
    x = (kl * rho / 2)**2

    def koseli(x_):
        return sum(c * math.gamma(s) * bir_eksi_hyp1f1(s, x_) for s, c in SPEKTRUM_TERIMLERI)

    if dalga == "duzlem":
        ortalama = koseli(x)
    else:
        ortalama = integrate.quad(lambda xi: koseli(x * xi * xi), 0, 1, epsabs=0, epsrel=1e-10, limit=200)[0]
    return 4 * math.pi**2 * 0.033 * g.Cn2 * dalga_sayisi(g)**2 * L * kl**(-5 / 3) * ortalama


def yapi_yaricapi(L, g, dalga, D_hedef):
    """Root ρ [m] of the equation D(ρ) = D_hedef. D increases monotonically with ρ; the root is found in ln ρ by
    Brent's method, within 10⁻³–10³ times the Kolmogorov estimate. ∞ if Cn² = 0."""
    if g.Cn2 == 0:
        return math.inf
    agirlik = 1.0 if dalga == "duzlem" else 3 / 8
    tahmin = (D_KOLM * agirlik * g.Cn2 * dalga_sayisi(g)**2 * L / D_hedef)**(-3 / 5)
    f = lambda u: math.log(yapi_fonksiyonu(math.exp(u), L, g, dalga) / D_hedef)
    return math.exp(optimize.brentq(f, math.log(tahmin * 1e-3), math.log(tahmin * 1e3), xtol=1e-10))


def koherans_parametreleri(L, g):
    """Coherence and AO parameters for the plane (pl) and spherical (sp) wave:
        ρ0 : spatial coherence radius, D(ρ0) = 2              (AP p. 193; AP 6.64, 6.71 for Kolmogorov)
        r0 : Fried parameter, D(r0) = 6.88 rad²               (FR; r0 = 2.10·ρ0 for Kolmogorov)
        f_G = 0.427·V/r0   Greenwood frequency                (GW; the book's "1/τ0" definition is 7.5 times larger)
        τ0  = 0.314·r0/V   coherence time, f_G·τ0 = 0.134     (AP 14.38–14.39)
        θ0  = 0.314·r0,sp/L isoplanatic angle                 (AP 14.37, constant Cn²)
    On a horizontal path the spherical-wave values apply to AO/FSM (Assumption 12)."""
    V = g.V_dik
    p = {}
    for dalga, e in (("duzlem", "pl"), ("kuresel", "sp")):
        p["rho0_" + e] = yapi_yaricapi(L, g, dalga, 2.0)
        p["r0_" + e] = r0 = yapi_yaricapi(L, g, dalga, 6.88)
        p["fG_" + e] = 0.427 * V / r0
        p["tau0_" + e] = 0.314 * r0 / V
    p["theta0"] = 0.314 * p["r0_sp"] / L
    return p


def _gezinme_cekirdegi(W2, c):
    """W^(−1/3) − (W² + c)^(−1/6) in cancellation-free form: −W^(−1/3)·expm1(−ln(1 + c/W²)/6)  (W2 = W², c = κ0⁻²).
    For W² ≫ κ0⁻² (beam much larger than the outer scale) the direct difference nearly cancels and loses digits."""
    return -W2**(-1 / 6) * math.expm1(-math.log1p(c / W2) / 6)


def _gezinme_saglam(Wc2, Th0, La0, NS, T, c):
    """Robust path for the isin_gezinmesi integral (used only when QUADPACK does not converge in the book's variable ξ).
    Variable s = 1 − ξ (distance from the transmitter): the beam grows beyond s ≈ 1/A (A: largest of |Θ0 − 1|, M²Λ0,
    T^(1/3.2); T = 1.63·σ_R^(12/5)·Λ0), and this structure is resolved in s with full relative precision. If the focus
    is on the path (Θ0 < 0), the linear term is computed cancellation-free as (1 − Θ0)·(s_f − s); the peak width is δ.
    Breakpoints: factors of 4 starting from s = 1/A and from s_f ± δ. Returns: (integral, error estimate, converged?)."""
    sf = 1 / (1 - Th0) if Th0 < 0 else None

    def fs(s):
        d = (1 - Th0) * (sf - s) if sf is not None else 1 + (Th0 - 1) * s
        W2 = Wc2 * (d * d + NS * La0 * La0 * s * s + T * s**3.2)
        return (1 - s) * (1 - s) * _gezinme_cekirdegi(W2, c)

    nokta = []
    A = max(abs(Th0 - 1), math.sqrt(NS) * La0, T**(1 / 3.2))
    if A > 2:
        s = 1 / A
        while s < 0.5:
            nokta.append(s)
            s *= 4
    if sf is not None:
        nokta.append(sf)
        dd = max(sf * 1e-15, math.sqrt(NS * La0 * La0 * sf * sf + T * sf**3.2) / (1 - Th0))
        while dd < 0.5 * min(sf, 1 - sf):
            nokta += [sf - dd, sf + dd]
            dd *= 4
    sonuc = integrate.quad(fs, 0, 1, points=nokta, limit=200 + 2 * len(nokta), epsabs=0, epsrel=1e-10, full_output=1)
    return sonuc[0], sonuc[1], len(sonuc) == 3


def isin_gezinmesi(L, g, kirinim=False):
    """Beam wander variance ⟨r_c²⟩ [m²] (displacement of the instantaneous beam centre), all fluctuation regimes
    (AP 7.63; geometrical-optics approximation AP 6.92, exponential outer scale AP 6.90, κ0 = 2π/L0):
        ⟨r_c²⟩ = 7.25·Cn²·L³ ∫₀¹ ξ²·{ W(ξ)^(−1/3) − [W(ξ)² + κ0^(−2)]^(−1/6) } dξ,   ξ = 1 − z/L
        W(ξ)² = W_c²·[ (Θ0 + Θ̄0·ξ)² + 1.63·σ_R^(12/5)·Λ0·(1 − ξ)^(16/5) ]        (AP 7.62, 2nd line)
    W(ξ): radius of the large-scale filter (only eddies larger than the beam deflect the beam).
    kirinim=True: free-space diffraction N_S·Λ0²·(1 − ξ)² is also added to the filter (first line of AP 7.62; N_S = M⁴
    for GSM). The book drops this term (p. 203); in the far field (Λ0 ≫ 1) this overestimates the wander. The two
    values form an uncertainty range (upper: AP 7.63, lower: diffractive). Reduces to AP (6.97) in weak fluctuations for
    a collimated beam, and to AP (6.94) for κ0 = 0 (test 15).
    Numerical method (Rev. 3.2): the curly bracket is evaluated cancellation-free (_gezinme_cekirdegi). The integral
    is first taken in the book's variable ξ; if QUADPACK does not converge (when the beam grows more than a thousandfold
    along the path or the focus is very close to the transmitter, the extrapolation table breaks down and the result can
    even be negative), it is recomputed with _gezinme_saglam. If neither converges, a warning is issued (test 17)."""
    if g.Cn2 == 0:
        return 0.0
    Wc2, Th0, La0 = cikis_parametreleri(L, g)
    sR_125 = rytov_varyansi(L, g)**1.2
    NS = g.M2**2 if kirinim else 0.0
    k0 = 2 * math.pi / g.L0

    def f(xi):
        W2 = Wc2 * ((Th0 + (1 - Th0) * xi)**2 + NS * La0**2 * (1 - xi)**2 + 1.63 * sR_125 * La0 * (1 - xi)**3.2)
        return xi**2 * _gezinme_cekirdegi(W2, k0**-2)

    odak = [-Th0 / (1 - Th0)] if Th0 < 0 else None     # if the geometric focus is on the path (Θ0 + Θ̄0·ξ = 0)
    sonuc = integrate.quad(f, 0, 1, points=odak, limit=200, epsabs=0, epsrel=1e-10, full_output=1)
    deger, hata, yakinsadi = sonuc[0], sonuc[1], len(sonuc) == 3
    if not yakinsadi or not deger > 0:
        d2, h2, y2 = _gezinme_saglam(Wc2, Th0, La0, NS, 1.63 * sR_125 * La0, k0**-2)
        if d2 > 0 and (y2 or not deger > 0 or h2 < hata):
            deger, yakinsadi = d2, y2
    if not (yakinsadi and deger > 0):
        warnings.warn(f"L = {L:g} m: beam-wander integral{' (diffractive)' if kirinim else ''} did not fully converge; "
                      + ("⟨r_c²⟩ is approximate" if deger > 0 else "⟨r_c²⟩ NaN"))
    return 7.25 * g.Cn2 * L**3 * deger if deger > 0 else math.nan


# =============================================================================
# 6. ALL OUTPUTS FOR A SINGLE RANGE (tables and plots call only this)
# =============================================================================
def hesapla(L, g):
    """Returns all outputs for range L [m] (in SI units) as a dictionary."""
    girdileri_dogrula(g)
    if L <= 0:
        raise ValueError("L must be > 0")

    k = dalga_sayisi(g)

    # Power (Beer–Lambert): on-state power, and the duty cycle for the time average
    T = g.T_1km**(L / 1000)
    P_acik = g.P0 * T

    # Spot radii (squares add: convolution of independent processes)
    Wfs2 = serbest_uzay_yaricapi2(L, g)
    WLT2 = Wfs2 + turbulans_genislemesi2(L, g)
    Wtop2 = WLT2 + 2 * (g.sigma_jit * L)**2          # radial RMS σ_r → σ_r²/2 per axis

    # Mean power densities (on-state, aim point) [W/m²]
    I_LT0 = 2 * P_acik / (math.pi * WLT2)            # long-term peak without jitter
    I_ort = 2 * P_acik / (math.pi * Wtop2)           # mean including jitter

    # Scintillation: two models. Validity is checked at each range in the receiver plane (Θ_ed, Λ_ed/M²)
    # (Assumption 7; calkanti_alani). Inside the box the bases in (9.97) and (9.109) are positive (test 11).
    sR2 = rytov_varyansi(L, g)
    Th, La, _ = gsm_etkin_parametreler(L, g)
    alan = calkanti_alani(Th, La, g.M2)
    if alan == "disinda":
        warnings.warn(f"L = {L:g} m: Θ_ed = {Th:.3g}, Λ_ed/M² = {La / g.M2:.3g} outside the validity "
                      "box; scintillation and hot spot are NaN (Assumption 7)")
        sB2 = lnX_K = lnY_K = lnX_i = lnY_i = q_K = q_i = math.nan
    else:
        if alan == "ekstrapolasyon":
            warnings.warn(f"L = {L:g} m: Θ_ed = {Th:.3g}, Λ_ed/M² = {La / g.M2:.3g} outside the collimated/"
                          "divergent region; scintillation computed by extrapolation (Assumption 7)")
        sB2 = huzme_rytov_varyansi(Th, La, sR2)
        if sB2 < 0:
            raise ValueError(f"σ_B² < 0 (L = {L:g} m): model outside its validity")
        lnX_K, lnY_K = log_varyanslar_kolmogorov(sB2, Th)
        lnX_i, lnY_i, _, Ql = log_varyanslar_ic_dis_olcek(Th, La, sR2, L, g)
        if Ql < 1:
            warnings.warn(f"L = {L:g} m: Q_l = {Ql:.2g} < 1, at the limit of the inner-scale model")

        # Instantaneous hot spot (exceeded with probability p). Radial scintillation coefficient σ²_I,r = Cr·r²/W_LT²:
        # Kolmogorov AP (9.88) [GSM: 16.69], l0,L0 model with the outer-scale factor of AP (9.113) (Assumption 9)
        Le = 2 * L / (k * WLT2)
        Cr_K = 4.42 * sR2 * Le**(5 / 6)
        Cr_i = Cr_K * max(0.0, 1 - 1.15 * (Le * L / (k * g.L0**2))**(1 / 6))
        beta_p = math.inf if g.sigma_jit == 0 else WLT2 / (2 * (g.sigma_jit * L)**2)
        # If the quantile falls outside the FFT grid, that model's hot spot becomes NaN and a warning is issued (Rev. 3.2;
        # in Rev. 3.1 a RuntimeError stopped the whole report). Typical condition β_p ≲ p/30: the jitter is much larger
        # than the beam, the beam rarely falls on the aim point and q is practically zero (< e⁻³⁰; test 20).
        q = {}
        for ad, lnX, lnY, Cr in (("Kolmogorov", lnX_K, lnY_K, Cr_K), ("l0,L0", lnX_i, lnY_i, Cr_i)):
            try:
                q[ad] = sicak_nokta_carpani(*gamma_gamma_parametreleri(lnX, lnY), beta_p, g.p_asim, Cr)
            except RuntimeError:
                warnings.warn(f"L = {L:g} m: hot-spot quantile ({ad}) outside the computation range "
                              f"(β_p = {beta_p:.3g}, p = {g.p_asim:g}); I_hot NaN")
                q[ad] = math.nan
        q_K, q_i = q["Kolmogorov"], q["l0,L0"]

    # Coherence, AO and tracking (Assumptions 12–13). Since (7.45) and (7.63) are separate approximations, in very weak
    # turbulence ⟨r_c²⟩ > W_turb² can occur; the short-term radius is not allowed to fall below the free-space value.
    koh = koherans_parametreleri(L, g)
    rc2_ust, rc2_alt = isin_gezinmesi(L, g), isin_gezinmesi(L, g, kirinim=True)
    WST2_ust, WST2_alt = max(WLT2 - rc2_ust, Wfs2), max(WLT2 - rc2_alt, Wfs2)
    tau_c = min(koh["rho0_sp"], math.sqrt(L / k)) / g.V_dik   # small-scale irradiance correlation time

    # PWM: on-time and mean energy density per pulse
    t_on = math.inf if g.pwm_f == 0 else g.pwm_D / g.pwm_f

    return dict(
        L=L, T=T, P=P_acik,
        W_fs=math.sqrt(Wfs2), W_LT=math.sqrt(WLT2), W_top=math.sqrt(Wtop2),
        sR2=sR2, Theta=Th, Lambda=La, sB2=sB2,
        zayif=(sR2 < 1 and sR2 * La**(5 / 6) < 1),     # criterion of AP pp. 264–265 (label only)
        sI2_K=math.expm1(lnX_K + lnY_K), sI2_i=math.expm1(lnX_i + lnY_i),
        I_LT0=I_LT0, I_ort=I_ort, I_zaman=g.pwm_D * I_ort,
        I_sicak_K=I_LT0 * q_K, I_sicak_i=I_LT0 * q_i,
        tau_c=tau_c, t_on=t_on,
        H_darbe=I_ort * t_on if math.isfinite(t_on) else math.nan,                 # mean per pulse
        H_sicak_K=I_LT0 * q_K * t_on if math.isfinite(t_on) else math.nan,         # exceeded with probability p
        H_sicak_i=I_LT0 * q_i * t_on if math.isfinite(t_on) else math.nan,         # (Assumption 10)
        **koh,                                              # rho0_*, r0_*, fG_*, tau0_* (pl, sp), theta0
        rc_ust=math.sqrt(rc2_ust), rc_alt=math.sqrt(rc2_alt),
        W_ST=math.sqrt(WST2_ust), I_ST=2 * P_acik / (math.pi * WST2_ust),
        kazanc_ust=WLT2 / WST2_ust, kazanc_alt=WLT2 / WST2_alt,
    )


# =============================================================================
# 7. REPORTING
# =============================================================================
def s3(x, en):
    """3 significant digits, right-aligned; a trailing decimal point is dropped (127. → 127, 0.750 stays)."""
    return f"{x:#.3g}".rstrip(".").rjust(en)


def rapor_basligi(g):
    k = dalga_sayisi(g)
    print("=" * 118)
    print("  ATMOSPHERIC LASER PROPAGATION — POWER DENSITY IN THE TARGET PLANE (Rev. 3.2)")
    print("=" * 118)
    print(f"  λ = {g.dalga_boyu*1e9:.1f} nm | P0 = {g.P0:g} W (CW, at output) | M² = {g.M2:g} | "
          f"W0 = {g.W0*1e3:g} mm | z0 = {g.z0:g} m"
          + ("   (W0, z0: default placeholder values)" if (g.W0, g.z0) == (5e-3, 0.0) else ""))
    print(f"  Cn² = {g.Cn2:.1e} m^-2/3 | l0 = {g.l0*1e3:g} mm | L0 = {g.L0:g} m | V⊥ = {g.V_dik:g} m/s | "
          f"T_1km = {g.T_1km:g} | σ_jit = {g.sigma_jit*1e6:g} μrad (radial RMS) | p = {g.p_asim:g}")
    print("  Drive: " + ("CW" if g.pwm_f == 0 else
                         f"PWM, D = {g.pwm_D:.0%}, f = {g.pwm_f:g} Hz, t_on = {g.pwm_D/g.pwm_f*1e3:.3g} ms")
          + f" | Ranges: {', '.join(f'{L:g}' for L in g.mesafeler)} m")
    print("-" * 118)
    print(f"  k = {k:.5e} rad/m | z_R = {rayleigh_menzili(g):.2f} m | "
          f"θ (half-angle) = {g.M2*g.dalga_boyu/(math.pi*g.W0)*1e6:.1f} μrad | "
          f"BPP = {g.M2*g.dalga_boyu/math.pi*1e6:.3f} mm·mrad")
    print("-" * 118)
    print("  ASSUMPTIONS AND VALIDITY LIMITS")
    print(VARSAYIMLAR)


def tablo_huzme_ve_turbulans(sonuclar):
    print("  TABLE 1 — Beam size and turbulence (same for CW and PWM)")
    print("  L [m] | T_atm | P [W] |  σ_R²  | Regime      | σ_I² Kolm | σ_I² l0,L0 | W_fs [cm] | W_LT [cm] | W_top [cm] | τ_c [ms]")
    print("  " + "-" * 114)
    for r in sonuclar:
        rejim = "weak" if r["zayif"] else "mod.-strong"
        print(f"  {r['L']:5.0f} | {r['T']:.3f} | {r['P']:5.2f} | {s3(r['sR2'], 6)} | {rejim:<11} | "
              f"{s3(r['sI2_K'], 9)} | {s3(r['sI2_i'], 10)} | {s3(r['W_fs']*100, 9)} | {s3(r['W_LT']*100, 9)} | "
              f"{s3(r['W_top']*100, 10)} | {r['tau_c']*1e3:8.2f}")
    print()


def tablo_guc_yogunlugu(sonuclar, baslik, g):
    pwm = g.pwm_f > 0                      # the time average and the pulse energy carry separate information only for PWM
    print(f"  TABLE 2 — Power densities [W/cm²], {baslik}")
    ust = ("  L [m] |   I_LT,0 (no jitter) |   ⟨I⟩ on | " + (" ⟨I⟩ time | " if pwm else "")
           + "  I_hot Kolm |   I_hot l0,L0 |   I_hot(l0)/⟨I⟩"
           + (" | H_pulse [J/cm²] |   H_hot(l0) [J/cm²]" if pwm else ""))
    print(ust)
    print("  " + "-" * (len(ust) - 2))
    for r in sonuclar:
        satir = f"  {r['L']:5.0f} | {s3(r['I_LT0']*1e-4, 20)} | {s3(r['I_ort']*1e-4, 8)} | "
        if pwm:
            satir += f"{s3(r['I_zaman']*1e-4, 9)} | "
        satir += f"{s3(r['I_sicak_K']*1e-4, 12)} | {s3(r['I_sicak_i']*1e-4, 13)} | {s3(r['I_sicak_i']/r['I_ort'], 15)}"
        if pwm:
            isaret = "*" if r["t_on"] > r["tau_c"] else " "      # t_on > τ_c: H_hot is an upper bound
            satir += f" | {s3(r['H_darbe']*1e-4, 15)} | {s3(r['H_sicak_i']*1e-4, 18)}{isaret}"
        print(satir)
    if pwm:
        print(f"  On-time t_on = D/f = {s3(g.pwm_D / g.pwm_f * 1e3, 0)} ms. H_pulse = ⟨I⟩ on · t_on (mean per "
              f"pulse). If t_on ≤ τ_c, each pulse sees a single frozen realisation of the turbulence.")
        print(f"  H_hot = I_hot(l0) · t_on: energy density exceeded by a fraction p = {g.p_asim:g} of the pulses (upper "
              f"edge of the band). Exact for t_on ≤ τ_c; in rows marked *, t_on > τ_c and it is an upper bound (τ_c: Table 1).")
    else:
        print("  CW: the time average equals ⟨I⟩ on; the energy density per pulse is defined only for PWM.")
    print(f"  Hot spot: the value that the on-state instantaneous intensity exceeds with probability p = {g.p_asim:g}.\n")


def tablo_koherans_ao(sonuclar):
    print("  TABLE 3 — Coherence and adaptive optics (AO) parameters, inner scale included (Assumption 12)")
    print("  L [m] | r0,pl [mm] | r0,sp [mm] | f_G,pl [Hz] | f_G,sp [Hz] | τ0,pl [ms] | τ0,sp [ms] | θ0 [μrad]")
    print("  " + "-" * 96)
    for r in sonuclar:
        print(f"  {r['L']:5.0f} | {s3(r['r0_pl']*1e3, 10)} | {s3(r['r0_sp']*1e3, 10)} | {r['fG_pl']:#11.4g} | "
              f"{r['fG_sp']:#11.4g} | {s3(r['tau0_pl']*1e3, 10)} | {s3(r['tau0_sp']*1e3, 10)} | {s3(r['theta0']*1e6, 9)}")
    print("  On a horizontal path the wave returning from the target beacon is spherical: the 'sp' columns apply to AO/FSM,")
    print("  'pl' (plane wave) is a reference. r0: D(r0) = 6.88 rad²; f_G = 0.427·V/r0; τ0 = 0.314·r0/V; θ0 = 0.314·r0,sp/L.")
    print("  Servo lag error σ² = (f_G/f_3dB)^(5/3) rad²: σ² ≤ 0.1 rad² requires f_3dB ≳ 4·f_G (Greenwood 1977).\n")


def tablo_gezinme_takip(sonuclar):
    print("  TABLE 4 — Beam wander and ideal tracking (FSM) — upper: AP 7.63, lower: full diffractive filter (Assumption 13)")
    print("  L [m] | √⟨r_c²⟩ [cm] upper/lower | W_LT [cm] | W_ST [cm] | I_LT,0 [W/cm²] | I_ST tracked [W/cm²] | "
          "tracking gain [%] upper/lower")
    print("  " + "-" * 114)
    for r in sonuclar:
        print(f"  {r['L']:5.0f} | {s3(r['rc_ust']*100, 12)} / {s3(r['rc_alt']*100, 8)} | {s3(r['W_LT']*100, 9)} | "
              f"{s3(r['W_ST']*100, 9)} | {s3(r['I_LT0']*1e-4, 14)} | {s3(r['I_ST']*1e-4, 20)} | "
              f"{100*(r['kazanc_ust']-1):#14.2f} / {100*(r['kazanc_alt']-1):#.2f}")
    print("  I_ST: peak power density with turbulence wander and platform jitter fully removed (computed with the upper value).\n")


# =============================================================================
# 8. PLOTS
# =============================================================================
def grafikleri_ciz(g, D_ornek=None, klasor="cikti", nokta=150):
    """Saves the range-dependent diameter, power density and scintillation plots as PNG files."""
    import matplotlib.pyplot as plt

    os.makedirs(klasor, exist_ok=True)
    D = g.pwm_D if D_ornek is None else D_ornek      # duty cycle for the time average (from the input)
    L_min, L_max = min(g.mesafeler), max(g.mesafeler)  # plot interval from the input ranges
    if L_min == L_max:
        L_min, L_max = 0.5 * L_min, 1.5 * L_max
    Ls = np.linspace(L_min, L_max, nokta)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sonuc = [hesapla(L, g) for L in Ls]
    dizi = lambda anahtar: np.array([r[anahtar] for r in sonuc])

    # Figure 1: beam diameters
    fig, ax = plt.subplots(figsize=(9, 5.5), dpi=150)
    ax.plot(Ls, 200 * dizi("W_fs"), "k--", label="Free space, 2W_fs (with M²)")
    ax.plot(Ls, 200 * dizi("W_LT"), "b-", label="Long-term incl. turbulence, 2W_LT")
    ax.plot(Ls, 200 * dizi("W_top"), "r-", label="Turbulence + jitter, 2W_top")
    ax.set(xlabel="Range L [m]", ylabel="1/e² beam diameter [cm]",
           title="Beam diameter in the target plane")
    ax.grid(True, ls=":")
    ax.legend()
    fig.tight_layout()
    yol1 = os.path.join(klasor, "huzme_capi.png")
    fig.savefig(yol1)
    plt.close(fig)

    # Figure 2: power densities (log) and scintillation indices
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(15, 5.5), dpi=150)
    a1.fill_between(Ls, 1e-4 * dizi("I_sicak_K"), 1e-4 * dizi("I_sicak_i"), color="m", alpha=0.25,
                    label=f"Instantaneous hot spot, p = {g.p_asim:g} (Kolmogorov – l0,L0)")
    # The two models can cross along the range; since the band does not show which one is on top,
    # the hot spot of each model is also drawn over the band
    a1.semilogy(Ls, 1e-4 * dizi("I_sicak_K"), "m--", label="Hot spot, Kolmogorov")
    a1.semilogy(Ls, 1e-4 * dizi("I_sicak_i"), "m-", label="Hot spot, incl. l0 and L0")
    a1.semilogy(Ls, 1e-4 * dizi("I_LT0"), "b--", label="Long-term peak without jitter, I_LT,0")
    a1.semilogy(Ls, 1e-4 * dizi("I_ort"), "r-", label="Mean, on-state ⟨I⟩")
    if D < 1:                                          # time average for a PWM input
        a1.semilogy(Ls, 1e-4 * D * dizi("I_ort"), "g:", label=f"Time average, PWM D = {D:.0%}")
    a1.set(xlabel="Range L [m]", ylabel="Power density [W/cm²]", title="Power density at the aim point")
    a1.grid(True, which="both", ls=":")
    a1.legend(fontsize=9)

    a2.semilogy(Ls, dizi("sR2"), "k--", label="Rytov variance σ_R²")
    a2.semilogy(Ls, dizi("sI2_K"), "b-", label="σ_I², Kolmogorov (AP 16.65)")
    a2.semilogy(Ls, dizi("sI2_i"), "r-", label="σ_I², incl. l0 and L0 (AP 8.17 + 9.106–9.112)")
    a2.set(xlabel="Range L [m]", ylabel="Dimensionless", title="On-axis scintillation index")
    a2.grid(True, which="both", ls=":")
    a2.legend(fontsize=9)
    fig.tight_layout()
    yol2 = os.path.join(klasor, "guc_yogunlugu_ve_calkanti.png")
    fig.savefig(yol2)
    plt.close(fig)
    return yol1, yol2


# =============================================================================
# 9. VERIFICATION TESTS
# =============================================================================
def dogrulama_testleri():
    """Independent checks of the model and the code. Each test prints the computed and the expected value."""
    ref = Girdiler(dalga_boyu=455e-9, P0=20.0, M2=2.0, W0=5e-3, z0=0.0, Cn2=1e-14, l0=5e-3,
                   L0=10.0, V_dik=5.0, T_1km=0.85, sigma_jit=50e-6, p_asim=1e-3)
    gecti = []
    print("Note: the tests run with fixed reference inputs and do not depend on the user inputs.\n")

    def kontrol(ad, hesap, beklenen, tol):
        ok = abs(hesap - beklenen) <= tol * abs(beklenen)
        gecti.append(ok)
        print(f"  [{'PASS' if ok else 'FAIL'}] {ad}: {hesap:.6g}  (expected {beklenen:.6g}, tolerance {tol*100:g}%)")

    def dogru_mu(ad, kosul):
        gecti.append(bool(kosul))
        print(f"  [{'PASS' if kosul else 'FAIL'}] {ad}")

    print("1) Independent hand calculation, L = 1 km (values obtained step by step with a calculator)")
    r = hesapla(1000.0, ref)
    for ad, anahtar, el, carpan in [("σ_R²", "sR2", 0.831958, 1), ("W_fs [cm]", "W_fs", 5.81478, 100),
                                    ("W_LT [cm]", "W_LT", 5.97534, 100), ("W_top [cm]", "W_top", 9.25768, 100),
                                    ("⟨I⟩ on [W/cm²]", "I_ort", 0.126277, 1e-4),
                                    ("I_LT,0 [W/cm²]", "I_LT0", 0.303112, 1e-4),
                                    ("Θ_ed", "Theta", 7.39391e-3, 1), ("Λ_ed", "Lambda", 0.171339, 1),
                                    ("σ_B² (₂F₁, with mpmath)", "sB2", 0.207085, 1),
                                    ("σ_I² Kolmogorov", "sI2_K", 0.208605, 1)]:
        kontrol(ad, r[anahtar] * carpan, el, 1e-4)

    print("2) Wave-model limits (AP 8.20): plane wave σ_B²/σ_R² → 1, spherical → 0.404")
    kontrol("plane wave (Θ=1, Λ=0)", huzme_rytov_varyansi(1.0, 0.0, 1.0), 3.86 * math.cos(5 * math.pi / 12), 1e-9)
    kontrol("spherical wave (Θ=0, Λ=0)", huzme_rytov_varyansi(0.0, 0.0, 1.0), 0.40393, 1e-4)
    alg = 3.86 * (0.40 * ((1 + 2 * r["Theta"])**2 + 4 * r["Lambda"]**2)**(5 / 12)
                  * math.cos(5 / 6 * math.atan((1 + 2 * r["Theta"]) / (2 * r["Lambda"])))
                  - 11 / 16 * r["Lambda"]**(5 / 6)) * r["sR2"]
    print(f"     info: algebraic approximation at 1 km (AP 8.23, exponent +5/12) = {alg:.4f}, exact = {r['sB2']:.4f}")

    print("3) Exact σ_G² (AP 8.17 + 3.22): reduces to the Kolmogorov ₂F₁ form (σ_B²) as Q_l → ∞")
    for Th, La in ((1.0, 0.0), (0.0, 0.0), (0.3, 0.2), (7.39e-3, 0.171)):
        kontrol(f"Θ = {Th:g}, Λ = {La:g}, Q_l = 1e12", sigma_G2_kesin(Th, La, 1.0, 1e12),
                huzme_rytov_varyansi(Th, La, 1.0), 1e-3)
    print("     info: the remaining 0.03% difference is the rounding of the 3.86 coefficient")

    print("4) GSM free-space identity: W_c²(Θ0² + N_SΛ0²) = ISO W_fs²")
    for z0 in (-50.0, 0.0, 50.0):
        g_z = replace(ref, z0=z0)
        kontrol(f"z0 = {z0:+.0f} m, L = 1 km", gsm_etkin_parametreler(1000.0, g_z)[2],
                serbest_uzay_yaricapi2(1000.0, g_z), 1e-10)

    print("5) Jitter convolution (Monte Carlo): mean peak = 2P/[π(W² + 2σ_r²L²)]")
    rng = np.random.default_rng(1)
    W, srL = 0.10, 0.08
    x, y = rng.normal(0, srL / math.sqrt(2), (2, 1_000_000))
    mc = np.mean(np.exp(-2 * (x**2 + y**2) / W**2)) * 2 / (math.pi * W**2)
    kontrol("MC / analytic", mc, 2 / (math.pi * (W**2 + 2 * srL**2)), 1e-2)

    print("6) Hot-spot quantile: jitter only → analytic q = (1 − p)^(1/β_p)")
    kontrol("β_p = 0.8, p = 1e-3", sicak_nokta_carpani(math.inf, math.inf, 0.8, 1e-3), (1 - 1e-3)**(1 / 0.8), 1e-5)

    print("7) Hot-spot quantile: FFT convolution ↔ Monte Carlo (α=1.0, β=1.1, β_p=1.0, p=1e-3)")
    a, b, bp = 1.0, 1.1, 1.0
    h = rng.gamma(a, 1 / a, 4_000_000) * rng.gamma(b, 1 / b, 4_000_000) * rng.random(4_000_000)**(1 / bp)
    kontrol("FFT / MC", sicak_nokta_carpani(a, b, bp, 1e-3), float(np.quantile(h, 1 - 1e-3)), 2e-2)

    print("8) Dimensional analysis: all lengths scaled by s = 1000 (Cn² × s^(−2/3))")
    s = 1000.0
    g_s = replace(ref, dalga_boyu=ref.dalga_boyu * s, W0=ref.W0 * s, l0=ref.l0 * s, L0=ref.L0 * s,
                  Cn2=ref.Cn2 * s**(-2 / 3))
    L, Ls = 2000.0, 2000.0 * s

    def boyutsuzlar(L_, g_):
        sR2 = rytov_varyansi(L_, g_)
        Th, La, _ = gsm_etkin_parametreler(L_, g_)
        lnX_i, lnY_i, _, _ = log_varyanslar_ic_dis_olcek(Th, La, sR2, L_, g_)
        return sR2, huzme_rytov_varyansi(Th, La, sR2), lnX_i, lnY_i

    for ad, v1, v2 in zip(("σ_R² invariant", "σ_B² invariant", "σ²_lnX(l0,L0) invariant", "σ²_lnY(l0) invariant"),
                          boyutsuzlar(L, ref), boyutsuzlar(Ls, g_s)):
        kontrol(ad, v2, v1, 1e-9)
    kontrol("W_turb² ∝ s²", turbulans_genislemesi2(Ls, g_s) / s**2, turbulans_genislemesi2(L, ref), 1e-9)
    kontrol("W_fs² ∝ s²", serbest_uzay_yaricapi2(Ls, g_s) / s**2, serbest_uzay_yaricapi2(L, ref), 1e-9)

    # ---- 9–12: FIRST-PRINCIPLES TESTS — closed forms against the book's basic integrals ----
    print("9) Closed forms ↔ AP (8.17) double integral (direct numerical; uses no closed form)")

    def ap817_cift_integral(Th, La, Ql=math.inf):
        """η: first half-period + oscillatory QAWF quadrature, ξ: adaptive quadrature."""
        Tb = 1 - Th

        def ic(a, b):
            a = abs(a)
            if a == 0:
                return 0.0

            def G_(e):
                v = e**(-11 / 6) * math.exp(-b * e)
                if math.isfinite(Ql):
                    x = e / Ql
                    v *= (1 + 1.802 * x**0.5 - 0.254 * x**(7 / 12)) * math.exp(-x)
                return v

            e1 = math.pi / a
            return (integrate.quad(lambda e: G_(e) * (1 - math.cos(a * e)), 0, e1,
                                   limit=400, epsabs=0, epsrel=1e-10)[0]
                    + integrate.quad(G_, e1, np.inf, limit=400, epsabs=0, epsrel=1e-10)[0]
                    - integrate.quad(G_, e1, np.inf, weight="cos", wvar=a, limlst=200)[0])

        return C_AP817 * integrate.quad(lambda xi: ic(xi * (1 - Tb * xi), La * xi**2), 0, 1,
                                        limit=200, epsabs=0, epsrel=1e-8)[0]

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", integrate.IntegrationWarning)
        for Th, La in ((1.0, 0.0), (7.39e-3, 0.171), (2.07e-4, 0.0288)):
            kontrol(f"σ_B² ₂F₁ (Θ = {Th:g}, Λ = {La:g})", huzme_rytov_varyansi(Th, La, 1.0),
                    ap817_cift_integral(Th, La), 5e-4)
        for Th, La, Ql in ((0.427, 0.989, 3.15), (0.5, 0.5, 1.0), (7.39e-3, 0.171, 31.5), (2.07e-4, 0.0288, 189.0)):
            kontrol(f"σ_G² exact (Θ = {Th:g}, Λ = {La:g}, Q_l = {Ql:g})", sigma_G2_kesin(Th, La, 1.0, Ql),
                    ap817_cift_integral(Th, La, Ql), 1e-4)

    print("10) Long-term on-axis mean: Gaussian approximation (AP 7.45) ↔ full EHF integral (AP 7.38–7.44)")
    Csp = 3 / 8 * 8 * math.pi**2 * 0.033 * math.gamma(1 / 6) / (2**(5 / 3) * 5 / 3 * math.gamma(11 / 6))  # 1.0927
    k = dalga_sayisi(ref)
    for L in (1000.0, 6000.0):
        r = hesapla(L, ref)
        Wfs2 = r["W_fs"]**2
        y = 0.5 * Csp * ref.Cn2 * k**2 * L * (4 * L * (2 * L / (k * Wfs2)) / k)**(5 / 6)   # AP 7.44, Λ → Λ_fs
        for ad, cj, W2 in (("no jitter", 0.0, r["W_LT"]**2),
                           ("incl. jitter", 2 * (ref.sigma_jit * L)**2 / Wfs2, r["W_top"]**2)):
            ehf = 2 * integrate.quad(lambda t: t * math.exp(-t * t * (1 + cj) - y * t**(5 / 3)),
                                     0, np.inf, epsabs=0, epsrel=1e-10)[0]
            kontrol(f"L = {L:g} m, {ad}: peak ratio Gauss / EHF", Wfs2 / W2, ehf, 0.04)
    print("     info: the 4% tolerance covers the known error of the (7.45) Gaussian approximation in this scenario (≤ 3.2%)")

    print("11) Validity domain (Assumption 7): receiver-plane circle, box limits, classification and NaN")
    zR = rayleigh_menzili(ref)
    artik = 0.0
    for s_ in (-2.0, 0.0, 0.5, 1.0, 2.0, 30.0):
        g_s = replace(ref, z0=s_ * zR)
        for L in np.geomspace(1.0, 5e4, 60):
            X, La, _ = gsm_etkin_parametreler(L, g_s)
            Y = La / ref.M2
            artik = max(artik, abs(X * X + Y * Y - X - s_ * Y))
    dogru_mu(f"circle X² + Y² − X − s·Y = 0, s = z0/z_R (360 points, largest residual {artik:.1e})", artik < 1e-10)
    A = 2.0                                               # analytic box limits for s = 1
    g1 = replace(ref, z0=zR)
    kontrol("s = 1: max. Θ_ed = c = (1 + √2)/2 at L = (A − √A)·z_R",
            gsm_etkin_parametreler((A - math.sqrt(A)) * zR, g1)[0], C_ALAN, 1e-9)
    kontrol("s = 1: min. Θ_ed = 1 − c at L = (A + √A)·z_R",
            gsm_etkin_parametreler((A + math.sqrt(A)) * zR, g1)[0], 1 - C_ALAN, 1e-9)
    kontrol("s = 1: max. Λ_ed/M² = c at L = √A·z_R",
            gsm_etkin_parametreler(math.sqrt(A) * zR, g1)[1] / ref.M2, C_ALAN, 1e-9)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        tutarli = True
        for s_ in (-1.0, 0.5, 1.0, 2.0, 3000.0 / zR):
            g_s = replace(ref, z0=s_ * zR)
            for L in np.geomspace(1.0, 2e4, 20):
                r = hesapla(float(L), g_s)
                degerler = [r[a] for a in ("sI2_K", "sI2_i", "I_sicak_K", "I_sicak_i")]
                gercel = all(isinstance(v, float) for v in degerler) and math.isfinite(r["I_LT0"])
                if calkanti_alani(r["Theta"], r["Lambda"], ref.M2) == "disinda":
                    tutarli &= gercel and all(math.isnan(v) for v in degerler)
                else:
                    tutarli &= gercel and all(math.isfinite(v) for v in degerler)
        dogru_mu("z0/z_R ∈ {−1, ½, 1, 2, 34.8}, L = 1 m–20 km (100 points): finite inside the box, NaN outside", tutarli)
        dogru_mu("z0 = −z_R (divergent), L = 1 m–20 km: all in the validated region",
                 all(calkanti_alani(*gsm_etkin_parametreler(L, replace(ref, z0=-zR))[:2], ref.M2)
                     == "dogrulanmis" for L in np.geomspace(1.0, 2e4, 20)))
        r = hesapla(6000.0, replace(ref, z0=2 * zR))
        dogru_mu("z0 = 2·z_R, L = 6 km (Θ_ed ≈ −0.03): finite by extrapolation", math.isfinite(r["I_sicak_K"]))
        r = hesapla(3000.0, replace(ref, z0=3000.0))
        dogru_mu("z0 = 3 km, L = 3 km (focus, Λ_ed/M² ≈ 35): NaN, mean density finite",
                 math.isnan(r["sI2_K"]) and math.isfinite(r["I_LT0"]))

    print("12) SciPy hyp2f1 self-check, far-field region |z| ≈ 1 (mpmath, 30 digits)")
    try:
        import mpmath as mp
    except ImportError:
        print("  [SKIPPED] mpmath not installed (pip install mpmath)")
    else:
        mp.mp.dps = 30
        for Th, La in ((2.07e-4, 0.0288), (7.39e-3, 0.171)):
            F = mp.hyp2f1(-mp.mpf(5) / 6, mp.mpf(11) / 6, mp.mpf(17) / 6, mp.mpc(1 - Th, La))
            sB2_mp = float(3.86 * ((mp.expjpi(mp.mpf(5) / 12) * F).real
                                   - mp.mpf(11) / 16 * mp.mpf(La)**(mp.mpf(5) / 6)))
            kontrol(f"σ_B²/σ_R² (Θ = {Th:g}, Λ = {La:g})", huzme_rytov_varyansi(Th, La, 1.0), sB2_mp, 1e-10)

    print("13) Hot spot with radial component: grouped FFT ↔ semi-analytic tail integral P(h > q)")
    from scipy.special import gammaincc

    def kuyruk_ref(q, a0, b, bp, Cr, nu=500, nt=8000):
        """P(h > q) = ∫₀¹du ∫ p_lnY(t)·Q(α(z), α(z)·q·e^(−z−t)) dt,  z = ln(u)/β_p (u ~ U(0,1), exact)."""
        u, wu = np.polynomial.legendre.leggauss(nu)
        u, wu = (u + 1) / 2, wu / 2
        z = np.log(u) / bp
        aZ = 1 / (1 / a0 + Cr * (-z) / 2)
        t = np.linspace(-30.0, 7.0, nt)
        pY = np.exp(b * math.log(b) + b * t - b * np.exp(t) - math.lgamma(b))
        Q = gammaincc(aZ[:, None], aZ[:, None] * q * np.exp(-z[:, None] - t[None, :]))
        return float(wu @ (Q @ pY) * (t[1] - t[0]))

    for ad, a, b, bp, Cr in (("6 km-like", 2.30, 1.14, 0.997, 1.155), ("strong radial", 3.0, 2.0, 0.5, 8.0),
                             ("weak", 400.0, 300.0, 1.2, 0.05)):
        q = sicak_nokta_carpani(a, b, bp, 1e-3, Cr)
        kontrol(f"{ad}: P(h > q_FFT = {q:.4g})", kuyruk_ref(q, a, b, bp, Cr), 1e-3, 0.01)

    print("14) Wave structure function and AO parameters: two asymptotic limits and the book's relations")
    L, k = 2000.0, dalga_sayisi(ref)
    C = ref.Cn2 * k**2 * L
    g_K = replace(ref, l0=1e-9)                       # Kolmogorov limit (κ_l → ∞)
    for dalga, w in (("duzlem", 1.0), ("kuresel", 3 / 8)):
        for ad, hedef in (("ρ0", 2.0), ("r0", 6.88)):
            kontrol(f"{ad}, {dalga}, l0 → 0 ↔ (D_KOLM·w·Cn²k²L/{hedef:g})^(−3/5)", yapi_yaricapi(L, g_K, dalga, hedef),
                    (D_KOLM * w * C / hedef)**(-3 / 5), 1e-6)
    print("     info: coefficients ρ0: 1.457 | 0.546, r0: 0.4235 | 0.1588 (book AP 6.64, 6.71: 1.46 | 0.55; r0: 0.423 | 0.16)")
    rho = 1e-4 * ref.l0                               # ρ ≪ l0: D → A·ρ², A = π²·0.033·Σ c_j·Γ(1+s_j)·κ_l^(1/3)·Cn²k²L
    A = math.pi**2 * 0.033 * sum(c * math.gamma(1 + s) for s, c in SPEKTRUM_TERIMLERI) * (3.3 / ref.l0)**(1 / 3) * C
    kontrol("ρ ≪ l0, plane: D/ρ² ↔ A", yapi_fonksiyonu(rho, L, ref, "duzlem") / rho**2, A, 1e-4)
    kontrol("ρ ≪ l0, spherical: D/ρ² ↔ A/3", yapi_fonksiyonu(rho, L, ref, "kuresel") / rho**2, A / 3, 1e-4)
    p_K = koherans_parametreleri(L, g_K)
    kontrol("θ0 = 0.314·r0,sp/L ↔ AP (14.37) [2.91·k²Cn²·(3/8)·L^(8/3)]^(−3/5)", p_K["theta0"],
            (2.91 * k**2 * ref.Cn2 * 3 / 8 * L**(8 / 3))**(-3 / 5), 5e-3)
    kontrol("f_G = 0.427·V/r0,pl ↔ Greenwood integral [0.102·k²Cn²·V^(5/3)·L]^(3/5)", p_K["fG_pl"],
            (0.102 * k**2 * ref.Cn2 * ref.V_dik**(5 / 3) * L)**(3 / 5), 5e-3)
    kontrol("f_G·τ0 = 0.134", p_K["fG_sp"] * p_K["tau0_sp"], 0.134, 1e-3)
    try:
        import mpmath as mp
    except ImportError:
        print("  [SKIPPED] mpmath not installed: comparison of D(ρ) with the direct Bessel integral")
    else:
        mp.mp.dps = 30                                # 20 digits would bias the reference by about 2e-5
        kl, rho = 3.3 / ref.l0, ref.l0

        def kPhi(kap):                                # κ·Φn(κ)·[1 − J0(κρ)], modified spectrum, L0 = ∞
            return (0.033 * ref.Cn2 * (1 + 1.802 * kap / kl - 0.254 * (kap / kl)**(mp.mpf(7) / 6))
                    * mp.exp(-(kap / kl)**2) * kap**(mp.mpf(-8) / 3) * (1 - mp.besselj(0, kap * rho)))

        kesit = [mp.mpf(0)] + [j * mp.pi / rho for j in range(1, 40)] + [mp.inf]
        kontrol("D(ρ = l0), plane: closed form ↔ AP (6.58) Bessel integral (mpmath)",
                yapi_fonksiyonu(rho, L, ref, "duzlem"), float(8 * mp.pi**2 * k**2 * L * mp.quad(kPhi, kesit)), 1e-5)

    print("15) Beam wander (AP 7.63): special cases from the book and report values")
    g_z = replace(ref, Cn2=1e-22)                     # weak fluctuations: turbulence broadening negligible
    L = 2000.0
    k0W0 = 2 * math.pi / ref.L0 * ref.W0
    kontrol("collimated, weak ↔ AP (6.97): (7.25/3)·Cn²L³W0^(−1/3)·[1 − (κ0²W0²/(1 + κ0²W0²))^(1/6)]",
            isin_gezinmesi(L, g_z), 7.25 / 3 * g_z.Cn2 * L**3 * ref.W0**(-1 / 3)
            * (1 - (k0W0**2 / (1 + k0W0**2))**(1 / 6)), 1e-6)
    zR = rayleigh_menzili(ref)
    g_o = replace(g_z, z0=(L - math.sqrt(L**2 - 4 * zR**2)) / 2, L0=1e15)   # F0 = L: focused on the target, κ0 → 0
    Wc2, Th0, _ = cikis_parametreleri(L, g_o)
    kontrol(f"focused (Θ0 = {Th0:.0e}), κ0 → 0 ↔ AP (6.96): 7.25·(3/8)·Cn²L³W_c^(−1/3)", isin_gezinmesi(L, g_o),
            7.25 * 3 / 8 * g_o.Cn2 * L**3 * Wc2**(-1 / 6), 1e-5)
    kontrol("6 km, default: √⟨r_c²⟩ AP 7.63 [cm] ↔ report Rev. 3", 100 * math.sqrt(isin_gezinmesi(6000.0, ref)),
            12.563, 1e-3)
    kontrol("6 km, default: √⟨r_c²⟩ full diffractive filter [cm] ↔ report Rev. 3",
            100 * math.sqrt(isin_gezinmesi(6000.0, ref, kirinim=True)), 9.785, 1e-3)

    print("16) PWM pulse energies: H_pulse = ⟨I⟩·t_on, H_hot = I_hot·t_on; undefined for CW (NaN)")
    g_p = replace(ref, pwm_D=0.5, pwm_f=1000.0)       # t_on = 0.5 ms
    r = hesapla(1000.0, g_p)
    kontrol("H_pulse = ⟨I⟩ on · t_on (1 km)", r["H_darbe"], r["I_ort"] * 5e-4, 1e-12)
    kontrol("H_hot(l0) = I_hot(l0) · t_on (1 km)", r["H_sicak_i"], r["I_sicak_i"] * 5e-4, 1e-12)
    kontrol("H_hot(l0) / H_pulse = I_hot(l0) / ⟨I⟩", r["H_sicak_i"] / r["H_darbe"], r["I_sicak_i"] / r["I_ort"], 1e-12)
    r = hesapla(1000.0, ref)
    dogru_mu("H_pulse and H_hot undefined for CW (NaN)", all(math.isnan(r[a]) for a in ("H_darbe", "H_sicak_K", "H_sicak_i")))

    # ---- 17–19: NUMERICAL ROBUSTNESS (Rev. 3.2) — quantities that are differences of two nearly equal numbers ----
    print("17) Beam wander, numerical robustness: cancellation-free kernel and extreme far-field beams")
    c0 = (ref.L0 / (2 * math.pi))**2
    kontrol("cancellation-free kernel ↔ direct difference (W² = κ0⁻², ordinary region)", _gezinme_cekirdegi(c0, c0),
            c0**(-1 / 6) - (2 * c0)**(-1 / 6), 1e-13)
    # Reference values: mpmath (50 digits), in the variable s = 1 − ξ, with binary breakpoints near the transmitter end
    # and around the focus. Rev. 3.1 was wrong in these cases: diffractive filter ⟨r_c²⟩ < 0 ("math domain error") or 75% low.
    for ad, d, L, ust, alt in (
            ("CO₂ far field (Λ0 ≈ 10⁵), z0 = 0", dict(dalga_boyu=10.6e-6, M2=50.0, W0=0.196e-3, z0=0.0, Cn2=1e-15, L0=0.118),
             2000.0, 1.7229909527984883e-4, 1.466131843079378e-9),
            ("focus 2.6 mm beyond the transmitter", dict(dalga_boyu=10.6e-6, M2=60.0, W0=0.43e-3, z0=2.6e-3, Cn2=1e-19, l0=2e-4,
                                                 L0=0.08), 35000.0, 9.5085627294354822e-11, 7.5471724842816371e-11),
            ("divergent, z0 = −9 mm", dict(dalga_boyu=455e-9, M2=10.0, W0=0.19e-3, z0=-9e-3, Cn2=3e-17, l0=1e-3, L0=1.5e-3),
             20000.0, 1.5986042716184061e-8, 7.1319594564565847e-9)):
        g_u = replace(ref, **d)
        with warnings.catch_warnings(record=True) as uyari:
            warnings.simplefilter("always")
            kontrol(f"{ad}, L = {L / 1000:g} km, upper ⟨r_c²⟩ ↔ mpmath", isin_gezinmesi(L, g_u), ust, 1e-10)
            kontrol(f"{ad}, L = {L / 1000:g} km, diffractive ⟨r_c²⟩ ↔ mpmath", isin_gezinmesi(L, g_u, kirinim=True), alt, 1e-10)
        dogru_mu(f"{ad}: no warning", not uyari)

    print("18) Structure function, small argument: 1 − ₁F₁(s; 1; −x) cancellation-free (the IntegrationWarning of Rev. 3.1)")
    try:
        import mpmath as mp
    except ImportError:
        print("  [SKIPPED] mpmath not installed: 30-digit comparison of 1 − ₁F₁")
    else:
        mp.mp.dps = 30
        enb = 0.0
        for s, _ in SPEKTRUM_TERIMLERI:
            for x in (1e-12, 1e-6, 1e-3, 0.1, 0.49, 0.5, 2.0, 50.0, 1e4):
                kesin = float(1 - mp.hyp1f1(s, 1, -x))
                enb = max(enb, abs(bir_eksi_hyp1f1(s, x) - kesin) / abs(kesin))
        dogru_mu(f"bir_eksi_hyp1f1 ↔ mpmath, x = 10⁻¹²…10⁴ (27 points, largest relative error {enb:.1e})", enb < 1e-13)
    g_w = replace(ref, W0=1e-3, Cn2=1e-12, sigma_jit=50e-6)   # input for which Rev. 3.1 issued an IntegrationWarning at 3 and 6 km
    with warnings.catch_warnings():
        warnings.simplefilter("error", integrate.IntegrationWarning)
        try:
            for L in (100.0, 1000.0, 3000.0, 6000.0):
                koherans_parametreleri(L, g_w)
            uyarisiz = True
        except integrate.IntegrationWarning:
            uyarisiz = False
    dogru_mu("W0 = 1 mm, Cn² = 10⁻¹², L = 0.1–6 km: no IntegrationWarning in the coherence calculation", uyarisiz)

    print("19) σ_G² and σ²_lnX: cancellation-free differences ↔ direct differences (ordinary) and mpmath (extreme)")
    p_, a_ = 2.0, 0.7                                 # ordinary region: the direct difference does not cancel
    for s, _ in SPEKTRUM_TERIMLERI:
        u = a_ / p_
        kontrol(f"σ_G² square bracket, s = {s:.3g}, a/p = 0.35", p_**-s * (2 * math.sin(s * math.atan(u) / 2)**2
                - math.cos(s * math.atan(u)) * math.expm1(-s / 2 * math.log1p(u * u))),
                p_**-s - (complex(p_, a_)**-s).real, 1e-13)
    Th, La, _ = gsm_etkin_parametreler(2000.0, ref)
    sR2 = rytov_varyansi(2000.0, ref)
    Ql = 10.89 * 2000.0 / (dalga_sayisi(ref) * ref.l0**2)
    Q0 = 64 * math.pi**2 * 2000.0 / (dalga_sayisi(ref) * ref.L0**2)
    Tb = 1 - Th
    cc = 1 / 3 - Tb / 2 + Tb**2 / 5
    etaX = 1 / (0.38 / (1 - 3.21 * Tb + 5.29 * Tb**2) + 0.47 * sR2 * Ql**(1 / 6) * (cc / (1 + 2.20 * Tb))**(6 / 7))

    def F(eta):                                       # (9.108)/(9.110), the direct form of Rev. 3.1
        rr = eta / (eta + Ql)
        return 0.49 * sR2 * cc * (eta * Ql / (eta + Ql))**(7 / 6) * (1 + 1.75 * rr**0.5 - 0.25 * rr**(7 / 12))

    kontrol("σ²_lnX (l0,L0), 2 km default: cancellation-free ↔ direct F(η_X) − F(η_X·Q0/(η_X + Q0))",
            log_varyanslar_ic_dis_olcek(Th, La, sR2, 2000.0, ref)[0], F(etaX) - F(etaX * Q0 / (etaX + Q0)), 1e-12)
    try:
        import mpmath as mp
    except ImportError:
        print("  [SKIPPED] mpmath not installed: extreme-case comparisons")
    else:
        mp.mp.dps = 40
        enb = 0.0
        for p_, a_ in ((1e3, 0.25), (1e5, 0.1), (31.6, 1e-6)):    # Q_l ≪ 1: a/p ≪ 1, the direct difference loses digits
            for s, _ in SPEKTRUM_TERIMLERI:
                u = a_ / p_
                yeni = p_**-s * (2 * math.sin(s * math.atan(u) / 2)**2 - math.cos(s * math.atan(u))
                                 * math.expm1(-s / 2 * math.log1p(u * u)))
                kesin = float(mp.mpf(p_)**(-mp.mpf(s)) - mp.re(mp.mpc(p_, a_)**(-mp.mpf(s))))
                enb = max(enb, abs(yeni - kesin) / abs(kesin))
        dogru_mu(f"σ_G² square bracket, a/p = 3·10⁻⁸…2.5·10⁻⁴ ↔ mpmath (largest relative error {enb:.1e})", enb < 1e-12)
        g_L, L = replace(ref, Cn2=1e-9, l0=1e-3, L0=3e-3), 50000.0   # Q0 ≫ η_X: strong turbulence, small outer scale
        Th, La, _ = gsm_etkin_parametreler(L, g_L)
        sR2 = rytov_varyansi(L, g_L)
        k = dalga_sayisi(g_L)
        Ql = 10.89 * L / (k * g_L.l0**2)
        Q0 = 64 * math.pi**2 * L / (k * g_L.L0**2)
        Tb = 1 - Th
        cc = 1 / 3 - Tb / 2 + Tb**2 / 5
        etaX = 1 / (0.38 / (1 - 3.21 * Tb + 5.29 * Tb**2) + 0.47 * sR2 * Ql**(1 / 6) * (cc / (1 + 2.20 * Tb))**(6 / 7))

        def F_mp(eta):
            eta, q = mp.mpf(eta), mp.mpf(Ql)
            rr = eta / (eta + q)
            return (0.49 * mp.mpf(sR2) * mp.mpf(cc) * (eta * q / (eta + q))**(mp.mpf(7) / 6)
                    * (1 + mp.mpf("1.75") * mp.sqrt(rr) - mp.mpf("0.25") * rr**(mp.mpf(7) / 12)))

        e2 = mp.mpf(etaX) * mp.mpf(Q0) / (mp.mpf(etaX) + mp.mpf(Q0))
        kontrol(f"σ²_lnX, Cn² = 10⁻⁹, L0 = 3 mm, 50 km (Q0/η_X = {Q0 / etaX:.0e}; error 3·10⁻⁴ in Rev. 3.1) ↔ mpmath",
                log_varyanslar_ic_dis_olcek(Th, La, sR2, L, g_L)[0], float(F_mp(etaX) - F_mp(e2)), 1e-12)

    print("20) Hot-spot quantile outside the computation range: hesapla() does not stop; that model's hot spot NaN + warning")
    try:                                              # the contract of the low-level function is unchanged: RuntimeError
        sicak_nokta_carpani(10.0, 10.0, 1e-3, 0.1)
        hata_verdi = False
    except RuntimeError:
        hata_verdi = True
    dogru_mu("sicak_nokta_carpani(α = β = 10, β_p = 10⁻³, p = 0.1): RuntimeError (q < e⁻⁹⁰)", hata_verdi)
    g_j = replace(ref, sigma_jit=1.6e-3, p_asim=0.1)  # jitter much larger than the beam (β_p ≪ 1); Rev. 3.1 stops here
    r_j = None
    with warnings.catch_warnings(record=True) as uyari:
        warnings.simplefilter("always")
        try:
            r_j = hesapla(2000.0, g_j)
        except RuntimeError:
            pass
    dogru_mu("σ_jit = 1.6 mrad, p = 0.1, L = 2 km: hesapla() returns without an exception", r_j is not None)
    if r_j is not None:
        dogru_mu("hot spot of both models NaN and two warnings", math.isnan(r_j["I_sicak_K"]) and math.isnan(r_j["I_sicak_i"])
                 and sum("outside the computation range" in str(u.message) for u in uyari) == 2)
        dogru_mu("other outputs finite (W_LT, ⟨I⟩, σ_I², ρ0, r0, ⟨r_c²⟩)",
                 all(math.isfinite(r_j[a]) for a in ("W_LT", "I_ort", "sI2_K", "sI2_i", "rho0_sp", "r0_pl", "rc_ust", "rc_alt")))

    print("21) Hot spot, jitter much larger than the beam (β_p ≪ 1, p = 10⁻²): single-group check ↔ semi-analytic tail")

    def kuyruk_z(q, a0, b, bp, Cr, nz=1000, nt=1500):
        """P(h > q) = ∫ β_p·e^(β_p·z)·P(X_α(z)·Y > q·e^(−z)) dz, z = ln h_p ∈ [−60, 0]. For β_p ≪ 1 the mass of h_p is
        spread almost uniformly along the z axis, so a uniform z grid is used instead of the u-integral of test 13."""
        z = np.linspace(-60.0, 0.0, nz)
        wz = bp * np.exp(bp * z) * (z[1] - z[0])
        wz[[0, -1]] *= 0.5
        aZ = 1 / (1 / a0 + Cr * (-z) / 2)
        t = np.linspace(-30.0, 7.0, nt)
        pY = np.exp(b * math.log(b) + b * t - b * np.exp(t) - math.lgamma(b)) * (t[1] - t[0])
        return float(wz @ (gammaincc(aZ[:, None], aZ[:, None] * q * np.exp(-z[:, None] - t[None, :])) @ pY))

    for ad, a, b, bp, Cr, eski in (("α = 1.5, Cr = 2.6, β_p = 0.003", 1.5, 1.05, 0.003, 2.6, 43),
                                   ("α = 0.6, Cr = 5, β_p = 0.006", 0.6, 1.0, 0.006, 5.0, 13)):
        q = sicak_nokta_carpani(a, b, bp, 1e-2, Cr)
        kontrol(f"{ad}: P(h > q_FFT = {q:.4g}) (the single group of Rev. 3.1 gave q {eski}% too low)",
                kuyruk_z(q, a, b, bp, Cr), 1e-2, 0.01)
    gecer = all(_tek_grup_katki_ln(math.log(sicak_nokta_carpani(a, b, bp, 1e-3, Cr)), a, b, bp, Cr, 2e-3)
                <= math.log(SICAK_TEK_GRUP_ESIGI * 1e-3)
                for a, b, bp, Cr in ((2.30, 1.14, 0.997, 1.155), (3.0, 2.0, 0.5, 8.0), (400.0, 300.0, 1.2, 0.05)))
    dogru_mu("in the three cases of test 13 the single-group check passes: no second pass, same result as Rev. 3.1", gecer)

    print(f"\nResult: {sum(gecti)}/{len(gecti)} tests passed.")
    return all(gecti)


# =============================================================================
# 10. MAIN PROGRAM
# =============================================================================
def main(g=None):
    """Produces the report with the given inputs. g: Girdiler object (defaults if not given).
    The CW table is always computed with the same inputs (D = 1); if the input is PWM (f > 0), a PWM table
    with the user's D and f is given in addition."""
    g = Girdiler() if g is None else g
    girdileri_dogrula(g)
    g_cw = replace(g, pwm_D=1.0, pwm_f=0.0)                  # CW comparison with the same inputs
    sonuc_cw = [hesapla(L, g_cw) for L in g.mesafeler]
    sonuc_pwm = [hesapla(L, g) for L in g.mesafeler] if g.pwm_f > 0 else None

    rapor_basligi(g)
    tablo_huzme_ve_turbulans(sonuc_cw)
    tablo_guc_yogunlugu(sonuc_cw, "CW", g_cw)
    if sonuc_pwm is not None:
        tablo_guc_yogunlugu(sonuc_pwm, f"PWM (D = {g.pwm_D:.0%}, f = {g.pwm_f:g} Hz)", g)
    tablo_koherans_ao(sonuc_cw)                              # independent of the drive
    tablo_gezinme_takip(sonuc_cw)

    yollar = grafikleri_ciz(g)
    for yol in yollar:
        print(f"  Plot saved: {os.path.abspath(yol)}")
    try:                                                     # show the plots inline in Jupyter
        from IPython import get_ipython
        from IPython.display import Image, display
        if get_ipython() is not None:
            for yol in yollar:
                display(Image(filename=yol))
    except ImportError:
        pass


if __name__ == "__main__":
    import sys
    if "--test" in sys.argv:
        sys.exit(0 if dogrulama_testleri() else 1)

    # ============================ INPUTS (change the values here) ============================
    girdiler = Girdiler(
        dalga_boyu=455e-9,     # λ [m]
        P0=20.0,               # CW output power [W], measured at the collimator output
        M2=2.0,                # M² [-] (measured, x = y)
        W0=5e-3,               # waist radius, D4σ/2 [m]                                            ← enter from the M² report
        z0=0.0,                # waist position from the output, + in the propagation direction [m] ← enter from the M² report
        pwm_D=1.0,             # duty cycle [0–1]; 1 for CW
        pwm_f=0.0,             # PWM frequency [Hz], 0–2000; 0 for CW
        Cn2=1e-14,             # refractive-index structure parameter [m^(−2/3)]
        l0=5e-3,               # inner scale [m]
        L0=10.0,               # outer scale [m]
        V_dik=5.0,             # wind speed perpendicular to the beam [m/s]
        T_1km=0.85,            # transmittance of a 1 km path [-]
        sigma_jit=50e-6,       # pointing jitter, total radial RMS [rad]
        p_asim=1e-3,           # hot-spot exceedance probability [-]
        mesafeler=(100, 1000, 2000, 3000, 4000, 5000, 6000),   # table ranges [m]
    )
    main(girdiler)
