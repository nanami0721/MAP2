# Stage 3 offline continuum candidate

Status: parent source/model frozen2026-11-18; formal64×96 generation v3
is complete; full numerical qualification failed and the failure evidence
is retained. No broad production table is accepted. All changes are confined to
opacity tools/data and this opacity-specific document.

## Physical model and source handling

The frozen EOS microphysics bundle is verified by `frozen_model` before use.
Every opacity state calls the exact nonideal free-energy equilibrium and uses
its resolved `_n` and `ne`. The frozen abundances, energy zero, EOS microstates
and occupation treatment are unchanged. Metals still supply EOS electrons;
metal continuum cross sections are omitted.

`solver/tools/opacity/sources.py` parses the actual source formats strictly:
820 complete HI nl states n1–40, 99 HeI LS cross sections, 99 identified HeI
core-ground negative-energy levels, and the van Hoof2014 81×146 Gaunt grid.
Hydrogen header n is the principal quantum number, confirmed against binding
1/n²; it is not the position within an l symmetry despite the generic header
explanation. Four-digit source photon energies can differ from five-digit
binding energies by roundoff; a relative 1e-4 check tolerates only that printed
precision. Threshold-aligned curves include the exact EOS edge explicitly.

HI shell cross sections are sum_l (2l+1) sigma_nl / n². HeII uses hydrogenic
Z=2 energy and area scaling, followed by translation to its frozen EOS threshold.
HeI NIST low-level labels are recovered from the exact frozen raw CSV row
matching both excitation energy and statistical weight. Configuration,
spin, L, parity and n select a NORAD LS term. Each fine-structure state's
actual population multiplies that term's cross section. This is not a
nearest-energy assignment or an invented excited-state population.

For the EOS HeI n≥6 shells, the candidate prescription is
Zeff²=binding_EOS n²/Ry and sigma(E)=sigma_H,n(E/Zeff²)/Zeff², with the actual
EOS shell population retained. NORAD-to-EOS isolated-edge translation is an
explicit approximation, also translating resonance positions. No nonideal
threshold displacement or pseudo-continuum is introduced.

For bound-free processes alpha_nu=n_level sigma_nu (1-exp(-hnu/kT)).
H-minus bound-free uses the actual EOS H-minus population, the McLaughlin2017
cross sections and a threshold-matched power3/2 law only between the physical
threshold and first source knot. Source threshold .754204eV is translated to
the frozen EOS electron affinity .754195eV. The exact same translation is
applied to the integration-knot union (v3 correction from independent review). No ideal-Saha H-minus reconstruction occurs.

Ion free-free uses the Gaussian-cgs Rybicki–Lightman Eq5.18b coefficient
3.692349099e8 T^-1/2 nu^-3 ne sum_i(n_i Z_i² gff), multiplied by
(1-exp(-hnu/kT)) once. Ions are H+, He+ and He++; their actual microstate
populations are summed. van Hoof gff uses four-point tensor cubic Lagrange interpolation of g in
its published log10(gamma²),log10(u) coordinates. Boundary stencils shift
within the actual grid; out-of-grid, nonfinite or nonpositive results fail.
A2000point pilot found bilinear/cubic g differences up to3.875e-3; six
mean comparisons changed by at most3.010e-5, so cubic is now frozen. The source assumes thermal
Maxwellian electron velocities while populations follow the frozen nonideal
model and its existing applicability mask.

John1988 Eq6, Tables3a/b gives **net** H-minus free-free absorption per HI
ground-state atom and electron pressure, in cm4/dyne. Multiply by the actual
EOS ground-state HI density and ne kT; do not add a second stimulated factor.
The fit supports T1400–10080K and wavelength≥.1823um, with branch .3645um.
Below .1823um the frozen C0 continuation has fixed power2. A zero/constant/
power1–4 envelope is computed in the total Planck and Rosseland means. Only
states/cells passing <=1e-3 may be considered model eligible. This is a
sensitivity envelope, not a rigorous atomic-accuracy bound. The unphysical
negative low-T endpoint derivative ruled out the earlier C1 tangent proposal.

## Spectral integration

Use x=hnu/kT. Exact normalization integrals are pi4/15 for Planck and
4pi4/15 for the Rosseland dB/dT weight. Every shifted/scaled source knot,
threshold and John branch is an interval edge, together with a smooth base
log grid. Gauss–Legendre order2/order4 rules integrate within each interval;
this retains narrow HeI resonances rather than hoping a uniform grid hits them.
Monochromatic mass absorption is the sum of all six required components.
Both means therefore come from precisely the same model.

The default x interval is 1e-8–100. The smallest bf source maximum after
all threshold translations is 135.9104eV; the largest default photon energy
(T10080) is 86.8627eV. Even the cutoff check x_max150 reaches only130.2941eV.
Thus no high-frequency cross-section extrapolation is used in these finite
integrals. The generic curve evaluator's declared high-energy power is outside
these model-domain integrals. Additional x_min1e-10/x_max150 comparisons are
retained as pilot cutoff sensitivity, separately from quadrature refinement.

## Pilot evidence and frozen target envelope

Raw ignored receipts:

- `build/rt-stage3-opacity-pilot/domain-v1.json`: 24states, rho={1e-14,1e-11,
  1e-8,1e-5}g/cm3, T={1500,2000,4000,6000,8000,10080}K. All passed production
  EOS four-corner validity. Worst Gauss2/order4 relative mean change4.033e-7.
- Every tested state through T6000 passed the UV envelope. Worst κR envelope
  there is3.860e-4 (rho1e-5,T6000). The early T≤6000 rectangular proposal was superseded by the parent
  decision to cover rho1e-18–1e-4g/cm3,T1500–10080K and mask actual physical
  failures. Hotter valid regions remain eligible. All1840 EOS cells wholly
  enclosed by the early smaller rectangle are EOS-valid; that count is not
  the final continuum valid-cell count.
- At T8000,rho1e-5 the κR envelope is5.770e-3; at T10080,rho1e-8 it is1.173e-3
  and at T10080,rho1e-5 it is2.061e-2. Those points fail the frozen1e-3
  physical-model gate. A blanket rectangle to10080K cannot be accepted.
- `helium-tail-v1.json` compares the n6–10 effective-charge shell prescription
  to actual NORAD LS shapes with the same shell populations and isolated EOS
  threshold. Spin statistical weights are (2S+1)(2L+1)/(4n²). Unavailable L≥8
  channels retain their corresponding hydrogenic nl shapes and are explicitly
  counted (n9 missing20.99%, n10 missing36% of shell statistical weight).
  Maximum total mean changes in12states are κP1.689e-5 and κR1.197e-4, both at
  rho1e-14,T10080. Maximum full HeI Planck component change is7.3835e-4.
  This tests LS shape sensitivity under the frozen shell population model;
  it does not establish exact high-n populations or an error bound for n11–40.

At rho1e-7,T6000, κP=.2688773788 and κR=.2012195627cm2/g. Required components
are individually recorded. Pointwise pilot eligibility is not a qualified
interpolation-cell mask. Full-domain EOS validity alone does not establish
continuum or gray-model validity. Omitted physics includes bound-bound lines,
metal bound/free continua, molecular absorption and scattering.

## Formal generation and format contract

`generate.py` refuses to run without an external freeze JSON whose status is
`parent_data_model_frozen`. That file must specify source and generator hashes,
canonical physical-model identity, exact EOS table SHA and explicit log axes.
The approved target envelope is rho1e-18–1e-4g/cm3,T1500–10080K, intersected
with EOS/source applicability and actual UV checks. T>10080 is not covered. No script invents or approves that freeze. Existing
outputs/receipts cannot be overwritten. Formal run receipts retain every node,
components, residual failures, quadrature changes and UV-envelope failures.

HDF5 format `map_continuum_opacity_logbilinear_v1` contains float64LE
`logrho[nr]`, `logT[nt]`, `logkappa[2,nr,nt]` (Planck,Rosseland), uint8
`valid_cell[nr-1,nt-1]`, uint16 `mask_reason_flags` and byte JSON `metadata`.
Coordinates are natural logs; units are g/cm3,K,cm2/g. Metadata identifies
EOS, atomic microphysics, abundance, energy zero and continuum model separately,
with source ledger, freeze hash and generation-receipt hash. Invalid nodes
carry finite logmean placeholders that confer no physical validity.

Every opacity cell must intersect only production EOS cells with four valid
node corners; candidate node failures are ORed into its reasons. Numerical
cell qualification uses direct spectral integrations and seeded off-grid mean
and log-derivative comparisons. `qualify.py` records actual sample values,
h/2 finite-difference reference checks and per-cell success. Significant
derivative budget is abs(Dtable-Ddirect)<=.01*max(abs(Ddirect),.1) for
both coordinates and both means; below .1 this gives absolute budget1e-3.
Formal qualification shares seeded T samples across density cells to reuse
the exact spectrum; a center and three seeded interior samples per cell
are checked, with h and h/2 derivative-reference convergence. Early numerical
mean failures may skip expensive derivative work but remain failures requiring
refinement. No numerical failure is hidden by changing validity masks. The parent independent holdout remains separate. Numerical
qualification cannot relax the source-model or UV-sensitivity mask.

## Reproduction

Set `PYTHONPATH=/Users/nanami/workspace/2608_MAP/build/step2/validation-python`
and `OPENBLAS_NUM_THREADS=1`. Run at most two workers. Scripts are standalone;
no source modifications or external package installs are needed.

`MAP_OPACITY_SOURCE_DIR=<raw-cache> python3 -W ignore::ResourceWarning
solver/tools/opacity/test_sources.py` runs six source/mapping/scaling/initialization
checks. ResourceWarning suppression applies only to existing frozen EOS raw
CSV readers; that protected EOS implementation is not edited here.

`python3 solver/tools/opacity/pilot.py --sources <raw-cache> --output
build/<new-receipt>.json` parses and samples sources without generating a table.
`compare_helium_tail.py` generates the separate high-n diagnostic. Formal
`generate.py --sources ... --freeze ... --output ... --receipt ...` requires
the parent-approved inputs above. Formal generation v3 has started; acceptance is separate.


## Rework and performance record

The first30node broad-domain pilot and8off-grid checks found up to89.49%
mean error and10.52 absolute log-derivative error on the deliberately coarse
5×6 grid. Those failures are retained in `grid-estimate-v1.json`. Parent
approved64×96 first generation and subsequent nonuniform refinement.

`PreparedSpectrum` retains the exact same per-level cross sections and full
quadrature, but builds a T-specific linear spectral basis once. Across9states
it agrees with direct assembly to7.44e-15 in both means. Order4 memory/build
time are .305GB/.48s at1500K,1.691GB/2.52s at6000K and1.902GB/2.83s at10080K.
Subsequent density evaluation including allUV variants takes .01/.08/.12s.
Only one T/order basis is retained; two large bases are never needed by one
generation worker. Offline memory/time and online lookup cost are reported
separately. The generation receipt records actual preparation, EOS, spectral,
total time and maximum basis bytes.

Generationv1's3×3 smoke exposed a poor continuation seed at the high-rho
endpoint: the frozen default seed solves the same state in5iterations. The
v2 opacity wrapper explicitly retries that frozen default seed, preserves the
continuation failure, and leaves equations/tolerances unchanged. A regression
compares all microstate populations and ne with the direct default solve.
The v1 interrupted formal raw journal and generator snapshot are retained.
Independent parent review then found the Hminus integration-knot union had
not applied the tiny frozen-affinity threshold translation. v3 fixes that
union consistently; v2 interrupted evidence and code are retained too.
The physical model identity remains unchanged across these numerical fixes.

Each formal cell checks actual source-model states at fractions .25,.5,.75
in both log coordinates. An actual UV/source failure sets physical reasons;
its mean interpolation error is separately saved without numerical masking.
The candidate table is immutable and carries `parent_frozen_candidate`.
It is usable for explicit qualification/test loading; production requires
the parent-accepted immutable SHA through the acceptance ledger. Numerical
qualification and parent acceptance cannot be inferred from candidate status.


## Gray-model reference (independent of table/SC errors)

Parent froze16isothermal slab cases: rho1e-7g/cm3,materialT5000/6000K,
blackbody bath4000/8000K at both surfaces, column masses1e-4,.01,1,100g/cm2.
Nine fractional mass depths are retained. Frequency-resolved analytic angular
moments use E2/E3; both gray means use the same angular formulas with integrated
B=sigma*T4/pi. x=hnu/(k*Tmaterial), explicitly based on material temperature.

`slab_reference.py` computes E2/E3 from convergent series/continued fractions,
checks them independently against adaptive mu quadrature, and separately bounds
its dense optical-depth cache. Small-tau loss .5-E3 is evaluated with expm1
to avoid subtraction loss. Zero/thick limits and midplane symmetry are tested.
Independent angular relative differences are at most1.022e-11; cache errors
are at most1.10e-8. The column-integrated Q profile is also numerically integrated
in optical depth with transformed Gauss quadrature, independent of the E3
surface antiderivative;128/256point refinement is1.693e-9, and its maximum
scaled discrepancy against actual surface flux is1.532e-7.

All16cases completed in127.1s. Maximum spectral2/4point change is3.38e-9 and
cutoff change2.72e-10 on the frozen J/F/Q scales. Full profiles, absolute values,
units, physical/generator identities and signed/relative/scaled differences
are in `gray-model-reference-v1.json`; compact results are in
`gray-model-summary-v1.json`. These are properties of the required H/He
continuum model, not a claim about line/scattering/full solar opacity.

The following is relative **column heating/cooling** error
(Hgray-Hspectral)/Hspectral. It is distinct from the1e-3 opacity-table numerical
budget; no such physical gray-error acceptance threshold is imposed.

| Tmaterial | Tbath | Column g/cm2 | Planck error | Rosseland error |
|---:|---:|---:|---:|---:|
| 5000 | 4000 | 0.0001 | +1.032% | -16.528% |
| 5000 | 4000 | 0.01 | +1.226% | -16.318% |
| 5000 | 4000 | 1 | +2.790% | -12.999% |
| 5000 | 4000 | 100 | +0.156% | +0.151% |
| 5000 | 8000 | 0.0001 | -6.600% | -22.834% |
| 5000 | 8000 | 0.01 | +17.814% | -2.605% |
| 5000 | 8000 | 1 | +17.460% | -0.582% |
| 5000 | 8000 | 100 | +0.199% | +0.194% |
| 6000 | 4000 | 0.0001 | +16.260% | -12.991% |
| 6000 | 4000 | 0.01 | +16.662% | -12.515% |
| 6000 | 4000 | 1 | +14.587% | -7.817% |
| 6000 | 4000 | 100 | +0.000% | +0.000% |
| 6000 | 8000 | 0.0001 | +15.720% | -13.396% |
| 6000 | 8000 | 0.01 | +31.021% | -1.747% |
| 6000 | 8000 | 1 | +25.003% | +0.563% |
| 6000 | 8000 | 100 | +0.001% | +0.001% |

The Planck mean weights emission with the local material Planck spectrum;
blackbody irradiation at another temperature has a different absorption
weight. Thus a Planck mean need not minimize error in these illuminated-slab
cases. The reported exchange errors reach31.0% for Planck and22.8% for
Rosseland even though spectral quadrature errors are tiny. The gray modeling
approximation and the opacity-table interpolation error remain separate.

## Reproducible bounded source acquisition

`fetch_sources.py` uses only Python's standard library. It pins each public
URL/commit, byte size and SHA, refuses mismatched existing files and never
publishes an unverified source under its expected filename. It refuses a
non-build destination inside the repository, keeping original PDFs/Korg
notices and bulk source data in ignored/external caches.

```sh
python3 solver/tools/opacity/fetch_sources.py \
  --destination build/rt-stage3-opacity-sources-reproduced
python3 solver/tools/opacity/fetch_sources.py \
  --destination build/rt-stage3-opacity-sources-reproduced --validate-cache
```

HI sends `Range: bytes=0-8000000` and caps **all** application reads at8,000,001
bytes even if a server returns200 and ignores Range. The independently
verified compressed-prefix SHA is checked before raw-DEFLATE decoding, whose
output is capped64MiB. Exactly820 complete nl blocks n1–40 are retained and
the30,389,629byte subset must match the frozen SHA. This does not verify the
whole1.58GB ZIP CRC. The tracked extraction receipt explicitly preserves that
limitation. Tests include an infinite fake response to demonstrate that an
ignored Range cannot trigger an unbounded application read.

Live reacquisition into a fresh ignored cache passed **all nine** pinned
inputs: HI subset, HeI cross sections/energies, Gaunt data, Hminus archive,
John original PDF, Korg license, Gaunt license and NORAD license snapshot.
HI returned206 with Content-Range0–8000000/1584834695 and exactly8,000,001
application bytes. `source-acquisition-live-v1.json` preserves every HTTP/
size/hash/extraction receipt. It also records that the fixed Korg Hminus
archive already removed one out-of-monotonic-order upstream data line; no
additional row cleaning is performed here. That preexisting archive edit is
not represented as an untouched original McLaughlin table.

Actual local NumPy2.3.4 uses Apple Accelerate, so later bounded offline runs
set both `OPENBLAS_NUM_THREADS=1` and `VECLIB_MAXIMUM_THREADS=1`. The former
alone does not limit Accelerate. Basis-array bytes and process peak RSS are
reported separately; the batched narrow qualification used1.69GB of basis
arrays but reached6.23GB process RSS. Earlier scientific generation timings
are not claimed to be single-BLAS-thread quiet performance measurements.


## Coarse table and bounded adaptive evidence

The first formal64×96 tensor candidate completed in2572s with5628physical
valid cells out of5985. Its SHA is
4172a7c1f38dd93194bf71ed0837be07edab5d1955db5466fad357a7cdf0a1b4.
Node and three-interior-state journals are preserved. Full four-sample mean/
derivative qualification completed22512points in3556s. Every direct-reference
check passed, but5306of5628physicalcells failed at least one table mean or
derivative test;322passed. Mean maxima are1.960%/1.945%, and maximum T-
derivative budget ratios1167/760. The process reached7.706GBRSS versus
1.900GBbasis arrays. All reference/equilibrium residuals and hashes are in
`coarse-logbilinear-failure-summary-v1.json`. Numerical failures are never
changed to physical masks. This candidate is not accepted production data.

The parent accepted the direct-derivative accelerator after35cross-check
states (32physically qualified), including near-zero and Hminus/ionization
transitions. Maximum difference from retained finite h/h2 means is1.414e-6
in log derivatives, spectral2/4derivative change1.371e-6, response h/2change
3.18e-9 and KKT active residual2.89e-12. A bounded density-batch implementation
matches scalar derivatives to3.55e-15. Full qualification retains per-point
KKT h/2 and spectral2/4checks (8if needed), parent holdouts and the old direct
finite-difference tool. It changes no physical model or interpolation budget.

The C0 quadtree representation passed shared-vertex/tie/balance/flat-layout
controls and a deliberately non-affine hanging-node test: direct versus
constrained hanging log values differ by.0125, while complete seams agree
within1.78e-15. The parent independently checked both flat HDF fixtures.
The actual Pmax pilot stopped at256leaves after793s because the next mesh
would exceed its256unique-T budget. It used162uniqueT/220basis builds and
3058source states, peakRSS4.69GB. Density derivatives pass; temperature
budget ratios remain82.78/78.26. The physical pilot therefore stays unqualified.

See `RT_STAGE3_OPACITY_INTERPOLATION_RESOURCES.md` for a read-only comparison
of directional bilinear costs and shared C1 Hermite diagnostics from existing
source data, and `RT_STAGE3_OPACITY_KD_PROPOSAL.md` for the conditional C0
constraint-graph design. Neither document authorizes a changed production
algorithm; the original log-bilinear plan remains in force pending user action.
