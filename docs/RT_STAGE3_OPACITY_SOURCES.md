# Stage 3 continuum sources — frozen physical model

Parent source/model review accepted these rules on2026-11-18. The former
n1–10/Bell-table proposal is superseded by this n1–40/John1988 inventory.
Exact hashes and rules are frozen in `solver/data/opacity/` manifests before
formal generation. Table numerical qualification and parent acceptance follow
separately; source/model approval does not confer interpolation accuracy.

| Component | Frozen source/model | Units and domain | Usage terms |
|---|---|---|---|
| Populations and ne | Existing `generate_free_energy.frozen_model(solar-nonideal-microphysics-v3.json)` and actual `Model.solve['_n']`, `ne` | cm^-3; unchanged EOS abundance, energy zero and applicability mask | Existing frozen repository source provenance |
| HI bf | Nahar2021 Atoms9,73; NORAD extracted `h1.px.1-40.extracted.txt`; all820 nl blocks | Source Ry/Mb; n1–40; shell sum(2l+1)/n² | NORAD CC BY-NC4.0, retained notice |
| HeI bf | Nahar2010 NewAstronomy15,417; NORAD99LS cross sections and energy labels | Ry/Mb; exact frozen NIST config/term/J recovered and matched by symmetry/n/l | NORAD CC BY-NC4.0 |
| HeII bf | Hydrogenic Z2 scaling of complete HI n1–40 | Energy×4, cross section/4; translate to frozen EOS isolated threshold | Derived NORAD restrictions retained |
| HeI high-n bf | EOS n6–40 shell, effective charge Zeff²=bindingEOS*n²/Ry, sigma_H(E/Zeff²)/Zeff² | Actual frozen shell populations unchanged; n6–10 LS-shape comparisons retained | Derived NORAD restrictions retained |
| H/He ion ff | vanHoof2014 MNRAS444,420 `gauntff.dat`; RybickiLightman5.18b thermal cgs factor | gff log10gamma²[-6,10],log10u[-16,13],.2dex; magic20140210,81×146 | Actual zlib-style notice retained; no GPL generator |
| Hminus bf | McLaughlin2017 JPB50,114001 raw numeric source acquired through frozen Korg archive | Source eV/Mb; threshold.754204eV; matched power3/2 between threshold and first knot | Actual upstream research-data redistribution terms not assumed from Korg BSD3; raw not redistributed here |
| Hminus ff | Original John1988 A&A193,189–192, Eq6 and Tables3a/b, direct numerical transcription | Net coefficient cm4/dyne per HI ground atom and electron pressure;1400≤T≤10080K,lambda≥.1823um; branch.3645um | Published equation/coefficients cited; original PDF not redistributed |

Source URLs: https://norad.astronomy.osu.edu/h1/px.h1.1-800.user.zip ,
https://norad.astronomy.osu.edu/he1/he1.px.ls.txt ,
https://norad.astronomy.osu.edu/he1/he1.en.ls.txt ,
https://data.nublado.org/gauntff/gauntff.dat .
Hminus acquisition archive: Korg commit6eae59ac03a595d94317b4ca32fb97415bee97a0;
Korg's implementation license is BSD-3-Clause, not MIT. Its implementation
is not imported. Exact source-file hashes appear in the frozen source ledger.

HI high-n extraction used a decoded prefix of the1.58GB upstream ZIP. All820
n1–40 blocks are complete. Whole upstream ZIP CRC was not verified. A second
independent HTTP Range download matched the decoded prefix bytes; retain
`H1_PREFIX_EXTRACTION.json` and its hash. This qualified extraction history
must not be represented as whole-archive integrity verification.

## Frozen numerical/physical rules

- Bound-free alpha=n_microstate*sigma*(1-exp(-hnu/kT)); ion ff includes the
  same factor once. j=alpha*Bnu. Hminus bf uses the actual nonideal Hminus
  population, never ideal Saha reconstruction.
- John ff is already net absorption; multiply actual HI ground population and
  ne*kT, without a second stimulated factor. UV lambda<.1823um uses a fixed
  p2 C0 continuation. Total κP and κR must both pass the zero/constant/p1–4
  sensitivity envelope<=1e-3 at corners and tested interior states. Failure
  excludes physical cells. This is model sensitivity, not a strict atomic
  error bound. The rejected C1 tangent proposal has negative low-T slopes.
- NORAD curves are linearly interpolated on their actual resolved resonance
  grids. Thresholds translate to frozen EOS isolated energies, translating
  resonance positions too. No new continuum lowering or pseudo-continuum.
- vanHoof gff uses four-point tensor cubic Lagrange in log10 axis coordinates,
  on g itself; full boundary stencils shift within the tabulated domain.
  Nonpositive/nonfinite results or out-of-domain inputs fail. Initial
  bilinear-vs-cubic g differences reached3.875e-3; six mean comparisons differ
  by at most3.010e-5. The cubic candidate is now used.
- Spectral integration uses every shifted source knot/edge as a quadrature
  interval. Gauss2/4 convergence<=1e-4; failures require spectral refinement,
  not removal of physically valid cells. Frequency x=hnu/kT is1e-8–100;
  independent cutoff1e-10–150 comparisons differ by at most3.31e-9 in the
  retained six-state pilot. The complete source high-energy limit is at
  least135.9104eV, while x150,T10080 reaches130.2941eV. No production
  high-energy extrapolation is needed or permitted. Development power-tail
  variants -2/-3/-3.5/-4 have zero effect within this covered integration.
- Production equilibrium residual guards are max(element,charge)<=1e-10 and
  chemical macro-reaction<=1e-9, matching frozen EOS domain_controls, plus
  moment<=1e-10. Actual residuals and initialization/iteration counts are saved.

## Frozen target envelope and independent gates

Target rho1e-18–1e-4g/cm3,T1500–10080K, intersected with existing EOS valid
cells and the actual UV-model/source mask. No blanket T≤6000 rectangle is
substituted for demonstrably valid hotter cells. T>10080 is explicitly outside
this real-continuum delivery. Analytic opacity tests cannot stand in for real
solar-atmosphere coverage.

First formal grid64×96 is approved, followed by nonuniform tensor refinement
from actual off-grid mean/derivative failures. Positive log-bilinear κP/κR
must each meet relative error<=1e-3. For D=dlnκ/dlnrho or dlnκ/dlnT, the
frozen derivative condition is abs(Dtable-Ddirect)<=.01*max(abs(Ddirect),.1).
Thus near-zero derivatives have absolute budget1e-3. Fixed-seed center/
interior and finite-difference step-convergence receipts are retained. Pure
interpolation/derivative failure triggers refinement and is never hidden by
a validity mask. Both means arise from the same six-component spectrum.

The model omits bound-bound lines, metal bf/ff, molecular opacity and
scattering. Nonideal populations multiply isolated cross sections; no claim
of full solar opacity, dissolved-level pseudo-continuum or full1e7K coverage.
Bulk raw data and pilot/failure histories remain ignored in build; compact
source hashes, notices, exact mapping and table qualification identity are
retained with delivered data. See `RT_STAGE3_OPACITY_OFFLINE.md` for methods
and evidence, including exact-spectrum basis reuse and its memory/time cost.
