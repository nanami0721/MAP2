# CPU EOS round1: design and provenance

The production `src/nd` solver dispatches `ideal_gas`, analytic `hydrogen_saha`
and externally identified `solar_lte_table`. Existing ideal inputs retain their
numerical path and supported D/V layouts. New physical backends require explicit
`unit_density`, `unit_length`, and `unit_velocity` in cgs. Conversion is owned by
`eos/units.hpp`; magnetic unit is sqrt(4*pi*rho0)*v0. Temperature and electron
number returned by EOS are K and cm^-3; pressure, specific energy, sound speed
squared and density derivatives use solver units.

`GeneralThermo.available` distinguishes the unavailable ideal-gas temperature
and electron fields from the complete physical-backend result. Every physical
return checks all available fields for finiteness. Invalid ranges, mask holes,
nonmonotone/ambiguous inverses and nonconvergence are explicit statuses. Recovery
turns failed EOS calls into an illegal candidate, which follows existing global
MPI stage rejection and rollback. There is no pressure floor or extrapolation.
Representational excursions at a log-coordinate endpoint no larger than8double
epsilon times its magnitude are canonicalized; larger excursions are rejected.

Host-owned table arrays are copied into resident Kokkos allocations once. Grid
and query handles contain unmanaged const Views. Valid monotone T segments are
indexed on the host; inversions search segments, binary-search their target cell,
then use a bracketed log-residual Newton solve. A prior T argument is only an
initial guess. Derivatives come from the same log-bilinear interpolation as p/e,
and cs² follows the thermodynamic identity. This representation has derivative
jumps; qualification reports them and compares directly with the source model.

The physical mixture is a dilute, one-temperature, single-fluid ideal LTE model,
with all listed ion stages and H-/H2/H2+. Energy zero is H2 ground for hydrogen
and neutral ground for other elements. Its approximation is distinct from the
analytic pure-H benchmark's neutral-H zero. Nonideal corrections and non-LTE
populations are not implemented. The validity mask records degeneracy, Coulomb,
Debye lowering, neutral packing and physical partition-sensitivity failures.
It is not a claim that the whole rectangular envelope is valid.

The independent offline chemistry follows Przybylski etal.2022 AppendixA ideal
mixture equations. Fixed-ne hydrogen nuclei reduce to a positive quadratic;
metal chains are normalized log-Saha weights. Bracketed Newton solves logne with
finite iterations and independent element/charge residual <=1e-10. The native
C++ accelerator uses an analytic charge derivative (centered ion-charge
variance); the Python implementation and the parent's Decimal oracle validate
it independently. Offline T-only partition caches are separate from production
cell execution. No reference implementation was copied.

Partition model: density-independent remaining-binding cutoff0.1eV; low ASD
levels and a modified Cardona2005 hydrogenic tail have disjoint excitation
ranges. The tail uses n0=2 for hydrogenic ions,6 otherwise, effective charge j+1,
and twice the next-stage ground degeneracy. Fe/Ni I-X use the fixed0.100eV LIE
slice of Halenka tables. Ionization thresholds are unshifted. Popovas-Jorgensen
Table25 supplies equilibrium H2 Q and its logarithmic derivative, with normalized
nuclear spin convention. Stancil Table2 supplies H2+ data, also nuclear-spin
normalized. Named ground-consistent low-T and bounded C1 high-T continuations
are tested by multiplicative partition perturbations. Sensitivity to binding
cutoffs0.03/0.3eV and to explicit ASD Fe/Ni sums is part of the mask. This tests
the specified model's sensitivity; it is not a universal atomic-data error bound.

HLLC physical waves use Coleman2020 AppendixA8-A17 intermediate rho/p and Gamma.
Invalid or unordered approximate PVRS states select counted per-side Davis HLLE fallback.
HLLD uses the independently expressed Miyoshi-Kusano five-wave construction with
EOS-admissible intermediate energies. Exact B=0 may use the hydrodynamic PVRS
estimator; finite B uses per-side Davis bounds. Strong-ionization weak-field convergence
must be qualified separately. `hllc_davis` is an explicit per-side Euler diagnostic,
`hlle_general` an Euler comparison; neither is silently selected as a new default.
Fallback counts distinguish PVRS estimates, HLLD stars, HLLC stars and retries.
HLLE retains the already selected outer bounds: valid PVRS bounds on physical
Euler/exact-B0 paths, and per-side bounds after an invalid PVRS estimate or on
finite-B paths. Configured Euler `hlle_general` uses PVRS by default.

References: Coleman2020, ApJS248,7, doi10.3847/1538-4365/ab82ff;
Miyoshi & Kusano2005, JCP208,315; Przybylski etal.2022, A&A664,A91;
Cardona etal.2005, RevMexFis51,476; Halenka etal.2001, AcA51,347;
Halenka & Madej2002, AcA52,195; Popovas & Jorgensen2016, A&A595,A130;
Stancil1994, ApJ430,360; NIST ASD5.12 (2024).

Raw numerical source files and original SHA256 identities are packaged under
`data/eos/raw`. `assemble_data.py` hashes stable source-root-relative names.
MURaM abundance input is pinned to NCAR/MURaM_main commit
c5edc583fd7f2bc17c493853c33184fba01385ab, Apache2.0 notice preserved alongside
it. Paper/data numerical facts are attributed; no paper or source-code license
is asserted to cover independently authored solver code. No Wittmann or Athena
software was copied in this round. The existing project's baseline third-party
notices remain in place.


Finite-field outer speeds are explicitly SL=min(uL-cfL,uR-cfR) and
SR=max(uL+cfL,uR+cfR). This matches the per-side variant in Athena++ commit
053bc738 (whose HLLD source cites Miyoshi-Kusano Eq.67); no Athena++ code was
copied. Shared-max experimental speeds were rejected after test4 at1024 cells
polluted the farfields. Their frozen sources/binaries/outputs remain archived;
the experimental `hllc_mk12` mode is not a supported production option.

Strong-ionization double shocks resolve much more slowly with these finite-B
bounds than with the hydrodynamic PVRS estimate. At4096 cells, tested pure-H
aligned test3/test4 plateau errors meet the frozen5% criterion; coarse1024/2048
profiles and their larger errors are retained. The full oblique/field-strength
matrix and exact numerical results belong to the round-1 acceptance report.
A positive HLLD intermediate state does not assert equality between its EOS
pressure and the assumed common star pressure; this remains an approximate
Riemann construction. No weak-field cutoff or silent estimator switch is used.

Physical output datasets `temperature_K` and `electron_density_cm3` use K and
cm^-3. `sound_speed_squared` uses v0² and `cv_specific_per_K` uses v0²/K.
Multiply the latter two by unit_velocity² for their cgs values. The raw
conservative/face fields, not these derived conveniences, define restart state.


## Analytic hydrogen identity preimage

For `hydrogen_saha`, metadata field `eos_atomic_sha256` is the SHA256 of the exact
UTF-8 bytes of `data/eos/hydrogen_saha_constants.json` (including its line ending):
`141cc1a327f048d8f3bc6ef03aa7baa20cb67c52b3de20f0f442bb65b0016c52`.
This is the analytic benchmark's constants/model descriptor, not the mixture
NIST/partition dataset. It records model name `hydrogen_saha_ground_state_v1`,
neutral-H energy zero, kB/h/electron and H masses, ionization energy, eV conversion
and neutral/proton/electron statistical weights2/1/2. The source hash separately
identifies the implementation and inversion algorithm. The descriptor is packaged
and its bytes are independently hashable; it is not merely a named version ID.
