# Fixed-input cumulative constraint evidence

Candidate source: `d3691533955d49fd72b8d4f45577ea30bc0b0072918762616b10be6d094eced0`.
The three original named tests remain failed. No input, threshold or physical state
was changed to force acceptance. The original e4db source/raw evidence remains separate.

| Case | Every accepted predictor/final nearest-even | Original passing steps also certified | Exact cumulative raw cgs defect | Original cumulative limit |
|---|---:|---:|---:|---:|
| thermal-planck | 64/64, 16 cells each | 0 | 0.009603060917333454 | 0.001463542458929583 |
| thermal-rosseland | 64/64, 16 cells each | 1 | 0.0025569819700264076 | 0.0019671930463825292 |
| near_extremum-planck | 64/64, 16 cells each | 1 | 0.12182842793464903 | 0.037171962127719164 |

For the recorded raw Q, geometry, units, dt, initial energies and actual rounded
predictors, the external checker reconstructs each rational target

\[
z_i^n=E_i^n+\frac{\Delta t_n}{2}
 \left(\frac{Q_{0i}^n}{H}+\frac{Q_{1i}^n}{H}\right),
\qquad E_i^{n+1}=\operatorname{RN}_{\rm even}(z_i^n).
\]

Here H is the same frozen binary64 heating-unit value represented exactly as a
rational. Thermal-only has no fluid-flux term. For fixed recorded RHS and these
nearest-even constraints, the stored state is unique. Define
\(\epsilon_i^n=E_i^{n+1}-z_i^n\) and the exact rational volume/energy-unit product C.
The reconstructed cumulative cgs book satisfies

\[
D=\sum_{n,i} C\epsilon_i^n+\delta_{\rm unit}.
\]

The three exact rounding sums are respectively 0.00960306194056659,
0.0025569833025844706 and 0.12182845159918906. Their independently reconstructed
cgs/solver unit differences are only -1.0232331343289168e-9,
-1.3325580627528656e-9 and -2.3664540031350095e-8. Floating reductions do not explain
or remove the failures. The necessary original condition `abs(D) <= original L`
fails for these fixed recorded trajectories despite correct per-cell rounding.
No cumulative storage allowance was added. This statement is conditional on the
recorded RHS, initial state, single-FP64 stored state and nearest-even update.

Full every-step exact numerator/denominator, original passing/failing status,
nearest-even predictor/final evidence and unit terms are in
`raw-evidence/thermal-only-every-step-exact-diagnosis.json`.
The three full original-field runs, binary/build receipts and input identities are
unpacked under `raw-evidence/unpacked/thermal-only-butcher-r2/`. The original archive
SHA256 is `7dabb23b2ddb5db4c68f6ba5bfe240367ec6877fd01fb9275ab606d0529086d0`.
