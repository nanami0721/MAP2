# CPU EOS round1: acceptance evidence and operating limits

This round adds production general-EOS recovery, fluxes, wavespeeds, CT/CFL,
initialization, diagnostics and schema4 restart for all six supported D/V layouts.
Phase-A full-atmosphere declarations specify ownership/energy interfaces only;
RT, gravity and conduction evolution are not enabled. CPU numerical acceptance,
final source/build binding and CPU cost measurements are separate receipts.
NVIDIA and domestic-device execution remain later platform stages.

## Physical table and independent checks

The dilute LTE model includes H/H+/H-/H2/H2+/electrons and all stages of the
selected15 elements. Its fixed0.1eV binding cutoff, partition functions, abundance
normalization, energy zero and nonideal/sensitivity masks are documented in
`EOS_CPU_ROUND1.md` and `data/eos/README.md`. They define this model's applicability;
they do not provide non-LTE populations or a verified geometric solar depth range.

The shipped runtime table155f0087… has1008×26369 nodes. All numerical arrays and
masks were checked bit for bit against the originalv10 output. Mesh-wide checking
covered24,485,158 valid cells at nine near-corner/center fractions each
(220,366,422 states). Maximum relative errors were p1.557e-5,e4.214e-5,
ne2.525e-5,cs²1.091e-3,cv3.131e-3 and normalized Maxwell residual1.682e-3.
The frozen limits are1e-3 for p/e and5e-3 for ne/cs²/cv/Maxwell.

Actual production C++ queries versus independent Python chemistry, including all
interior physical-sensitivity models, passed6148 fixed-seed samples/5202 valid
states. Maxima were p1.530e-5,e3.597e-5,ne2.313e-5,cs²8.784e-4,cv2.282e-3,
Maxwell1.428e-3; inverse/temperature roundtrip was1.001e-12 with no inverse or
status-domain failures. Raw forward/inverse outputs and each maximum-error state
are retained. Additional independent held-out seeds, Decimal source checks and
exact-node inversions are recorded by the parent acceptance audit.

Log-bilinear derivatives are piecewise discontinuous. An8192-pair node audit
measured maximum T-direction cv/cs² jumps0.491%/0.133% and rho-direction cs² jump
0.209%; the standalone relative e_rho jump reached5.63%, also retained in the raw
report. Maxwell consistency and characteristic accuracy use their stated physical
normalizations. No differentiable/smoothed EOS is claimed.

## Fluid coupling and Riemann choice

Hydrodynamic physical HLLC uses Coleman AppendixA PVRS estimates with actual
intermediate EOS Gamma. Finite-field HLLD and its HLLE fallback use per-side
Davis bounds, matching the variant in current Athena++ HLLD, not the rejected
shared-maximum experiment. Physical Euler/exact-B0 HLLD keep valid PVRS bounds
when star failure or forced retry selects HLLE; an invalid PVRS estimate leaves
the original per-side bounds in place. Configured Euler `hlle_general` also
uses the PVRS estimate by default. No magnetic-strength threshold switches algorithms.

The symmetric mixture shocks were compared with independent45-digit RH roots.
At1024 cells, dissociation plateau rho/p errors were below0.83%/0.70%, and
ionization below0.15%/0.073%; shock positions were within0.21/0.084 cells.
Full-profile errors decreased through128/256/512/1024. Farfield flux-form mass,
momentum and total-energy budgets were independently checked. Moving/stationary
contacts, smooth advection, both CTs, MPI decompositions and empty ranks were
included; norms, thresholds and raw outputs are retained.

Per-side pure-H strong-ionization tests3 and4 require substantially finer grids
than their hydrodynamic PVRS counterparts. Across aligned/oblique fields and
inverse plasma beta B²/(2p_left)=1e-8/1e-4, all4096-cell central50% plateau errors
met the frozen5% criterion. Worst test3 rho/v/p errors were1.216%/0.259%/0.039%;
test4 were2.585%/0.494%/0.038%. Test4 density error remained about48.6% at1024 and
9.5% at2048. These coarse failures and measured cost are part of the result.
CFL and same-dx wider-domain controls show that the per-side coarse density error
is not removed by reducing CFL or moving the boundaries. An unchanged independent
Athena++ comparison likewise showed a substantial finite-resolution limitation.

The alternative shared-max experiment polluted test4 farfields at1024 cells and
was rejected. Its immutable sources, binaries, inputs and outputs are archived;
it is not a supported production alias. Positive approximate star states do not
assert exact equality between assumed common star pressure and EOS pressure.

## Waves and reversible material parcels

Hydro/finite-B1D waves and genuinely active2D staggered-By waves were measured
for both physical EOS models and both CTs. The resolved64/128/256 range achieved
orders1.865–2.173, and saved ByFace transients changed by at least1.988e-6 for
amplitude1e-6. The32→64 slopes1.71–1.73 are retained as pre-asymptotic failures.
Pure-H512 confirmations retain about1.96 order.

For the solar table, a base state exactly at T10000K encounters a derivative
knot and reaches a small-error floor by512. A controlled shift to T10005K inside
a table cell, keeping rho/amplitude/algorithm fixed, restores orders
1.878/1.956/1.957 through64/128/256/512. The original512 flattening and measured
one-sided cs²/cv jump are retained; the resolved-range result is not extrapolated
to arbitrarily fine grids at a knot.

Four reversible homogeneous material-parcel trajectories test de/dlnrho=p/rho,
separately from spatial MHD. Molecular/dissociation/ionization/fully-ionized cases
used64–1024 steps and an independently integrated temperature ODE. Finest loop
closure was below2.6e-14; independent path T/p errors below3.91e-5 and e below
6.64e-6. Discrete-work residuals and step refinements are recorded. The checked-in
helper emits complete paths and reproduced the qualified trajectories exactly.

## Engineering, provenance and cost

Schema4 identifies EOS, runtime-file SHA, atomic/abundance source identities,
units and energy zero; genuine schema3 checkpoints remain ideal-only. Normal
run/validate/plot paths support schema4 and explicit relocated-table overrides.
Raw conservative/staggered fields define restart; serialized physical derived
T/ne/cs²/cv were separately checked against independent raw-energy recovery.

Both CTs passed finite-E inverse-range failure, actual iteration exhaustion,
RK-stage NaN and persistent-failure tests on MPI2/4. Every rejected attempt kept
accepted-state hashes unchanged on all ranks. Transient results matched controlled
retry fields bit for bit, with actual forced-HLLE counts. Finite-E audits record
E=1e100 and all B components finite. Persistent failures leave no later committed
event. Corrupt hash/shape/type/identity/masks, byte-overflow dimensions, empty
mesh checks and worker exceptions fail explicitly. Atomic HDF publication is
no-replace and deterministic for identical metadata/arrays; concurrent publication
and stale temporary ownership were tested.

On Apple M5 Pro/18 logical CPUs/64GiB RAM, the table owns664,762,124 resident EOS
bytes per MPI rank. A single-thread Kokkos Serial mixed rho,e/rho,p off-center
query benchmark measured about1.51million queries/s with zero failures;
94.14% of queries used two iterations and the remainder one. This is a
warm repeated512-state benchmark, not a full-step speed or cross-platform claim.
Environment/build options, full-step timings and final delivery-source checks
are separate measured receipts in the round-1 execution package. GPU runtime,
device residency and multi-GPU performance have not been qualified in this round.
