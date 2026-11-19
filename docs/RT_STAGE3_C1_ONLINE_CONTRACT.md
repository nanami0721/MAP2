# Authorized C1 online opacity contract

User authorization relayed by the parent on 2026-11-19 supersedes the pending
status in the retained c5dd specification proposal. The physical model,
source/EOS validity envelope and numerical error gates remain unchanged.
The old bilinear failures remain failures and its tables remain unqualified.

The numerical storage schema is `solver/data/opacity/logbicubic-schema-v1.json`,
exact SHA256 `e6c1f1cf95a9f3320923b6f5ea48dd77894d486b5ac162f80dda993794a0c6a3`.
The online loader pins that SHA independently of the new continuum-model
manifest SHA. C1 metadata also records a valid `mixed_jet_protocol_sha256`;
the new continuum-model manifest records the independently frozen protocol.
Full table SHA, expected physical/model identity, external acceptance ledger
and independent report retain their existing production checks. The explicit
qualification flag permits a frozen development candidate, not production
acceptance. Unit-test synthetic tables do not establish physical qualification.

`jet_status[nr,nt]` is an unsigned-byte dataset. A value of 1 certifies all
four jets for both means. Zero is an unused placeholder and cannot be consumed
by any valid cell. All other values are rejected. A physically eligible cell
with unresolved numerical jets remains a recorded numerical failure; it must
not be hidden by a zero status or a new physical mask. Every stored jet must
be finite, and every stored nodal mean must exponentiate to a finite positive
value. Placeholders therefore use finite representable values.

`OpacityLayout` dispatches explicitly to either the retained bilinear values
or shared Hermite jets. The C1 query gathers 16 doubles for one selected mean,
evaluates the physical-width-scaled polynomial and differentiates that same
polynomial. Value data are centered by F00 before the partition-of-unity sum,
then F00 is restored; this is the same polynomial and reduces cancellation.
Kokkos Views own the arrays; evaluation uses fixed-size local arithmetic.
No device/backend qualification follows from the CPU tests.

The exact-knot right/up-first valid-incident-cell selection is shared with the
bilinear backend. No coordinate tolerance, extrapolation, clipping, automatic
fallback or cross-mask continuation is introduced. Invalid layout/data returns
explicit status; exponent or chi underflow is not vacuum.

Old bilinear files and identities keep their meaning. A C1 table or changed
model manifest receives a new SHA. Existing checkpoint identity equality
therefore rejects implicit table/manifest migration. No restart schema or old
identity is rewritten by introducing the new query layout.

Current tests cover every Q3 monomial with independent analytic derivatives
on nonuniform widths, genuine extrema/zero derivatives, inaccurate mixed-jet
rejection against a direct value gate, complete edge traces, both means in a
Kokkos kernel, exact-knot mask behavior, shape/type/jet-order/nonfinite and
uncertified-node failures, numerical-schema identity, old and new acceptance
ledgers, and retained bilinear/material controls. Global physical table,
seam/direct-reference, coupled knot-crossing and final frozen-matrix tests
remain separate required gates.
