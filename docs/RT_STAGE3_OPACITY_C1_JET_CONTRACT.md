# C1 jet contract addendum

2026-11-19. The user approved the C1 route; the parent authorized only the
bounded9vertex certification pilot before a new global freeze. The reviewed
`RT_STAGE3_OPACITY_C1_SPEC_PROPOSAL.md` SHA
c5dd16738edb049031842e55acaff4bc70e2fa5c3ca0759aebd1f27c3ad754ec
is retained unchanged. This addendum makes the agreed node status explicit.

The main RT executor owns `solver/data/opacity/logbicubic-schema-v1.json`,
SHA e6c1f1cf95a9f3320923b6f5ea48dd77894d486b5ac162f80dda993794a0c6a3.
The offline executor owns the mixed protocol, source generation and receipts.

- `log_jets[2,nr,nt,4]` stores `[F,Fx,Fy,Fxy]`, mean orderPlanck,Rosseland.
- `jet_status[nr,nt]` uint8 has only0and1. Status1 means **both means and all
  four jets** have passed nodal/reference certification. Status0 is allowed
  only at an unused node consumed by no valid cell. Other values are rejected.
- A physical eligible cell with an unresolved numerical jet must be reworked;
  it cannot be removed by setting its mask or corner status0.
- Every stored jet is finite and exp(F) positive/representable, including
  explicitly unused placeholders. Every valid cell consumes only status1nodes.
- Metadata pins `numerical_schema='map.opacity.shared_log_hermite.v1'`, its
  exact schema SHA, explicit `jet_order`, and `mixed_jet_protocol_sha256`.
  The new continuum manifest pins that protocol and schema too. Physical
  EOS/atomic/abundance/energy-zero identities do not change; the new numerical
  representation has a new manifest/table SHA and keeps bilinear compatibility.

The small pilot records all auxiliary equilibrium states, signed dual-chain
and step/order responses, support choices, uncertainty estimates and budgets.
A successful pilot is not global production acceptance. A failure publishes
raw numerical evidence, not a physical-invalid mask or an executable table.
Gaunt source-branch one-sided derivatives/mixed derivatives may jump; their
jump and C1 approximation reachability remain targeted global/parent holdouts.
