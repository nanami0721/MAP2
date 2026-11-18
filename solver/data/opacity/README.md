# Frozen H/He continuum model and table candidates

Parent source/model review is complete; numerical opacity-table qualification
and independent acceptance follow separately. The broad target envelope is
rho1e-18–1e-4g/cm3,T1500–10080K with actual EOS/source/UV masks. No real
continuum coverage above10080K is claimed.

`source-inventory-v1.json` pins raw source/version/license/extraction hashes.
`continuum-model-v1.json` specifies the physical model. The approved model
identity is unchanged by numerical generator revisions. `continuum-v1/2/3-
freeze.json` retain generator history: v1 bad-continuation smoke discovery,
v2 frozen-default initialization retry, v3 consistent Hminus threshold-shifted
frequency knots from independent parent review. v3 is the completed64×96 coarse candidate; its complete22512point numerical qualification failed (5306/5628physical
cells), with all raw interpolation/derivative evidence retained. It is not
accepted production data.
Each freeze binds all source/generator identities, exact EOS SHA and log axes.

`microstate-mapping-proposed.json` records the exact189 H/He bound microstate
mapping, now accepted with the source model. Fine-structure populations remain
separate even when they share a NORAD LS cross section. Proposed JSON files
are retained as the earlier review inputs, not the current freeze.

The required continua are HI/HeI/HeII bound-free, H/He-ion free-free, Hminus
bound-free/free-free. Actual frozen `Model.solve['_n']` and `ne` are reused;
abundance and energy zero are unchanged. No ideal Saha Hminus rebuilding,
new continuum lowering or pseudo-continuum is introduced.

Bulk raw files, all pilots, failed/interrupted runs and spectra remain in
ignored build directories. Retain `NORAD_NOTICE.txt` and `VAN_HOOF_LICENSE.txt`
with derived data. NORAD is CC BY-NC4.0 and is not covered by the solver code
license. McLaughlin raw source is not redistributed here; research-data
redistribution terms are not presumed from Korg's BSD3 implementation license.
John1988 original Eq6/Table3 coefficients are directly transcribed and cited;
no Korg implementation or original paper PDF is redistributed.

Formal tables remain immutable `parent_frozen_candidate` artifacts until
external numerical qualification and parent acceptance pin the exact SHA.
Production requires that accepted SHA through the acceptance ledger. Pure
interpolation/derivative errors cause grid refinement, never physical masking.
See `docs/RT_STAGE3_OPACITY_OFFLINE.md` and `RT_STAGE3_OPACITY_SOURCES.md`.

`fetch_sources.py --destination build/rt-stage3-opacity-sources-reproduced`
provides bounded fixed-URL/hash acquisition, including the independently pinned
HI8MB ZIP prefix; it never fetches the whole1.58GB archive. Full fresh-cache
live checks passed; `source-acquisition-live-v1.json` retains their receipts.
The HI extraction receipt is also tracked as `h1-prefix-extraction-v1.json`.
Original paper/Korg notice/bulk files remain outside tracked data. The fixed
Korg Hminus .dat contains its documented preexisting one-row monotonicity edit.
