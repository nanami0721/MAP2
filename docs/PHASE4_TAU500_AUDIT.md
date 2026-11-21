# Independent column-by-column 500 nm continuum audit

`scripts/audit_solar_tau500.py` reads an accepted fluid snapshot through the independent EOS and MPI-shard reader. It queries monochromatic continuum true absorption and total extinction at 500 nm from a pinned opacity table. The gray RT optical depths, hybrid cut, and deep SC placeholders are outside this calculation. It evaluates the actual EOS density and temperature of every native fluid cell, including layers deeper than the crossing and the gray transport split.

## Standalone table and qualified domain

The standalone `map_phase4_500nm_logbicubic_v1` HDF5 table carries natural-log density and temperature axes, shared Hermite jets for both `kappa500_absorption` and `kappa500_extinction`, a common cell mask, and separate role masks. Metadata pins the wavelength, units and EOS table identity. The CLI takes the SHA256 of the HDF5 file and the independent domain record. Numerical replay can also use the older embedded 500 nm fields from the ATLAS gray absorption file.

The domain record uses format `map.tau500.qualification.v1` and observable `continuum_total_extinction_500_nm`. It contains `table_sha256`, `eos_table_sha256`, `status` and `verified_cells`. The latter maps `absorption` and `extinction` to independent 0/1 arrays indexed by density interval and temperature interval. A `qualified` record includes nonempty `evidence` with file paths and SHA256 values checked on load. Optional `limits` narrow the exact material envelope with the keys `rho_g_cm3` and `temperature_K`. The table mask, role mask and independently evidenced domain must all admit a query. The status `numerical_smoke_only` requires an explicit CLI switch, and always leaves the physical full-column verdict false.

## Optical depth, coverage and sampling

Set `tau=0` at the geometrical upper face. Integrate `rho*kappa500*dz` down the finite-volume column, with the center-evaluated monochromatic opacity held constant in each cell. The crossing location is the exact linear optical-depth root in the crossing cell. The script samples temperature, density, velocity and available CT-centered magnetic components from that same cell. The surface fields follow the total-extinction crossing and use the snapshot's physical units.

Every role has two distinct outputs. The surface is available when all cells from the top to its crossing are admitted. A gap before the crossing ends that path. A deeper gap leaves an already valid surface available. Full-column coverage still requires every native cell to be admitted and reports optical depth at the physical lower face only in that case. Each unavailable surface and native cell carries a reason code. The separate full-column verdict requires both roles and an externally qualified domain across the entire snapshot.

The report records the input and output hashes, EOS and table identity, native temperature/density range, coverage counts by role and vertical layer, and the available surface fraction. The sibling NPZ stores every native cell's status and each horizontal column's surface height, coverage and sampled values. Native arrays are stored in vertical, then horizontal order, with horizontal coordinates `[x]` in 2D and `[y,x]` in 3D. Use `--include-opacity-fields` to also archive native material samples and coefficients. The switch `--require-full-qualification` saves the audit and returns exit status 3 when the physically qualified domain fails to cover the entire snapshot.

```sh
python3 scripts/audit_solar_tau500.py <run/event_NNNN/manifest.json> \
  --table <500nm.h5> --table-sha256 <table-sha> \
  --domain <domain.json> --domain-sha256 <domain-sha> \
  --require-full-qualification --output <report.json>
```

## Numerical replay

Manufactured tests verify separate role masks, frozen identities, exact within-cell slab crossings, missing intermediate layers, and the separation between valid surfaces and full-column coverage. At the end of the 0.2 s, 192×64 EOS-only startup, the standalone full-temperature candidate covers 12,288 native sites numerically in each role, from 4180 to 16291 K. All 192 extinction surfaces are available. Replay of the accepted MPI1 and MPI2 files produced bitwise-identical arrays. The truncated candidate still reaches an extinction surface in all columns and covers zero entire columns. This is a direct control for the distinction between surface and full-temperature coverage. The 3D MPI2 footpoint output exercises Gauss-unit reconstruction at each crossing. These archived runs exercise the diagnostic path. The standalone table awaits independent physical full-temperature validation.
