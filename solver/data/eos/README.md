# Physical EOS data and reproducibility

The accepted CPU runtime table is `generated/solar-lte-v10-runtime-v1.h5`,
SHA256 `155f0087509b43323619dd79aca8d3dc0579798ab278aaa29c76ea6623a7e1eb`.
It has1008×26369 log-density/log-temperature nodes and three log fields
(pressure, specific energy and electron density), a validity mask and explicit
mask-reason flags. Its dilute LTE source model and limitations are described
in `../../docs/EOS_CPU_ROUND1.md`. Table accuracy acceptance is distinct from
fluid/MPI acceptance and from future NVIDIA/domestic-device qualification.

The complete15-element, all-ion-stage source model is
`solar-mixture-0p1-v1.json`, SHA256
`6e0b521c4cfc8c2937dbfefdc58d0a6769e67f1fb667fd2564ec24cf19556519`.
Its three sensitivity datasets are alongside it; attributed original numerical
sources, source papers and licenses/notices are in `raw/`. Source references
are relative to that source root. `tools/eos/assemble_data.py` checks complete
stage coverage and reconstructs the assembled model from packaged source
facts. Missing physical data fail explicitly; no ideal-gas substitution occurs.
The analytic `hydrogen_saha` backend is separate and consumes no mixture table.

The frozen generation manifest is
`generated/solar-lte-v10.table-manifest.json`. It contains exact final axes,
physical identities, sensitivity-file hashes and frozen mask thresholds.
Sensitivity paths resolve relative to the source-model JSON directory, not the
current working directory. Runtime inputs in `inputs/eos/fluid/` use a portable
path relative to each input. Runtime loaders and checkpoints pin the exact
runtime-file SHA independently of source/build hashes.

From the repository root, after the normal dependency bootstrap/build:

```sh
scripts/build --preset cpu-serial-release --ndim 1 --ncomp 1
build/step2/cpu-serial-release-1d1v/native_eos_generate \
  solver/data/eos/solar-mixture-0p1-v1.json \
  solver/data/eos/generated/solar-lte-v10.table-manifest.json \
  /tmp/solar-lte-v10-rebuilt.h5 8
build/step2/cpu-serial-release-1d1v/eos_table_repack \
  /tmp/solar-lte-v10-rebuilt.h5 /tmp/solar-lte-v10-runtime-rebuilt.h5
```

Use new output filenames: publication is atomic and cannot replace an existing
file. The native generator is the practical full-table route; the independent
Python chemistry/thermodynamics implementation supplies qualification rather
than being required to generate this very large Cartesian table. To audit
source/interpolation error, use `native_mesh_check TABLE DATA REPORT THREADS`
and the independent production-probe check:

```sh
python3 solver/tools/eos/validate_table.py \
  --table solver/data/eos/generated/solar-lte-v10-runtime-v1.h5 \
  --data solver/data/eos/solar-mixture-0p1-v1.json \
  --probe build/step2/cpu-serial-release-1d1v/eos_probe \
  --plan solver/data/eos/validation/solar-lte-v10-plan.json \
  --output /tmp/solar-lte-v10-validation.json
```

This Python check needs NumPy/h5py and retains raw query outputs plus each
maximum-error state.

Reproducibility has two levels. Exact numerical arrays/masks can be compared
against the shipped artifact, with toolchain-sensitive floating-point effects
reported. Metadata records the actual generator/compiler/dependency/source and
binary identities; rebuilding a generator changes those provenance fields and
therefore normally changes the output-file SHA even if all numerical arrays
match. The deterministic repacker removes volatile generation time/thread
count only, preserving the original numerical arrays and generator provenance.
It gives identical bytes for identical metadata/arrays with this HDF5 writer;
it does not falsely label a rebuilt generator as the original. The delivered
runtime155f artifact was verified bit for bit against the originalv10 arrays
and masks. A regenerated artifact must be assigned its own SHA, and restart
identity checks intentionally reject a different file identity.
