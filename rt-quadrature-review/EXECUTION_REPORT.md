# RT quadrature naming and selectable rules

Implemented on 2026-11-08. Numerical short-characteristic transport is unchanged.

- Canonical `LSE_S4` preserves the former `A4` nodes, signs, ordering and equal weights.
- Canonical `Carlson_A4` adds the distinct `(b,a,a)` rule with `a=1/3`, `b=sqrt(7)/3`.
- Both use 24 directions and weights `4pi/24`. Default is `LSE_S4`.
- Deprecated input `A4` maps to `LSE_S4`; executable and normal launcher expose its stderr warning. Launcher also retains it in launch.json.
- Output-v1 summary gains quadrature `{rule, requested_rule, count, polar}`; polar is null except for GL. Omitted rule records effective default request LSE_S4.
- New metadata-aware validation checks canonical rule, request, count, polar, nodes and weights. Historical output-v1 records lacking this additive metadata remain readable.
- Qualifier checks LSE-S4 fourth moments against 1/5 and 1/15, Carlson A4 against 17/81 and 5/81; new plans include both rules and the deprecated alias. Its continuous-angle assessment reads actual plan cases, including old frozen A4 plans.
- Permanent C++ tests cover ordered nodes, equal weights and every monomial through degree four. Permanent Python regression exercises six normal run/validate paths and full-array alias/default identity.
- Documentation and normal examples use explicit canonical names and explain regenerating angle-dependent boundary arrays when rules change. Historical evidence and ROADMAP are untouched.

## Changed files

- solver/src/rt/rt.hpp
- solver/src/rt/main.cpp
- solver/src/rt/README.md
- solver/tools/rt/reference.py
- solver/tools/rt/qualify.py
- solver/tests/rt/rt_test.cpp
- solver/tests/rt/quadrature_regression.py (new)
- solver/inputs/rt/manufactured-1d.json
- solver/inputs/rt/manufactured-2d.json
- solver/inputs/rt/manufactured-3d.json
- solver/docs/RT_STAGE1_CPU.md
- solver/README.md
- scripts/run-rt
- scripts/validate-rt

## Checks completed

```sh
python3 -m py_compile solver/tools/rt/reference.py solver/tools/rt/qualify.py solver/tests/rt/quadrature_regression.py scripts/validate-rt scripts/run-rt
scripts/build --preset cpu-serial-release --ndim 1 --ncomp 1
build/step2/cpu-serial-release-1d1v/rt_test
python3 solver/tests/rt/quadrature_regression.py --evidence /tmp/rt-quadrature-regression-frozen-20261108
python3 solver/tools/rt/qualify.py --plan /tmp/rt-quadrature-plan-20261108.json
python3 solver/tools/rt/qualify.py --run /tmp/rt-quadrature-plan-20261108.json --evidence /tmp/rt-quadrature-qualify-angles-20261108 --skip-build --case-filter angles-
python3 solver/tools/rt/qualify.py --run /tmp/rt-quadrature-plan-20261108.json --evidence /tmp/rt-quadrature-qualify-continuous-20261108 --skip-build --case-filter angular-
```

All listed checks passed. The two filtered qualifier runs execute the selected cases, coefficient oracle and normal validation; they do not claim a rerun of the complete Stage1 acceptance suite. Coefficient maximum relative error: 7.796481501149574e-15. Six integration paths pass, and A4/default match LSE_S4 for every HDF5 dataset bit-for-bit.

Final source SHA256: `575e29b5e6443443e2e7384db0eeaf60675698501b28418ead90e7a230e53689`.

Final build directory: `build/step2/cpu-serial-release-1d1v`; build_parameters.json source hash matches. Final map_rt SHA256: `d1e155ec87dbb8d2eb93e17ef1f8a6ad5b45846dc8a297173935ee4ff304a257`.

Build log: `/tmp/rt-quadrature-build-frozen.log`. Permanent regression evidence: `/tmp/rt-quadrature-regression-frozen-20261108/results.json`. The earlier filtered qualifier evidence reflects the same numerical implementation; the final rebuild also incorporates the final source README in its source digest.

## Default D2V3 build refresh

Also completed normal `scripts/build --preset cpu-serial-release` and `scripts/build --preset cpu-serial-debug`, retaining the frozen source hash above. Both default `rt_test` executables passed. Both default D2V3 normal run/validate entry points passed with a freshly generated Carlson_A4 manufactured fixture; the Debug run omitted preset/dimension/component flags and exercised launcher defaults.

Evidence: `/tmp/rt-quadrature-default-builds-20261108/results.json`. Build logs: `/tmp/rt-quadrature-build-default-release.log` and `/tmp/rt-quadrature-build-default-debug.log`.

- `cpu-serial-release` map_rt SHA256: `58b1f40902ab693a99c29a3c2cb486360fb07f4d07101b792589a863ee2498d5`.

- `cpu-serial-debug` map_rt SHA256: `1d9dec7b6c52622142c9545ef41e72919c955502eb4222c55f77ab8af601f368`.
