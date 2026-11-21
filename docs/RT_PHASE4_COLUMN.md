# Phase 4.1 hydrostatic reference columns

The deep reference covers −800 to +600 km with a nominal VAL-C surface at
$z=0$. Its lower layers inherit the superadiabatic excess from Spruit's solar
convection model. Its upper layers follow the VAL-C temperature. MAP's solar
Helmholtz EOS sets pressure and density in both layers. The stable reference
uses 6000 K throughout.

## Sources and matching

- Spruit (1974), *Solar Physics*, 34, 277–290, Table II, p. 285. The source
  lists the mean gradient $\nabla=\mathrm{GR}$ and adiabatic gradient
  $\nabla_{\rm ad}=\mathrm{AGRAD}$ against positive depth from $\tau_{500}=1$.
  `spruit-superadiabatic.dat` records the first 34 rows of these gradients
  checked against the NASA ADS scan, with depth expressed as upward height
  in cm. The scan SHA256 is
  `5df248d085ef647322f93faf161c887d096bedbba8e28fb220381040fdde084b`.
  The input table SHA256 is
  `c771ef8f36edbb7d2474c59b63c553b3375d7e33665a2c0f49674a3f3bec5077`.
  [Spruit (1974)](https://doi.org/10.1007/BF00153665) · [ADS scan](https://articles.adsabs.harvard.edu/pdf/1974SoPh...34..277S)
- Vernazza, Avrett & Loeser (1981), *ApJS*, 45, 635, model C. The local
  sample `MHD-reference/snapshots/MANCHA3D/samples/Sources/valc.dat`
  is from MANCHA3D `1a0ce1077c05c6dc60d1d4f6dd1a3332ccb11dc2`.
  Its SHA256 is `778ae557dbf9553c2121f236f587fa971f5ed616b4c49057b3fb96a4d42ba00e`.
  Columns 1 and 4 give height in km and temperature in K. The $z=0$ row
  supplies the reference density $2.727\times10^{-7}\ {\rm g\,cm^{-3}}$.
  The scan and complete VAL-C data stay at their sources. The sample carries
  no explicit data-specific redistribution grant in the local snapshot.
  The derived MAP profile is an internal research qualification input.
  [VAL-C](https://doi.org/10.1086/190731)
- The local AMRVAC 4.0 manuscript `amrvac4_0.pdf`, §6.6.3, pp. 26–27,
  lines 950–953, describes matching a Spruit superadiabatic layer to VAL-C
  and recomputing hydrostatic equilibrium with the AMRVAC LTE EOS.
  Navarro et al. (2025, §3.1) use Spruit from −2 to 0 Mm, VAL-C up to
  2 Mm and extend into a 1 MK corona. The MAP reconstruction uses its own
  EOS and a shallower 1.4 Mm box, with a join at the first Spruit row.
  [Navarro et al. (2025)](https://arxiv.org/html/2511.05380v1#S3.SS1)

The first Spruit row is at −33 km, where its temperature is 7140 K.
Interpolated VAL-C gives 7134 K. Adopt 7134 K and use the MAP EOS to
continue both density and pressure across the join. Temperature is
continuous and its slope may change. Source heights keep their nominal
$\tau_{500}$ alignment. The separate 500 nm continuum diagnostic integrates
from the simulation top, so the simulated unit-depth surface depends
on the finite top height, MAP EOS, and adopted continuum opacity.

## Equations

With upward height $z$, use $g_z=-27400\ {\rm cm\,s^{-2}}$ and
the potential $\Phi=-g_z z+\mathrm{const}$. Below −33 km, linearly
interpolate the tabulated excess
$\Delta\nabla(z)=\nabla_{\rm Spruit}-\nabla_{\rm ad,Spruit}$.
Define $p_\rho=(\partial p/\partial\rho)_T$,
$p_T=(\partial p/\partial T)_\rho$, and $c_s^2=(\partial p/\partial\rho)_s$.
With local MAP EOS derivatives, solve

$$
\nabla_{\rm ad}=\frac{p}{Tp_T}\left(1-\frac{p_\rho}{c_s^2}\right),
\qquad
\frac{d\ln T}{dz}=\big[\nabla_{\rm ad}+\Delta\nabla(z)\big]\frac{\rho g_z}{p},
\qquad
\frac{d\ln\rho}{dz}=\frac{g_z-(Tp_T/\rho)(d\ln T/dz)}{p_\rho}.
$$

Above the join, integrate density with the linearly interpolated VAL-C
temperature. The generator samples the lower part at intervals of at most
1 km and keeps the VAL-C knots above it. The output contains ascending
whitespace-delimited $z$ in cm and $T$ in K. Its SHA256 in the recorded
environment is `bab03a5e97bd998b68e3a610ef14fe831205badb55aea3626df8890965b7b085`.

The standalone audit `hse_column_reference.py` integrates
$d\ln\rho/dz=[g_z-(p_T/\rho)dT/dz]/p_\rho$ and
$d\ln p/dz=\rho g_z/p$ with DOP853, splitting at each temperature knot.
It compares the second result with EOS pressure calculated from the first.
It evaluates $N^2=(-g_z)[g_z/c_s^2-d\ln\rho/dz]$, with a right-hand derivative
at interior knots. This continuous integration is independent of the
production finite-volume midpoint recurrence. The script uses the separate
EOS evaluator in `scripts/free_energy_reference.py`, which constructs
interpolation polynomials from the Helmholtz node jets. It logs the runtime
gray mask eligibility and mask flags at each state.

## Initial reference checks

All runs used the solar EOS SHA256
`14750da6e522b03bd94288c83240948582efd83258654d56219973c4da27eace`
and Stage 3 gray qualification table SHA256
`1eab184170718ad0654ae043595c5fb320be5f589c20f15dc8413dd5fef579ec`.
The checks include both faces and centers of 128 cells. Ghost layers are
counted on each end.

| Profile | Height (km) | Ghost layers | Bottom T (K) | Bottom density (g/cm³) | EOS valid | Gray eligible / masked / outside | Maximum pressure difference |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Isothermal | 0 to 650 | 2 | 6000 | 1.0000e−6 | 265 | 265 / 0 / 0 | 9.12e−10 |
| VAL-C portion | 0 to 600 | 2 | 6420 | 2.7270e−7 | 265 | 265 / 0 / 0 | 1.40e−9 |
| VAL-C portion | −8 to 600 | 0 | 6576.8 | 2.80087e−7 | 257 | 257 / 0 / 0 | 1.28e−9 |
| Spruit + VAL-C | −800 to 600 | 2 | 13816.9 | 1.60246e−6 | 265 | 116 / 27 / 122 | 1.57e−9 |

Pressure differences are relative. The stable column has $N^2$ between
$6.76\times10^{-4}$ and $7.38\times10^{-4}\ {\rm s^{-2}}$. The deep reference
reaches $N^2=-1.73\times10^{-3}\ {\rm s^{-2}}$ in its superadiabatic layer.
Its initial states are rejected by the gray table from the lower ghost
region to −12.5 km, so the deep column exercises the EOS and hydrostatic
initialization with radiation off.

Direct 500 nm startup depth at the lower face is 7.8988 for the isothermal
case and 1.0848 for the VAL-C −8 to 600 km case. Their unit-depth surfaces
are +183.42 km and −4.25 km respectively. These are calibration results
for a prescribed initial column. The near-surface VAL-C interval barely
straddles unit depth, making the isothermal column the deeper transfer
test. These 500 nm depths and the gray transport depths are separate
quantities. A time-dependent run needs its own cold/hot trajectory
checks against the opacity mask and its own flux diagnostics.

## Reproduce

Run from the solver checkout with NumPy, SciPy, and h5py. Point `valc`
at the local MANCHA3D sample and `eos` and `gray` at the checked Stage 3
files. The recorded environment used NumPy 2.4.6, SciPy 1.18.0 and h5py 3.16.0.

```sh
eos_sha=14750da6e522b03bd94288c83240948582efd83258654d56219973c4da27eace
atmos=solver/data/atmosphere
python scripts/build_spruit_temperature.py --solver-root . \
  --eos "$eos" --eos-sha256 "$eos_sha" --val-c "$valc" \
  --spruit "$atmos/spruit-superadiabatic.dat" --output /tmp/spruit-val-c-temperature.dat

python scripts/hse_column_reference.py --solver-root . --eos "$eos" \
  --eos-sha256 "$eos_sha" --opacity "$gray" \
  --temperature-cgs "$atmos/spruit-val-c-temperature.dat" \
  --bottom-km -800 --top-km 600 --anchor-km 0 --anchor-rho 2.727e-7 \
  --cells 128 --ghost-cells 2 --output /tmp/spruit-column.csv

python scripts/test_hse_column_reference.py
```

For the isothermal check use
`--isothermal-K 6000 --bottom-km 0 --top-km 650 --anchor-rho 1e-6`
in place of the thermal and height arguments.
