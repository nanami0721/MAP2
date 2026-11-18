# Continuum opacity source inventory — data review gate

2026-11-18. Proposed models, not yet frozen. No formal opacity table generated.
All bulk downloads are in ignored build/rt-stage3-opacity-sources; source
identity and compact model data will be retained in solver/data/opacity after
approval. Required processes have not been removed. Existing abundance,
energy zero and microstate equilibrium are unchanged.

## Acquired sources and exact roles

| Process/data | Source and version | Units/support | License/status |
|---|---|---|---|
| Absorber populations, ne | Existing frozen solar nonideal microphysics v3; generate_free_energy.frozen_model; Model.solve `_n`, `ne` | number density cm^-3; production EOS valid-cell mask | Existing repository provenance; reusing exact model, not a new Saha approximation |
| HI level bf | NORAD `h1/h1.px.1-10.txt`, downloaded 2026-11-18 | photon energy Ry, cross section Mb=1e-18 cm^2; n,l-resolved 1–10 | Official site CC BY-NC 4.0; SHA256 ba70e4998649309ef0e8aa4d86d1621e8088518a91428d61958735e2874a1e2b |
| HeI level bf | Nahar2010 New Astronomy15,417–426, NORAD `he1/he1.px.ls.txt` plus `he1.en.ls.txt`, downloaded 2026-11-18 | energy Ry, cross section Mb; 99 LS states to n10/l7; resolved resonance grids | Official site CC BY-NC4.0; cross sections SHA256 8ee47074a6ad2af98ae7e21d4c7464f8b2c89d286c2f2c0163d8fef243ebd552; energies 79ed8b8f9f2cdf0c455d35fefa1f41cc564222d67eb211e3256d2dfc8fc0b3ec |
| HeII bf | Hydrogenic scaling of HI nl cross sections: photon energy x4 and cross section /4, with actual EOS HeII threshold alignment stated | Requires matched n,l populations/degeneracy convention, and a tail prescription through EOS n40 | Proposed, independent verification required |
| H/He ion ff | van Hoof et al.2014 MNRAS444,420, thermally averaged `gauntff.dat` | gff dimensionless; gamma^2=Z^2 Ry/(kT), u=hnu/(kT); exact axes read from downloaded header | Data/interpolation programs BSD-style on official site; generator separately GPLv3 and will not be imported |
| H-minus bf candidate | McLaughlin et al.2017 J.Phys.B50,114001; Korg archived data path `McLaughlin2017Hminusbf.dat`/h5; Korg SHA6eae59ac03a595d94317b4ca32fb97415bee97a0 | sigma cm^2 excluding stimulated emission; threshold .754204eV; threshold matched power 3/2 below tabulated low edge | Korg BSD-3-Clause implementation; upstream data redistribution terms and actual table still need verification |
| H-minus ff candidate | Bell&Berrington1987 J.Phys.B20,801, DOI10.1088/0022-3700/20/4/019; numeric table in same frozen Korg absorption_H.jl | coefficient K in 1e-26 cm^4/dyne, multiply n_HI_ground*ne*kT; theta=5040/T; lambda1823–151890Angstrom; T1400–10080K | Korg BSD-3-Clause implementation; upstream table citation retained; coverage restriction unresolved |

Exact URLs: https://norad.astronomy.osu.edu/h1/h1.px.1-10.txt ,
https://norad.astronomy.osu.edu/he1/he1.px.ls.txt ,
https://norad.astronomy.osu.edu/he1/he1.en.ls.txt ,
https://data.nublado.org/gauntff/gauntff.dat .
The NORAD official license snapshot SHA256 is
ba94f2310f90e89a85445195d67cb83607c0edcaa6e383b37fb5af36b5a7ca3f.
Its noncommercial term must remain attached to redistributed input/derived data.

## Physics rules to freeze

For each microstate use actual EOS number density, not total neutral density
with a ground-state cross section. Sum fine-structure levels into LS terms
only after matching spin/orbital/parity/energy. HI/HeII shell populations use
statistical nl allocation only where EOS itself represents a shell; avoid
counting an nl table as already degeneracy weighted. HeI NIST low states must
map to the corresponding NORAD LS term. The current EOS loses configuration/
term labels in Model.states, so a provenance-backed matching file must recover
them from frozen NIST data rather than nearest-energy guesses alone.

A proposed high-n prescription is hydrogenic/effective-charge bf with its
specified bound-free Gaunt factor, rather than discarding EOS n11–40 or
unmatched HeI states. Its source/equations and quantitative contribution need
review before use. Exact threshold alignment between calculated NORAD and
NIST/production EOS also requires a declared choice: translating frequency
threshold preserves the EOS energy convention but changes tabulated resonance
positions; leave that measurable approximation explicit.

Net LTE bf alpha=n_level*sigma*(1-exp(-hnu/kT)); j=alpha*Bnu. Ion ff uses the
same stimulated-emission factor exactly once. Bell&Berrington ff's tabulated
net absorption convention must be checked before applying another factor.
Ground-state H density for H-minus ff is the actual EOS ground population,
not n_HI/partition unless those are demonstrably identical.

## Unresolved domain issues before table generation

1. Bell&Berrington/John H-minus ff fit does not cover the full production EOS
   temperature range or all frequencies. Setting its contribution to zero
   outside that support is an omission, not a validity mask for a full
   monochromatic Planck/Rosseland integral. Need reviewed analytic extension,
   broader data, or a quantified tail bound and a narrowed explicit domain.
2. NORAD level/frequency coverage must be parsed; high-n EOS tail, HeI term
   matching and high-frequency/low-frequency extrapolation cannot be silent.
3. Strong HeI autoionizing resonances demand frequency-grid union/adaptive
   integration. A smooth uniform log grid alone does not establish 1e-4
   spectral convergence. Freeze independent high-resolution integral checks.
4. H-minus bf original table and upstream attribution/license still required;
   published John1988 analytic bf is an alternate to review, not a silent swap.
5. van Hoof file axes, license hash and charge-domain coverage must be frozen
   from actual download. No unreviewed constant Gaunt factor substitute.

Online validity is EOS/data-intersection at the cell level, no extrapolation.
A narrowed continuum model cannot be labeled full 1500–1e7K until the missing
source supports or contribution bounds are accepted. All mask exclusions and
omitted line/metal/molecular/scattering physics are separately reported.

Acquired van Hoof file: magic20140210; 81 log10(gamma^2) nodes -6…10,
146 log10(u) nodes -16…13, step.2dex. SHA256
07312b2068393c39acac6fb7478003060210b936b0547e8569749a792b851cf7;
license SHA256 68a5ea05577479ebae97b9a2c388b305a159dc408fe80c77382b45a9c4579b34.
The actual data notice is a permissive zlib-style three-clause notice (site
calls it BSD-style); it explicitly permits commercial use and redistribution,
requires retained notice and marked alterations. No GPL generator imported.

The intended physical model is population-consistent LTE continuum: actual
nonideal EOS populations multiply isolated-atom cross sections and net LTE
absorption/emission obey Kirchhoff. It does not implement nonideal threshold
broadening, dissolution pseudo-continuum or occupation-shifted cross sections.
Threshold alignment uses the frozen EOS isolated energies; no new nonideal
threshold displacement may be introduced without a separate specification.
H-minus bf always uses the actual EOS H-minus population, never ideal Saha
n_H*ne reconstruction.
