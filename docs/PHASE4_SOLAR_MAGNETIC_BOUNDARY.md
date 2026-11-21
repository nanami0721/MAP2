# Solar vertical-field CT boundary and adaptive gray coupling

The closed vertical wall imposes zero normal fluid motion and permits tangential motion. The boundary Riemann state uses zero tangential magnetic field and the actual normal CT face field. The ghost magnetic field is odd in the tangential components and even in the normal component, giving a centered zero normal derivative of the normal field. The signed net vertical flux is inherited from the initial face field and transported by CT. Local normal face values evolve with the boundary edge EMFs.

On a physical vertical wall the tangential induction flux is `-v_t B_n`. The boundary edge EMF averages the two adjacent, consistently oriented vertical-face induction fluxes. This moves the magnetic footpoints while preserving the shared edge EMF and the cell divergence constraint. With zero tangential magnetic field, the physical normal Poynting flux is zero. The MHD conserved energy in the stage ledger includes magnetic energy. At the closed wall the gas mass, tangent momentum and total energy fluxes vanish. At the open lower wall inflow uses the MAP specific-entropy reservoir and outflow extrapolates the internal state. Vögler et al. use an inflowing internal-energy condition `epsilon0`. [Vögler et al. (2005), Sect. 2.3](zotero://select/library/items/MZ7TX4BI)

The transmitting top applies a linearized compressive characteristic relative to the reference face state, with the same vertical magnetic condition. It transmits normal acoustic waves propagating parallel to the background field. A transverse Alfvén perturbation remains reflective under that magnetic condition. Oblique compressive and Alfvénic mode conversion and strong field concentrations need separate evidence before a fully transmitting MHD boundary can be claimed. The Vögler reproduction uses the closed stress-free top.

The gray linear short-characteristic solver supports adaptive stepping with no fixed cap. Write the bottom incoming intensity as
`I_in = (1.5+a) B0 - (0.5+a) B1`, `a = mu/(chi dz)`.
The incoming response bound sums the two absolute Planck sensitivities with coefficients `1.5+a` and `0.5+a`, plus `a abs(B0-B1) abs(d log(chi)/dE)`. The transport response takes the larger of source and incoming sensitivities and uses the maximum of material source and incoming intensity in the opacity contribution. Both stages bound the radiative energy increment and the linear response. The predictor uses 90% of its limit, and the corrector can reject a trial that exceeds its recomputed bound. An explicitly supplied positive time cap retains the original fractional-source qualification policy. The magnetic diffusion boundary uses the same CT face-to-center thermal recovery as the other RT material queries.

## Test design

- Move the wall footpoints with a smooth horizontal sinusoidal velocity perturbation. Require normalized divergence and horizontally integrated vertical face flux variation below `1e-12`. Compare the initial trend `d B_n/dt = -div_h(v_h B_n)` on both vertical faces to the short-time result, to within 15%. Check zero closed-wall mass and energy exchange. Exercise 2D and 3D, UCT-HLL and UCT-contact, and MPI1 against MPI2.
- Compare the reflected upper-third normal acoustic characteristic with closed and transmitting tops for a finite, vertically traveling pulse. Require the transmitting signal to be at most 30% of the closed-wall signal at the scheduled samples. Repeat with a transverse pulse to demonstrate that the fixed vertical magnetic condition remains Alfvén-reflecting.
- Run the uncapped gray linear case in 1D hydro and 2D MHD. Check trial chronology, both accepted stage limits, radiation closure from raw HDF5 and the gravitational energy balance. Require at least one adaptive radiation-limited accepted step.

## Local CPU qualification

The final normal-entry 1D1V, 2D2V and 3D3V runs use source SHA256
`42d90833644cc89032079621156b0c50a7fe575a74cd28debd19b329608209d8`.
Inputs, build fingerprints, raw fields and the independent `audit_solar_ct_boundary.py` report are archived in `runs/phase41-magnetic-r3`.

- The 2D and 3D closed-wall seeds redistribute local normal flux. The early-time error at either face is at most 4.48% in 2D and 12.93% in 3D. The plane-integrated vertical flux varies by at most `2.32e-16` and normalized divergence is at most `7.76e-16`. The 2D MPI1 and MPI2 conservative cell fields and CT face fields match bitwise. Both UCT-HLL and UCT-contact met the 2D gate.
- The normal-acoustic reflected signal with the transmitting top is 12.4% and 15.2% of the closed-wall signal after 55 and 75 s. The corresponding transverse Alfvén amplitudes differ by at most `8.01e-6` relative over the sampled 55–100 s interval.
- Uncapped gray hydro and MHD took 32 and 12 accepted steps over 0.02 s. Radiation set 30 and 10 of those steps, respectively. Both runs passed each accepted-stage guard with zero retries. The original capped qualification took 40 steps over 0.4 s.
