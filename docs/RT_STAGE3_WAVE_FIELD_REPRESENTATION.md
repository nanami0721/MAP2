# Wave Fourier comparisons and stored field representation

The frozen continuous initial eigenmode is unchanged. The normal initializer
stores Euler radiation_wave states at cell centers. For MHD it instead stores
four-point Gauss volume averages of conserved fields and transverse four-point
Gauss area averages of staggered magnetic faces. These are different finite-N
representations of the same prescribed continuous state.

For a plane x wave, exact density cell averaging multiplies its Fourier
amplitude by sinc(pi/N). For the square diagonal k=(2pi/L,2pi/L,0) wave the factor
is sinc(pi/N)^2. The numerical Gauss factor is the product, over excited axes,
of sum_j (w_j/2) cos(pi*x_j/N), where x_j,w_j are four-point Legendre nodes and
weights. The checker independently verifies the actual initial density
projection against this Gauss factor; its difference from exact sinc averaging
is reported rather than confused with evolution error.

Main MHD density amplitude comparisons multiply the continuous/discrete-source
linear reference by the exact cell-average factor. Euler comparisons retain
the point amplitude. Both point-reference amplitude/phase errors remain extra
columns, so changing the reference readout cannot hide an original difference.
The exact same initialization and reference are used for each on/off control;
the off reference evolves the initial eigenvector as a mode superposition.

For the square diagonal magnetic field
B=b(1+a cos(k dot x))(-1,1,0)/sqrt2, Bx and By are sampled by area quadrature on
their respective staggered faces. Equal dx=dy and equal quadrature give equal
and opposite discrete face differences; no vector-potential repair is applied.
Converting the staggered face field to a cell-centered B introduces an extra
cos(pi/N) factor along the normal coordinate. Relative to an exact physical
cell average its diagonal perturbation differs by cos(pi/N)/sinc(pi/N)-1.
This known O(h^2) initialization/field-mapping error is reported separately;
it is not an RT error. Primitive temperature recovered from averaged total
energy may also carry this discretization effect and nonlinear O(a^2) terms.
No field is corrected using the reference, and no physical amplitude, phase,
energy, or divB acceptance threshold changes.
