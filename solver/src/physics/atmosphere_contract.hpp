#pragma once
#include "eos/units.hpp"
#include <Kokkos_Core.hpp>
#include <limits>
namespace map::atmosphere {
// Phase-A specification types only. No gravity/RT/conduction evolution operator
// is enabled by these declarations or by the EOS integration.
enum class SourceStatus : int {
  ok,
  invalid_state,
  nonfinite,
  nonconverged,
  unavailable
};
struct StageResult {
  SourceStatus status = SourceStatus::ok;
  double dt_limit = std::numeric_limits<double>::infinity();
};
struct EnergyExchange {
  // Solver energy units, positive source heats gas. Boundary terms are outward.
  double gas_volume_heating = 0, gravity_work = 0;
  double radiation_boundary = 0, conduction_boundary = 0;
  double mass_boundary = 0, enthalpy_boundary = 0, kinetic_boundary = 0,
         poynting_boundary = 0;
};
using ConstField = Kokkos::View<const double *****, Kokkos::LayoutRight,
                                Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
using MutableField = Kokkos::View<double *****, Kokkos::LayoutRight,
                                  Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
struct SourceStageViews {
  ConstField conservative_input, temperature_K, electron_density_cm3;
  MutableField conservative_output;
  // Owners belong to mesh/module storage, must outlive every submitted kernel.
  // An operator reads its specified stage, writes only its owned output/source,
  // and must not overwrite accepted state before MPI-global stage acceptance.
};
enum class Centering : int { cell, face_x, face_y, face_z };
struct GravitySpecification {
  int vertical_axis = 2;
  double reference_height_cm = 0;
  bool conservative_potential_energy = true;
};
struct ConductionSpecification {
  bool anisotropic = true;
  bool zero_B_isotropic = true;
  int coefficient_identity = -1;
};
struct FaceEnergyFluxes {
  MutableField flux_x, flux_y, flux_z;
};
struct BoundaryEnergySpecification {
  int lower_entropy_law = -1, upper_mass_law = -1, radiation_law = -1,
      conduction_law = -1;
};
struct RadiationIdentity {
  // Indices refer to host-owned provenance records: EOS, abundance, opacity,
  // grouping and radiation-boundary identities must be checked together.
  int eos_record = -1, abundance_record = -1, opacity_record = -1,
      group_record = -1;
};
struct DomainSpecification {
  double lower_z_cm = -2e8, upper_z_cm = 15e8;
  bool provisional = true;
  // Lower entropy/heating and upper mass/radiation/conduction flux laws must be
  // frozen with an atmosphere benchmark; an outflow label does not define them.
};
} // namespace map::atmosphere
