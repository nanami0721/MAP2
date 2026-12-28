#pragma once
#include "io/sha256.hpp"
#include "nd/numerics.hpp"
#include "rt/hybrid_flux_admission.hpp"
#include <filesystem>
#include <fstream>
#include <hdf5.h>
#include <nlohmann/json.hpp>
namespace map::nd {
using Json = nlohmann::json;
namespace fs = std::filesystem;
inline Json read_json(const fs::path &p) {
  std::ifstream f(p);
  if (!f)
    throw std::runtime_error("cannot read JSON " + p.string());
  Json j;
  f >> j;
  return j;
}
inline std::string digest(const fs::path &p) {
  std::ifstream f(p, std::ios::binary);
  if (!f)
    throw std::runtime_error("cannot hash " + p.string());
  Sha256 s;
  char buf[65536];
  while (f) {
    f.read(buf, sizeof(buf));
    s.update(reinterpret_cast<const char *>(buf), f.gcount());
  }
  return s.finish();
}
inline void write_json(const fs::path &p, Json j) {
  std::ofstream f(p);
  if (!f)
    throw std::runtime_error("cannot write JSON");
  f << j.dump(2) << '\n';
}
inline void check(herr_t n) {
  if (n < 0)
    throw std::runtime_error("HDF5 operation failed");
}
inline void dataset(hid_t f, const std::string &name,
                    std::vector<hsize_t> shape, hid_t dtype, hid_t mem,
                    const void *data) {
  hid_t sp = H5Screate_simple(shape.size(), shape.data(), nullptr);
  if (sp < 0)
    throw std::runtime_error("HDF5 dataspace failed");
  hid_t ds = H5Dcreate2(f, name.c_str(), dtype, sp, H5P_DEFAULT, H5P_DEFAULT,
                        H5P_DEFAULT);
  if (ds < 0)
    throw std::runtime_error("HDF5 dataset failed");
  if (data)
    check(H5Dwrite(ds, mem, H5S_ALL, H5S_ALL, H5P_DEFAULT, data));
  check(H5Dclose(ds));
  check(H5Sclose(sp));
}
inline std::vector<double> read_dataset(hid_t f, const std::string &name,
                                        const std::vector<hsize_t> &expected) {
  hid_t ds = H5Dopen2(f, name.c_str(), H5P_DEFAULT);
  if (ds < 0)
    throw std::runtime_error("checkpoint missing field " + name);
  hid_t sp = H5Dget_space(ds);
  int rank = H5Sget_simple_extent_ndims(sp);
  std::vector<hsize_t> actual(rank);
  H5Sget_simple_extent_dims(sp, actual.data(), nullptr);
  if (actual != expected)
    throw std::runtime_error("checkpoint field shape mismatch " + name);
  size_t n = 1;
  for (auto d : actual)
    n *= d;
  std::vector<double> v(n);
  if (n)
    check(H5Dread(ds, H5T_NATIVE_DOUBLE, H5S_ALL, H5S_ALL, H5P_DEFAULT,
                  v.data()));
  check(H5Sclose(sp));
  check(H5Dclose(ds));
  return v;
}
inline std::string read_text(hid_t f, const char *name) {
  hid_t ds = H5Dopen2(f, name, H5P_DEFAULT);
  if (ds < 0)
    throw std::runtime_error("missing checkpoint metadata");
  hid_t sp = H5Dget_space(ds);
  if (H5Sget_simple_extent_ndims(sp) != 1)
    throw std::runtime_error("checkpoint metadata rank mismatch");
  hsize_t n;
  H5Sget_simple_extent_dims(sp, &n, nullptr);
  if (n > 10000000)
    throw std::runtime_error("oversized metadata");
  std::string s(n, '\0');
  if (n)
    check(
        H5Dread(ds, H5T_NATIVE_UCHAR, H5S_ALL, H5S_ALL, H5P_DEFAULT, s.data()));
  H5Sclose(sp);
  H5Dclose(ds);
  return s;
}
inline Json build_record() {
  return {{"ndim", D},
          {"ncomp", V},
          {"owner_rule", "normalized coordinate; upper/right containing block, "
                         "domain upper face uses last block"},
          {"backend", Kokkos::DefaultExecutionSpace::name()},
          {"compiler", __VERSION__},
          {"cplusplus", __cplusplus},
          {"kokkos_version", KOKKOS_VERSION},
          {"scalar_bytes", sizeof(double)},
          {"source_sha256", MAP_SOURCE_HASH},
          {"dependency_sha256", MAP_DEPENDENCY_HASH}};
}
inline Json fields(bool magnetic) {
  Json f = Json::array();
  f.push_back({{"name", "rho"}, {"index", 0}, {"centering", "Cell"}});
  for (int v = 0; v < V; ++v)
    f.push_back({{"name", std::string("m") + "xyz"[v]},
                 {"index", 1 + v},
                 {"centering", "Cell"}});
  f.push_back({{"name", "E"}, {"index", EN}, {"centering", "Cell"}});
  if (magnetic) {
    for (int v = D; v < V; ++v)
      f.push_back({{"name", std::string("B") + "xyz"[v]},
                   {"index", CB + v - D},
                   {"centering", "Cell"}});
    for (int a = 0; a < D; ++a)
      f.push_back({{"name", std::string("B") + "xyz"[a] + "Face"},
                   {"centering", std::string("Face") + "XYZ"[a]}});
  }
  return f;
}
inline std::vector<std::string> integral_names(bool magnetic) {
  std::vector<std::string> names;
  for (const auto &f : fields(magnetic))
    if (f.at("centering") == "Cell")
      names.push_back(f.at("name"));
  if (magnetic) {
    for (int a = 0; a < V; ++a)
      names.push_back(std::string("B") + "xyz"[a] + "_volume");
    names.push_back("magnetic_energy");
  }
  return names;
}
inline Json config_record(const Mesh &m) {
  const auto &c = m.c;
  Json result = {{"ndim", D},
          {"ncomp", V},
          {"global_shape", {c.nx, c.ny, c.nz}},
          {"bounds", {c.xmin, c.xmax, c.ymin, c.ymax, c.zmin, c.zmax}},
          {"block_shape", {c.bx, c.by, c.bz}},
          {"physics", c.physics},
          {"problem", c.problem},
          {"ct", c.ct},
          {"ct_contact_velocity_rule",
           "opposite-sign cancellation <=64*epsilon*local_HLLE_signal uses "
           "zero-speed mean branch"},
          {"gamma", c.gamma},
          {"eos", c.eos},
          {"unit_density", c.unit_density},
          {"unit_length", c.unit_length},
          {"unit_velocity", c.unit_velocity},
          {"eos_table_sha256",
           c.eos_table_sha256.empty() ? "none" : c.eos_table_sha256},
          {"eos_atomic_sha256",
           c.eos == "ideal_gas" ? "none" : c.eos_atomic_sha256},
          {"eos_abundance_sha256", c.eos_abundance_sha256},
          {"eos_energy_zero",
           c.eos == "ideal_gas" ? "ideal-gas-thermal-zero" : c.eos_energy_zero},
          {"cfl", c.cfl},
          {"boundary", {c.bcx, c.bcy, c.bcz}},
          {"velocity", {c.velocity_x, c.velocity_y, c.velocity_z}},
          {"magnetic", {c.magnetic_x, c.magnetic_y, c.magnetic_z}},
          {"pressure", c.pressure},
          {"shear_a", c.a},
          {"perturb_sigma", c.sigma},
          {"perturb_amplitude", c.amp},
          {"perturb_kx", c.kx},
          {"perturb_z", c.perturb_z},
          {"wave_direction", c.wave_direction},
          {"output_times", c.outputs},
          {"checkpoint_times", c.checkpoints},
          {"t_end", c.end},
          {"packs_per_rank", c.packs},
          {"precision", "fp64"},
          {"reconstruction", "mc_plm"},
          {"riemann", c.riemann.empty()
                          ? (m.g.magnetic ? "hlle_mhd" : "hllc_ideal")
                          : c.riemann},
          {"time_integrator", "ssprk2"}};
  if (m.g.deep) {
    const auto &seed = c.deep_perturbation;
    result["deep_convection"] = {
      {"scheme", "adiabatic_polytrope_fv_v1"}, {"depth", Config::deep_depth},
      {"temperature_scale", Config::deep_temperature_scale}, {"bottom_density", 1.}, {"bottom_pressure", 1.},
      {"vertical_axis", Grid::vertical}, {"gravity_solver", m.g.gravity},
      {"potential_zero", "lower_face"}, {"reconstruction", "relative"},
      {"fluid_vertical_boundary", "impenetrable_stress_free_v1"},
      {"magnetic_vertical_boundary", "bottom_horizontal_top_vertical_v1"},
      {"forcing_scheme", "deep_fv_pressure_gaussian_v1"}, {"mstar", c.deep_mstar},
      {"dcool", c.deep_dcool}, {"forcing", c.deep_forcing},
      {"perturbation", seed}, {"amplitude", c.deep_amplitude},
      {"perturbation_scheme", seed == "velocity" ? "fourier_sine_squared_v1" :
                              seed == "bubble" ? "compact_isobaric_sphere_v1" : "none"},
      {"amplitude_units", seed == "velocity" ? "vertical_velocity_rms_over_vstar" :
                          seed == "bubble" ? "delta_s_over_cp_at_bubble_center" : "none"}};
    if (seed == "bubble")
      result["deep_convection"]["bubble_radius"] = Config::deep_bubble_radius;
  }
  if (c.problem == "solar_column")
    result["solar_column"] = {
      {"scheme", "discrete_midpoint_hydrostatic_v1"},
      {"vertical_axis", Grid::vertical}, {"gravity_cgs", Config::solar_gravity_cgs},
      {"potential_zero", "lower_face"}, {"initial_profile", c.solar_initial_profile},
      {"temperature_profile", c.solar_temperature_table.empty() ? "linear_in_height" : "tabulated_linear"},
      {"temperature_table_sha256", c.solar_temperature_table_sha256},
      {"bottom_density_solver", c.solar_bottom_density},
      {"bottom_temperature_K", m.g.lower_temperature},
      {"top_temperature_K", m.g.upper_temperature},
      {"lower_entropy_cgs", m.g.lower_entropy},
      {"lower", c.solar_lower}, {"upper", c.solar_upper},
      {"velocity_amplitude_solver", c.solar_velocity_amplitude}};
  if (c.solar_uniform_lower_pressure)
    result["solar_column"]["lower_pressure_mode"] = "uniform";
  if (c.solar_lower_mean_pressure_cgs > 0.)
    result["solar_column"]["lower_mean_pressure_cgs"] = c.solar_lower_mean_pressure_cgs;
  if (c.solar_relative_reconstruction)
    result["solar_column"]["reconstruction"] = "relative";
  if(!c.solar_snapshot.empty()) {
    result["solar_column"]["perturbation"]="snapshot";
    result["solar_column"]["snapshot_sha256"]=c.solar_snapshot_sha256;
  }
  if (c.problem == "solar_column" && c.solar_perturbation == "isobaric") {
    result["solar_column"]["perturbation"] = "isobaric_fourier_v1";
    result["solar_column"]["density_amplitude"] = c.solar_density_amplitude;
  }
  if (c.problem == "solar_column" && m.g.magnetic) {
    result["solar_column"]["magnetic_vertical_boundary"] = "odd_tangential_even_normal_ct_v1";
    if (c.solar_perturbation != "isobaric")
      result["solar_column"]["perturbation"] = c.solar_perturbation;
  }
  // These initial conditions also define radiation-off control runs.
  // Other problem records remain byte-compatible with older schemas.
  if(c.problem=="radiation_wave" || c.problem=="radiation_shock" ||
     c.problem=="radiation_thermal" || c.problem=="radiation_flow")result["problem_initialization"]={
    {"format","map.radiation_initialization.v1"},{"ideal_mu",c.radiation_mu},
    {"density",c.radiation_density},{"temperature",c.radiation_temperature},
    {"wave_mode",c.radiation_wave_mode},{"phase",c.radiation_phase},
    {"right_density",c.radiation_right_density},{"right_temperature",c.radiation_right_temperature},
    {"right_velocity_x",c.radiation_right_velocity_x},
    {"wave_velocity_coefficient",{c.radiation_wave_velocity_real,c.radiation_wave_velocity_imag}},
    {"wave_temperature_coefficient",{c.radiation_wave_temperature_real,c.radiation_wave_temperature_imag}}};
  if(c.radiation)result["radiation"]={
    {"model","static_gray_lte_absorption_v1"},{"mode",c.radiation_mode},
    {"opacity_model",c.opacity_model},{"opacity_mean",c.opacity_mean},
    {"opacity_kappa",c.opacity_kappa},{"opacity_rho_ref",c.opacity_rho_ref},
    {"opacity_T_ref",c.opacity_T_ref},{"opacity_rho_power",c.opacity_rho_power},
    {"opacity_T_power",c.opacity_T_power},{"ideal_mu",c.radiation_mu},
    {"boundary",c.radiation_boundary},{"boundary_temperature",c.radiation_boundary_temperature},
    {"quadrature",c.radiation_quadrature},{"polar",c.radiation_polar},
    {"heating_depth_rule","top_column_bounded_local_cell_periodic_v1"},{"tau_switch",.1},{"safety",c.radiation_safety},{"fixed_dt",c.radiation_fixed_dt},
    {"initial_temperature",c.radiation_temperature},{"wave_mode",c.radiation_wave_mode},
    {"phase",c.radiation_phase},{"initial_density",c.radiation_density},
    {"right_density",c.radiation_right_density},{"right_temperature",c.radiation_right_temperature},
    {"right_velocity_x",c.radiation_right_velocity_x},
    {"wave_velocity_coefficient",{c.radiation_wave_velocity_real,c.radiation_wave_velocity_imag}},
    {"wave_temperature_coefficient",{c.radiation_wave_temperature_real,c.radiation_wave_temperature_imag}}};
  if(c.radiation && c.radiation_boundary=="solar_diffusion_vacuum" && c.radiation_hybrid_cut_cells==0)
    result["radiation"]["lower_source_rule"]="shared_linear_planck_face_v1";
  if(c.radiation && c.opacity_model=="castelli_rosseland_2kms")
    result["radiation"]["opacity_table_sha256"]=c.opacity_table_sha256;
  if(c.radiation_hybrid_cut_cells > 0) {
    auto &record = result["radiation"];
    record["model"] = "experimental_sc_diffusion_shared_faces_v1";
    record["hybrid"] = {{"cut_cells",c.radiation_hybrid_cut_cells},
      {"overlap_cells",c.radiation_hybrid_overlap_cells},{"min_absorption_tau",c.radiation_hybrid_min_tau},
      {"max_knudsen",c.radiation_hybrid_max_kn},{"flux_match_tolerance",c.radiation_hybrid_match_tolerance},
      {"constant_diffusion_kappa",c.radiation_diffusion_kappa},
      {"diffusion_bottom_boundary",c.radiation_diffusion_bottom_boundary},
      {"sc_timestep_policy",c.radiation_hybrid_sc_timestep},
      {"bottom_flux_cgs",c.radiation_diffusion_bottom_flux},
      {"sc_absorption_table_sha256",c.radiation_absorption_table_sha256},
      {"diffusion_transport_table_sha256",c.radiation_transport_table_sha256}};
    if (c.radiation_hybrid_gray_model!="split")
      record["hybrid"]["gray_model"]=c.radiation_hybrid_gray_model;
    if constexpr (D > 1)
      record["hybrid"]["overlap_flux_admission"] = rt::distributed::overlap_flux_admission;
  }
  // The missing field denotes linear transport in existing schema-5 checkpoints.
  if(c.radiation && c.radiation_formal_scheme!="linear")
    result["radiation"]["formal_scheme"]=c.radiation_formal_scheme;
  if(c.radiation && c.radiation_upstream_scheme!="linear")
    result["radiation"]["upstream_scheme"]=c.radiation_upstream_scheme;
  if (c.radiation && m.g.gravity != 0 && c.radiation_fixed_dt == 0.)
    result["radiation"]["adaptive_predictor_headroom"] = Config::solar_radiation_predictor_headroom;
  if(c.radiation&&c.opacity_model=="continuum_table") {
    result["radiation"]["opacity_table_sha256"]=c.opacity_table_sha256;
    result["radiation"]["opacity_model_sha256"]=c.opacity_model_sha256;
    result["radiation"]["opacity_qualification"]=c.opacity_qualification;
    result["radiation"]["opacity_acceptance_sha256"]=c.opacity_acceptance_sha256;
    result["radiation"]["opacity_acceptance_report_sha256"]=c.opacity_acceptance_report_sha256;
  }
  return result;
}
struct Clock {
  double time = 0, dt = 0;
  long long step = 0, rejected = 0, retries = 0;
  int next = 0;
  Json origin = nullptr, restart_parent = nullptr, radiation_budget=nullptr, solar_budget=nullptr;
  Json deep_budget = nullptr, deep_seed = nullptr, deep_magnetic_budget = nullptr;
};
inline Json clock_record(const Clock &r) {
  Json result = {{"time", r.time},       {"dt", r.dt},
          {"nstep", r.step},      {"rejected", r.rejected},
          {"retries", r.retries}, {"next_event", r.next},
          {"origin", r.origin},   {"restart_parent", r.restart_parent}};
  if(!r.radiation_budget.is_null())result["radiation_budget"]=r.radiation_budget;
  if (!r.solar_budget.is_null())result["solar_budget"]=r.solar_budget;
  if (!r.deep_budget.is_null())result["deep_budget"]=r.deep_budget;
  if (!r.deep_seed.is_null()) result["deep_seed"] = r.deep_seed;
  if (!r.deep_magnetic_budget.is_null()) result["deep_magnetic_budget"] = r.deep_magnetic_budget;
  return result;
}
inline std::vector<double> pack_field(Mesh &m, int f, int state = 0) {
  std::vector<double> out;
  for (auto &p : m.packs) {
    Handle a = field(p.d, f, state);
    auto h = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, a);
    int n[3] = {m.g.n[0], m.g.n[1], m.g.n[2]};
    if (f > 0)
      ++n[f - 1];
    int nv = f == 0 ? (m.g.magnetic ? NU : NE) : 1;
    for (int b = 0; b < p.d.count; ++b)
      for (int v = 0; v < nv; ++v)
        for (int k = 0; k < n[2]; ++k)
          for (int j = 0; j < n[1]; ++j)
            for (int i = 0; i < n[0]; ++i)
              out.push_back(h(b, v, k + ghost(2), j + ghost(1), i + G));
  }
  return out;
}
inline std::string accepted_hash(Mesh &m) {
  Sha256 s;
  for (int f = 0; f < 1 + (m.g.magnetic ? D : 0); ++f) {
    auto v = pack_field(m, f);
    s.update(reinterpret_cast<const char *>(v.data()),
             v.size() * sizeof(double));
  }
  return s.finish();
}
inline Json gather(Json j, int size) {
  auto s = j.dump();
  int n = s.size();
  std::vector<int> counts(size), displs(size);
  MPI_Allgather(&n, 1, MPI_INT, counts.data(), 1, MPI_INT, MPI_COMM_WORLD);
  int total = 0;
  for (int r = 0; r < size; ++r) {
    displs[r] = total;
    total += counts[r];
  }
  std::string all(total, '\0');
  MPI_Allgatherv(s.data(), n, MPI_CHAR, all.data(), counts.data(),
                 displs.data(), MPI_CHAR, MPI_COMM_WORLD);
  Json out = Json::array();
  for (int r = 0; r < size; ++r)
    out.push_back(Json::parse(all.substr(displs[r], counts[r])));
  return out;
}
inline std::vector<double> derived(Mesh &m) {
  std::vector<double> out;
  auto g = m.g;
  for (auto &pack : m.packs) {
    auto p = pack.d;
    int derived_variables = V + 1 + (g.eos.kind ? 4 : 0);
    Array tmp("output_derived", p.count, derived_variables, g.n[2], g.n[1],
              g.n[0]);
    Kokkos::parallel_for(
        "derive_output_B_pressure", p.count * g.cells(), KOKKOS_LAMBDA(int t) {
          int b = t / g.cells(), x[3];
          coord(t % g.cells(), g.n, x);
          Q q = recover(p, 0, b, x, g);
          for (int a = 0; a < V; ++a)
            tmp(b, a, x[2], x[1], x[0]) = q[QB + a];
          tmp(b, V, x[2], x[1], x[0]) = q[EN];
          if (g.eos.kind) {
            auto thermo = g.eos.from_rho_p(q[0], q[EN]);
            tmp(b, V + 1, x[2], x[1], x[0]) = thermo.T;
            tmp(b, V + 2, x[2], x[1], x[0]) = thermo.ne;
            tmp(b, V + 3, x[2], x[1], x[0]) = thermo.cs2;
            tmp(b, V + 4, x[2], x[1], x[0]) = thermo.cv;
          }
        });
    auto h = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, tmp);
    out.insert(out.end(), h.data(), h.data() + h.size());
  }
  return out;
}
inline void vtk_block(const fs::path &dest, const Block &b, Grid g,
                      const double *u, const double *der) {
  std::ofstream f(dest / ("block_" + std::to_string(b.id) + ".vti"));
  if (!f)
    throw std::runtime_error("VTK output failed");
  f << std::setprecision(17);
  f << "<?xml version=\"1.0\"?><VTKFile type=\"ImageData\" version=\"1.0\" "
       "byte_order=\"LittleEndian\"><ImageData WholeExtent=\"0 "
    << g.n[0] << " 0 " << (D >= 2 ? g.n[1] : 0) << " 0 "
    << (D == 3 ? g.n[2] : 0) << "\" Origin=\"";
  for (int a = 0; a < 3; ++a)
    f << g.lo[a] + b.start[a] * g.dx[a] << " ";
  f << "\" Spacing=\"";
  for (int a = 0; a < 3; ++a)
    f << g.dx[a] << " ";
  f << "\"><Piece Extent=\"0 " << g.n[0] << " 0 " << (D >= 2 ? g.n[1] : 0)
    << " 0 " << (D == 3 ? g.n[2] : 0) << "\"><CellData>";
  std::vector<std::string> names = {"rho"};
  for (int a = 0; a < V; ++a)
    names.push_back(std::string("m") + "xyz"[a]);
  names.push_back("E");
  if (g.magnetic)
    for (int a = D; a < V; ++a)
      names.push_back(std::string("B") + "xyz"[a]);
  for (size_t v = 0; v < names.size(); ++v) {
    f << "<DataArray type=\"Float64\" Name=\"" << names[v]
      << "\" format=\"ascii\">";
    for (int n = 0; n < g.cells(); ++n)
      f << u[v * g.cells() + n] << ' ';
    f << "</DataArray>";
  }
  for (int a = 0; a < V + 1; ++a) {
    f << "<DataArray type=\"Float64\" Name=\""
      << (a == V ? "pressure" : std::string("Bcell_") + "xyz"[a])
      << "\" format=\"ascii\">";
    for (int n = 0; n < g.cells(); ++n)
      f << der[a * g.cells() + n] << ' ';
    f << "</DataArray>";
  }
  f << "</CellData></Piece></ImageData></VTKFile>\n";
}
inline void publish(Mesh &m, const std::string &dir, int event, Clock r,
                    bool vtk = true) {
  std::string name =
      event < 0 ? "snapshot_final"
                : "event_" +
                      std::string(
                          4 - std::min<size_t>(4, std::to_string(event).size()),
                          '0') +
                      std::to_string(event);
  fs::path final = fs::path(dir) / name;
  fs::path dest = fs::path(dir) / (name + ".tmp");
  if (m.rank == 0) {
    if (fs::exists(dest) || fs::exists(final))
      throw std::runtime_error("output event already exists");
    fs::create_directories(dest);
  }
  MPI_Barrier(MPI_COMM_WORLD);
  bool checkpoint = false;
  for (double t : m.c.checkpoints)
    checkpoint |= near(t, r.time);
  Json metadata = {{"schema_version", m.g.deep ? 6 : m.c.radiation ? 5 : 4},
                   {"build", build_record()},
                   {"build_identity_sha256", hash_text(build_record().dump())},
                   {"binary_sha256", m.binary_sha256},
                   {"input_sha256", m.input_sha256},
                   {"kind", checkpoint ? "checkpoint" : "snapshot"},
                   {"config", config_record(m)},
                   {"eos_table_locator",m.c.eos_table.empty()?Json(nullptr):Json(m.c.eos_table)},
                   {"opacity_table_locator",m.c.opacity_table.empty()?Json(nullptr):Json(m.c.opacity_table)},
                   {"fields", fields(m.g.magnetic)},
                   {"source_sha256", MAP_SOURCE_HASH},
                   {"dependency_sha256", MAP_DEPENDENCY_HASH},
                   {"clock", clock_record(r)}};
  if (m.g.deep) {
    if (!r.deep_budget.is_object())
      throw std::runtime_error("missing deep_convection accepted-state budget");
    metadata["deep_identity_sha256"] = hash_text(metadata.at("config").at("deep_convection").dump());
  }
  if(m.c.radiation) {
    if(m.radiation_diagnostic_version!=r.step)
      throw std::runtime_error("radiation diagnostics do not match accepted output state");
    metadata["radiation_identity_sha256"]=hash_text(config_record(m).at("radiation").dump());
    metadata["radiation_diagnostic_fields"]={"T_K","chi_cm_inverse","J_cgs","Qabs_cgs","Qface_cgs",
      "mixing_w","Qrad_cgs","Qdiv_center_cgs","cv_cgs","ne_cm_inverse3"};
    metadata["radiation_diagnostic_state_version"]=r.step;
  }
  std::string file = "rank_" + std::to_string(m.rank) + ".h5";
  hid_t h =
      H5Fcreate((dest / file).c_str(), H5F_ACC_EXCL, H5P_DEFAULT, H5P_DEFAULT);
  if (h < 0)
    throw std::runtime_error("cannot create HDF5 output");
  std::vector<int> ids;
  for (auto &p : m.packs)
    for (auto b : p.blocks)
      ids.push_back(b.id);
  dataset(h, "block_ids", {ids.size()}, H5T_STD_I32LE, H5T_NATIVE_INT,
          ids.empty() ? nullptr : ids.data());
  std::string text = metadata.dump();
  dataset(h, "metadata", {text.size()}, H5T_STD_U8LE, H5T_NATIVE_UCHAR,
          text.data());
  for (int f = 0; f < 1 + (m.g.magnetic ? D : 0); ++f) {
    auto data = pack_field(m, f);
    int n[3] = {m.g.n[0], m.g.n[1], m.g.n[2]};
    if (f)
      ++n[f - 1];
    std::string nm = f ? std::string("B") + "xyz"[f - 1] + "Face" : "U";
    dataset(h, nm,
            {ids.size(), hsize_t(f ? 1 : (m.g.magnetic ? NU : NE)),
             hsize_t(n[2]), hsize_t(n[1]), hsize_t(n[0])},
            H5T_IEEE_F64LE, H5T_NATIVE_DOUBLE,
            data.empty() ? nullptr : data.data());
  }
  if(m.c.radiation) {
    std::vector<double> values;
    for(const auto &field:m.radiation_diagnostics) {
      auto host=Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(),field);
      values.insert(values.end(),host.data(),host.data()+host.size());
    }
    dataset(h,"radiation_diagnostics",{ids.size(),10,hsize_t(m.g.n[2]),hsize_t(m.g.n[1]),hsize_t(m.g.n[0])},
      H5T_IEEE_F64LE,H5T_NATIVE_DOUBLE,values.empty()?nullptr:values.data());
  }
  auto der = derived(m);
  std::vector<double> bcells, pressure;
  size_t nc = m.g.cells();
  int derived_variables = V + 1 + (m.g.eos.kind ? 4 : 0);
  for (size_t b = 0; b < ids.size(); ++b) {
    for (int a = 0; a < V; ++a)
      bcells.insert(bcells.end(),
                    der.begin() + (b * derived_variables + a) * nc,
                    der.begin() + (b * derived_variables + a + 1) * nc);
    pressure.insert(pressure.end(),
                    der.begin() + (b * derived_variables + V) * nc,
                    der.begin() + (b * derived_variables + V + 1) * nc);
  }
  dataset(
      h, "Bcell_derived",
      {ids.size(), V, hsize_t(m.g.n[2]), hsize_t(m.g.n[1]), hsize_t(m.g.n[0])},
      H5T_IEEE_F64LE, H5T_NATIVE_DOUBLE,
      bcells.empty() ? nullptr : bcells.data());
  dataset(h, "pressure_derived",
          {ids.size(), hsize_t(m.g.n[2]), hsize_t(m.g.n[1]), hsize_t(m.g.n[0])},
          H5T_IEEE_F64LE, H5T_NATIVE_DOUBLE,
          pressure.empty() ? nullptr : pressure.data());
  if (m.g.eos.kind) {
    const char *names[4] = {"temperature_K", "electron_density_cm3",
                            "sound_speed_squared", "cv_specific_per_K"};
    for (int variable = 0; variable < 4; ++variable) {
      std::vector<double> values;
      for (size_t b = 0; b < ids.size(); ++b)
        values.insert(
            values.end(),
            der.begin() + (b * derived_variables + V + 1 + variable) * nc,
            der.begin() + (b * derived_variables + V + 2 + variable) * nc);
      dataset(
          h, names[variable],
          {ids.size(), hsize_t(m.g.n[2]), hsize_t(m.g.n[1]), hsize_t(m.g.n[0])},
          H5T_IEEE_F64LE, H5T_NATIVE_DOUBLE,
          values.empty() ? nullptr : values.data());
    }
  }
  check(H5Fclose(h));
  if (vtk) {
    auto us = pack_field(m, 0);
    size_t index = 0;
    for (auto &pack : m.packs)
      for (const auto &block : pack.blocks) {
        vtk_block(dest, block, m.g,
                  us.data() + index * (m.g.magnetic ? NU : NE) * nc,
                  der.data() + index * derived_variables * nc);
        ++index;
      }
  }
  Json shard = {
      {"file", file}, {"sha256", digest(dest / file)}, {"block_ids", ids}};
  auto shards = gather(shard, m.size);
  if (m.rank == 0) {
    metadata["shards"] = shards;
    write_json(dest / "manifest.json", metadata);
    fs::rename(dest, final);
  }
  MPI_Barrier(MPI_COMM_WORLD);
}
inline Clock restore(Mesh &m, const std::string &path) {
  fs::path mp = fs::absolute(path);
  Json j = read_json(mp);
  const int schema = j.value("schema_version", 0);
  if (schema < 3 || schema > 6)
    throw std::runtime_error("legacy checkpoint requires explicit "
                             "migrate_schema2.py conversion for 2D3V");
  const bool deep_checkpoint = schema == 6;
  if (deep_checkpoint != m.g.deep)
    throw std::runtime_error("checkpoint deep_convection problem identity mismatch");
  bool radiation_checkpoint = schema == 5;
  if(radiation_checkpoint!=m.c.radiation)
    throw std::runtime_error("checkpoint radiation enablement mismatch (schema3/4 mean radiation off)");
  if(radiation_checkpoint && (j.at("config").at("radiation")!=config_record(m).at("radiation") ||
      j.at("radiation_identity_sha256")!=hash_text(config_record(m).at("radiation").dump())))
    throw std::runtime_error("checkpoint radiation physical identity mismatch");
  if (j.at("kind") != "checkpoint")
    throw std::runtime_error("snapshot is not a checkpoint");
  if (j.at("fields") != fields(m.g.magnetic))
    throw std::runtime_error("checkpoint field schema mismatch");
  Json old = j.at("config"), now = config_record(m);
  if (deep_checkpoint &&
      (!old.contains("deep_convection") || old.at("deep_convection") != now.at("deep_convection") ||
       j.value("deep_identity_sha256", std::string{}) != hash_text(now.at("deep_convection").dump())))
    throw std::runtime_error("checkpoint deep_convection physical identity mismatch");
  if(now.contains("problem_initialization") &&
     (!old.contains("problem_initialization") ||
       old.at("problem_initialization")!=now.at("problem_initialization")))
    throw std::runtime_error("checkpoint problem initialization identity mismatch");
  if (j.at("schema_version") == 3) {
    if (m.c.eos != "ideal_gas" ||
        old.value("eos", std::string("ideal_gas")) != "ideal_gas")
      throw std::runtime_error("legacy schema3 is ideal_gas only");
  } else {
    for (const auto *key :
         {"eos", "unit_density", "unit_length", "unit_velocity",
          "eos_table_sha256", "eos_atomic_sha256", "eos_abundance_sha256",
          "eos_energy_zero"})
      if (old.at(key) != now.at(key))
        throw std::runtime_error(
            std::string("checkpoint EOS identity mismatch: ") + key);
  }
  for (const auto *key : {"ndim",
                          "ncomp",
                          "global_shape",
                          "bounds",
                          "physics",
                          "problem",
                          "gamma",
                          "cfl",
                          "boundary",
                          "velocity",
                          "magnetic",
                          "pressure",
                          "shear_a",
                          "perturb_sigma",
                          "perturb_amplitude",
                          "perturb_kx",
                          "perturb_z",
                          "wave_direction",
                          "precision",
                          "reconstruction",
                          "riemann",
                          "time_integrator"})
    if (old.at(key) != now.at(key))
      throw std::runtime_error(std::string("checkpoint config mismatch: ") +
                               key);
  if (canonical_ct(old.at("ct")) != m.c.ct)
    throw std::runtime_error("checkpoint CT mismatch");
  auto rc = j.at("clock");
  for (const auto *key : {"nstep", "rejected", "retries", "next_event"})
    if (!rc.at(key).is_number_integer())
      throw std::runtime_error("checkpoint clock integer type mismatch");
  Clock r;
  if (m.c.problem == "solar_column") {
    if (old.at("solar_column") != now.at("solar_column"))
      throw std::runtime_error("checkpoint solar column identity mismatch");
    r.solar_budget = rc.at("solar_budget");
  }
  if (deep_checkpoint) {
    r.deep_budget = rc.at("deep_budget");
    if (!r.deep_budget.is_object())
      throw std::runtime_error("invalid deep_convection checkpoint budget");
    r.deep_seed = rc.value("deep_seed", Json(nullptr));
    if (!r.deep_seed.is_null() &&
        (!m.g.magnetic || !r.deep_seed.is_object() || r.deep_seed.value("applied", Json(false)) != true))
      throw std::runtime_error("invalid deep_convection checkpoint seed marker");
    // Preserve lineage without requiring the originating filesystem to be mounted.
    if (!r.deep_seed.is_null()) {
      const auto &seed = r.deep_seed;
      const double ratio = seed.at("target_ratio").get<double>();
      const double k = seed.at("kinetic_fluctuation_mean").get<double>();
      const double e = seed.at("magnetic_energy_mean").get<double>();
      const auto &source = seed.at("parent_manifest_sha256").get_ref<const std::string &>();
      if (seed.at("algorithm") != "periodic_az_numpy42_v1" ||
          (ratio != 1e-8 && ratio != 1e-10) || !(k > 0. && e > 0.) ||
          !finite(k) || !finite(e) || std::abs(e / k / ratio - 1.) > 1.e-12 ||
          seed.at("parent_step").get<long long>() > rc.at("nstep").get<long long>() ||
          seed.at("parent_time").get<double>() > rc.at("time").get<double>() ||
          source.size() != 64 || source.find_first_not_of("0123456789abcdef") != std::string::npos)
        throw std::runtime_error("invalid deep magnetic seed lineage");
    }
    if (m.c.deep_seed_ratio > 0 && !r.deep_seed.is_null())
      throw std::runtime_error("deep magnetic seed has already been applied");
    r.deep_magnetic_budget = rc.value("deep_magnetic_budget", Json(nullptr));
    if (!r.deep_magnetic_budget.is_null() &&
        (r.deep_seed.is_null() || !r.deep_magnetic_budget.is_object()))
      throw std::runtime_error("invalid deep_convection checkpoint magnetic budget");
  }
  if(radiation_checkpoint) {
    r.radiation_budget=rc.at("radiation_budget");
    for(const auto *key:{"source_cgs","absolute_source_cgs","boundary_cgs","absolute_boundary_cgs"}) {
      double value=r.radiation_budget.at(key);
      if(!std::isfinite(value))throw std::runtime_error("nonfinite radiation checkpoint budget");
    }
    if (m.c.radiation_hybrid_cut_cells > 0)
      for (const auto *key : {"sc_defect_cgs", "absolute_sc_defect_cgs"})
        if (!std::isfinite(r.radiation_budget.at(key).get<double>()))
          throw std::runtime_error("nonfinite hybrid radiation checkpoint budget");
  }
  r.time = rc.at("time");
  r.dt = rc.at("dt");
  r.step = rc.at("nstep");
  r.rejected = rc.at("rejected");
  r.retries = rc.at("retries");
  r.origin = rc.value("origin", Json(nullptr));
  if (r.origin.is_null())
    r.origin = {{"manifest", mp.string()},
                {"manifest_sha256", digest(mp)},
                {"source_sha256", j.at("source_sha256")},
                {"dependency_sha256", j.at("dependency_sha256")}};
  if (!r.origin.is_object())
    throw std::runtime_error("checkpoint origin must be an object");
  r.restart_parent = {{"manifest", mp.string()},
                      {"manifest_sha256", digest(mp)},
                      {"source_sha256", j.at("source_sha256")},
                      {"dependency_sha256", j.at("dependency_sha256")},
                      {"time", r.time},
                      {"nstep", r.step}};
  if (!r.origin.contains("restart_chain"))
    r.origin["restart_chain"] = Json::array();
  if (!r.origin.at("restart_chain").is_array())
    throw std::runtime_error("checkpoint restart chain must be an array");
  r.origin["restart_chain"].push_back(r.restart_parent);
  int stored_next = rc.at("next_event");
  if (!finite(r.time) || !finite(r.dt) || r.time < 0 || r.dt < 0 ||
      r.step < 0 || r.rejected < 0 || r.retries < 0 ||
      (r.time > 0 && r.step == 0) || (r.step > 0 && r.dt <= 0) ||
      r.dt > r.time + 1e-14 || stored_next < 0 ||
      stored_next > int(old.at("output_times").size()))
    throw std::runtime_error("invalid checkpoint clock");
  bool scheduled = false;
  for (double t : old.at("checkpoint_times"))
    scheduled |= near(t, r.time);
  if (!scheduled)
    throw std::runtime_error("checkpoint time is not a scheduled checkpoint");
  int expected_next = 0;
  for (const auto &t : old.at("output_times"))
    if (double(t) < r.time || near(double(t), r.time))
      ++expected_next;
  if (expected_next != stored_next)
    throw std::runtime_error("checkpoint event cursor inconsistent");
  if (r.time > m.c.end)
    throw std::runtime_error("checkpoint time past t_end");
  while (r.next < int(m.c.outputs.size()) &&
         (m.c.outputs[r.next] < r.time || near(m.c.outputs[r.next], r.time)))
    ++r.next;
  // Preserve the complete existing schedule through the checkpoint time.
  for (const auto *key : {"output_times", "checkpoint_times"}) {
    std::vector<double> before, after;
    for (double t : old.at(key))
      if (t < r.time || near(t, r.time))
        before.push_back(t);
    for (double t : now.at(key))
      if (t < r.time || near(t, r.time))
        after.push_back(t);
    if (before.size() != after.size())
      throw std::runtime_error("checkpoint prior schedule prefix mismatch");
    for (size_t i = 0; i < before.size(); ++i)
      if (!near(before[i], after[i]))
        throw std::runtime_error("checkpoint prior schedule prefix mismatch");
  }

  int on[3];
  for (int a = 0; a < 3; ++a)
    on[a] = old.at("block_shape")[a];
  int og[3];
  for (int a = 0; a < 3; ++a)
    og[a] = m.g.global[a] / on[a];
  int total = og[0] * og[1] * og[2];
  std::vector<int> seen(total);
  // Every rank verifies every shard/hash and shared face. Restore into a global
  // canonical map on host only at restart.
  std::vector<std::vector<double>> global(1 + (m.g.magnetic ? D : 0));
  std::vector<std::vector<unsigned char>> marks(global.size());
  for (size_t f = 0; f < global.size(); ++f) {
    int n[3] = {m.g.global[0], m.g.global[1], m.g.global[2]};
    if (f)
      ++n[f - 1];
    size_t len =
        size_t(n[0]) * n[1] * n[2] * (f ? 1 : (m.g.magnetic ? NU : NE));
    global[f].resize(len);
    marks[f].resize(len);
  }
  for (const auto &shard : j.at("shards")) {
    std::string rel = shard.at("file");
    if (fs::path(rel).is_absolute() || rel.find("..") != std::string::npos)
      throw std::runtime_error("unsafe shard path");
    auto file = mp.parent_path() / rel;
    if (digest(file) != shard.at("sha256"))
      throw std::runtime_error("checkpoint shard hash mismatch");
    hid_t h = H5Fopen(file.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT);
    if (h < 0)
      throw std::runtime_error("cannot open checkpoint shard");
    Json metadata = j;
    metadata.erase("shards");
    if (Json::parse(read_text(h, "metadata")) != metadata)
      throw std::runtime_error("checkpoint embedded metadata mismatch");
    std::vector<int> ids = shard.at("block_ids");
    hid_t bid = H5Dopen2(h, "block_ids", H5P_DEFAULT);
    if (bid < 0)
      throw std::runtime_error("missing block ids");
    hid_t bsp = H5Dget_space(bid);
    hsize_t bidn = 0;
    if (H5Sget_simple_extent_ndims(bsp) != 1)
      throw std::runtime_error("block ids rank mismatch");
    H5Sget_simple_extent_dims(bsp, &bidn, nullptr);
    H5Sclose(bsp);
    if (bidn != ids.size())
      throw std::runtime_error("block ids size mismatch");
    std::vector<int> stored(ids.size());
    if (!ids.empty())
      check(H5Dread(bid, H5T_NATIVE_INT, H5S_ALL, H5S_ALL, H5P_DEFAULT,
                    stored.data()));
    H5Dclose(bid);
    if (stored != ids)
      throw std::runtime_error("block ids mismatch");
    for (int id : ids) {
      if (id < 0 || id >= total || seen[id]++)
        throw std::runtime_error("duplicate/illegal checkpoint block");
    }
    for (size_t f = 0; f < global.size(); ++f) {
      int n[3] = {on[0], on[1], on[2]},
          gn[3] = {m.g.global[0], m.g.global[1], m.g.global[2]};
      if (f) {
        ++n[f - 1];
        ++gn[f - 1];
      }
      int nv = f ? 1 : (m.g.magnetic ? NU : NE);
      std::string nm = f ? std::string("B") + "xyz"[f - 1] + "Face" : "U";
      auto v = read_dataset(h, nm,
                            {ids.size(), hsize_t(nv), hsize_t(n[2]),
                             hsize_t(n[1]), hsize_t(n[0])});
      size_t off = 0;
      for (int id : ids) {
        int base[3];
        coord(id, og, base);
        for (int d = 0; d < 3; ++d)
          base[d] *= on[d];
        for (int var = 0; var < nv; ++var)
          for (int k = 0; k < n[2]; ++k)
            for (int y = 0; y < n[1]; ++y)
              for (int x = 0; x < n[0]; ++x) {
                size_t idx = ((size_t(var) * gn[2] + base[2] + k) * gn[1] +
                              base[1] + y) *
                                 gn[0] +
                             base[0] + x;
                double value = v[off++];
                if (!finite(value))
                  throw std::runtime_error("nonfinite checkpoint field");
                if (m.c.deep_seed_ratio > 0 && f > 0 && value != 0.)
                  throw std::runtime_error("deep magnetic seed requires exactly zero parent face fields");
                if (marks[f][idx] && global[f][idx] != value)
                  throw std::runtime_error(
                      "checkpoint conflicting shared face");
                global[f][idx] = value;
                marks[f][idx] = 1;
              }
      }
    }
    check(H5Fclose(h));
  }
  for (int f = 1; f <= D && m.g.magnetic; ++f)
    if (m.g.bc[f - 1] == 0) {
      int n[3] = {m.g.global[0], m.g.global[1], m.g.global[2]};
      ++n[f - 1];
      int stride[3] = {1, n[0], n[0] * n[1]};
      for (int t = 0; t < n[0] * n[1] * n[2]; ++t) {
        int x[3];
        coord(t, n, x);
        if (x[f - 1] == 0 &&
            global[f][t] != global[f][t + m.g.global[f - 1] * stride[f - 1]])
          throw std::runtime_error("checkpoint conflicting periodic face");
      }
    }
  for (int s : seen)
    if (s != 1)
      throw std::runtime_error("checkpoint block coverage incomplete");
  for (const auto &f : marks)
    for (auto s : f)
      if (!s)
        throw std::runtime_error("checkpoint field coverage incomplete");
  for (auto &p : m.packs)
    for (size_t f = 0; f < global.size(); ++f) {
      auto arr = field(p.d, f, 0);
      auto h = Kokkos::create_mirror_view(arr);
      int n[3] = {m.g.n[0], m.g.n[1], m.g.n[2]},
          gn[3] = {m.g.global[0], m.g.global[1], m.g.global[2]};
      if (f) {
        ++n[f - 1];
        ++gn[f - 1];
      }
      int nv = f ? 1 : (m.g.magnetic ? NU : NE);
      for (size_t b = 0; b < p.blocks.size(); ++b) {
        auto block = p.blocks[b];
        for (int v = 0; v < nv; ++v)
          for (int k = 0; k < n[2]; ++k)
            for (int y = 0; y < n[1]; ++y)
              for (int x = 0; x < n[0]; ++x) {
                size_t idx = ((size_t(v) * gn[2] + block.start[2] + k) * gn[1] +
                              block.start[1] + y) *
                                 gn[0] +
                             block.start[0] + x;
                h(b, v, k + ghost(2), y + ghost(1), x + G) = global[f][idx];
              }
      }
      Kokkos::deep_copy(arr, h);
    }
  return r;
}
} // namespace map::nd
