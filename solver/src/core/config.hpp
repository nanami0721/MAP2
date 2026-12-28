#pragma once
#include "nd/traits.hpp"
#include <Kokkos_Core.hpp>
#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>
namespace map {
inline std::string trim(std::string x) {
  auto a = x.find_first_not_of(" \t\r\n");
  if (a == std::string::npos)
    return "";
  return x.substr(a, x.find_last_not_of(" \t\r\n") - a + 1);
}
// Canonical public name; accept the pre-rename spelling for existing inputs.
inline std::string canonical_ct(std::string name) {
  if (name == "amrvac_uct_contact")
    return "uct_contact";
  if (name == "hll_uct")
    return "uct_hll";
  return name;
}
// Starting points from the current Pack scan, not platform-wide optima.
// Classify the execution space, including device backends with host-accessible
// memory.
inline constexpr int default_packs_per_rank() {
  return std::is_same_v<Kokkos::DefaultExecutionSpace,
                        Kokkos::DefaultHostExecutionSpace>
             ? 4
             : 1;
}
struct Config {
  int nx = 64, ny = nd::D >= 2 ? 64 : 1, nz = nd::D == 3 ? 64 : 1, bx = 16,
      by = nd::D >= 2 ? 16 : 1, bz = nd::D == 3 ? 16 : 1,
      packs = default_packs_per_rank(), steps = -1;
  double xmin = 0, xmax = 1, ymin = 0, ymax = 1, gamma = 5. / 3, cfl = .3,
         end = 1, a = .025, sigma = .05, amp = .01, kx = 12.566370614359172;
  double zmin = 0, zmax = 1, perturb_z = 0;
  std::string eos = "ideal_gas", riemann = "", eos_table, eos_table_sha256;
  std::string
      eos_atomic_sha256 =
          "141cc1a327f048d8f3bc6ef03aa7baa20cb67c52b3de20f0f442bb65b0016c52",
      eos_abundance_sha256 = "none", eos_energy_zero = "neutral-H-ground";
  double unit_density = 1, unit_length = 1, unit_velocity = 1;
  bool radiation = false, opacity_qualification=false;
  std::string radiation_audit = "none";
  bool audit_radiation_events() const { return radiation_audit != "none"; }
  bool audit_radiation_stages() const { return radiation_audit == "moments" || radiation_audit == "stages"; }
  bool audit_radiation_intensity() const { return radiation_audit == "stages"; }
  std::string opacity_table,opacity_table_sha256,opacity_model_sha256,
              opacity_acceptance,opacity_acceptance_sha256,opacity_acceptance_report_sha256;
  std::string radiation_mode="thermal_only", opacity_model="constant", opacity_mean="planck",
              radiation_boundary="material", radiation_quadrature="LSE_S4",
              radiation_formal_scheme="linear", radiation_upstream_scheme="linear";
  double opacity_kappa=1, opacity_rho_ref=1, opacity_T_ref=1,
         opacity_rho_power=0, opacity_T_power=0, radiation_mu=0,
         radiation_boundary_temperature=6000, radiation_safety=.1,
         radiation_fixed_dt=0, radiation_temperature=6000, radiation_phase=0;
  double radiation_density=1,radiation_right_density=.9,radiation_right_temperature=5500,
         radiation_right_velocity_x=-.02,radiation_wave_velocity_real=1,radiation_wave_velocity_imag=0,
         radiation_wave_temperature_real=2./3,radiation_wave_temperature_imag=0;
  int radiation_polar=4, radiation_batch=4, radiation_wave_mode=1;
  int radiation_hybrid_cut_cells = 0, radiation_hybrid_overlap_cells = 0;
  double radiation_hybrid_min_tau = 10., radiation_hybrid_max_kn = .1,
         radiation_hybrid_match_tolerance = .1,
         radiation_diffusion_kappa = 0., radiation_diffusion_bottom_flux = 0.;
  std::string radiation_diffusion_bottom_boundary = "prescribed_flux";
  std::string radiation_hybrid_gray_model = "split";
  std::string radiation_hybrid_sc_timestep = "response";
  std::string radiation_absorption_table, radiation_absorption_table_sha256,
              radiation_transport_table, radiation_transport_table_sha256;
  static constexpr double solar_gravity_cgs = -27400.;
  static constexpr double solar_radiation_predictor_headroom = .9;
  double solar_bottom_density = 10., solar_bottom_temperature = 9900.,
         solar_top_temperature = 4700., solar_inflow_entropy = 0.,
         solar_velocity_amplitude = 0., solar_density_amplitude = 0.;
  std::string solar_snapshot, solar_snapshot_sha256;
  double solar_lower_mean_pressure_cgs = 0.;
  bool solar_uniform_lower_pressure = false;
  bool solar_relative_reconstruction = false;
  std::string solar_lower = "closed", solar_upper = "closed",
              solar_initial_profile = "hydrostatic", solar_perturbation = "vertical_pulse",
              solar_temperature_table,
              solar_temperature_table_sha256;
  static constexpr double deep_depth = 2.2, deep_temperature_scale = 2.5,
                          deep_bubble_radius = .30;
  double deep_mstar = .03, deep_dcool = .30, deep_amplitude = 0;
  double deep_seed_ratio = 0;
  std::string deep_forcing = "off", deep_perturbation = "none";
  std::string bcz = "periodic";
  std::string physics = "euler", wave_direction = "x", ct = "uct_hll";
  double magnetic_x = .1, magnetic_y = 0, magnetic_z = .05, pressure = 1,
         velocity_x = .2, velocity_y = -.1, velocity_z = .3;
  std::string problem = "uniform", bcx = "periodic", bcy = "periodic", input,
              canonical;
  std::vector<double> outputs, checkpoints;
  double dx() const { return (xmax - xmin) / nx; }
  double dy() const { return (ymax - ymin) / ny; }
  double dz() const { return (zmax - zmin) / nz; }
};
inline std::vector<double> times(const std::string &s) {
  std::vector<double> v;
  if (trim(s).empty())
    return v;
  std::stringstream z(s);
  std::string a;
  while (std::getline(z, a, ',')) {
    size_t used = 0;
    double t = std::stod(trim(a), &used);
    if (used != trim(a).size() || !std::isfinite(t))
      throw std::runtime_error("invalid time list");
    v.push_back(t);
  }
  return v;
}
inline bool near(double a, double b) {
  return std::abs(a - b) <= 32 * std::numeric_limits<double>::epsilon() *
                                std::max(1., std::abs(b));
}
inline Config read_config(const std::string &path) {
  Config c;
  c.input = path;
  std::ifstream f(path);
  if (!f)
    throw std::runtime_error("cannot read input " + path);
  std::map<std::string, std::string> m;
  std::string line;
  std::set<std::string> keys = {"schema_version",
                                "eos",
                                "unit_density",
                                "unit_length",
                                "unit_velocity",
                                "eos_table",
                                "eos_table_sha256",
                                "problem",
                                "physics",
                                "wave_direction",
                                "ct",
                                "magnetic_x",
                                "magnetic_y",
                                "magnetic_z",
                                "pressure",
                                "velocity_x",
                                "velocity_y",
                                "velocity_z",
                                "ndim",
                                "ncomp",
                                "nz",
                                "block_nz",
                                "zmin",
                                "zmax",
                                "boundary_z",
                                "perturb_z",
                                "nx",
                                "ny",
                                "block_nx",
                                "block_ny",
                                "xmin",
                                "xmax",
                                "ymin",
                                "ymax",
                                "boundary_x",
                                "boundary_y",
                                "gamma",
                                "shear_a",
                                "perturb_sigma",
                                "perturb_amplitude",
                                "perturb_kx",
                                "cfl",
                                "t_end",
                                "output_dt",
                                "output_times",
                                "checkpoint_times",
                                "reconstruction",
                                "riemann",
                                "time_integrator",
                                "precision",
                                "packs_per_rank",
                                "max_steps"};
  for (const auto *key : {"radiation_hybrid_cut_cells", "radiation_hybrid_overlap_cells",
       "radiation_hybrid_min_tau", "radiation_hybrid_max_kn", "radiation_hybrid_match_tolerance",
       "radiation_hybrid_sc_timestep", "radiation_hybrid_gray_model",
       "radiation_diffusion_kappa", "radiation_diffusion_bottom_flux",
       "radiation_diffusion_bottom_boundary", "radiation_absorption_table",
       "radiation_absorption_table_sha256", "radiation_transport_table", "radiation_transport_table_sha256"})
    keys.insert(key);
  for (const auto *key : {"radiation", "radiation_mode", "opacity_model", "opacity_mean",
       "opacity_kappa", "opacity_rho_ref", "opacity_T_ref", "opacity_rho_power",
       "opacity_T_power", "radiation_mu", "radiation_boundary", "radiation_boundary_temperature",
       "radiation_quadrature", "radiation_formal_scheme", "radiation_upstream_scheme", "radiation_polar", "radiation_batch", "radiation_safety",
       "radiation_fixed_dt", "radiation_temperature", "radiation_wave_mode", "radiation_phase", "radiation_audit", "opacity_table", "opacity_table_sha256", "opacity_model_sha256", "opacity_acceptance", "opacity_acceptance_sha256", "opacity_qualification", "radiation_density", "radiation_right_density", "radiation_right_temperature", "radiation_right_velocity_x", "radiation_wave_velocity_real", "radiation_wave_velocity_imag", "radiation_wave_temperature_real", "radiation_wave_temperature_imag"})
    keys.insert(key);
  for (const auto *key : {"solar_bottom_density", "solar_bottom_temperature",
       "solar_top_temperature", "solar_inflow_entropy", "solar_lower_mean_pressure_cgs", "solar_lower_pressure_mode", "solar_reconstruction", "solar_lower",
       "solar_upper", "solar_velocity_amplitude", "solar_density_amplitude",
       "solar_initial_profile", "solar_perturbation","solar_snapshot","solar_snapshot_sha256",
       "solar_temperature_table", "solar_temperature_table_sha256"})
    keys.insert(key);
  for (const auto *key : {"deep_mstar", "deep_dcool", "deep_forcing",
                          "deep_perturbation", "deep_amplitude", "deep_seed_ratio"})
    keys.insert(key);
  while (std::getline(f, line)) {
    line = trim(line.substr(0, line.find('#')));
    if (line.empty())
      continue;
    auto eq = line.find('=');
    if (eq == std::string::npos)
      throw std::runtime_error("expected key=value");
    auto k = trim(line.substr(0, eq)), v = trim(line.substr(eq + 1));
    if (!keys.count(k) || m.count(k))
      throw std::runtime_error("unknown/duplicate key: " + k);
    m[k] = v;
  }
  auto str = [&](std::string k, std::string d) {
    return m.count(k) ? m[k] : d;
  };
  auto number = [&](std::string k, double d) {
    if (!m.count(k))
      return d;
    size_t n;
    double x = std::stod(m[k], &n);
    if (n != m[k].size() || !std::isfinite(x))
      throw std::runtime_error("invalid numeric key: " + k);
    return x;
  };
  auto integer = [&](std::string k, int d) {
    double x = number(k, d);
    if (x != std::floor(x) || std::abs(x) > 1e8)
      throw std::runtime_error("invalid integer: " + k);
    return int(x);
  };
  if (integer("schema_version", 1) != 1 || integer("ndim", nd::D) != nd::D ||
      integer("ncomp", nd::V) != nd::V || str("precision", "fp64") != "fp64" ||
      str("reconstruction", "mc_plm") != "mc_plm" ||
      str("time_integrator", "ssprk2") != "ssprk2")
    throw std::runtime_error("unsupported schema/numerics");
  c.problem = str("problem", c.problem);
  const bool deep = c.problem == "deep_convection";
  if (deep && (nd::D != 3 || nd::V != 3))
    throw std::runtime_error("deep_convection requires 3D3V");
  for (const auto &[key, value] : m) {
    if (!deep && key.rfind("deep_", 0) == 0)
      throw std::runtime_error("deep configuration requires problem=deep_convection");
    if (deep && ((key == "radiation" && value != "off") || key.rfind("radiation_", 0) == 0 ||
                 key.rfind("opacity_", 0) == 0 || key.rfind("eos_table", 0) == 0))
      throw std::runtime_error("deep_convection does not use radiation, opacity or EOS tables");
    if (deep && (key.rfind("perturb_", 0) == 0 || key == "shear_a" || key == "wave_direction"))
      throw std::runtime_error("deep_convection uses deep_perturbation and deep_amplitude");
  }
  c.physics = str("physics", deep ? "ideal_mhd" : "euler");
  c.ct = canonical_ct(str("ct", "uct_hll"));
  if (c.ct != "uct_hll" && c.ct != "uct_contact")
    throw std::runtime_error("unknown CT method");
  if (c.physics != "ideal_mhd" && m.count("ct"))
    throw std::runtime_error("ct requires ideal_mhd");
  c.wave_direction = str("wave_direction", "x");
  c.magnetic_x = number("magnetic_x", deep ? 0. : .1);
  c.magnetic_y = number("magnetic_y", 0);
  c.magnetic_z = number("magnetic_z", deep ? 0. : .05);
  c.pressure = number("pressure", 1);
  c.velocity_x = number("velocity_x", deep ? 0. : (c.physics == "euler" ? .3 : .2));
  c.velocity_y = number("velocity_y", deep ? 0. : (c.physics == "euler" ? -.2 : -.1));
  c.velocity_z = number("velocity_z", deep ? 0. : (c.physics == "euler" ? .1 : .3));
  if (c.physics != "euler" && c.physics != "ideal_mhd")
    throw std::runtime_error("unknown physics");
  c.nx = integer("nx", c.nx);
  c.ny = integer("ny", c.ny);
  c.nz = integer("nz", c.nz);
  c.bz = integer("block_nz", c.bz);
  c.zmin = number("zmin", 0);
  c.zmax = number("zmax", deep ? Config::deep_depth : 1.);
  c.bcz = str("boundary_z", deep ? "closed" : c.bcz);
  c.perturb_z = number("perturb_z", 0);
  c.bx = integer("block_nx", c.bx);
  c.by = integer("block_ny", c.by);
  c.packs = integer("packs_per_rank", c.packs);
  c.steps = integer("max_steps", -1);
  c.bcx = str("boundary_x", c.bcx);
  c.bcy = str("boundary_y", c.bcy);
  c.xmin = number("xmin", 0);
  c.xmax = number("xmax", deep ? 6.6 : 1.);
  c.ymin = number("ymin", 0);
  c.ymax = number("ymax", deep ? 6.6 : 1.);
  c.riemann =
      str("riemann",
          c.physics == "ideal_mhd"
              ? (!deep && str("eos", "ideal_gas") == "ideal_gas" ? "hlle_mhd"
                                                                 : "hlld_general")
              : (str("eos", "ideal_gas") == "ideal_gas" ? "hllc_ideal"
                                                        : "hllc_general"));
  if (c.physics == "ideal_mhd"
          ? (c.riemann != "hlle_mhd" && c.riemann != "hlld_general")
          : (c.riemann != "hllc_ideal" && c.riemann != "hllc_general" &&
             c.riemann != "hlle_general" && c.riemann != "hllc_davis"))
    throw std::runtime_error("unsupported Riemann solver");
  c.eos = str("eos", "ideal_gas");
  if (c.eos != "ideal_gas" && c.eos != "hydrogen_saha" &&
      c.eos != "solar_lte_table" && c.eos != "solar_free_energy_table")
    throw std::runtime_error("unsupported or unavailable EOS: " + c.eos);
  c.eos_table = str("eos_table", "");
  c.eos_table_sha256 = str("eos_table_sha256", "");
  if (!c.eos_table.empty() && std::filesystem::path(c.eos_table).is_relative())
    c.eos_table = (std::filesystem::absolute(path).parent_path() / c.eos_table)
                      .lexically_normal()
                      .string();
  if ((c.eos == "solar_lte_table" || c.eos == "solar_free_energy_table") &&
      (c.eos_table.empty() || c.eos_table_sha256.size() != 64 ||
       c.eos_table_sha256.find_first_not_of("0123456789abcdef") !=
           std::string::npos))
    throw std::runtime_error(
        "solar_lte_table requires path and lowercase SHA256 identity");
  c.unit_density = number("unit_density", 1);
  c.unit_length = number("unit_length", 1);
  c.unit_velocity = number("unit_velocity", 1);
  if (c.unit_density <= 0 || c.unit_length <= 0 || c.unit_velocity <= 0)
    throw std::runtime_error("EOS units must be positive");
  if (c.eos != "ideal_gas" &&
      (!m.count("unit_density") || !m.count("unit_length") ||
       !m.count("unit_velocity")))
    throw std::runtime_error(
        "physical EOS requires explicit density,length,velocity units");
  auto radiation = str("radiation", "off");
  if (radiation != "off" && radiation != "gray_lte")
    throw std::runtime_error("unknown radiation model");
  c.radiation = radiation == "gray_lte";
  c.radiation_audit=str("radiation_audit","none");
  if(c.radiation_audit!="none" && c.radiation_audit!="stages" &&
     c.radiation_audit!="moments" && c.radiation_audit!="events")
    throw std::runtime_error("unknown radiation audit mode");
  c.radiation_mode = str("radiation_mode", "thermal_only");
  c.opacity_model = str("opacity_model", "constant");
  c.opacity_table=str("opacity_table","");c.opacity_table_sha256=str("opacity_table_sha256","");
  c.opacity_model_sha256=str("opacity_model_sha256","");
  c.opacity_acceptance=str("opacity_acceptance","");
  c.opacity_acceptance_sha256=str("opacity_acceptance_sha256","");
  int qualification=integer("opacity_qualification",0);
  if(qualification!=0&&qualification!=1)throw std::runtime_error("opacity_qualification requires 0 or 1");
  c.opacity_qualification=qualification;
  for(auto *locator:{&c.opacity_table,&c.opacity_acceptance})
    if(!locator->empty()&&std::filesystem::path(*locator).is_relative())
      *locator=(std::filesystem::absolute(path).parent_path()/ *locator).lexically_normal().string();
  auto hash=[](const std::string &s){return s.size()==64&&s.find_first_not_of("0123456789abcdef")==std::string::npos;};
  if(c.radiation&&c.opacity_model=="continuum_table") {
    if(c.eos!="solar_free_energy_table"||c.opacity_table.empty()||!hash(c.opacity_table_sha256)||
       !hash(c.opacity_model_sha256)||(!c.opacity_qualification&&(c.opacity_acceptance.empty()||!hash(c.opacity_acceptance_sha256))))
      throw std::runtime_error("continuum opacity requires consistent solar EOS, pinned table/model and accepted ledger (or explicit qualification flag)");
  }
  c.opacity_mean = str("opacity_mean", "planck");
  if(c.opacity_model=="castelli_rosseland_2kms" &&
     (!c.radiation || c.eos!="solar_free_energy_table" || c.opacity_mean!="rosseland" ||
      c.opacity_table.empty() || !hash(c.opacity_table_sha256)))
    throw std::runtime_error("Castelli full SC requires solar EOS, Rosseland mean and identified table");
  c.opacity_kappa = number("opacity_kappa", 1);
  c.opacity_rho_ref = number("opacity_rho_ref", 1);
  c.opacity_T_ref = number("opacity_T_ref", 1);
  c.opacity_rho_power = number("opacity_rho_power", 0);
  c.opacity_T_power = number("opacity_T_power", 0);
  c.radiation_mu = number("radiation_mu", 0);
  c.radiation_boundary = str("radiation_boundary", "material");
  c.radiation_boundary_temperature = number("radiation_boundary_temperature", 6000);
  c.radiation_quadrature = str("radiation_quadrature", "LSE_S4");
  c.radiation_formal_scheme = str("radiation_formal_scheme", "linear");
  if (c.radiation_formal_scheme != "linear" && c.radiation_formal_scheme != "bezier2")
    throw std::runtime_error("unknown radiation_formal_scheme: " + c.radiation_formal_scheme);
  c.radiation_upstream_scheme = str("radiation_upstream_scheme", "linear");
  if (c.radiation_upstream_scheme != "linear" && c.radiation_upstream_scheme != "limited_quadratic")
    throw std::runtime_error("unknown radiation_upstream_scheme: " + c.radiation_upstream_scheme);
  c.radiation_polar = integer("radiation_polar", 4);
  c.radiation_batch = integer("radiation_batch", 4);
  c.radiation_wave_mode = integer("radiation_wave_mode", 1);
  c.radiation_safety = number("radiation_safety", .1);
  c.radiation_fixed_dt = number("radiation_fixed_dt", 0);
  if (c.radiation && c.radiation_fixed_dt <= 0) {
    if (c.radiation_formal_scheme == "bezier2")
      throw std::runtime_error("bezier2 radiation feedback requires positive radiation_fixed_dt");
    if (c.radiation_upstream_scheme == "limited_quadratic")
      throw std::runtime_error("limited_quadratic radiation feedback requires positive radiation_fixed_dt");
  }
  c.radiation_temperature = number("radiation_temperature", 6000);
  c.radiation_phase = number("radiation_phase", 0);
  c.radiation_density=number("radiation_density",1);
  c.radiation_right_density=number("radiation_right_density",.9);
  c.radiation_right_temperature=number("radiation_right_temperature",5500);
  c.radiation_right_velocity_x=number("radiation_right_velocity_x",-.02);
  c.radiation_wave_velocity_real=number("radiation_wave_velocity_real",1);
  c.radiation_wave_velocity_imag=number("radiation_wave_velocity_imag",0);
  c.radiation_wave_temperature_real=number("radiation_wave_temperature_real",2./3);
  c.radiation_wave_temperature_imag=number("radiation_wave_temperature_imag",0);
  if(c.radiation_density<=0||c.radiation_right_density<=0||c.radiation_right_temperature<=0)
    throw std::runtime_error("radiation problem density/temperature must be positive");
  if (c.radiation && ((c.radiation_mode != "thermal_only" && c.radiation_mode != "coupled") ||
      (c.opacity_model != "constant" && c.opacity_model != "power_law" && c.opacity_model != "continuum_table" && c.opacity_model != "castelli_rosseland_2kms") ||
      (c.opacity_mean != "planck" && c.opacity_mean != "rosseland") ||
      c.opacity_kappa < 0 || (c.opacity_model == "power_law" && c.opacity_kappa == 0) ||
      c.opacity_rho_ref <= 0 || c.opacity_T_ref <= 0 ||
      (c.eos == "ideal_gas" && c.radiation_mu <= 0) || c.radiation_batch < 1 ||
      c.radiation_safety <= 0 || c.radiation_safety > .1 || c.radiation_fixed_dt < 0 ||
      c.radiation_temperature <= 0 || c.radiation_wave_mode < 0 ||
      (c.radiation_boundary != "material" && c.radiation_boundary != "fixed_blackbody" &&
       c.radiation_boundary != "vacuum" &&
       !(c.problem == "solar_column" && c.radiation_boundary == "solar_diffusion_vacuum")) || c.radiation_boundary_temperature <= 0))
    throw std::runtime_error("invalid radiation/opacity configuration");
  c.radiation_hybrid_cut_cells = integer("radiation_hybrid_cut_cells", 0);
  c.radiation_hybrid_overlap_cells = integer("radiation_hybrid_overlap_cells", 0);
  c.radiation_hybrid_min_tau = number("radiation_hybrid_min_tau", 10.);
  c.radiation_hybrid_max_kn = number("radiation_hybrid_max_kn", .1);
  c.radiation_hybrid_match_tolerance = number("radiation_hybrid_match_tolerance", .1);
  c.radiation_diffusion_kappa = number("radiation_diffusion_kappa", 0.);
  c.radiation_diffusion_bottom_flux = number("radiation_diffusion_bottom_flux", 0.);
  c.radiation_absorption_table = str("radiation_absorption_table", "");
  c.radiation_absorption_table_sha256 = str("radiation_absorption_table_sha256", "");
  c.radiation_transport_table = str("radiation_transport_table", "");
  c.radiation_transport_table_sha256 = str("radiation_transport_table_sha256", "");
  c.radiation_diffusion_bottom_boundary = str("radiation_diffusion_bottom_boundary",
      c.radiation_transport_table.empty() ? "prescribed_flux" : "one_sided_gradient");
  c.radiation_hybrid_sc_timestep = str("radiation_hybrid_sc_timestep", "response");
  c.radiation_hybrid_gray_model = str("radiation_hybrid_gray_model", "split");
  const auto hybrid_enabled = c.radiation_hybrid_cut_cells > 0;
  if (hybrid_enabled) {
    const bool tables = !c.radiation_absorption_table.empty() &&
                        !c.radiation_transport_table.empty() &&
                        hash(c.radiation_absorption_table_sha256) &&
                        hash(c.radiation_transport_table_sha256);
    const bool constants = c.radiation_absorption_table.empty() &&
                           c.radiation_transport_table.empty() &&
                           c.radiation_absorption_table_sha256.empty() &&
                           c.radiation_transport_table_sha256.empty() &&
                           c.opacity_kappa > 0 && c.radiation_diffusion_kappa > 0;
    const int nz = nd::D == 1 ? c.nx : nd::D == 2 ? c.ny : c.nz;
    if ((c.radiation_hybrid_gray_model != "split" &&
         (c.radiation_hybrid_gray_model != "castelli_rosseland_2kms" || !tables ||
          c.radiation_absorption_table_sha256 != c.radiation_transport_table_sha256)) || !c.radiation ||
        c.radiation_hybrid_overlap_cells < 2 ||
        c.radiation_hybrid_cut_cells >= nz - c.radiation_hybrid_overlap_cells - 1 ||
        c.radiation_hybrid_min_tau <= 0 || c.radiation_hybrid_max_kn <= 0 ||
        c.radiation_hybrid_max_kn > .1 || c.radiation_hybrid_match_tolerance <= 0 ||
        c.radiation_hybrid_match_tolerance > .2 ||
        c.opacity_model != "constant" || c.radiation_formal_scheme != "linear" ||
        c.radiation_upstream_scheme != "linear" ||
        (!tables && !constants) || (tables && c.eos != "solar_free_energy_table") ||
        (c.radiation_hybrid_sc_timestep != "response" &&
         c.radiation_hybrid_sc_timestep != "fixed_cap") ||
        (c.radiation_hybrid_sc_timestep == "fixed_cap" && c.radiation_fixed_dt <= 0) ||
        (c.radiation_diffusion_bottom_boundary != "prescribed_flux" &&
         c.radiation_diffusion_bottom_boundary != "one_sided_gradient") ||
        (c.radiation_diffusion_bottom_boundary == "one_sided_gradient" &&
         m.count("radiation_diffusion_bottom_flux")) ||
        c.audit_radiation_intensity())
      throw std::runtime_error("invalid experimental hybrid radiation configuration");
    for (auto *locator: {&c.radiation_absorption_table, &c.radiation_transport_table})
      if (!locator->empty() && std::filesystem::path(*locator).is_relative())
        *locator = (std::filesystem::absolute(path).parent_path() / *locator).lexically_normal().string();
  } else {
    for (const auto &entry : m)
      if (entry.first.rfind("radiation_hybrid_", 0) == 0 ||
          entry.first.rfind("radiation_diffusion_", 0) == 0 ||
          entry.first.rfind("radiation_absorption_", 0) == 0 ||
          entry.first.rfind("radiation_transport_", 0) == 0)
        throw std::runtime_error("hybrid radiation settings require a positive cut cell");
  }
  if (c.problem == "solar_column") {
    c.solar_bottom_density = number("solar_bottom_density", c.solar_bottom_density);
    c.solar_bottom_temperature = number("solar_bottom_temperature", c.solar_bottom_temperature);
    c.solar_top_temperature = number("solar_top_temperature", c.solar_top_temperature);
    c.solar_inflow_entropy = number("solar_inflow_entropy", c.solar_inflow_entropy);
    c.solar_velocity_amplitude = number("solar_velocity_amplitude", c.solar_velocity_amplitude);
    c.solar_density_amplitude = number("solar_density_amplitude", c.solar_density_amplitude);
    c.solar_lower = str("solar_lower", c.solar_lower);
    c.solar_lower_mean_pressure_cgs = number("solar_lower_mean_pressure_cgs", 0.);
    if (m.count("solar_lower_mean_pressure_cgs") &&
        (!(c.solar_lower_mean_pressure_cgs > 0.) || c.solar_lower != "entropy"))
      throw std::runtime_error("solar_lower_mean_pressure_cgs requires positive pressure and an entropy lower boundary");
    const auto lower_mode = str("solar_lower_pressure_mode", "preserve_fluctuations");
    if (lower_mode != "preserve_fluctuations" && lower_mode != "uniform")
      throw std::runtime_error("invalid solar_lower_pressure_mode");
    c.solar_uniform_lower_pressure = lower_mode == "uniform";
    if (c.solar_uniform_lower_pressure && !(c.solar_lower_mean_pressure_cgs > 0.))
      throw std::runtime_error("uniform lower pressure requires solar_lower_mean_pressure_cgs");
    const auto reconstruction = str("solar_reconstruction", "absolute");
    if (reconstruction != "absolute" && reconstruction != "relative")
      throw std::runtime_error("invalid solar_reconstruction");
    c.solar_relative_reconstruction = reconstruction == "relative";
    c.solar_upper = str("solar_upper", c.solar_upper);
    c.solar_initial_profile = str("solar_initial_profile", c.solar_initial_profile);
    c.solar_perturbation = str("solar_perturbation", c.solar_perturbation);
    c.solar_snapshot=str("solar_snapshot","");
    c.solar_snapshot_sha256=str("solar_snapshot_sha256","");
    if (c.solar_perturbation=="snapshot") {
      if((nd::D!=2 && nd::D!=3) || nd::V!=nd::D || (c.physics!="euler" && !(nd::D==3 && c.physics=="ideal_mhd")) || c.solar_initial_profile!="hydrostatic" ||
         c.solar_velocity_amplitude!=0 || c.solar_snapshot.empty() || !hash(c.solar_snapshot_sha256))
        throw std::runtime_error("invalid solar snapshot configuration");
      c.solar_snapshot=(std::filesystem::absolute(path).parent_path()/c.solar_snapshot).lexically_normal().string();
    } else if(!c.solar_snapshot.empty() || !c.solar_snapshot_sha256.empty())
      throw std::runtime_error("snapshot fields require solar_perturbation=snapshot");
    c.solar_temperature_table = str("solar_temperature_table", "");
    c.solar_temperature_table_sha256 = str("solar_temperature_table_sha256", "");
    if (!c.solar_temperature_table.empty()) {
      if (c.solar_temperature_table_sha256.size() != 64 ||
          c.solar_temperature_table_sha256.find_first_not_of("0123456789abcdef") != std::string::npos)
        throw std::runtime_error("solar_temperature_table requires a lowercase SHA256 identity");
      if (std::filesystem::path(c.solar_temperature_table).is_relative())
        c.solar_temperature_table = (std::filesystem::absolute(path).parent_path() /
                                     c.solar_temperature_table).lexically_normal().string();
    } else if (!c.solar_temperature_table_sha256.empty())
      throw std::runtime_error("solar_temperature_table_sha256 requires a table locator");

    const std::string bc[3] = {c.bcx, c.bcy, c.bcz};
    for (int d = 0; d < nd::D - 1; ++d)
      if (bc[d] != "periodic")
        throw std::runtime_error("solar_column requires periodic horizontal boundaries");
    const bool magnetic = c.physics == "ideal_mhd";
    const double fields[3] = {c.magnetic_x, c.magnetic_y, c.magnetic_z};
    if (magnetic)
      for (int a = 0; a < nd::V; ++a)
        if (a != nd::D - 1 && fields[a] != 0.)
          throw std::runtime_error("solar_column requires a purely vertical initial magnetic field");
    if (c.eos != "solar_free_energy_table" ||
        bc[nd::D - 1] != "outflow" ||
        c.solar_bottom_density <= 0 || c.solar_bottom_temperature <= 0 ||
        c.solar_top_temperature <= 0 ||
        (c.solar_lower != "closed" && c.solar_lower != "entropy") ||
        (c.solar_upper != "closed" && c.solar_upper != "transmitting" &&
         (c.solar_upper != "local_open" || (magnetic && nd::D != 3)) &&
         (c.solar_upper != "snapshot_reservoir" || nd::D != 2 || c.solar_snapshot.empty())) ||
        (c.solar_initial_profile != "hydrostatic" && c.solar_initial_profile != "uniform_free_fall") ||
        (c.solar_perturbation != "snapshot" && c.solar_perturbation != "vertical_pulse" && c.solar_perturbation != "isobaric" &&
         (!magnetic || nd::D < 2 ||
          (c.solar_perturbation != "footpoint" && c.solar_perturbation != "alfven_pulse"))) ||
        (c.solar_perturbation == "isobaric" &&
         (nd::D != 2 || c.solar_initial_profile != "hydrostatic" ||
          c.solar_velocity_amplitude != 0. || c.solar_density_amplitude <= 0. ||
          c.solar_density_amplitude >= 1.)) ||
        (c.solar_perturbation != "isobaric" && c.solar_density_amplitude != 0.) ||
        (c.solar_initial_profile == "uniform_free_fall" &&
         (magnetic || c.radiation || c.solar_lower != "closed" || c.solar_upper != "closed" ||
          !c.solar_temperature_table.empty() || c.solar_velocity_amplitude != 0.)) ||
        (c.radiation && (c.radiation_mode != "coupled" ||
                         c.radiation_boundary != "solar_diffusion_vacuum")))
      throw std::runtime_error("invalid solar_column configuration");
  } else {
    for (const auto &entry : m)
      if (entry.first.rfind("solar_", 0) == 0)
        throw std::runtime_error("solar configuration requires problem=solar_column");
  }
  c.gamma = number("gamma", c.gamma);
  c.cfl = number("cfl", c.cfl);
  c.end = number("t_end", 1);
  c.a = number("shear_a", .025);
  c.sigma = number("perturb_sigma", .05);
  c.amp = number("perturb_amplitude", .01);
  c.kx = number("perturb_kx", c.kx);
  if (c.cfl <= 0 || c.cfl > .95)
    throw std::runtime_error("cfl must satisfy 0 < cfl <= 0.95");
  if (c.bx < 2 || (nd::D >= 2 && c.by < 2) || (nd::D == 3 && c.bz < 2) ||
      c.nz < c.bz || c.nz % c.bz || c.zmax <= c.zmin ||
      (nd::D < 3 && (c.nz != 1 || c.bz != 1 || m.count("boundary_z"))) ||
      (nd::D < 2 && (c.ny != 1 || c.by != 1 || m.count("boundary_y"))) ||
      c.nx < c.bx || c.ny < c.by || c.nx % c.bx || c.ny % c.by || c.packs < 1 ||
      c.steps < -1 || c.xmax <= c.xmin || c.ymax <= c.ymin || c.gamma <= 1 ||
      c.end <= 0 || c.a <= 0 || c.sigma <= 0)
    throw std::runtime_error("invalid grid/EOS/time configuration");
  if (deep) {
    if (c.bcx != "periodic" || c.bcy != "periodic" || c.bcz != "closed" ||
        c.zmin != 0 || c.zmax != Config::deep_depth || !std::isfinite(c.xmax - c.xmin) ||
        !std::isfinite(c.ymax - c.ymin))
      throw std::runtime_error("deep_convection requires periodic x/y and closed z=[0,2.2]");
    if (c.eos != "ideal_gas" || c.gamma != 5. / 3 ||
        c.unit_density != 1 || c.unit_length != 1 || c.unit_velocity != 1 ||
        c.pressure != 1 || c.velocity_x != 0 || c.velocity_y != 0 || c.velocity_z != 0 ||
        c.magnetic_x != 0 || c.magnetic_y != 0 || c.magnetic_z != 0 ||
        (c.physics == "ideal_mhd" ? c.riemann != "hlld_general" : c.riemann == "hlle_general"))
      throw std::runtime_error("deep_convection requires normalized ideal gas, gamma=5/3, "
                               "zero bulk velocity/field, and HLLD or Euler HLLC");
    c.deep_mstar = number("deep_mstar", c.deep_mstar);
    c.deep_dcool = number("deep_dcool", c.deep_dcool);
    c.deep_forcing = str("deep_forcing", c.deep_forcing);
    c.deep_perturbation = str("deep_perturbation", c.deep_perturbation);
    c.deep_amplitude = number("deep_amplitude", c.deep_perturbation == "velocity" ? .001 : 0.);
    c.deep_seed_ratio = number("deep_seed_ratio", 0.);
    if (c.deep_seed_ratio != 0 &&
        (c.physics != "ideal_mhd" || (c.deep_seed_ratio != 1e-8 && c.deep_seed_ratio != 1e-10)))
      throw std::runtime_error("deep_seed_ratio requires ideal_mhd and must be 0, 1e-8 or 1e-10");
    if (c.deep_seed_ratio != 0 && (c.nx < 13 || c.ny < 13))
      throw std::runtime_error("deep magnetic seed requires at least 13 cells per horizontal axis");
    if (c.deep_mstar <= 0 || c.deep_mstar >= 1 ||
        c.deep_dcool <= 0 || c.deep_dcool >= Config::deep_depth ||
        (c.deep_forcing != "off" && c.deep_forcing != "heat" &&
         c.deep_forcing != "cool" && c.deep_forcing != "both"))
      throw std::runtime_error("invalid deep_convection forcing");
    if (!((c.deep_perturbation == "none" && c.deep_amplitude == 0) ||
          (c.deep_perturbation == "velocity" && c.deep_amplitude > 0) ||
          (c.deep_perturbation == "bubble" && c.deep_amplitude != 0)))
      throw std::runtime_error("invalid deep_convection perturbation or amplitude");
    if (c.deep_perturbation == "bubble" &&
        std::hypot(c.nx % 2 ? 0. : .5 * c.dx(), c.ny % 2 ? 0. : .5 * c.dy(),
                   c.nz % 2 ? 0. : .5 * c.dz()) >= Config::deep_bubble_radius)
      throw std::runtime_error("deep_convection bubble support contains no cell center");
  }
  if(c.problem=="radiation_wave"&&c.physics=="ideal_mhd"&&nd::V<2)
    throw std::runtime_error("radiation MHD fast-wave initializer requires at least two vector components");
  if(c.problem=="radiation_wave"&&c.wave_direction=="diagonal"&&
     (nd::D<2||c.nx!=c.ny||c.dx()!=c.dy()))
    throw std::runtime_error("radiation diagonal wave requires a square x/y box and equal x/y cell counts");
  for (auto bc : {c.bcx, c.bcy, c.bcz})
    if (bc != "periodic" && bc != "outflow" && bc != "reflecting" && !(deep && bc == "closed"))
      throw std::runtime_error("unknown boundary");
  if (c.physics == "ideal_mhd") {
    if (c.bcx == "reflecting" || c.bcy == "reflecting" || c.bcz == "reflecting")
      throw std::runtime_error("MHD reflecting boundary not implemented");
    if (!deep && c.problem != "solar_column" && c.problem != "radiation_wave" && c.problem != "radiation_shock" && c.problem != "radiation_thermal" && c.problem != "radiation_flow" && c.problem != "mhd_uniform" && c.problem != "alfven" &&
        c.problem != "brio_wu" && c.problem != "orszag_tang" &&
        c.problem != "field_loop" && c.problem != "mhd_khi" &&
        c.problem != "mhd_entropy" && c.problem != "mhd_abc" &&
        c.problem != "boundary_sentinel" &&
        c.problem != "mhd_hydrogen_shock3" &&
        c.problem != "mhd_hydrogen_shock4" && c.problem != "mhd_sound_wave" &&
        c.problem != "mhd_hydrogen_shock1" &&
        c.problem != "mhd_hydrogen_shock2" &&
        c.problem != "mhd_hydrogen_shock5" &&
        c.problem != "mhd_hydrogen_shock6" &&
        c.problem != "mhd_hydrogen_shock7" &&
        c.problem != "mhd_lte_dissociation_shock" &&
        c.problem != "mhd_lte_ionization_shock" &&
        c.problem != "mhd_lte_contact")
      throw std::runtime_error("unknown MHD problem");
    if (c.wave_direction != "x" && c.wave_direction != "y" &&
        c.wave_direction != "z" && c.wave_direction != "diagonal")
      throw std::runtime_error("unknown wave direction");
  } else if (!deep && c.problem != "solar_column" && c.problem != "radiation_wave" && c.problem != "radiation_shock" && c.problem != "radiation_thermal" && c.problem != "radiation_flow" && c.problem != "uniform" && c.problem != "smooth_advection" &&
             c.problem != "sod" && c.problem != "sod_y" &&
             c.problem != "khi_periodic_smooth_v1" &&
             c.problem != "diagnostic_field" &&
             c.problem != "boundary_sentinel" &&
             c.problem != "hydrogen_shock3" && c.problem != "hydrogen_shock4" &&
             c.problem != "sound_wave" && c.problem != "hydrogen_shock1" &&
             c.problem != "hydrogen_shock2" && c.problem != "hydrogen_shock5" &&
             c.problem != "hydrogen_shock6" &&
             c.problem != "lte_dissociation_shock" &&
             c.problem != "lte_ionization_shock" && c.problem != "lte_contact")
    throw std::runtime_error("unknown problem");
  if (c.problem.find("lte_") != std::string::npos &&
      c.eos != "solar_lte_table" && c.eos != "solar_free_energy_table")
    throw std::runtime_error("LTE mixture benchmark requires solar_lte_table");
  if (c.problem == "mhd_hydrogen_shock7" && nd::V != 3)
    throw std::runtime_error("Coleman7 requires3vectorcomponents");
  if (c.problem.find("hydrogen_shock") != std::string::npos &&
      c.eos != "hydrogen_saha")
    throw std::runtime_error("hydrogen benchmark requires hydrogen_saha EOS");
  if ((c.wave_direction == "y" && nd::D < 2) ||
      (c.wave_direction == "z" && nd::D < 3) ||
      (c.wave_direction == "diagonal" && nd::D < 2))
    throw std::runtime_error(
        "wave direction is inactive in compiled dimension");
  if ((c.problem == "alfven" && nd::V < 3) ||
      (c.problem == "brio_wu" && nd::V < 2) ||
      ((c.problem == "orszag_tang" || c.problem == "field_loop" ||
        c.problem == "mhd_khi" || c.problem == "khi_periodic_smooth_v1" ||
        c.problem == "sod_y") &&
       nd::D < 2))
    throw std::runtime_error(
        "problem requires additional active dimensions/components");
  if (c.problem == "mhd_abc" && nd::D != 3)
    throw std::runtime_error("mhd_abc requires 3D");
  if (nd::D < 3 && c.perturb_z != 0)
    throw std::runtime_error("z perturbation requires 3D");
  for (int d = nd::V; d < 3; ++d) {
    std::string axis(1, "xyz"[d]);
    if (m.count("velocity_" + axis) || m.count("magnetic_" + axis))
      throw std::runtime_error("input requests disabled vector component: " +
                               axis);
  }
  if (m.count("output_dt") && m.count("output_times"))
    throw std::runtime_error(
        "output_dt and output_times are mutually exclusive");
  if (m.count("output_times"))
    c.outputs = times(m["output_times"]);
  else {
    double dt = number("output_dt", c.end);
    if (dt <= 0 || c.end / dt > 1e6)
      throw std::runtime_error("invalid output_dt");
    for (int n = 0; double(n) * dt < c.end && !near(double(n) * dt, c.end); ++n)
      c.outputs.push_back(double(n) * dt);
    c.outputs.push_back(c.end);
  }
  if (c.outputs.empty() || !near(c.outputs.front(), 0) ||
      !near(c.outputs.back(), c.end))
    throw std::runtime_error("output_times must contain 0 and t_end");
  c.outputs.front() = 0;
  c.outputs.back() = c.end;
  for (size_t i = 0; i < c.outputs.size(); ++i)
    if (c.outputs[i] < 0 || c.outputs[i] > c.end ||
        (i && (!(c.outputs[i] > c.outputs[i - 1]) ||
               near(c.outputs[i], c.outputs[i - 1]))))
      throw std::runtime_error("invalid output schedule");
  c.checkpoints = times(str("checkpoint_times", ""));
  for (size_t i = 0; i < c.checkpoints.size(); ++i) {
    int match = 0;
    double canonical = 0;
    for (double o : c.outputs)
      if (near(o, c.checkpoints[i])) {
        ++match;
        canonical = o;
      }
    if (match != 1 || (i && (canonical <= c.checkpoints[i - 1] ||
                             near(canonical, c.checkpoints[i - 1]))))
      throw std::runtime_error("checkpoint must be unique output event");
    c.checkpoints[i] = canonical;
  }
  for (auto &kv : m)
    c.canonical += kv.first + "=" + kv.second + "\n";
  return c;
}
} // namespace map
