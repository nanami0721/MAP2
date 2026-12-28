#pragma once
#include "eos/general.hpp"
#include "eos/table_file.hpp"
#include "io/sha256.hpp"
#include <climits>
#include <memory>
#include <vector>
namespace map {
struct LoadedFreeEnergyTable {
  FreeEnergyTableViews<EosDeviceMemory> views;
  FreeEnergyTableViews<Kokkos::HostSpace> host_views;
  Kokkos::View<const double *> rho_owner, temperature_owner;
  Kokkos::View<const double ***, Kokkos::LayoutRight> jets_owner, electrons_owner;
  Kokkos::View<const unsigned char **, Kokkos::LayoutRight> valid_owner;
  Kokkos::View<const int **, Kokkos::LayoutRight> ranges_owner;
  decltype(rho_owner)::HostMirror::const_type host_rho_owner, host_temperature_owner;
  decltype(jets_owner)::HostMirror::const_type host_jets_owner, host_electrons_owner;
  decltype(valid_owner)::HostMirror::const_type host_valid_owner;
  decltype(ranges_owner)::HostMirror::const_type host_ranges_owner;
  std::string atomic, abundance, energy_zero;
};
inline LoadedFreeEnergyTable
load_free_energy_table(const std::string &path, const std::string &expected) {
  if (hash_file(path) != expected)
    throw std::runtime_error("EOS potential table SHA256 mismatch");
  if (!table_file::is_hdf5(path))
    throw std::runtime_error("EOS potential table requires HDF5");
  table_file::Handle file(H5Fopen(path.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT),
                          H5Fclose);
  const auto meta = table_file::metadata(file);
  if (meta.at("format") != "map_solar_helmholtz_biquintic_hdf5_v1")
    throw std::runtime_error("EOS potential format invalid");
  if (meta.at("coordinates") != "natural_log_rho_T" ||
      meta.at("units") != nlohmann::json{{"density", "g cm^-3"},
                                         {"temperature", "K"},
                                         {"specific_free_energy", "erg g^-1"},
                                         {"electron_density", "cm^-3"}})
    throw std::runtime_error(
        "EOS potential coordinate/unit convention invalid");
  if (meta.at("model") != "level_lte_pair_DH_electron_virial2_v1")
    throw std::runtime_error("EOS potential physical model invalid");
  const auto shape = meta.at("shape");
  if (shape.size() != 2 || !shape.at(0).is_number_integer() ||
      !shape.at(1).is_number_integer())
    throw std::runtime_error("EOS potential shape requires two integers");
  size_t nr = shape.at(0), nt = shape.at(1);
  if (nr < 2 || nt < 2 || nr > INT_MAX || nt > INT_MAX ||
      nr > std::numeric_limits<size_t>::max() / nt / 13 / sizeof(double) ||
      nr > std::vector<double>().max_size() / nt / 13)
    throw std::runtime_error("EOS potential dimensions overflow");
  if (table_file::dimensions(file, "logrho") != std::vector<hsize_t>{nr} ||
      table_file::dimensions(file, "logT") != std::vector<hsize_t>{nt} ||
      table_file::dimensions(file, "potential_jets") !=
          std::vector<hsize_t>{nr, nt, 9} ||
      table_file::dimensions(file, "electron_jets") !=
          std::vector<hsize_t>{nr, nt, 4} ||
      table_file::dimensions(file, "valid") != std::vector<hsize_t>{nr, nt})
    throw std::runtime_error("EOS potential dataset shape mismatch");
  LoadedFreeEnergyTable out;
  out.atomic = meta.at("identity").at("atomic_sha256");
  out.abundance = meta.at("identity").at("abundance_sha256");
  out.energy_zero = meta.at("identity").at("energy_zero");
  if (out.atomic.size() != 64 || out.abundance.size() != 64 ||
      out.atomic.find_first_not_of("0123456789abcdef") != std::string::npos ||
      out.abundance.find_first_not_of("0123456789abcdef") !=
          std::string::npos ||
      out.energy_zero != "H2-ground_other-neutral-ground")
    throw std::runtime_error("EOS potential physical identity invalid");
  Kokkos::View<double *> rho("potential_logrho", nr), T("potential_logT", nt);
  Kokkos::View<double ***, Kokkos::LayoutRight> jets("potential_jets", nr, nt,
                                                     9),
      electrons("electron_jets", nr, nt, 4);
  Kokkos::View<unsigned char **, Kokkos::LayoutRight> valid("potential_valid",
                                                            nr, nt);
  auto rh = Kokkos::create_mirror_view(rho), th = Kokkos::create_mirror_view(T);
  auto jh = Kokkos::create_mirror_view(jets);
  auto eh = Kokkos::create_mirror_view(electrons);
  auto vh = Kokkos::create_mirror_view(valid);
  if (!jh.span_is_contiguous() || jh.span() != nr * nt * 9 ||
      !eh.span_is_contiguous() || eh.span() != nr * nt * 4 ||
      !vh.span_is_contiguous() || vh.span() != nr * nt)
    throw std::runtime_error("EOS potential host layout invalid");
  table_file::read(file, "logrho", {nr}, H5T_NATIVE_DOUBLE, rh.data());
  table_file::read(file, "logT", {nt}, H5T_NATIVE_DOUBLE, th.data());
  table_file::read(file, "potential_jets", {nr, nt, 9}, H5T_NATIVE_DOUBLE,
                   jh.data());
  table_file::read(file, "electron_jets", {nr, nt, 4}, H5T_NATIVE_DOUBLE,
                   eh.data());
  table_file::read(file, "valid", {nr, nt}, H5T_NATIVE_UCHAR, vh.data());
  std::vector<unsigned short> reasons(nr * nt);
  table_file::read(file, "mask_reason_flags", {nr, nt}, H5T_NATIVE_USHORT,
                   reasons.data());
  for (size_t i = 0; i < nr; ++i)
    if (!finite(rh(i)) || (i && rh(i) <= rh(i - 1)))
      throw std::runtime_error("EOS potential rho axis invalid");
  for (size_t j = 0; j < nt; ++j)
    if (!finite(th(j)) || (j && th(j) <= th(j - 1)))
      throw std::runtime_error("EOS potential T axis invalid");
  for (size_t i = 0; i < nr; ++i)
    for (size_t j = 0; j < nt; ++j) {
      if (vh(i, j) > 1 || bool(vh(i, j)) != (reasons[i * nt + j] == 0))
        throw std::runtime_error("EOS potential validity/reason mismatch");
      for (int k = 0; k < 9; ++k)
        if (!finite(jh(i, j, k)))
          throw std::runtime_error("EOS potential nonfinite jet");
      for (int k = 0; k < 4; ++k)
        if (!finite(eh(i, j, k)))
          throw std::runtime_error("EOS potential nonfinite electron jet");
    }
  std::vector<std::vector<std::pair<int, int>>> segments(nr - 1);
  size_t maximum = 0;
  for (size_t i = 0; i < nr - 1; ++i) {
    int begin = -1;
    for (size_t j = 0; j < nt - 1; ++j) {
      bool cell = vh(i, j) && vh(i + 1, j) && vh(i, j + 1) && vh(i + 1, j + 1);
      if (cell && begin < 0)
        begin = j;
      if (begin >= 0 && (!cell || j == nt - 2)) {
        segments[i].push_back({begin, cell ? int(j + 1) : int(j)});
        begin = -1;
      }
    }
    maximum = std::max(maximum, segments[i].size());
  }
  Kokkos::View<int **, Kokkos::LayoutRight> ranges("potential_segments", nr - 1,
                                                   1 + 2 * maximum);
  auto sh = Kokkos::create_mirror_view(ranges);
  for (size_t i = 0; i < nr - 1; ++i) {
    sh(i, 0) = segments[i].size();
    for (size_t j = 0; j < segments[i].size(); ++j) {
      sh(i, 1 + 2 * j) = segments[i][j].first;
      sh(i, 2 + 2 * j) = segments[i][j].second;
    }
  }
  Kokkos::deep_copy(rho, rh);
  Kokkos::deep_copy(T, th);
  Kokkos::deep_copy(jets, jh);
  Kokkos::deep_copy(electrons, eh);
  Kokkos::deep_copy(valid, vh);
  Kokkos::deep_copy(ranges, sh);
  out.rho_owner = rho;
  out.temperature_owner = T;
  out.jets_owner = jets;
  out.electrons_owner = electrons;
  out.valid_owner = valid;
  out.ranges_owner = ranges;
  out.host_rho_owner = rh;
  out.host_temperature_owner = th;
  out.host_jets_owner = jh;
  out.host_electrons_owner = eh;
  out.host_valid_owner = vh;
  out.host_ranges_owner = sh;
  out.views = {rho, T, jets, electrons, valid, ranges};
  out.host_views = {rh, th, jh, eh, vh, sh};
  return out;
}
} // namespace map
