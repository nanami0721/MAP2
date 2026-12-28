#pragma once
#include "eos/general.hpp"
#include "eos/table_file.hpp"
#include "io/sha256.hpp"
#include <climits>
#include <fstream>
#include <memory>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>
namespace map {
struct LoadedSolarTable {
  SolarTableViews<EosDeviceMemory> views;
  SolarTableViews<Kokkos::HostSpace> host_views;
  Kokkos::View<const double *> rho_owner, temperature_owner;
  Kokkos::View<const double ***, Kokkos::LayoutRight> fields_owner;
  Kokkos::View<const unsigned char **, Kokkos::LayoutRight> valid_owner;
  Kokkos::View<const int **, Kokkos::LayoutRight> ranges_owner;
  decltype(rho_owner)::HostMirror::const_type host_rho_owner, host_temperature_owner;
  decltype(fields_owner)::HostMirror::const_type host_fields_owner;
  decltype(valid_owner)::HostMirror::const_type host_valid_owner;
  decltype(ranges_owner)::HostMirror::const_type host_ranges_owner;
  std::string atomic, abundance, energy_zero;
};
// Host-only loader. LoadedSolarTable owns all allocations; Grid/EOS receive
// unmanaged const handles valid for the host owner's entire lifetime.
inline LoadedSolarTable load_solar_table(const std::string &path,
                                         const std::string &expected) {
  if (hash_file(path) != expected)
    throw std::runtime_error("EOS table SHA256 mismatch");
  bool binary = table_file::is_hdf5(path);
  nlohmann::json j;
  std::unique_ptr<table_file::Handle> hdf;
  if (binary) {
    hdf = std::make_unique<table_file::Handle>(
        H5Fopen(path.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT), H5Fclose);
    j = table_file::metadata(*hdf);
  } else {
    std::ifstream f(path);
    if (!f)
      throw std::runtime_error("cannot read EOS table " + path);
    f >> j;
  }
  std::string format = j.at("format");
  if (format != (binary ? "map_solar_lte_log_bilinear_hdf5_v1"
                        : "map_solar_lte_log_bilinear_v1"))
    throw std::runtime_error("unknown EOS table format");
  auto shape = j.at("shape");
  if (shape.size() != 2 || !shape.at(0).is_number_integer() ||
      !shape.at(1).is_number_integer())
    throw std::runtime_error("EOS table shape must contain two integers");
  size_t nr_size = shape.at(0), nt_size = shape.at(1);
  if (nr_size < 2 || nt_size < 2 || nr_size > INT_MAX || nt_size > INT_MAX ||
      nr_size >
          std::numeric_limits<size_t>::max() / nt_size / 3 / sizeof(double) ||
      nr_size > std::vector<double>().max_size() / nt_size / 3)
    throw std::runtime_error("EOS table dimensions overflow");
  int nr = nr_size, nt = nt_size;
  if (!binary &&
      (j.at("logrho").size() != nr_size || j.at("logT").size() != nt_size ||
       j.at("logfields").size() != nr_size * nt_size * 3 ||
       j.at("valid").size() != nr_size * nt_size))
    throw std::runtime_error("EOS table field size mismatch");
  if (binary) {
    if (table_file::dimensions(*hdf, "logrho") !=
            std::vector<hsize_t>{nr_size} ||
        table_file::dimensions(*hdf, "logT") != std::vector<hsize_t>{nt_size} ||
        table_file::dimensions(*hdf, "logfields") !=
            std::vector<hsize_t>{nr_size, nt_size, 3} ||
        table_file::dimensions(*hdf, "valid") !=
            std::vector<hsize_t>{nr_size, nt_size})
      throw std::runtime_error("EOS HDF5 shape mismatch");
  }
  Kokkos::View<double *> rho("EOS_logrho", nr), T("EOS_logT", nt);
  Kokkos::View<double ***, Kokkos::LayoutRight> fields("EOS_logfields", nr, nt,
                                                       3);
  Kokkos::View<unsigned char **, Kokkos::LayoutRight> valid("EOS_valid", nr,
                                                            nt);
  auto rh = Kokkos::create_mirror_view(rho), th = Kokkos::create_mirror_view(T);
  auto fh = Kokkos::create_mirror_view(fields);
  auto vh = Kokkos::create_mirror_view(valid);
  if (!fh.span_is_contiguous() || fh.span() != nr_size * nt_size * 3 ||
      !vh.span_is_contiguous() || vh.span() != nr_size * nt_size)
    throw std::runtime_error("EOS host mirror layout is not dense LayoutRight");
  if (binary) {
    table_file::read(*hdf, "logrho", {nr_size}, H5T_NATIVE_DOUBLE, rh.data());
    table_file::read(*hdf, "logT", {nt_size}, H5T_NATIVE_DOUBLE, th.data());
    table_file::read(*hdf, "logfields", {nr_size, nt_size, 3},
                     H5T_NATIVE_DOUBLE, fh.data());
    table_file::read(*hdf, "valid", {nr_size, nt_size}, H5T_NATIVE_UCHAR,
                     vh.data());
  } else {
    for (int i = 0; i < nr; ++i)
      rh(i) = j.at("logrho").at(i);
    for (int k = 0; k < nt; ++k)
      th(k) = j.at("logT").at(k);
    for (int i = 0; i < nr; ++i)
      for (int k = 0; k < nt; ++k) {
        int mask = j.at("valid").at(size_t(i) * nt + k);
        if (mask != 0 && mask != 1)
          throw std::runtime_error("EOS mask invalid");
        vh(i, k) = mask;
        for (int f = 0; f < 3; ++f)
          fh(i, k, f) = j.at("logfields").at((size_t(i) * nt + k) * 3 + f);
      }
  }
  for (int i = 0; i < nr; ++i)
    if (!finite(rh(i)) || (i && rh(i) <= rh(i - 1)))
      throw std::runtime_error("EOS rho axis invalid");
  for (int k = 0; k < nt; ++k)
    if (!finite(th(k)) || (k && th(k) <= th(k - 1)))
      throw std::runtime_error("EOS T axis invalid");
  for (int i = 0; i < nr; ++i)
    for (int k = 0; k < nt; ++k) {
      if (vh(i, k) > 1)
        throw std::runtime_error("EOS mask invalid");
      for (int f = 0; f < 3; ++f)
        if (!finite(fh(i, k, f)))
          throw std::runtime_error("EOS nonfinite field");
    }
  if (binary) {
    std::vector<unsigned short> codes(nr_size * nt_size);
    table_file::read(*hdf, "mask_reason_flags", {nr_size, nt_size},
                     H5T_NATIVE_USHORT, codes.data());
    for (size_t i = 0; i < nr_size; ++i)
      for (size_t k = 0; k < nt_size; ++k)
        if (bool(vh(i, k)) != (codes[i * nt_size + k] == 0))
          throw std::runtime_error("EOS validity/reason mask inconsistency");
  }
  const auto &identity = j.at("identity");
  LoadedSolarTable loaded;
  loaded.atomic = identity.at("atomic_sha256");
  loaded.abundance = identity.at("abundance_sha256");
  loaded.energy_zero = identity.at("energy_zero");
  if (loaded.atomic.size() != 64 || loaded.abundance.size() != 64 ||
      loaded.energy_zero != "H2-ground_other-neutral-ground" ||
      loaded.atomic.find_first_not_of("0123456789abcdef") !=
          std::string::npos ||
      loaded.abundance.find_first_not_of("0123456789abcdef") !=
          std::string::npos)
    throw std::runtime_error("EOS physical identity invalid");
  // Index each contiguous valid, strictly monotone temperature segment for
  // a rho interval. Production inversions search only these segments and then
  // binary-search the selected cell; masks cannot be crossed by a trial.
  std::vector<std::vector<std::pair<int, int>>> segments(nr - 1);
  size_t maximum = 0;
  for (int i = 0; i < nr - 1; ++i) {
    int begin = -1;
    for (int k = 0; k < nt - 1; ++k) {
      bool cell = vh(i, k) && vh(i + 1, k) && vh(i, k + 1) && vh(i + 1, k + 1);
      for (int di = 0; di < 2; ++di)
        for (int f = 0; f < 2; ++f)
          cell &= fh(i + di, k + 1, f) > fh(i + di, k, f);
      if (cell && begin < 0)
        begin = k;
      if (begin >= 0 && (!cell || k == nt - 2)) {
        segments[i].push_back({begin, cell ? k + 1 : k});
        begin = -1;
      }
    }
    maximum = std::max(maximum, segments[i].size());
  }
  Kokkos::View<int **, Kokkos::LayoutRight> ranges("EOS_monotone_segments",
                                                   nr - 1, 1 + 2 * maximum);
  auto ranges_host = Kokkos::create_mirror_view(ranges);
  for (int i = 0; i < nr - 1; ++i) {
    ranges_host(i, 0) = segments[i].size();
    for (size_t k = 0; k < segments[i].size(); ++k) {
      ranges_host(i, 1 + 2 * k) = segments[i][k].first;
      ranges_host(i, 2 + 2 * k) = segments[i][k].second;
    }
  }
  Kokkos::deep_copy(ranges, ranges_host);
  Kokkos::deep_copy(rho, rh);
  Kokkos::deep_copy(T, th);
  Kokkos::deep_copy(fields, fh);
  Kokkos::deep_copy(valid, vh);
  loaded.rho_owner = rho;
  loaded.temperature_owner = T;
  loaded.fields_owner = fields;
  loaded.valid_owner = valid;
  loaded.ranges_owner = ranges;
  loaded.host_rho_owner = rh;
  loaded.host_temperature_owner = th;
  loaded.host_fields_owner = fh;
  loaded.host_valid_owner = vh;
  loaded.host_ranges_owner = ranges_host;
  loaded.views = {rho, T, fields, valid, ranges};
  loaded.host_views = {rh, th, fh, vh, ranges_host};
  return loaded;
}
} // namespace map
