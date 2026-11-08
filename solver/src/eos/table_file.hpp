#pragma once
// Host-only HDF5 table serialization. Numerical kernels do not depend on HDF5.
#include <filesystem>
#include <fstream>
#include <hdf5.h>
#include <limits>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>
#include <vector>
namespace map::table_file {
using Json = nlohmann::json;
struct Handle {
  hid_t id = -1;
  herr_t (*closer)(hid_t) = nullptr;
  Handle(hid_t value, herr_t (*close)(hid_t)) : id(value), closer(close) {
    if (id < 0)
      throw std::runtime_error("EOS HDF5 handle creation failed");
  }
  Handle(const Handle &) = delete;
  Handle &operator=(const Handle &) = delete;
  ~Handle() {
    if (id >= 0 && closer)
      closer(id);
  }
  void close_checked() {
    if (id >= 0 && closer) {
      check_close(closer(id));
      id = -1;
    }
  }
  static void check_close(herr_t value) {
    if (value < 0)
      throw std::runtime_error("EOS HDF5 close failed");
  }
  operator hid_t() const { return id; }
};
inline void check(herr_t status) {
  if (status < 0)
    throw std::runtime_error("EOS HDF5 operation failed");
}
inline bool is_hdf5(const std::string &path) {
  std::ifstream f(path, std::ios::binary);
  unsigned char b[8]{};
  f.read(reinterpret_cast<char *>(b), 8);
  const unsigned char signature[8] = {137, 72, 68, 70, 13, 10, 26, 10};
  for (int i = 0; i < 8; ++i)
    if (b[i] != signature[i])
      return false;
  return true;
}
inline std::vector<hsize_t> dimensions(hid_t file, const char *name) {
  Handle dataset(H5Dopen2(file, name, H5P_DEFAULT), H5Dclose);
  Handle space(H5Dget_space(dataset), H5Sclose);
  int rank = H5Sget_simple_extent_ndims(space);
  if (rank < 1 || rank > 3)
    throw std::runtime_error("EOS HDF5 dataset rank invalid");
  std::vector<hsize_t> shape(rank);
  check(H5Sget_simple_extent_dims(space, shape.data(), nullptr));
  return shape;
}
inline void read(hid_t file, const char *name,
                 const std::vector<hsize_t> &expected, hid_t memory_type,
                 void *destination) {
  if (dimensions(file, name) != expected)
    throw std::runtime_error(std::string("EOS HDF5 dataset shape mismatch: ") +
                             name);
  Handle dataset(H5Dopen2(file, name, H5P_DEFAULT), H5Dclose);
  Handle type(H5Dget_type(dataset), H5Tclose);
  hid_t required = memory_type == H5T_NATIVE_DOUBLE  ? H5T_IEEE_F64LE
                   : memory_type == H5T_NATIVE_UCHAR ? H5T_STD_U8LE
                                                     : H5T_STD_U16LE;
  if (H5Tequal(type, required) <= 0)
    throw std::runtime_error(std::string("EOS HDF5 dataset type mismatch: ") +
                             name);
  check(H5Dread(dataset, memory_type, H5S_ALL, H5S_ALL, H5P_DEFAULT,
                destination));
}
inline Json metadata(hid_t file) {
  auto shape = dimensions(file, "metadata");
  if (shape.size() != 1 || shape[0] > std::numeric_limits<size_t>::max())
    throw std::runtime_error("EOS HDF5 metadata dimensions");
  std::string bytes(size_t(shape[0]), '\0');
  read(file, "metadata", shape, H5T_NATIVE_UCHAR, bytes.data());
  return Json::parse(bytes);
}
inline void write(hid_t file, const char *name,
                  const std::vector<hsize_t> &shape, hid_t file_type,
                  hid_t memory_type, const void *source) {
  Handle space(H5Screate_simple(shape.size(), shape.data(), nullptr), H5Sclose);
  Handle creation(H5Pcreate(H5P_DATASET_CREATE), H5Pclose);
  check(H5Pset_obj_track_times(creation, 0));
  Handle dataset(H5Dcreate2(file, name, file_type, space, H5P_DEFAULT, creation,
                            H5P_DEFAULT),
                 H5Dclose);
  check(H5Dwrite(dataset, memory_type, H5S_ALL, H5S_ALL, H5P_DEFAULT, source));
  dataset.close_checked();
  creation.close_checked();
  space.close_checked();
}
inline void write_table(const std::string &path, Json meta,
                        const std::vector<double> &rho,
                        const std::vector<double> &T,
                        const std::vector<double> &fields,
                        const std::vector<unsigned char> &valid,
                        const std::vector<unsigned short> &reasons) {
  if (std::filesystem::exists(path))
    throw std::runtime_error("EOS output exists; select a versioned filename");
  std::string temporary = path + ".tmp";
  bool created = false;
  try {
    Handle creation(H5Pcreate(H5P_FILE_CREATE), H5Pclose);
    check(H5Pset_obj_track_times(creation, 0));
    Handle file(
        H5Fcreate(temporary.c_str(), H5F_ACC_EXCL, creation, H5P_DEFAULT),
        H5Fclose);
    created = true;
    meta["format"] = "map_solar_lte_log_bilinear_hdf5_v1";
    meta["shape"] = {rho.size(), T.size()};
    std::string bytes = meta.dump();
    write(file, "metadata", {bytes.size()}, H5T_STD_U8LE, H5T_NATIVE_UCHAR,
          bytes.data());
    write(file, "logrho", {rho.size()}, H5T_IEEE_F64LE, H5T_NATIVE_DOUBLE,
          rho.data());
    write(file, "logT", {T.size()}, H5T_IEEE_F64LE, H5T_NATIVE_DOUBLE,
          T.data());
    write(file, "logfields", {rho.size(), T.size(), 3}, H5T_IEEE_F64LE,
          H5T_NATIVE_DOUBLE, fields.data());
    write(file, "valid", {rho.size(), T.size()}, H5T_STD_U8LE, H5T_NATIVE_UCHAR,
          valid.data());
    write(file, "mask_reason_flags", {rho.size(), T.size()}, H5T_STD_U16LE,
          H5T_NATIVE_USHORT, reasons.data());
    check(H5Fflush(file, H5F_SCOPE_GLOBAL));
    file.close_checked();
    // Both names are on the same filesystem. Publishing a hard link is atomic
    // and fails if another writer has created path in the meantime.
    std::filesystem::create_hard_link(temporary, path);
    std::filesystem::remove(temporary);
    created = false;
  } catch (...) {
    if (created) {
      std::error_code ignored;
      std::filesystem::remove(temporary, ignored);
    }
    throw;
  }
}
struct Arrays {
  Json meta;
  std::vector<double> rho, T, fields;
  std::vector<unsigned char> valid;
};
inline Arrays read_arrays(const std::string &path) {
  Arrays out;
  if (is_hdf5(path)) {
    Handle f(H5Fopen(path.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT), H5Fclose);
    out.meta = metadata(f);
    auto r = dimensions(f, "logrho"), t = dimensions(f, "logT");
    if (r.size() != 1 || t.size() != 1 || r[0] < 2 || t[0] < 2 ||
        r[0] > std::numeric_limits<size_t>::max() / t[0] / 3 / sizeof(double) ||
        r[0] > std::vector<double>().max_size() / t[0] / 3)
      throw std::runtime_error("EOS HDF5 axes overflow");
    if (out.meta.at("format") != "map_solar_lte_log_bilinear_hdf5_v1" ||
        out.meta.at("shape") != Json::array({r[0], t[0]}))
      throw std::runtime_error("EOS HDF5 metadata shape/format mismatch");
    out.rho.resize(r[0]);
    out.T.resize(t[0]);
    out.fields.resize(size_t(r[0]) * t[0] * 3);
    out.valid.resize(size_t(r[0]) * t[0]);
    read(f, "logrho", r, H5T_NATIVE_DOUBLE, out.rho.data());
    read(f, "logT", t, H5T_NATIVE_DOUBLE, out.T.data());
    read(f, "logfields", {r[0], t[0], 3}, H5T_NATIVE_DOUBLE, out.fields.data());
    read(f, "valid", {r[0], t[0]}, H5T_NATIVE_UCHAR, out.valid.data());
  } else {
    std::ifstream f(path);
    if (!f)
      throw std::runtime_error("EOS table file missing");
    f >> out.meta;
    out.rho = out.meta.at("logrho").get<std::vector<double>>();
    out.T = out.meta.at("logT").get<std::vector<double>>();
    out.fields = out.meta.at("logfields").get<std::vector<double>>();
    out.valid = out.meta.at("valid").get<std::vector<unsigned char>>();
  }
  return out;
}
} // namespace map::table_file
