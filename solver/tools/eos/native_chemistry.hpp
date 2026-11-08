#pragma once
// Host-only offline accelerator, independently ported from the documented ideal
// mixture equations. Production cell kernels remain in eos/general.hpp.
#include <algorithm>
#include <array>
#include <cmath>
#include <fstream>
#include <map>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>
#include <vector>
namespace map::offline {
using Json = nlohmann::json;
constexpr double kb = 1.380649e-16, h = 6.62607015e-27, me = 9.1093837139e-28,
                 amu = 1.66053906892e-24, ev = 1.602176634e-12,
                 pi = 3.14159265358979323846;
inline double logadd(double a, double b) {
  double m = std::max(a, b);
  return m + std::log(std::exp(a - m) + std::exp(b - m));
}
struct Partition {
  double logU, du;
};
inline Partition partition(const Json &m, double T) {
  std::string kind = m.at("kind");
  if (kind == "levels") {
    double maxlog = -INFINITY;
    for (const auto &l : m.at("levels_eV_g"))
      maxlog = std::max(maxlog, std::log(double(l.at(1))) -
                                    double(l.at(0)) * ev / (kb * T));
    double sum = 0, energy = 0;
    for (const auto &l : m.at("levels_eV_g")) {
      double energyT = double(l.at(0)) * ev / (kb * T);
      double w = std::exp(std::log(double(l.at(1))) - energyT - maxlog);
      sum += w;
      energy += w * energyT;
    }
    return {maxlog + std::log(sum), energy / sum};
  }
  if (kind == "cardona_fixed") {
    auto low = partition(
        Json{{"kind", "levels"}, {"levels_eV_g", m.at("levels_eV_g")}}, T);
    double cut = m.at("binding_cutoff_eV"), charge = m.at("effective_charge"),
           n0 = m.at("tail_n0");
    double ns = std::sqrt(13.605693122994 * charge * charge / cut),
           exc = double(m.at("ionization_eV")) - cut;
    if (ns <= n0)
      return low;
    double tail = std::log(double(m.at("tail_weight_factor")) / 3 *
                           (ns * ns * ns - n0 * n0 * n0)) -
                  exc * ev / (kb * T);
    double total = logadd(low.logU, tail);
    return {total, std::exp(low.logU - total) * low.du +
                       std::exp(tail - total) * exc * ev / (kb * T)};
  }
  if (kind == "hermite_log") {
    auto xs = m.at("log_temperature").get<std::vector<double>>(),
         ys = m.at("log_partition").get<std::vector<double>>(),
         ds = m.at("slopes").get<std::vector<double>>();
    double x = std::log(T);
    if (x < xs.front()) {
      if (!m.value("low_ground_extension", false))
        throw std::runtime_error("partition below verified range");
      double ground = m.at("ground_partition"), u0 = std::exp(ys.front()),
             fraction = 1 - ground / u0, theta = ds.front() / fraction,
             r = std::exp(x - xs.front());
      double bell = 16 * r * r * (1 - r) * (1 - r),
             dbell = 32 * r * r * (1 - r) * (1 - 2 * r),
             perturb = std::log(m.value("low_extension_excited_factor", 1.));
      double excited =
                 (u0 - ground) * std::exp(theta * (1 - 1 / r) + perturb * bell),
             sum = ground + excited;
      return {std::log(sum), excited / sum * (theta / r + perturb * dbell)};
    }
    if (x > xs.back()) {
      if (!m.value("bounded_high_extension", false))
        throw std::runtime_error("partition above verified range");
      double r = std::exp(xs.back() - x),
             perturb = std::log(m.value("high_extension_partition_factor", 1.));
      return {ys.back() + ds.back() * (1 - r) + perturb * (1 - r) * (1 - r),
              ds.back() * r + 2 * perturb * (1 - r) * r};
    }
    int i = std::min(int(xs.size()) - 2,
                     std::max(0, int(std::upper_bound(xs.begin(), xs.end(), x) -
                                     xs.begin()) -
                                     1));
    double step = xs[i + 1] - xs[i], u = (x - xs[i]) / step;
    double value = (2 * u * u * u - 3 * u * u + 1) * ys[i] +
                   (u * u * u - 2 * u * u + u) * step * ds[i] +
                   (-2 * u * u * u + 3 * u * u) * ys[i + 1] +
                   (u * u * u - u * u) * step * ds[i + 1];
    double derivative =
        ((6 * u * u - 6 * u) * ys[i] + (3 * u * u - 4 * u + 1) * step * ds[i] +
         (-6 * u * u + 6 * u) * ys[i + 1] +
         (3 * u * u - 2 * u) * step * ds[i + 1]) /
        step;
    return {value, derivative};
  }
  throw std::runtime_error("unsupported native partition " + kind);
}
struct Element {
  std::string symbol;
  int Z;
  double number_per_rho;
  std::vector<double> ion;
  std::vector<Json> partitions;
};
struct ElementRates {
  int Z;
  double number_per_rho;
  std::array<double, 29> logalpha{}, energy{};
};
struct Rates {
  std::vector<ElementRates> elements;
  Partition H, Hplus, Hminus, H2, H2plus;
  double logSH, logSm, logK0, logKp, d0, dp, chi, affinity;
};
struct NativeThermo {
  double p = 0, e = 0, T = 0, ne = 0, cv = 0, cs2 = 0, pr = 0, pt = 0, er = 0,
         Maxwell = 0, element_residual = 0, charge_residual = 0, degeneracy = 0,
         gamma_e = 0, debye_eV = 0, packing = 0;
  int iterations = 0;
};
struct Population {
  std::array<double, 5> H{};
  double f = 0, df = 0, positive = 0, negative = 0, particles = 0, internal = 0,
         charge2 = 0, hres = 0;
};
class NativeMixture {
public:
  Json data;
  std::vector<Element> elements;
  std::map<double, Rates> cache;
  std::vector<double> knots;
  explicit NativeMixture(Json input) : data(std::move(input)) {
    data.erase("coverage_report");
    data.erase("source_files");
    if (data.at("model") != "ideal_dilute_LTE_fixed_partition_v1")
      throw std::runtime_error("native physical model identity");
    for (const auto &a : data.at("elements")) {
      Element element;
      element.symbol = a.at("symbol");
      element.Z = a.at("Z");
      element.number_per_rho = double(a.at("mass_fraction")) /
                               (double(a.at("atomic_weight_u")) * amu);
      element.ion = a.at("ionization_eV").get<std::vector<double>>();
      if (element.ion.size() != size_t(element.Z) ||
          a.at("stages").size() != size_t(element.Z + 1))
        throw std::runtime_error("native stage coverage");
      for (const auto &stage : a.at("stages")) {
        if (stage.value("density_dependent", false))
          throw std::runtime_error("native density-dependent partition");
        element.partitions.push_back(stage.at("partition"));
      }
      elements.push_back(std::move(element));
    }
    if (elements.size() != 15 || elements[0].symbol != "H")
      throw std::runtime_error("native element coverage/order");
    auto collect = [&](const Json &p) {
      if (p.contains("log_temperature"))
        for (double x : p.at("log_temperature"))
          knots.push_back(std::exp(x));
    };
    for (const auto &e : elements)
      for (const auto &p : e.partitions)
        collect(p);
    for (const char *name : {"Hminus", "H2", "H2plus"})
      collect(data.at(name).at("partition"));
    std::sort(knots.begin(), knots.end());
    knots.erase(std::unique(knots.begin(), knots.end()), knots.end());
  }
  const Rates &rates(double T) {
    auto existing = cache.find(T);
    if (existing != cache.end())
      return existing->second;
    Rates q;
    double logS = std::log(2.) + 1.5 * std::log(2 * pi * me * kb * T / (h * h));
    std::vector<Partition> hydrogen;
    for (const auto &e : elements) {
      ElementRates a;
      a.Z = e.Z;
      a.number_per_rho = e.number_per_rho;
      std::vector<Partition> us;
      for (const auto &m : e.partitions)
        us.push_back(partition(m, T));
      double cumulative = 0;
      for (int j = 0; j <= e.Z; ++j) {
        a.logalpha[j] =
            j * logS + us[j].logU - us[0].logU - cumulative / (kb * T);
        a.energy[j] = cumulative + kb * T * us[j].du;
        if (j < e.Z)
          cumulative += e.ion[j] * ev;
      }
      if (e.symbol == "H")
        hydrogen = us;
      q.elements.push_back(a);
    }
    q.H = hydrogen[0];
    q.Hplus = hydrogen[1];
    q.Hminus = partition(data.at("Hminus").at("partition"), T);
    q.H2 = partition(data.at("H2").at("partition"), T);
    q.H2plus = partition(data.at("H2plus").at("partition"), T);
    q.d0 = data.at("H2").at("dissociation_eV");
    q.dp = data.at("H2plus").at("dissociation_eV");
    q.affinity = data.at("Hminus").at("electron_affinity_eV");
    q.chi = elements[0].ion[0];
    q.logSH = logS + q.Hplus.logU - q.H.logU - q.chi * ev / (kb * T);
    q.logSm = logS + q.H.logU - q.Hminus.logU - q.affinity * ev / (kb * T);
    double mass = .5 / elements[0].number_per_rho *
                  double(data.at("elements").at(0).at("mass_fraction"));
    double transl = 1.5 * std::log(2 * pi * mass * kb * T / (h * h));
    q.logK0 = transl + 2 * q.H.logU - q.H2.logU - q.d0 * ev / (kb * T);
    q.logKp =
        transl + q.H.logU + q.Hplus.logU - q.H2plus.logU - q.dp * ev / (kb * T);
    return cache.emplace(T, std::move(q)).first->second;
  }
  Population populations(const Rates &q, double rho, double T,
                         double logne) const {
    Population p;
    double NH = rho * elements[0].number_per_rho, logNH = std::log(NH);
    double logb = logadd(0., logadd(q.logSH - logne, logne - q.logSm));
    double loga =
        std::log(2.) + logNH + logadd(-q.logK0, q.logSH - logne - q.logKp);
    double logy =
        std::log(2.) - logadd(logb, .5 * logadd(2 * logb, std::log(4.) + loga));
    double logh = logNH + logy;
    p.H = {std::exp(logh), std::exp(logh + q.logSH - logne),
           std::exp(logh + logne - q.logSm), std::exp(2 * logh - q.logK0),
           std::exp(2 * logh + q.logSH - logne - q.logKp)};
    auto [H, Hp, Hm, H2, H2p] = p.H;
    double ne = std::exp(logne);
    double ha = (Hp - Hm + 2 * H2p) / (H + Hp + Hm + 4 * H2 + 4 * H2p);
    p.positive = Hp + H2p;
    p.negative = ne + Hm;
    double dp = Hp * (ha - 1) + H2p * (2 * ha - 1), dm = ne + Hm * (ha + 1);
    p.particles = ne + H + Hp + Hm + H2 + H2p;
    p.charge2 = ne + Hp + Hm + H2p;
    p.internal = H * (.5 * q.d0 * ev + kb * T * q.H.du) +
                 Hp * ((.5 * q.d0 + q.chi) * ev + kb * T * q.Hplus.du) +
                 Hm * ((.5 * q.d0 - q.affinity) * ev + kb * T * q.Hminus.du) +
                 H2 * (kb * T * q.H2.du) +
                 H2p * ((q.d0 + q.chi - q.dp) * ev + kb * T * q.H2plus.du);
    p.hres = std::abs((H + Hp + Hm + 2 * (H2 + H2p)) / NH - 1);
    for (size_t element = 1; element < q.elements.size(); ++element) {
      const auto &a = q.elements[element];
      std::array<double, 29> w{};
      double maxlog = -INFINITY;
      for (int j = 0; j <= a.Z; ++j)
        maxlog = std::max(maxlog, a.logalpha[j] - j * logne);
      double sum = 0, mean = 0, energy = 0;
      for (int j = 0; j <= a.Z; ++j) {
        w[j] = std::exp(a.logalpha[j] - j * logne - maxlog);
        sum += w[j];
        mean += j * w[j];
        energy += a.energy[j] * w[j];
      }
      mean /= sum;
      double variance = 0;
      for (int j = 0; j <= a.Z; ++j)
        variance += (j - mean) * (j - mean) * w[j] / sum;
      double nuclei = rho * a.number_per_rho;
      p.positive += nuclei * mean;
      dp -= nuclei * variance;
      p.particles += nuclei;
      p.internal += nuclei * energy / sum;
      p.charge2 += nuclei * (variance + mean * mean);
    }
    p.f = std::log(p.positive) - std::log(p.negative);
    p.df = dp / p.positive - dm / p.negative;
    return p;
  }
  NativeThermo solve(double rho, double T) {
    if (!(rho > 0 && T > 0 && std::isfinite(rho + T)))
      throw std::runtime_error("native invalid rho,T");
    const auto &q = rates(T);
    double electrons_max = 0, nuclei_total = 0;
    for (const auto &e : elements) {
      electrons_max += rho * e.number_per_rho * e.Z;
      nuclei_total += rho * e.number_per_rho;
    }
    double hi = std::log(electrons_max), lo = hi - 64;
    while (populations(q, rho, T, lo).f < 0 && lo > hi - 20000)
      lo -= 64;
    if (populations(q, rho, T, lo).f < 0 ||
        populations(q, rho, T, hi).f > 1e-12)
      throw std::runtime_error("native charge bracket");
    double x = .5 * (lo + hi);
    Population pop;
    int iteration;
    for (iteration = 1; iteration <= 128; ++iteration) {
      pop = populations(q, rho, T, x);
      if (std::abs(pop.f) <= 2e-13)
        break;
      if (pop.f > 0)
        lo = x;
      else
        hi = x;
      double trial = x - pop.f / pop.df;
      if (!std::isfinite(trial) || trial <= lo || trial >= hi ||
          iteration % 8 == 0)
        trial = .5 * (lo + hi);
      x = trial;
    }
    if (iteration > 128)
      throw std::runtime_error("native charge nonconverged");
    NativeThermo out;
    out.p = pop.particles * kb * T;
    out.e = (1.5 * out.p + pop.internal) / rho;
    out.T = T;
    out.ne = std::exp(x);
    out.iterations = iteration;
    out.element_residual = pop.hres;
    out.charge_residual = std::abs(pop.positive - pop.negative) / nuclei_total;
    if (std::max(out.element_residual, out.charge_residual) > 1e-10)
      throw std::runtime_error("native element/charge residual");
    double electron_charge = 4.803204712570263e-10,
           lambda = h / std::sqrt(2 * pi * me * kb * T),
           radius = std::cbrt(3 / (4 * pi * out.ne));
    out.degeneracy = out.ne * lambda * lambda * lambda / 2;
    out.gamma_e = electron_charge * electron_charge / (radius * kb * T);
    out.debye_eV =
        electron_charge * electron_charge /
        (std::sqrt(kb * T /
                   (4 * pi * electron_charge * electron_charge * pop.charge2)) *
         ev);
    out.packing = nuclei_total * 4 * pi / 3 * std::pow(5.29177210544e-9, 3);
    return out;
  }
  NativeThermo thermo(double rho, double T) {
    auto q = solve(rho, T);
    constexpr double eps = 2e-5;
    auto left = solve(rho * (1 - eps), T), right = solve(rho * (1 + eps), T);
    bool knot = T <= 1500;
    double temperature_step = eps;
    for (double t : knots) {
      double distance = std::abs(std::log(T / t));
      knot |= distance < 1e-10;
      if (distance >= 1e-10)
        temperature_step = std::min(temperature_step, .2 * distance);
    }
    if (knot) {
      auto u = solve(rho, T * (1 + temperature_step)),
           v = solve(rho, T * (1 + 2 * temperature_step));
      q.cv = (-3 * q.e + 4 * u.e - v.e) / (2 * temperature_step * T);
      q.pt = (-3 * q.p + 4 * u.p - v.p) / (2 * temperature_step * T);
    } else {
      auto l = solve(rho, T * (1 - temperature_step)),
           r = solve(rho, T * (1 + temperature_step));
      q.cv = (r.e - l.e) / (2 * temperature_step * T);
      q.pt = (r.p - l.p) / (2 * temperature_step * T);
    }
    q.pr = (right.p - left.p) / (2 * eps * rho);
    q.er = (right.e - left.e) / (2 * eps * rho);
    q.cs2 = q.pr + q.pt * (q.p / (rho * rho) - q.er) / q.cv;
    q.Maxwell =
        (q.er - (q.p - T * q.pt) / (rho * rho)) / ((q.e + q.p / rho) / rho);
    return q;
  }
};
inline Json read_json(const std::string &path) {
  std::ifstream f(path);
  if (!f)
    throw std::runtime_error("cannot read native data " + path);
  Json j;
  f >> j;
  return j;
}
} // namespace map::offline
