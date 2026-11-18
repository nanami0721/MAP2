#include "rt/opacity.hpp"
#include <iostream>
#include <stdexcept>
using namespace map::rt;
static void require(bool ok, const char *message) {
  if (!ok) throw std::runtime_error(message);
}
int main(int argc, char **argv) {
  Kokkos::initialize(argc, argv);
  int status = 0;
  try {
    Opacity power;
    power.kind = OpacityKind::power_law;
    power.constant_kappa = 3; power.rho_ref = .01; power.T_ref = 5000;
    power.rho_power = .3; power.T_power = -2.7;
    auto p = power.query(.03, 7000);
    require(p.status == OpacityStatus::ok, "power-law query failed");
    require(std::abs(p.kappa/(3*std::pow(3.,.3)*std::pow(1.4,-2.7))-1)<1e-14,
            "power-law units/value failed");
    Opacity table;
    table.kind = OpacityKind::continuum_table;
    Kokkos::View<double *> x("x",3), y("y",3);
    Kokkos::View<double ***,Kokkos::LayoutRight> values("logk",2,3,3);
    Kokkos::View<unsigned char **,Kokkos::LayoutRight> mask("mask",2,2);
    auto hx=Kokkos::create_mirror_view(x), hy=Kokkos::create_mirror_view(y);
    auto hv=Kokkos::create_mirror_view(values);
    hx(0)=-20; hx(1)=-16; hx(2)=-10;
    hy(0)=7; hy(1)=8; hy(2)=9;
    for(int i=0;i<3;++i) for(int j=0;j<3;++j) for(int m=0;m<2;++m)
      hv(m,i,j)=2+m+.3*hx(i)-2.7*hy(j)+.02*hx(i)*hy(j);
    Kokkos::deep_copy(x,hx); Kokkos::deep_copy(y,hy);
    Kokkos::deep_copy(values,hv); Kokkos::deep_copy(mask,1);
    table.logrho=x;table.logT=y;table.logkappa=values;table.valid_cell=mask;
    for(auto mean:{OpacityMean::planck,OpacityMean::rosseland}) {
      table.mean=mean;
      double lr=-17.25,lt=8.3;
      auto a=table.query(std::exp(lr),std::exp(lt));
      double expected=std::exp(2+int(mean)+.3*lr-2.7*lt+.02*lr*lt);
      require(a.status==OpacityStatus::ok && std::abs(a.kappa/expected-1)<2e-14,
              "log-bilinear value/mean selection failed");
      require(std::abs(a.dlogk_dlogrho-(.3+.02*lt))<1e-14 &&
              std::abs(a.dlogk_dlogT-(-2.7+.02*lr))<1e-14,
              "interpolant derivatives failed");
    }
    require(table.query(0,5000).status==OpacityStatus::invalid,"nonpositive state accepted");
    require(table.query(NAN,5000).status==OpacityStatus::nonfinite,"nonfinite state accepted");
    require(table.query(1,5000).status==OpacityStatus::out_of_domain,"extrapolation accepted");
    Kokkos::deep_copy(mask,0);
    require(table.query(std::exp(-17.),std::exp(8.3)).status==OpacityStatus::invalid_cell,
            "masked table cell accepted");
    std::cout << "opacity analytic/interpolant/status tests passed\n";
  } catch(const std::exception &e) {std::cerr<<e.what()<<'\n';status=1;}
  Kokkos::finalize();
  return status;
}
