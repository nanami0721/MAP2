#include "rt/opacity.hpp"
#include <algorithm>
#include <iostream>
#include <stdexcept>
using namespace map::rt;
static void require(bool ok,const char *why){if(!ok)throw std::runtime_error(why);}
static void close(double a,double b,const char *why){require(std::abs(a-b)<=3e-13*std::max(1.,std::abs(b)),why);}
// Independent monomial reference over centered coordinates. Includes all Q3
// monomials separately so cancellation cannot hide a missing Hermite term.
static double power(double x,int n){double z=1;for(int k=0;k<n;++k)z*=x;return z;}
static double monomial(double x,double y,int p,int q,int dx=0,int dy=0){
 if(p<dx||q<dy)return 0;
 return (dx?p:1)*(dy?q:1)*power(x,p-dx)*power(y,q-dy);
}
int main(int argc,char **argv){
 Kokkos::initialize(argc,argv);int result=0;
 try {
  for(int p=0;p<4;++p)for(int q=0;q<4;++q)
   for(auto hx:{.13,.7,2.3})for(auto hy:{.21,1.1,3.2}) {
    double x0=-.4,y0=.2,jets[2][2][4];
    for(int a=0;a<2;++a)for(int b=0;b<2;++b){
     const double x=x0+a*hx,y=y0+b*hy;
     jets[a][b][0]=monomial(x,y,p,q);jets[a][b][1]=monomial(x,y,p,q,1,0);
     jets[a][b][2]=monomial(x,y,p,q,0,1);jets[a][b][3]=monomial(x,y,p,q,1,1);
    }
    for(auto u:{0.,.07,.25,.5,.79,1.})for(auto v:{0.,.11,.5,.93,1.}){
     auto r=log_bicubic_hermite(jets,hx,hy,u,v);double x=x0+u*hx,y=y0+v*hy;
     close(r.value,monomial(x,y,p,q),"Q3 value mismatch");
     close(r.dx,monomial(x,y,p,q,1,0),"Q3 physical x derivative mismatch");
     close(r.dy,monomial(x,y,p,q,0,1),"Q3 physical y derivative mismatch");
    }
   }
  // True extrema and zero derivatives are represented, not limited/clipped.
  double jets[2][2][4];
  for(int a=0;a<2;++a)for(int b=0;b<2;++b){double x=a-.5,y=b-.5;
   jets[a][b][0]=-x*x-y*y;jets[a][b][1]=-2*x;jets[a][b][2]=-2*y;jets[a][b][3]=0;}
  auto extremum=log_bicubic_hermite(jets,1,1,.5,.5);
  close(extremum.value,0,"extremum value");close(extremum.dx,0,"extremum dx");close(extremum.dy,0,"extremum dy");
  // A wrong mixed jet remains positive after exp but fails a direct value gate.
  jets[0][0][3]=10;auto bad=log_bicubic_hermite(jets,1,1,.25,.25);
  require(std::exp(bad.value)>0&&std::abs(std::expm1(bad.value-(-.125)))>1e-3,
          "inaccurate mixed jet escaped direct value gate");
  Opacity table;table.kind=OpacityKind::continuum_table;table.layout=OpacityLayout::log_bicubic_hermite;
  Kokkos::View<double*> x("x",3),y("y",3);
  Kokkos::View<double****,Kokkos::LayoutRight> j("jets",2,3,3,4);
  Kokkos::View<unsigned char**,Kokkos::LayoutRight> mask("mask",2,2);
  auto X=Kokkos::create_mirror_view(x),Y=Kokkos::create_mirror_view(y);
  auto J=Kokkos::create_mirror_view(j);auto M=Kokkos::create_mirror_view(mask);
  X(0)=-2;X(1)=-1;X(2)=.5;Y(0)=1;Y(1)=1.5;Y(2)=3;
  for(int m=0;m<2;++m)for(int a=0;a<3;++a)for(int b=0;b<3;++b){
   double u=X(a)+1,v=Y(b)-1.5;
   J(m,a,b,0)=m+.1*u*u*u*v*v*v-.2*u*u-.3*v*v;
   J(m,a,b,1)=.3*u*u*v*v*v-.4*u;
   J(m,a,b,2)=.3*u*u*u*v*v-.6*v;
   J(m,a,b,3)=.9*u*u*v*v;
  }
  Kokkos::deep_copy(x,X);Kokkos::deep_copy(y,Y);Kokkos::deep_copy(j,J);Kokkos::deep_copy(mask,1);
  table.logrho=x;table.logT=y;table.log_jets=j;table.valid_cell=mask;
  // Execute queries through a Kokkos kernel, using resident Views.
  Kokkos::View<double**> values("values",2,3);
  Kokkos::parallel_for("bicubic_query",2,KOKKOS_LAMBDA(int m){auto t=table;t.mean=OpacityMean(m);
   auto r=t.query(Kokkos::exp(-.7),Kokkos::exp(2.));
   values(m,0)=r.kappa;values(m,1)=r.dlogk_dlogrho;values(m,2)=r.dlogk_dlogT;});
  auto V=Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(),values);
  for(int m=0;m<2;++m){double u=.3,v=.5;
   close(std::log(V(m,0)),m+.1*u*u*u*v*v*v-.2*u*u-.3*v*v,"query mean");
   close(V(m,1),.3*u*u*v*v*v-.4*u,"query dx");close(V(m,2),.3*u*u*u*v*v-.6*v,"query dy");}
  // Entire nonuniform edge traces agree, including normal derivatives.
  for(int axis=0;axis<2;++axis)for(auto f:{0.,.13,.25,.5,.75,.91,1.}) {
   double left[2][2][4],right[2][2][4];
   for(int a=0;a<2;++a)for(int b=0;b<2;++b)for(int k=0;k<4;++k){
    left[a][b][k]=J(0,a,b,k);right[a][b][k]=J(0,a+(axis==0),b+(axis==1),k);}
   auto l=log_bicubic_hermite(left,X(1)-X(0),Y(1)-Y(0),axis==0?1:f,axis==0?f:1);
   auto r=log_bicubic_hermite(right,X(axis==0?2:1)-X(axis==0?1:0),Y(axis==1?2:1)-Y(axis==1?1:0),axis==0?0:f,axis==0?f:0);
   require(std::abs(l.value-r.value)<=5e-14,"C1 seam value");
   require(std::abs(l.dx-r.dx)<=5e-12*std::max({1.,std::abs(l.dx),std::abs(r.dx)}),"C1 seam dx");
   require(std::abs(l.dy-r.dy)<=5e-12*std::max({1.,std::abs(l.dy),std::abs(r.dy)}),"C1 seam dy");
  }
  require(table.query(std::exp(.5),std::exp(3.)).status==OpacityStatus::ok,"closed upper bound rejected");
  require(table.query(std::exp(.5)*(1+16*std::numeric_limits<double>::epsilon()),std::exp(3.)).status==OpacityStatus::out_of_domain,
          "outward upper excursion snapped");
  Kokkos::deep_copy(mask,0);M(0,0)=1;M(0,1)=0;M(1,0)=0;M(1,1)=0;Kokkos::deep_copy(mask,M);
  require(table.query(std::exp(-1),std::exp(1.5)).status==OpacityStatus::ok,"exact corner valid neighbor rejected");
  require(table.query(std::exp(-.9),std::exp(1.6)).status==OpacityStatus::invalid_cell,"invalid interior bridged");
  require(table.query(std::exp(-3),std::exp(1.2)).status==OpacityStatus::out_of_domain,"C1 extrapolation accepted");
  require(table.query(NAN,3).status==OpacityStatus::nonfinite,"C1 nonfinite accepted");
  Kokkos::deep_copy(mask,1);
  for(int m=0;m<2;++m)for(int a=0;a<3;++a)for(int b=0;b<3;++b)for(int k=0;k<4;++k)J(m,a,b,k)=k==0?-1000:0;
  Kokkos::deep_copy(j,J);require(table.query(1,std::exp(2.)).status==OpacityStatus::invalid,"C1 exponent underflow became vacuum");
  for(int m=0;m<2;++m)for(int a=0;a<3;++a)for(int b=0;b<3;++b)J(m,a,b,0)=1000;
  Kokkos::deep_copy(j,J);require(table.query(1,std::exp(2.)).status==OpacityStatus::nonfinite,"C1 exponent overflow accepted");
  table.layout=OpacityLayout(99);require(table.query(1,3).status==OpacityStatus::unavailable,"unknown layout accepted");
  std::cout<<"C1 opacity Q3, extrema, direct-error, seams, Kokkos query and masks passed\n";
 }catch(const std::exception &e){std::cerr<<e.what()<<'\n';result=1;}
 Kokkos::finalize();return result;
}
