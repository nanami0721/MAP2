#include "mhd/numerics.hpp"
#include <iostream>
#include <iomanip>
using namespace map;
using namespace map::mhd;
int main(int argc,char**argv) {
 MPI_Init(&argc,&argv); Kokkos::initialize(argc,argv); int bad=0;
 {
  constexpr int n=8; const double g=5./3.;
  MPack p({Block{}},n,n,true);
  for(auto view:{p.q,p.sx,p.sy,p.fx,p.fy,p.ctx,p.cty})Kokkos::deep_copy(view,0.);
  // Smooth, discontinuous, supersonic and near-floor legal states are all
  // recovered and limited by production kernels, including halo cells.
  for(int mode=0;mode<5;++mode) {
   auto u=Kokkos::create_mirror_view(p.u[0]);auto bx=Kokkos::create_mirror(p.bx[0]);auto by=Kokkos::create_mirror_view(p.by[0]);
   Kokkos::deep_copy(bx,.125);Kokkos::deep_copy(by,-.25);
   for(int j=-NG;j<n+NG;++j)for(int i=-NG;i<n+NG;++i){
    Q q; q[0]=mode==3?2e-12:1.+.01*i; q[4]=mode==3?2e-12:1.+.02*j;
    q[1]=mode==2?30.:(mode==4?-30.:(mode==1?(i<4?.2:-.3):.2+.01*i)); q[2]=mode==2?25.:(mode==4?-25.:.1+.01*j);q[3]=-.2;q[5]=.125;q[6]=-.25;q[7]=.3;
    if(mode==1){q[0]=i<4?1.:.125;q[4]=i<4?1.:.1;}
    Q c=conserved(q,g);for(int v=0;v<NU;++v)u(0,v,0,j+NG,i+NG)=c[v<5?v:7];
   }
   Kokkos::deep_copy(p.u[0],u);Kokkos::deep_copy(p.bx[0],bx);Kokkos::deep_copy(p.by[0],by);
   reconstruct(p,0,n,n,g,false);
   // Deliberately force a reconstructed pressure below the legal threshold;
   // the production face kernel must restore both cell averages.
   auto qb=Kokkos::create_mirror(p.q);Kokkos::deep_copy(qb,p.q);
   auto sb=Kokkos::create_mirror(p.sx);Kokkos::deep_copy(sb,p.sx);
   for(int scenario=0;scenario<6;++scenario){
    Kokkos::deep_copy(p.q,qb);Kokkos::deep_copy(p.sx,sb);Kokkos::deep_copy(p.bx[0],bx);
    if(scenario==1){auto s=Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{},p.sx);s(0,4,0,NG+3,NG+3)=-1e6;Kokkos::deep_copy(p.sx,s);}
    if(scenario==2){auto b=Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{},p.bx[0]);b(0,0,0,NG+3,NG+4)=mode==4?std::numeric_limits<double>::infinity():std::numeric_limits<double>::quiet_NaN();Kokkos::deep_copy(p.bx[0],b);}
    if(scenario>=3){auto h=Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{},p.q);
     h(0,scenario==3?4:(scenario==4?5:1),0,NG+3,NG+3)=scenario==3?-1.:(scenario==4?std::numeric_limits<double>::quiet_NaN():1e300);Kokkos::deep_copy(p.q,h);}
    Kokkos::View<long long*> flags("flags",2);Kokkos::deep_copy(flags,0LL);
    face_flux<0>(p,0,n,n,g,flags,true);
    auto xf=Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{},flags);
    if(scenario==4 && (xf(0)==0 || xf(1)!=0))++bad;
    std::cout<<"xflags "<<mode<<" "<<scenario<<" "<<xf(0)<<" "<<xf(1)<<"\n";
    face_flux<1>(p,0,n,n,g,flags,true);
    auto fl=Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{},flags);
    if(scenario==1 && fl(0)==0)++bad;
    if((scenario==2 || scenario==3 || scenario==4 || scenario==5) && fl(1)==0)++bad;
    if(scenario==0 && mode!=3 && (fl(0)||fl(1)))++bad;
    std::cout<<"input mode="<<mode<<" rho="<<(mode==3?2e-12:1.)<<" p="<<(mode==3?2e-12:1.)<<" vx="<<(mode==2?30.:(mode==4?-30.:.2))<<" vy="<<(mode==2?25.:(mode==4?-25.:.1))<<" gamma="<<g<<" first=false override_sx_p="<<(scenario==1?-1e6:0.)<<" normal_B_nan="<<(scenario==2 && mode!=4)<<" normal_B_inf="<<(scenario==2 && mode==4)<<" cell_p_negative="<<(scenario==3)<<" cell_Bx_nan="<<(scenario==4)<<" cell_vx_overflow="<<(scenario==5)<<"\n";
    std::cout<<"case "<<mode<<" "<<scenario<<" flags "<<fl(0)<<" "<<fl(1)<<"\n";
    // Full deterministic kernel outputs support baseline/candidate exact diff.
    for(auto view:{p.q,p.sx,p.sy,p.fx,p.fy,p.ctx,p.cty}){
     auto h=Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{},view);
     for(size_t k=0;k<h.size();++k)std::cout<<std::hexfloat<<h.data()[k]<<"\n";
    }
   }
  }
 }
 std::cout<<"bad="<<bad<<"\n";Kokkos::finalize();MPI_Finalize();return bad?1:0;
}
