#pragma once
// Test-only scalar reference, preserving AMRVAC's EL/ER and ELC/ERC ordering.
// Kept separate from production contact_upwind/uct_contact helpers.
inline double contact_reference(const double *xf, const double *yf,
    const double *vx, const double *vy, const double *cc) {
  double f = .25 * (yf[0] + yf[1] + xf[0] + xf[1]);
  for (int d = 0; d < 2; ++d) {
    double el[2], er[2];
    for (int a = 0; a < 2; ++a) {
      el[a] = (d == 0 ? yf[a] : xf[a]) - cc[d == 0 ? a : 2*a];
      er[a] = (d == 0 ? yf[a] : xf[a]) - cc[d == 0 ? a+2 : 2*a+1];
    }
    const double *vn = d == 0 ? vx : vy;
    double lc, rc;
    if (vn[0] > 0) lc = el[0];
    else if (vn[0] < 0) lc = el[1];
    else lc = .5 * (el[0]+el[1]);
    if (vn[1] > 0) rc = er[0];
    else if (vn[1] < 0) rc = er[1];
    else rc = .5 * (er[0]+er[1]);
    f += .25 * (lc+rc);
  }
  return f;
}
inline int contact_formula_test(int rank) {
  constexpr int cases = 81 * 17;
  // Generate once on host and upload: comparing independently evaluated
  // large-phase sin/cos on host/device would test transcendental/FMA inputs,
  // rather than the contact formula on identical data.
  Kokkos::View<double **> input("contact_formula_inputs",cases,12);
  auto in=Kokkos::create_mirror_view(input);
  for(int n=0;n<cases;++n) {
    int code=n%81;
    for(int k=0;k<4;++k) {
      in(n,4+k)=(code%3-1)*(.13+.017*(n%17)+.31*k);code/=3;
      in(n,8+k)=std::sin(.37*n+.83*k)*(.1+k);
    }
    for(int k=0;k<2;++k) {
      in(n,k)=std::cos(.29*n+.41*k)*(1.7-k);
      in(n,2+k)=std::sin(.19*n+.71*k)*(.3+2*k);
    }
  }
  Kokkos::deep_copy(input,in);
  Kokkos::View<double **> out("contact_formula_results", cases, 4);
  Kokkos::parallel_for("contact_formula_device", cases, KOKKOS_LAMBDA(int n) {
    double vx[2], vy[2], xf[2], yf[2], cc[4];
    for(int k=0;k<2;++k){xf[k]=input(n,k);yf[k]=input(n,2+k);
      vx[k]=input(n,4+k);vy[k]=input(n,6+k);}
    for(int k=0;k<4;++k)cc[k]=input(n,8+k);
    out(n,0)=uct_contact(xf,yf,vx,vy,cc);
    // transpose x/y: pseudoscalar Ez reverses; cells SE and NW exchange.
    double tx[2]={-yf[0],-yf[1]},ty[2]={-xf[0],-xf[1]},
      tc[4]={-cc[0],-cc[2],-cc[1],-cc[3]};
    out(n,1)=uct_contact(tx,ty,vy,vx,tc);
    for(int k=0;k<2;++k) {xf[k]=-xf[k];yf[k]=-yf[k];}
    for(int k=0;k<4;++k) cc[k]=-cc[k];
    out(n,2)=uct_contact(xf,yf,vx,vy,cc);
    // One-dimensional x/y reduction to the actual asymmetric HLLE flux.
    int d=n%2;
    Q l,r;
    l[0]=.7+.01*(n%13);r[0]=.3+.02*(n%7);
    l[4]=.2+.01*(n%11);r[4]=.4+.03*(n%5);
    for(int a=0;a<3;++a) {
      l[1+a]=.1*(a+1)+.03*(n%19);r[1+a]=-.2*(a+1)+.02*(n%23);
      l[5+a]=.3*(a+1);r[5+a]=-.13*(a+1);
    }
    if(n%5==0) {l[1+d]+=10;r[1+d]+=12;}
    if(n%5==1) {l[1+d]-=10;r[1+d]-=12;}
    r[5+d]=l[5+d];
    double e=(d==0 ? -1:1)*hll(l,r,d,5./3)[d==0 ? 6:5];
    double cl=l[2]*l[5]-l[1]*l[6],cr=r[2]*r[5]-r[1]*r[6];
    double xx[2], yy[2], ax[2],ay[2],c[4];
    if(d==0) {
      xx[0]=xx[1]=e;yy[0]=cl;yy[1]=cr;
      ax[0]=ax[1]=.5*(l[1]+r[1]);ay[0]=l[2];ay[1]=r[2];
      c[0]=c[2]=cl;c[1]=c[3]=cr;
    } else {
      yy[0]=yy[1]=e;xx[0]=cl;xx[1]=cr;
      ay[0]=ay[1]=.5*(l[2]+r[2]);ax[0]=l[1];ax[1]=r[1];
      c[0]=c[1]=cl;c[2]=c[3]=cr;
    }
    out(n,3)=absd(uct_contact(xx,yy,ax,ay,c)-e)/maxd(1.,absd(e));
  });
  auto h=Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{},out);
  double error=0,sym=0,one=0;
  for(int n=0;n<cases;++n) {
    double vx[2],vy[2],xf[2],yf[2],cc[4];
    for(int k=0;k<2;++k){xf[k]=in(n,k);yf[k]=in(n,2+k);
      vx[k]=in(n,4+k);vy[k]=in(n,6+k);}
    for(int k=0;k<4;++k)cc[k]=in(n,8+k);
    double ref=contact_reference(xf,yf,vx,vy,cc);
    error=std::max(error,std::abs(ref-h(n,0))/std::max(1.,std::abs(ref)));
    sym=std::max(sym,std::max(std::abs(h(n,0)+h(n,1)),std::abs(h(n,0)+h(n,2)))/std::max(1.,std::abs(h(n,0))));
    one=std::max(one,h(n,3));
  }
  if(rank==0) std::cout<<std::setprecision(17)<<"CONTACT_FORMULA cases="<<cases<<" oracle="<<error<<" symmetry="<<sym<<" hlle_1d="<<one<<"\n";
  return std::max(error,std::max(sym,one))>=5e-14;
}
inline int contact_dump_test(int rank) {
  int nx=5,ny=4;
  MPack p({Block{}},nx,ny,true);
  auto q=Kokkos::create_mirror_view(p.q),x=Kokkos::create_mirror_view(p.ctx),y=Kokkos::create_mirror_view(p.cty);
  Kokkos::deep_copy(p.q,NAN);Kokkos::deep_copy(p.ctx,NAN);Kokkos::deep_copy(p.cty,NAN);
  for(int j=-1;j<=ny;++j)for(int i=-1;i<=nx;++i)for(int v=0;v<NQ;++v)
    q(0,v,0,j+NG,i+NG)=std::sin(.37*i+.61*j+.19*v)+.2*v;
  for(int j=-1;j<=ny;++j)for(int i=0;i<=nx;++i) {
    x(0,0,0,j+1,i+1)=std::cos(.29*i+.73*j);
    x(0,1,0,j+1,i+1)=((i+2*j+30)%3-1)*(.2+.07*i+.11*(j+1));
  }
  for(int j=0;j<=ny;++j)for(int i=-1;i<=nx;++i) {
    y(0,0,0,j+1,i+1)=std::sin(.53*i+.31*j);
    y(0,1,0,j+1,i+1)=((2*i+j+30)%3-1)*(.4+.13*(i+1)+.03*j);
  }
  Kokkos::deep_copy(p.q,q);Kokkos::deep_copy(p.ctx,x);Kokkos::deep_copy(p.cty,y);
  Kokkos::View<long long*> flags("contact_dump_flags",2);Kokkos::deep_copy(flags,0LL);
  contact_emf(p,nx,ny,flags);
  auto e=Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{},p.ez);
  auto bad=Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{},flags);
  double error=0;
  if(rank==0)std::cout<<"i,j,xf_s,xf_n,yf_w,yf_e,vx_s,vx_n,vy_w,vy_e,c_sw,c_se,c_nw,c_ne,ez\n"<<std::setprecision(17);
  for(int j=0;j<=ny;++j)for(int i=0;i<=nx;++i){
    double xf[2]={x(0,0,0,j,i+1),x(0,0,0,j+1,i+1)},yf[2]={y(0,0,0,j+1,i),y(0,0,0,j+1,i+1)},
      vx[2]={x(0,1,0,j,i+1),x(0,1,0,j+1,i+1)},vy[2]={y(0,1,0,j+1,i),y(0,1,0,j+1,i+1)},cc[4];
    for(int k=0;k<4;++k){int ic=i-1+k%2+NG,jc=j-1+k/2+NG;cc[k]=q(0,2,0,jc,ic)*q(0,5,0,jc,ic)-q(0,1,0,jc,ic)*q(0,6,0,jc,ic);}
    double ez=e(0,0,0,j,i),ref=contact_reference(xf,yf,vx,vy,cc);
    error=std::max(error,std::abs(ez-ref)/std::max(1.,std::abs(ref)));
    if(rank==0){std::cout<<i<<","<<j;for(auto a:{xf,yf,vx,vy,cc}){int count=a==cc?4:2;for(int k=0;k<count;++k)std::cout<<","<<a[k];}std::cout<<","<<ez<<"\n";}
  }
  return bad(1)||error>=5e-14;
}
// Actual production reconstruction and face_flux cover all transverse layers.
// Export actual faces and cell Ez for a wholly separate host-side audit.
inline int contact_face_dump_test(int rank) {
  Config c;c.physics="ideal_mhd";c.ct="uct_contact";
  c.problem="alfven";c.wave_direction="diagonal";
  c.nx=c.ny=8;c.bx=c.by=4;c.packs=2;
  MMesh m(c);initialize(m);Exchange halo(m,true),shared(m,false);halo.fill(0);
  Kokkos::View<long long*>flags("contact_face_flags",2);Kokkos::deep_copy(flags,0LL);
  for(auto &p:m.packs){reconstruct(p,0,c.bx,c.by,c.gamma,false);
    face_flux<0>(p,0,c.bx,c.by,c.gamma,flags,true);
    face_flux<1>(p,0,c.bx,c.by,c.gamma,flags,true);
    contact_emf(p,c.bx,c.by,flags);
  }
  auto bad=Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{},flags);
  double error=0;
  if(rank==0)std::cout<<"rank,block,i,j,xf_s,xf_n,yf_w,yf_e,vx_s,vx_n,vy_w,vy_e,c_sw,c_se,c_nw,c_ne,ez\n"<<std::setprecision(17);
  // Only root writes; MPI2 independent field tests cover remote data consistency.
  for(auto &p:m.packs){
    auto q=Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{},p.q),
      x=Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{},p.ctx),
      y=Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{},p.cty),
      e=Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{},p.ez);
    for(size_t b=0;b<p.blocks.size();++b)for(int j=0;j<=c.by;++j)for(int i=0;i<=c.bx;++i){
      double xf[2]={x(b,0,0,j,i+1),x(b,0,0,j+1,i+1)},yf[2]={y(b,0,0,j+1,i),y(b,0,0,j+1,i+1)},
        vx[2]={x(b,1,0,j,i+1),x(b,1,0,j+1,i+1)},vy[2]={y(b,1,0,j+1,i),y(b,1,0,j+1,i+1)},cc[4];
      for(int k=0;k<4;++k){int ic=i-1+k%2+NG,jc=j-1+k/2+NG;cc[k]=q(b,2,0,jc,ic)*q(b,5,0,jc,ic)-q(b,1,0,jc,ic)*q(b,6,0,jc,ic);}
      double ez=e(b,0,0,j,i),ref=contact_reference(xf,yf,vx,vy,cc);
      if(!std::isfinite(ez)||!std::isfinite(ref))return 1;
      error=std::max(error,std::abs(ez-ref)/std::max(1.,std::abs(ref)));
      if(rank==0){std::cout<<rank<<","<<p.blocks[b].id<<","<<i<<","<<j;for(auto a:{xf,yf,vx,vy,cc}){int count=a==cc?4:2;for(int k=0;k<count;++k)std::cout<<","<<a[k];}std::cout<<","<<ez<<"\n";}
    }
  }
  shared.fill(0);
  return bad(1)||error>=5e-14;
}
