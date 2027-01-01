// cal.py'nin kare() hesabı: nokta = toplam(agirlik * kemik) * dinlenme + ruzgar. Çıktı float32.
#include <cmath>
#include <thread>
#include <vector>
#include <algorithm>
#ifdef _WIN32
#define DISA extern "C" __declspec(dllexport)
#else
#define DISA extern "C" __attribute__((visibility("default")))
#endif
// X: n*3, I/W: satir*nb, satir = n (nokta basina) ya da n/K (tel basina); M: kemik*12; g: tel basina ruzgar ya da null
DISA void kemik(const float*X,const int*I,const float*W,const float*M,long long n,int K,int telbasi,int nb,const double*g,double t,float*O){
  int k=K>0?K:1; long long N=n/k;
  auto is=[=](long long a,long long b){ std::vector<double> u(k); for(int j=0;j<k;j++){ double v=k>1?(double)j/(k-1):0; u[j]=v*v; }
    float A[12];
    for(long long c=a;c<b;c++){ for(int j=0;j<k;j++){ long long p=c*k+j; if(j==0||!telbasi){ long long r=telbasi?c:p; const int*ii=I+r*nb; const float*ww=W+r*nb; for(int q=0;q<12;q++)A[q]=0; for(int e=0;e<nb;e++){ float w=ww[e]; if(w==0)continue; const float*m=M+12LL*ii[e]; for(int q=0;q<12;q++)A[q]+=m[q]*w; } }
        const float*x=X+3*p; float*o=O+3*p; for(int q=0;q<3;q++) o[q]=A[4*q]*x[0]+A[4*q+1]*x[1]+A[4*q+2]*x[2]+A[4*q+3]; }
      if(g){ float*o=O+3*c*k; double fz=o[0]*23.+o[2]*11., s=g[c]*(std::sin(t*2.1+fz)+.6*std::sin(t*3.7+fz*1.7+1)); for(int j=0;j<k;j++){ double d=s*u[j]; o[3*j]+=(float)d; o[3*j+1]+=(float)(d*.35); o[3*j+2]+=(float)(d*.1); } } } };
  int T=n<20000?1:(int)std::max(1u,std::min(8u,std::thread::hardware_concurrency())); if(T==1){ is(0,N); return; }
  std::vector<std::thread> th; for(int i=0;i<T;i++) th.emplace_back(is,N*i/T,N*(i+1)/T); for(auto&q:th) q.join(); }
template<class F> static void bol(long long n,long long az,F is){ int T=n<az?1:(int)std::max(1u,std::min(8u,std::thread::hardware_concurrency())); if(T==1){is(0,n);return;} std::vector<std::thread> th; for(int i=0;i<T;i++) th.emplace_back(is,n*i/T,n*(i+1)/T); for(auto&q:th) q.join(); }
// ribbons() sayisal kismi: a/size secilmis teller, t: nk adet 0..1; m 3x4 satir sirali; r yaricap (yerel), cikti teller*(nk-1)*2*9
DISA void serit(const float*P,const float*R,const int*a,const int*size,long long nt,const double*t,int nk,const double*m,double olcek,double kat,const double*eye,float*O){
  bol(nt,256,[=](long long b,long long s){ std::vector<double> p(3*nk),w(nk),l(3*nk),q(3*nk);
    for(long long c=b;c<s;c++){ int n=size[c]; const float*B=P+3LL*a[c];
      auto nok=[&](int k,double*o){ k=std::max(0,std::min(k,n-1)); const float*x=B+3*k; for(int j=0;j<3;j++) o[j]=m[4*j]*x[0]+m[4*j+1]*x[1]+m[4*j+2]*x[2]+m[4*j+3]; };
      for(int j=0;j<nk;j++){ double at=t[j]*(n-1); int i=std::min((int)at,std::max(n-2,0)); double u=(float)(at-i),q0[3],q1[3],q2[3],q3[3]; nok(i-1,q0);nok(i,q1);nok(i+1,q2);nok(i+2,q3);
        w[j]=(R[a[c]+i]*(1-u)+R[a[c]+std::min(i+1,n-1)]*u)*olcek*kat;
        for(int d=0;d<3;d++) p[3*j+d]=.5*(2*q1[d]+(q2[d]-q0[d])*u+(2*q0[d]-5*q1[d]+4*q2[d]-q3[d])*u*u+(3*q1[d]-q0[d]-3*q2[d]+q3[d])*u*u*u); }
      for(int j=0;j<nk;j++){ int i0=std::max(j-1,0),i1=std::min(j+1,nk-1); double A[3],E[3],C[3]; for(int d=0;d<3;d++){A[d]=p[3*i1+d]-p[3*i0+d];E[d]=p[3*j+d]-eye[d];} C[0]=A[1]*E[2]-A[2]*E[1];C[1]=A[2]*E[0]-A[0]*E[2];C[2]=A[0]*E[1]-A[1]*E[0];
        double k=w[j]/std::max(std::sqrt(C[0]*C[0]+C[1]*C[1]+C[2]*C[2]),1e-12); for(int d=0;d<3;d++){l[3*j+d]=p[3*j+d]-C[d]*k;q[3*j+d]=p[3*j+d]+C[d]*k;} }
      float*o=O+c*(nk-1)*18; for(int j=0;j<nk-1;j++){ const double*v[6]={&l[3*j],&q[3*j],&q[3*j+3],&l[3*j],&q[3*j+3],&l[3*j+3]}; for(int e=0;e<6;e++)for(int d=0;d<3;d++)*o++=(float)v[e][d]; } } }); }
// kose -> dunya yeri -> ucgen kosesi dizisi
DISA void ucgen(const float*co,const int*ix,long long n,const float*m,float*O){ bol(n,60000,[=](long long b,long long s){ for(long long i=b;i<s;i++){ const float*x=co+3LL*ix[i]; for(int j=0;j<3;j++) O[3*i+j]=m[4*j]*x[0]+m[4*j+1]*x[1]+m[4*j+2]*x[2]+m[4*j+3]; } }); }
#include <atomic>
// iki dizi e'den cok ayriliyor mu (ilk farkta durur)
DISA int oynadi(const float*A,const float*B,long long n,float e){ std::atomic<int> v{0}; auto*V=&v; bol(n,200000,[=](long long b,long long s){ for(long long i=b;i<s;i+=4096){ if(V->load(std::memory_order_relaxed))return; float k=0; long long u=std::min(i+4096,s); for(long long j=i;j<u;j++) k=std::max(k,std::fabs(A[j]-B[j])); if(k>e) V->store(1); } }); return v.load(); }
