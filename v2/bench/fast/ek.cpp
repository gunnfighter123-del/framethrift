// vis: kose normalleri + seyrek carpim + dogrudan ucgen
#include "kemik.cpp"
#include <mutex>
// kafes normalleri (acı agirlikli), ps: yuz baslari (np+1), pv: koseler
DISA void normal(const float*co,long long n,const int*ps,const int*pv,long long np,float*N){ std::vector<double> A(3*n,0.);
  for(long long f=0;f<np;f++){ int b=ps[f],k=ps[f+1]-b; double m[3]={0,0,0}; const int*v=pv+b;
    for(int i=0;i<k;i++){ const float*p=co+3LL*v[i],*q=co+3LL*v[(i+1)%k]; m[0]+=(double)(p[1]-q[1])*(p[2]+q[2]); m[1]+=(double)(p[2]-q[2])*(p[0]+q[0]); m[2]+=(double)(p[0]-q[0])*(p[1]+q[1]); }
    double l=std::sqrt(m[0]*m[0]+m[1]*m[1]+m[2]*m[2]); if(l<1e-30)continue; for(int d=0;d<3;d++)m[d]/=l;
    for(int i=0;i<k;i++){ const float*o=co+3LL*v[i],*p=co+3LL*v[(i+k-1)%k],*q=co+3LL*v[(i+1)%k]; double a[3],e[3],la=0,le=0,s=0; for(int d=0;d<3;d++){a[d]=p[d]-o[d];e[d]=q[d]-o[d];la+=a[d]*a[d];le+=e[d]*e[d];s+=a[d]*e[d];}
      double w=std::acos(std::max(-1.,std::min(1.,s/std::max(std::sqrt(la*le),1e-30)))); for(int d=0;d<3;d++)A[3LL*v[i]+d]+=m[d]*w; } }
  for(long long i=0;i<n;i++){ double l=std::sqrt(A[3*i]*A[3*i]+A[3*i+1]*A[3*i+1]+A[3*i+2]*A[3*i+2]); for(int d=0;d<3;d++)N[3*i+d]=l>0?(float)(A[3*i+d]/l):0; } }
DISA void seyrek(const int*rs,const int*ci,const float*w,long long n,const float*x,float*O){ bol(n,3000,[=](long long b,long long s){ for(long long i=b;i<s;i++){ const float*c=x+3LL*ci[rs[i]]; double a=0,e=0,g=0; for(int j=rs[i];j<rs[i+1];j++){ const float*p=x+3LL*ci[j]; double k=w[j]; a+=k*(p[0]-c[0]); e+=k*(p[1]-c[1]); g+=k*(p[2]-c[2]); } O[3*i]=(float)(c[0]+a);O[3*i+1]=(float)(c[1]+e);O[3*i+2]=(float)(c[2]+g);} }); }
