#pragma once
#include <algorithm>
#include <cmath>
#include <complex>
#include <numeric>
#include <vector>
#include <stdexcept>
namespace bassbeta {
constexpr double pi=3.14159265358979323846;
struct Window { double f,ac,agree,low,decay; bool active,yin,sweep; };
struct Features {std::vector<Window> windows; std::vector<double> attacks; double duration=0;};
inline double i0(double x){double t=1,s=1;for(int k=1;k<40;++k){t*=x*x/(4.*k*k);s+=t;if(t<1e-16*s)break;}return s;}
inline std::vector<double> resample(const std::vector<double>& x,int sr){
 if(sr<=0)throw std::invalid_argument("sample rate");
 int g=std::gcd(sr,12000),u=12000/g,d=sr/g;if(u==d)return x;
 int m=std::max(u,d),h=10*m;std::vector<double> f(2*h+1);double sum=0;
 for(int k=-h;k<=h;++k){double z=double(k)/m;double v=(k?std::sin(pi*z)/(pi*z):1.)/m*i0(5*std::sqrt(std::max(0.,1.-double(k)*k/(double(h)*h))))/i0(5);f[k+h]=v;sum+=v;}
 for(auto&v:f)v*=u/sum;
 std::vector<double> y((x.size()*u+d-1)/d);
 for(size_t j=0;j<y.size();++j){long long t=static_cast<long long>(j)*d;long long lo=std::max(0LL,(t-h+u-1)/u),hi=std::min(static_cast<long long>(x.size())-1,(t+h)/u);for(long long k=lo;k<=hi;++k)y[j]+=x[k]*f[t-k*u+h];}return y;
}
inline void fft(std::vector<std::complex<double>>& a){size_t n=a.size();for(size_t i=1,j=0;i<n;++i){size_t b=n>>1;for(;j&b;b>>=1)j^=b;j^=b;if(i<j)std::swap(a[i],a[j]);}for(size_t l=2;l<=n;l*=2){auto z=std::polar(1.,-2*pi/l);for(size_t i=0;i<n;i+=l){std::complex<double>w=1;for(size_t j=0;j<l/2;++j){auto u=a[i+j],v=a[i+j+l/2]*w;a[i+j]=u+v;a[i+j+l/2]=u-v;w*=z;}}}}
inline Features extract(const std::vector<double>& mono,int sr){
 auto x=resample(mono,sr);Features out;out.duration=double(mono.size())/sr;if(x.size()<2400)return out;
 size_t n=1+(x.size()-2400)/600;std::vector<double> rms(n);std::vector<bool> voiced(n);out.windows.resize(n);
 for(size_t i=0;i<n;++i){auto p=x.data()+i*600;double mean=std::accumulate(p,p+2400,0.)/2400;double w[2400],energy=0,first=0,last=0;for(int j=0;j<2400;++j){w[j]=p[j]-mean;energy+=w[j]*w[j];rms[i]+=p[j]*p[j];if(j<600)first+=w[j]*w[j];if(j>=1800)last+=w[j]*w[j];}rms[i]=std::sqrt(rms[i]/2400);
 double best=-1;int lag=24;for(int k=24;k<=400;++k){double a=0;for(int j=0;j<2400-k;++j)a+=w[j]*w[j+k];a/=std::max(energy,1e-20);if(a>best){best=a;lag=k;}}
 double cm[401]={},sum=0;for(int k=1;k<=400;++k){double d=0;for(int j=0;j<2000;++j){double v=p[j]-p[j+k];d+=v*v;}sum+=d;cm[k]=d*k/std::max(sum,1e-20);}
 int k=24;for(int j=25;j<=400;++j)if(cm[j]<cm[k])k=j;for(int j=24;j<400;++j){if(cm[j]<.15&&cm[j]<cm[j-1]&&cm[j]<=cm[j+1]){int e=j;while(e<400&&cm[e+1]==cm[j])++e;if(e<400&&cm[e]>cm[e+1])continue;if(e<400){k=(j+e)/2;break;}}}
 double f=12000./k;voiced[i]=cm[k]<.15;std::vector<std::complex<double>> a(8192);for(int j=0;j<2400;++j)a[j]=w[j]*(.5-.5*std::cos(2*pi*j/2399));fft(a);double low=0,total=0;for(int j=0;j<=4096;++j){double v=std::norm(a[j]),hz=j*12000./8192;total+=v;if(hz>=20&&hz<200)low+=v;}
 out.windows[i]={f,best,std::abs(1200*std::log2((12000./lag)/f)),low/std::max(total,1e-20),20*std::log10((std::sqrt(first/600)+1e-10)/(std::sqrt(last/600)+1e-10)),false,false,i>0&&voiced[i]&&voiced[i-1]&&1200*std::log2(out.windows[i-1].f/f)>250};}
 double mx=*std::max_element(rms.begin(),rms.end());for(size_t i=0;i<n;++i){out.windows[i].active=rms[i]>.1*mx;out.windows[i].yin=voiced[i]&&out.windows[i].active;}
 std::vector<double> e(x.size()/120),flux(e.size());for(size_t i=0;i<e.size();++i){for(int j=0;j<120;++j)e[i]+=x[i*120+j]*x[i*120+j];e[i]=std::sqrt(e[i]/120);if(i)flux[i]=std::max(0.,std::log(e[i]+1e-6)-std::log(e[i-1]+1e-6));}
 if(e.empty()) { return out; }
 auto sorted=flux;std::sort(sorted.begin(),sorted.end());double q=.9*(sorted.size()-1);size_t l=q;double threshold=std::max(.5,sorted[l]+(q-l)*(sorted[std::min(l+1,sorted.size()-1)]-sorted[l]));std::vector<int> peaks;for(int i=1;i+1<int(flux.size());++i)if(flux[i]>=threshold&&flux[i]>flux[i-1]&&flux[i]>=flux[i+1]){int j=i;while(j+1<int(flux.size())&&flux[j+1]==flux[i])++j;if(j+1<int(flux.size())&&flux[j]>flux[j+1])peaks.push_back((i+j)/2);i=j;}
 std::sort(peaks.begin(),peaks.end(),[&](int a,int b){return flux[a]==flux[b]?a>b:flux[a]>flux[b];});std::vector<int> kept;for(int p:peaks)if(std::none_of(kept.begin(),kept.end(),[&](int k){return std::abs(p-k)<20;}))kept.push_back(p);std::sort(kept.begin(),kept.end());double em=*std::max_element(e.begin(),e.end());for(int p:kept)if(e[p]>.1*em)out.attacks.push_back(p*.01);return out;
}
}
