#include "AcousticFeatures.h"
#include <iostream>
#include <iomanip>
#include <utility>
using Region=std::pair<double,double>;
using Regions=std::vector<Region>;
static Regions regions(const std::vector<bool>& mask,double dur,int minimum){
 Regions out;int count=0;double start=0,end=-1;
 auto flush=[&]{if(count>=minimum)out.emplace_back(start,end);};
 for(size_t i=0;i<mask.size();++i)if(mask[i]){
 double t=i*.05;if(t>end+1e-8){flush();start=t;count=0;}end=std::min(dur,t+.2);++count;
 }flush();return out;
}
int main(){
 int sr;size_t samples;if(!(std::cin>>sr>>samples)||sr<=0||samples==0)return 2;
 std::vector<double>x(samples);for(auto&v:x)if(!(std::cin>>v)||!std::isfinite(v))return 2;
 auto f=bassbeta::extract(x,sr);int n=int(f.windows.size());if(!n)return 2;
 auto cl=[](double x){return std::clamp(x,0.,1.);};
 std::vector<double> base(n),ptt(n),prox(n),score(n);
 std::vector<bool>a(n),b(n),beta(n),stableMask(n);
 int ca=0,cb=0,ra=0,rb=0,ma=0,mb=0;
 for(int i=0;i<n;++i){
 auto v=f.windows[i],u=f.windows[std::max(0,i-1)];
 double center=i*.05+.1,dist=10;bool gap=true;
 for(double t:f.attacks){dist=std::min(dist,std::abs(center-t));if(center>=t-.025&&center<t+.075)gap=false;}
 a[i]=v.active&&v.yin&&v.ac>=.6&&v.agree<100&&v.low>=.55&&v.decay<9&&!v.sweep;b[i]=a[i]&&gap;
 ca+=a[i];cb+=b[i];ra=a[i]?ra+1:0;rb=b[i]?rb+1:0;ma=std::max(ma,ra);mb=std::max(mb,rb);
 base[i]=(.30*cl(v.ac)+.20*v.yin+.20*std::exp(-v.agree/200)+.15*cl(v.low)+.15*cl(1-std::max(0.,v.decay)/18))*v.active;
 ptt[i]=cl((v.decay-u.decay)/5)*cl((v.ac-u.ac)/.1)*cl(-1200*std::log2(v.f/u.f)/100);prox[i]=std::exp(-dist/.08);
 }
 bool stable=(double(ca)/n>=.15&&ma>=3)||(f.attacks.size()>=3&&double(cb)/n>=.025&&mb>=2);
 for(int i=0;i<n;++i){int l=std::max(0,i-2),r=std::min(n,i+3);
 score[i]=f.windows[i].active?cl(.65*base[i]+.35*std::accumulate(base.begin()+l,base.begin()+r,0.)/(r-l)-.18*ptt[i]-.12*prox[i]):0;
 beta[i]=score[i]>=.68;stableMask[i]=stable&&(a[i]||b[i]);}
 auto rs=regions(stableMask,f.duration,1),re=regions(beta,f.duration,2);
 std::cout<<std::setprecision(17)<<"windows "<<n<<" stable "<<stable<<" beta "<<!re.empty()<<"\n";
 for(auto p:rs)std::cout<<"stable_region "<<p.first<<" "<<p.second<<"\n";
 for(auto p:re)std::cout<<"beta_region "<<p.first<<" "<<p.second<<"\n";
 for(int i=0;i<n;++i){auto v=f.windows[i];std::cout<<"window "<<i<<" "<<v.f<<" "<<v.ac<<" "<<v.agree<<" "<<v.low<<" "<<v.decay<<" "<<v.active<<" "<<v.yin<<" "<<v.sweep<<" "<<a[i]<<" "<<b[i]<<" "<<score[i]<<"\n";}
}
