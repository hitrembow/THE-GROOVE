#include "OffgridEngine.h"
#include <iostream>
#include <cmath>
#include <algorithm>
using namespace groove;
int main(){uint32_t n=0,sr=0;
while(std::cin.read((char*)&n,4)&&std::cin.read((char*)&sr,4)){
 Audio a(2,std::vector<float>(n));std::array<Audio,6> target;for(auto& t:target)t=a;
 for(auto& c:a)if(!std::cin.read((char*)c.data(),4*n))return 3;
 for(auto& t:target)for(auto& c:t)if(!std::cin.read((char*)c.data(),4*n))return 3;
 auto r=groupVisibleStems(a,sr,128,separateExperimental(a,sr,{},true,55,true));auto hits=isolatedHits(r);
 Settings s;s.bpm=128;s.strength=0;s.removeAmount=1;
 std::cout<<"[";
 for(int k:{3,4}){
  auto inst=k==3?Instrument::Clap:Instrument::HandDrum;
  Settings q=s;q.removed[size_t(inst)]=true;
  if(k==3){q.removeClap=true;q.removed[size_t(Instrument::ClapGhost)]=true;}
  auto prec=renderIsolated(a,r,hits,sr,q);q.deepRemove[size_t(inst)]=true;q.protectOthers=false;if(k==3)q.deepRemove[size_t(Instrument::ClapGhost)]=true;
  auto deep=renderIsolated(a,r,hits,sr,q);
  // Least squares fit to known target and other sources. Global coefficients
  // are diagnostics of average behaviour, not perfect perceptual separation.
  double tt=0,oo=0,to=0;for(size_t c=0;c<a.size();++c)for(size_t j=0;j<n;++j){double t=target[k][c][j],o=a[c][j]-t;tt+=t*t;oo+=o*o;to+=t*o;}
  if(k==4)std::cout<<",";
  std::cout<<"{\"present\":"<<(tt>1e-8&&oo>1e-8)<<",\"metrics\":[";
  int m=0;for(auto* x:{&prec,&deep}){double ty=0,oy=0,e=0;for(size_t c=0;c<a.size();++c)for(size_t j=0;j<n;++j){double t=target[k][c][j],o=a[c][j]-t,y=(*x)[c][j];ty+=t*y;oy+=o*y;e+=(y-o)*(y-o);}
    double det=tt*oo-to*to;double alpha=det>1e-20?(ty*oo-oy*to)/det:0,beta=det>1e-20?(oy*tt-ty*to)/det:0;
    if(m++)std::cout<<",";std::cout<<"["<<alpha<<","<<beta<<","<<10*std::log10((oo+1e-18)/(e+1e-18))<<"]";}
  std::cout<<"]}";
 }
 std::cout<<"]"<<std::endl;
}}
