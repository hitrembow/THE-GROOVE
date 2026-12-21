#include "OffgridEngine.h"
#include "DrumEngine.h"
#include <iostream>
#include <iomanip>
#include <cmath>
#include <cstdint>
#include <algorithm>
#include <chrono>
using namespace groove;
double energy(const Audio&a){double e=0;for(auto&c:a)for(float v:c)e+=double(v)*v;return e;}
double error(const Audio&a,const Audio&b){double e=0;for(size_t c=0;c<a.size();++c)for(size_t j=0;j<a[c].size();++j){double d=double(a[c][j])-b[c][j];e+=d*d;}return e;}
double corr(const Audio&a){double e=0,l=0,r=0;for(size_t j=0;j<a[0].size();++j){double x=a[0][j],y=a[1][j];e+=x*y;l+=x*x;r+=y*y;}return e/std::sqrt(std::max(l*r,1e-30));}
int main(int argc,char**argv){
 int mode=argc>1?std::atoi(argv[1]):0;uint32_t n=0,sr=0;double bpm=128;std::cout<<std::setprecision(9);
 while(std::cin.read((char*)&n,4)&&std::cin.read((char*)&sr,4)&&std::cin.read((char*)&bpm,8)){
  if(n<8||n>sr*30)return 2;Audio a(2,std::vector<float>(n));std::array<Audio,6> target;for(auto& t:target)t=a;
  for(auto& c:a)if(!std::cin.read((char*)c.data(),4*n))return 3;
  for(auto& t:target)for(auto& c:t)if(!std::cin.read((char*)c.data(),4*n))return 3;
  auto started=std::chrono::steady_clock::now();
  auto evidence=analyseKickPresence099(a,sr);bool allow=evidence.valid&&evidence.allow;
  auto drums=analyseGridDrums(a,sr,bpm,allow);
  NeuralSeparation r;
#ifdef ADAPTIVE
  if(mode)r=separateAdaptive0102(a,sr,{},allow,55,mode);
  else
#endif
  r=separateExperimental(a,sr,{},allow,55,true);
  if(!r.valid)return 4;
  for(int k:{9,4}){
    auto inst=modelClasses[k];int count=k==9?drums.removableKicks:drums.removableClaps;
    if(r.supported[k]||count<2||(k==9&&!allow))continue;
    r.stems[k]=k==9?drums.kick:drums.clap;
    for(auto& e:drums.events)if(e.instrument==inst){Hit h;h.sample=e.sample;h.instrument=inst;h.confidence=e.confidence;h.instrumentConfidence=e.confidence;r.hits[k].push_back(h);}
    r.supported[k]=!r.hits[k].empty();
  }
  r=groupVisibleStems(a,sr,bpm,std::move(r));auto h=isolatedHits(r);markStructuralHits(h,sr,bpm);
  Settings s;s.bpm=bpm;s.strength=0;s.humanize=0;s.removeAmount=1;
  auto bypass=renderIsolated(a,r,h,sr,s);bool finite=true;for(auto& c:bypass)for(float v:c)finite&=std::isfinite(v);
  std::cout<<"{\"bypass_error\":"<<error(bypass,a)<<",\"finite\":"<<(finite?1:0)<<",\"allow_kick\":"<<(allow?1:0)<<",\"classes\":[";
  std::array<Instrument,6> inst={Instrument::Kick,Instrument::HiHat,Instrument::Shaker,Instrument::Clap,Instrument::HandDrum,Instrument::Tom};
  for(int k=0;k<6;++k){
    if(k)std::cout<<",";auto local=s;local.soloInstrument=inst[k];
    auto solo=renderIsolated(a,r,h,sr,local);
    std::vector<int> events;for(auto& q:h)if(q.instrument==inst[k]||(k==3&&q.instrument==Instrument::ClapGhost))events.push_back(q.sample);
    if(k==3){
      local.soloInstrument=Instrument::ClapGhost;auto g=renderIsolated(a,r,h,sr,local);
      for(size_t c=0;c<solo.size();++c)for(size_t j=0;j<n;++j)solo[c][j]+=g[c][j];
    }
    auto e=energy(target[k]),err=error(solo,target[k]);
    std::cout<<"{\"present\":"<<(e>1e-10?1:0)<<",\"energy\":"<<energy(solo)<<",\"snr\":"<<10*std::log10((e+1e-20)/(err+1e-20))<<",\"corr_error\":"<<std::abs(corr(solo)-corr(target[k]))<<",\"events\":[";
    for(size_t j=0;j<events.size();++j){if(j)std::cout<<",";std::cout<<events[j];}std::cout<<"]}";
  }
  std::cout<<"],\"runtime_ms\":"<<std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-started).count()<<"}"<<std::endl;
 }
}
