#include "OffgridEngine.h"
#include "DrumEngine.h"
#include <cstdlib>
#include <iostream>
#include <cmath>
#include <algorithm>
using namespace groove;
int main(int argc,char**argv){int mode=argc>1?std::atoi(argv[1]):0;uint32_t n=0,sr=0;double bpm=128;
while(std::cin.read((char*)&n,4)&&std::cin.read((char*)&sr,4)&&std::cin.read((char*)&bpm,8)){
 Audio a(2,std::vector<float>(n));std::array<Audio,6> target;for(auto& t:target)t=a;
 for(auto& c:a)if(!std::cin.read((char*)c.data(),4*n))return 3;
 for(auto& t:target)for(auto& c:t)if(!std::cin.read((char*)c.data(),4*n))return 3;
 auto evidence=analyseKickPresence099(a,sr);bool allow=evidence.valid&&evidence.allow;
 auto r=mode?separateAdaptive0102(a,sr,{},allow,55,mode):separateExperimental(a,sr,{},allow,55,true);
 auto drums=analyseGridDrums(a,sr,bpm,allow);for(int k:{9,4}){int count=k==9?drums.removableKicks:drums.removableClaps;auto inst=modelClasses[k];if(r.supported[k]||count<2||(k==9&&!allow))continue;r.stems[k]=k==9?drums.kick:drums.clap;for(auto& e:drums.events)if(e.instrument==inst){Hit h;h.sample=e.sample;h.instrument=inst;h.confidence=e.confidence;h.instrumentConfidence=e.confidence;r.hits[k].push_back(h);}r.supported[k]=!r.hits[k].empty();}
 r=groupVisibleStems(a,sr,bpm,std::move(r));auto hits=isolatedHits(r);
 Settings s;s.bpm=bpm;s.strength=0;s.removeAmount=1;
 std::cout<<"[";
 std::array<Instrument,6> insts{Instrument::Kick,Instrument::HiHat,Instrument::Shaker,Instrument::Clap,Instrument::HandDrum,Instrument::Tom};
 for(int k=0;k<6;++k){
  auto inst=insts[k];
  Settings q=s;q.removed[size_t(inst)]=true;
  if(k==3){q.removeClap=true;q.removed[size_t(Instrument::ClapGhost)]=true;}
  auto prec=renderIsolated(a,r,hits,sr,q);q.deepRemove[size_t(inst)]=true;q.protectOthers=false;if(k==3)q.deepRemove[size_t(Instrument::ClapGhost)]=true;
  auto deep=renderIsolated(a,r,hits,sr,q);
  // Least squares fit to known target and other sources. Global coefficients
  // are diagnostics of average behaviour, not perfect perceptual separation.
  double tt=0,oo=0,to=0;for(size_t c=0;c<a.size();++c)for(size_t j=0;j<n;++j){double t=target[k][c][j],o=a[c][j]-t;tt+=t*t;oo+=o*o;to+=t*o;}
  if(k)std::cout<<",";
  std::cout<<"{\"present\":"<<(tt>1e-8&&oo>1e-8)<<",\"metrics\":[";
  int m=0;for(auto* x:{&prec,&deep}){double ty=0,oy=0,e=0;for(size_t c=0;c<a.size();++c)for(size_t j=0;j<n;++j){double t=target[k][c][j],o=a[c][j]-t,y=(*x)[c][j];ty+=t*y;oy+=o*y;e+=(y-o)*(y-o);}
    double det=tt*oo-to*to;double alpha=det>1e-20?(ty*oo-oy*to)/det:0,beta=det>1e-20?(oy*tt-ty*to)/det:0;
    if(m++)std::cout<<",";std::cout<<"["<<alpha<<","<<beta<<","<<10*std::log10((oo+1e-18)/(e+1e-18))<<"]";}
  std::cout<<"]}";
 }
 std::cout<<"]"<<std::endl;
}}
