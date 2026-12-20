#include "OffgridEngine.h"
#include <iostream>
#include <cstdint>
#include <cassert>
#include <cmath>
#include <algorithm>
using namespace groove;
// Private audio is streamed by the Python evaluator; no WAV embedded in source.
// Protocol: n, sr, channels, target class index, then mixture and known target (float32).
int main(){
 uint32_t n=0,sr=0,ch=0,k=0;
 while(std::cin.read((char*)&n,4)&&std::cin.read((char*)&sr,4)&&std::cin.read((char*)&ch,4)&&std::cin.read((char*)&k,4)){
  if(n==0||ch<1||ch>2||k>=modelClasses.size())return 2;
  Audio mix(ch,std::vector<float>(n)),target=mix;
  for(auto* a:{&mix,&target})for(auto& c:*a)std::cin.read((char*)c.data(),n*4);
  if(!std::cin)return 3;
  auto sep=separateExperimental(mix,sr,{},true);
  auto hits=isolatedHits(sep);
  Settings s;s.strength=0;s.freeMode=false;s.lockClaps=false;s.lockKicks=false;
  bool null=renderIsolated(mix,sep,hits,sr,s)==mix;
  auto inst=modelClasses[k];
  s.applyTo=inst;
  if(inst==Instrument::Kick)s.removeKick=true;else if(inst==Instrument::Clap)s.removeClap=true;else s.removed[size_t(inst)]=true;
  auto removed=renderIsolated(mix,sep,hits,sr,s);
  s.removeKick=false;s.removeClap=false;s.removed.fill(false);s.freeMode=true;
  for(auto& h:hits)if(h.instrument==inst)h.manualMs=20.;
  auto moved=renderIsolated(mix,sep,hits,sr,s);
  auto truthHits=detect(target,sr,Profile::Auto,52);
  for(auto& h:truthHits){h.instrument=inst;h.manualMs=20.;}
  auto truthMoved=render(target,truthHits,sr,s);
  // Real mixture: two independent saved grooves must produce the exact
  // additive sum of their isolated edits, regardless of selected UI lane.
  if(sep.supported[k]){
   size_t other=0;while(other<modelClasses.size()&&(!sep.supported[other]||other==k))++other;
   if(other<modelClasses.size()){
    auto oi=modelClasses[other];auto hh=hits;
    for(auto& h:hh)if(h.instrument==inst)h.manualMs=20.;else if(h.instrument==oi)h.manualMs=-12.;
    Settings a;a.independentTiming=true;a.lockKicks=false;a.lockClaps=false;a.globalTiming.enabled=true;a.globalTiming.strength=0;
    StemTiming custom;custom.enabled=true;custom.freeMode=true;a.stemTiming[size_t(inst)]=custom;a.applyTo=oi;
    auto first=renderIsolated(mix,sep,hh,sr,a);
    a.stemTiming[size_t(inst)].enabled=false;a.stemTiming[size_t(oi)]=custom;
    auto second=renderIsolated(mix,sep,hh,sr,a);
    a.stemTiming[size_t(inst)]=custom;
    auto both=renderIsolated(mix,sep,hh,sr,a);
    for(size_t c=0;c<mix.size();++c)for(size_t j=0;j<mix[c].size();++j)
      if(std::abs(both[c][j]-(first[c][j]+second[c][j]-mix[c][j]))>2.e-6f)return 7;
   }
  }
  uint32_t hdr[4]={uint32_t(sep.valid),uint32_t(sep.supported[k]),uint32_t(null),uint32_t(sep.hits[k].size())};
  std::cout.write((char*)hdr,sizeof(hdr));
  for(auto* a:{&sep.stems[k],&removed,&moved,&truthMoved})for(auto& c:*a)std::cout.write((char*)c.data(),n*4);
 }
}
