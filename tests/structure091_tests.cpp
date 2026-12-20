#ifdef NDEBUG
#undef NDEBUG
#endif
#include "OffgridEngine.h"
#include "CreativeEngine.h"
#include <cassert>
#include <cmath>
#include <iostream>
using namespace groove;
int main(){
 const double sr=48000,bpm=120;Settings s;s.bpm=bpm;s.strength=100;s.swing=75;s.humanize=100;s.gridLock=true;
 std::vector<Hit> h;
 for(auto inst:{Instrument::Kick,Instrument::Clap,Instrument::Snare,Instrument::OpenHat,Instrument::ClosedHat,Instrument::Unknown,Instrument::Bongo,Instrument::Shaker}){
   Hit a;a.instrument=inst;a.sample=12000;a.instrumentConfidence=.94f;
   if(inst==Instrument::Clap||inst==Instrument::Snare)a.sample=24000;
   h.push_back(a);
 }
 markStructuralHits(h,sr,bpm);
 for(size_t i=0;i<6;++i)assert(offsetMs(h[i],i,sr,s)==0);
 h[2].sample=27000;h[2].gridProtected=false;assert(!structuralHit(h[2],sr,bpm));
 s.freeMode=true;h[3].manualMs=25;assert(offsetMs(h[3],3,sr,s)==0);h[3].manualUnlock=true;assert(offsetMs(h[3],3,sr,s)==25);
 auto p=generatePattern(Instrument::Bongo,2,.7,.5,.75,123);
 auto q=generatePattern(Instrument::Bongo,2,.7,.5,.75,123);
 assert(p.learned&&p.beats==8&&p.hits.size()==q.hits.size()&&!p.hits.empty());
 for(size_t i=0;i<p.hits.size();++i)assert(p.hits[i].beat==q.hits[i].beat&&p.hits[i].gain==q.hits[i].gain);
 for(auto inst:{Instrument::Conga,Instrument::Bongo,Instrument::Shaker})for(int seed=1;seed<100;++seed){
   auto p=generatePattern(inst,2,.7,.5,.75,seed);assert(p.learned&&!p.hits.empty());
   for(auto& a:p.hits){assert(a.beat>=0&&a.beat<p.beats&&a.gain>=.09f&&a.gain<=1);}
 }
 std::cout<<"PASS grid protection, manual unlock, deterministic learned clusters, 297 generated pattern structures\n";
}
