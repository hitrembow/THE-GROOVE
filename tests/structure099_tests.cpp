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
 Audio a(2,std::vector<float>(44100));double sr=44100,bpm=120;
 assert(!groupVisibleStems(a,sr,bpm,{}).valid);
 NeuralSeparation r;r.valid=true;for(auto& x:r.stems)x=a;
 // Explicit metadata fixtures on silence, not training/evaluation instruments.
 auto add=[&](int k,int at,Instrument inst){Hit h;h.sample=at;h.instrument=inst;h.instrumentConfidence=.99;r.hits[k].push_back(h);r.supported[k]=true;};
 add(0,11025,Instrument::OpenHat);add(1,11027,Instrument::ClosedHat);add(2,28000,Instrument::HiHat);
 add(4,22050,Instrument::Clap);add(5,22060,Instrument::Snare);add(5,34000,Instrument::Snare);
 add(6,12300,Instrument::Conga);add(7,12305,Instrument::Bongo);add(8,4200,Instrument::Timbale);add(11,9000,Instrument::Crash);
 auto g=groupVisibleStems(a,sr,bpm,std::move(r));assert(g.grouped&&g.supported[2]&&g.supported[6]&&g.supported[4]&&g.supported[5]);assert(!g.supported[0]&&!g.supported[1]&&!g.supported[7]&&!g.supported[8]&&!g.supported[11]);
 assert(g.hits[4].size()==1&&g.hits[5].size()==1&&g.hits[2].size()==2&&g.hits[6].size()==1);
 assert(g.hits[2][0].intrinsicGridLock&&g.hits[4][0].intrinsicGridLock);
 auto hits=isolatedHits(g);markStructuralHits(hits,sr,bpm);Settings s;s.bpm=bpm;s.strength=100;s.swing=66;s.gridLock=true;
 auto d=isolatedTargets(hits,g,int(a.front().size()),sr,s);for(size_t i=0;i<hits.size();++i)if(structuralHit(hits[i],sr,bpm))assert(d[i]==hits[i].sample);
 s.strength=0;assert(renderIsolated(a,g,hits,sr,s)==a);
 assert(supportsInstrument(g,Instrument::ClapGhost)&&supportsInstrument(g,Instrument::HandDrum)&&supportsInstrument(g,Instrument::HiHat)&&!supportsInstrument(g,Instrument::Crash));
 s.removeKick=true;s.deepRemove[size_t(Instrument::Kick)]=true;assert(renderIsolated(a,g,hits,sr,s)==a);
 auto p=transferPattern(a,sr,bpm,Instrument::HandDrum,&g);assert(p.hits.size()==1);
 std::cout<<"PASS family mapping, ghost deduplication, protected grid and exact bypass metadata\n";
}
