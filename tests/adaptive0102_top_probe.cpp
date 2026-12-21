#include "OffgridEngine.h"
#include "DrumEngine.h"
#include <iostream>
#include <iomanip>
#include <cmath>
#include <cstdint>
#include <algorithm>
using namespace groove;
int main(int argc,char**argv){int mode=argc>1?std::atoi(argv[1]):2;uint32_t n=0,sr=0;std::cout<<std::setprecision(7);
 while(std::cin.read((char*)&n,4)&&std::cin.read((char*)&sr,4)){
 Audio a(2,std::vector<float>(n));for(auto&c:a)if(!std::cin.read((char*)c.data(),4*n))return 3;
 auto q=analyseKickPresence099(a,sr);auto e=analyseKickPresence098(a,sr);
 auto old=separateExperimental(a,sr,{},q.allow,55,true);
 auto candidate=separateAdaptive0102(a,sr,{},q.allow,55,mode);
 auto oldg=groupVisibleStems(a,sr,128,std::move(old));auto newg=groupVisibleStems(a,sr,128,std::move(candidate));
 auto drums=analyseGridDrums(a,sr,128,q.allow);
 int fallback=0;for(auto& h:drums.events)fallback+=h.instrument==Instrument::Kick;
 auto h=isolatedHits(newg);Settings s;s.bpm=128;s.strength=0;s.humanize=0;
 auto bypass=renderIsolated(a,newg,h,sr,s);bool exact=(a==bypass),finite=true;
 for(auto& c:bypass)for(float v:c)finite&=std::isfinite(v);
 std::cout<<"{\"gate\":"<<q.allow<<",\"legacy_gate\":"<<e.allow<<",\"gate_score\":"<<q.maxScore<<",\"base_kick\":"<<(oldg.hits[9].empty()&&drums.removableKicks>=2?fallback:oldg.hits[9].size())<<",\"candidate_kick\":"<<(newg.hits[9].empty()&&drums.removableKicks>=2?fallback:newg.hits[9].size())<<",\"exact\":"<<exact<<",\"finite\":"<<finite<<"}"<<std::endl;
 }
}
