#include "CreativeEngine.h"
#include <iostream>
#include <cassert>
#include <cmath>
#include <cstdint>
using namespace groove;
Audio readAudio(uint32_t n,uint32_t ch){Audio a(ch,std::vector<float>(n));for(auto& x:a)std::cin.read((char*)x.data(),n*4);return a;}
int main(){
 uint32_t sr,n,m,ch,rc;std::cin.read((char*)&sr,4);std::cin.read((char*)&n,4);std::cin.read((char*)&ch,4);std::cin.read((char*)&m,4);std::cin.read((char*)&rc,4);auto one=readAudio(n,ch),ref=readAudio(m,rc);
 auto original=one;auto pattern=generatePattern(Instrument::Bongo,2,.75,.55,.7,2026);auto render=renderPatternBank({one},sr,128,pattern);
 assert(!render.empty()&&render[0].size()==size_t(std::round(8*60./128*sr)));assert(one==original);
 auto transferred=transferPattern(ref,sr,130,Instrument::All);assert(!transferred.hits.empty());auto rr=renderPatternBank({one},sr,128,transferred);assert(!rr.empty());
 float gr=0,trim=0;assert(glueOutput(render,sr,0,gr)==render&&gr==0);auto glued=glueOutput(render,sr,70,gr);assert(gr>0&&gr<=2.5f);preventOvers(glued,trim);
 for(auto& c:glued)for(float x:c){assert(std::isfinite(x));assert(std::abs(x)<=1);}
 auto sep=separateExperimental(ref,sr,{},true,65);assert(sep.valid);Settings settings;settings.strength=0;settings.freeMode=false;settings.applyTo=Instrument::Unknown;
 auto hits=isolatedHits(sep);assert(renderIsolated(ref,sep,hits,sr,settings)==ref);
 int target=-1;for(int k=0;k<int(modelClasses.size());++k)if(sep.supported[k]){target=k;break;}
 assert(target>=0);settings.soloInstrument=modelClasses[target];auto solo=renderIsolated(ref,sep,hits,sr,settings);assert(solo==sep.stems[target]);
 settings.soloInstrument=Instrument::All;settings.stemGain[size_t(modelClasses[target])]=0;auto muted=renderIsolated(ref,sep,hits,sr,settings);
 for(size_t c=0;c<ref.size();++c)for(size_t j=0;j<ref[c].size();++j)assert(std::abs(muted[c][j]-(ref[c][j]-solo[c][j]))<1e-6);
 std::cout<<"PASS real WAVs: generated "<<pattern.hits.size()<<" hits, transferred "<<transferred.hits.size()<<" hits, exact output length, no input changes, bypass and finite peak, estimated stem null/solo/mute; target "<<instrumentName(modelClasses[target])<<"; glue GR "<<gr<<" dB, trim "<<trim<<" dB\n";
}
