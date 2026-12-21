#ifdef NDEBUG
#undef NDEBUG
#endif
#include "CreativeEngine.h"
#include <iostream>
#include <cassert>
#include <cmath>
#include <cstdint>
using namespace groove;
double energy(const Audio& a){double e=0;for(auto&c:a)for(float x:c)e+=x*x;return e;}
double diff(const Audio& a,const Audio& b){double e=0;for(size_t c=0;c<a.size();++c)for(size_t j=0;j<a[c].size();++j){double d=a[c][j]-b[c][j];e+=d*d;}return e;}
double corr(const Audio& a){if(a.size()<2)return 1;double x=0,y=0,z=0;for(size_t i=0;i<a[0].size();++i){x+=a[0][i]*a[0][i];y+=a[1][i]*a[1][i];z+=a[0][i]*a[1][i];}return z/std::sqrt(x*y+1e-20);}
int main(){
 uint32_t n=0,sr=0,k=0;while(std::cin.read((char*)&n,4)&&std::cin.read((char*)&sr,4)&&std::cin.read((char*)&k,4)){
 Audio a(2,std::vector<float>(n)),target=a,others=a;
 for(auto* v:{&a,&target,&others})for(auto& c:*v)std::cin.read((char*)c.data(),n*4);
 auto sep=separateExperimental(a,sr,{},true,58);assert(sep.valid);auto hits=isolatedHits(sep);markStructuralHits(hits,sr,128);
 Settings s;s.bpm=128;s.strength=0;s.gridLock=true;assert(renderIsolated(a,sep,hits,sr,s)==a);
 s.strength=100;s.swing=75;s.humanize=100;s.independentTiming=false;auto moved=isolatedTargets(hits,sep,n,sr,s);
 for(size_t i=0;i<hits.size();++i)if(structuralHit(hits[i],sr,s.bpm)||hits[i].instrument==Instrument::Unknown)assert(moved[i]==hits[i].sample);
 auto out=renderIsolated(a,sep,hits,sr,s);assert(out[0].size()==n);for(auto& c:out)for(float x:c)assert(std::isfinite(x));
 s.strength=0;s.applyTo=modelClasses[k];s.removeKick=k==9;s.removeClap=k==4;s.removed[size_t(modelClasses[k])]=true;
 auto precision=renderIsolated(a,sep,hits,sr,s);s.deepRemove[size_t(modelClasses[k])]=true;auto deep=renderIsolated(a,sep,hits,sr,s);
 float trim=0;preventOvers(deep,trim);for(auto& c:deep)for(float x:c)assert(std::isfinite(x)&&std::abs(x)<=1);
 auto db=[&](const Audio& b){return 10*std::log10((diff(b,others)+1e-20)/(energy(target)+1e-20));};
 std::cout<<instrumentName(modelClasses[k])<<" "<<sep.supported[k]<<" "<<sep.hits[k].size()<<" "<<db(precision)<<" "<<db(deep)<<" "<<corr(a)<<" "<<corr(deep)<<"\n"<<std::flush;
 }
}
