#include "OffgridEngine.h"
#include "DrumEngine.h"
#include <iostream>
#include <iomanip>
#include <cstdint>
#include <cmath>
#include <algorithm>
#include <cstring>
using namespace groove;
double energy(const Audio& a){double q=0;for(auto&c:a)for(float v:c)q+=double(v)*v;return q;}
double error(const Audio& a,const Audio& b){double q=0;for(size_t c=0;c<a.size();++c)for(size_t i=0;i<a[c].size();++i){double d=double(a[c][i])-b[c][i];q+=d*d;}return q;}
double maxerror(const Audio& a,const Audio& b){double q=0;for(size_t c=0;c<a.size();++c)for(size_t i=0;i<a[c].size();++i)q=std::max(q,std::abs(double(a[c][i])-b[c][i]));return q;}
double corr(const Audio& a){double l=0,r=0,m=0;for(size_t i=0;i<a[0].size();++i){double x=a[0][i],y=a[1][i];l+=x*x;r+=y*y;m+=x*y;}return m/std::sqrt(std::max(l*r,1e-30));}
bool finite(const Audio&a,const Audio&b){if(a.size()!=b.size())return false;for(size_t c=0;c<a.size();++c){if(a[c].size()!=b[c].size())return false;for(float v:a[c])if(!std::isfinite(v))return false;}return true;}
struct Result{std::vector<int> generic,grid,isolated;int supported=0;double maxRemove=0,maxDeep=0,maxUnprotected=0,maxDeepUnprotected=0,stereoDelta=0,removalSNR=0,soloSNR=0,bypass=0;bool valid=false;uint64_t otherHash=1469598103934665603ull;};
void hashValue(uint64_t& h,uint32_t x){h^=x;h*=1099511628211ull;}
Result run(const Audio&a,const Audio&target,const Audio&others,double sr,bool allow){
 Result r;auto hits=detect(a,sr,Profile::Auto,55);classifyInstruments(a,sr,hits,allow);
 auto drums=analyseGridDrums(a,sr,128,allow);applyGridLabels(hits,drums,sr);
 for(auto& h:hits)if(h.instrument==Instrument::Kick)r.generic.push_back(h.sample);
 for(auto& e:drums.events)if(e.instrument==Instrument::Kick)r.grid.push_back(e.sample);
 auto sep=separateExperimental(a,sr,{},allow,55);
 if(sep.valid)for(int k:{9,4}){
    int count=k==9?drums.removableKicks:drums.removableClaps;
    if(sep.supported[k]||count<2)continue;
    sep.stems[k]=k==9?drums.kick:drums.clap;
    for(auto& e:drums.events)if(e.instrument==modelClasses[k]){Hit h;h.sample=e.sample;h.instrument=e.instrument;h.confidence=e.confidence;h.instrumentConfidence=e.confidence;sep.hits[k].push_back(h);}
    sep.supported[k]=!sep.hits[k].empty();
 }
 auto ih=isolatedHits(sep);for(auto& h:ih)if(h.instrument==Instrument::Kick)r.isolated.push_back(h.sample);
 r.supported=sep.valid&&sep.supported[9];
 // Hash every other supported stem's PCM and hit times; do not export audio.
 for(int k=0;k<15;++k)if(k!=9){hashValue(r.otherHash,k);hashValue(r.otherHash,sep.supported[k]);for(auto& h:sep.hits[k])hashValue(r.otherHash,uint32_t(h.sample));for(auto& c:sep.stems[k])for(float v:c){uint32_t x;std::memcpy(&x,&v,sizeof(x));hashValue(r.otherHash,x);}}
 Settings s;s.bpm=128;s.strength=0;s.humanize=0;s.removeAmount=1;s.protectOthers=true;
 auto bypass=sep.valid?renderIsolated(a,sep,ih,sr,s):removeGridDrums(a,drums,false,false);r.bypass=maxerror(bypass,a);
 s.removeKick=true;auto rem=sep.valid?renderIsolated(a,sep,ih,sr,s):removeGridDrums(a,drums,true,false);
 s.deepRemove[size_t(Instrument::Kick)]=true;auto deep=sep.valid?renderIsolated(a,sep,ih,sr,s):rem;
 s.protectOthers=false;auto deepU=sep.valid?renderIsolated(a,sep,ih,sr,s):rem;s.deepRemove[size_t(Instrument::Kick)]=false;auto remU=sep.valid?renderIsolated(a,sep,ih,sr,s):rem;
 s.removeKick=false;s.soloInstrument=Instrument::Kick;auto solo=sep.valid?renderIsolated(a,sep,ih,sr,s):drums.kick;
 r.maxRemove=maxerror(rem,a);r.maxDeep=maxerror(deep,a);r.maxUnprotected=maxerror(remU,a);r.maxDeepUnprotected=maxerror(deepU,a);
 r.stereoDelta=std::abs(corr(rem)-corr(a));r.removalSNR=10*std::log10((energy(target)+1e-20)/(error(rem,others)+1e-20));r.soloSNR=10*std::log10((energy(target)+1e-20)/(error(solo,target)+1e-20));
 r.valid=finite(rem,a)&&finite(deep,a)&&finite(remU,a)&&finite(deepU,a)&&finite(solo,a);return r;
}
void array(const std::vector<int>& v){std::cout<<"[";for(size_t i=0;i<v.size();++i){if(i)std::cout<<",";std::cout<<v[i];}std::cout<<"]";}
void print(const Result&r){std::cout<<"{\"generic\":";array(r.generic);std::cout<<",\"grid\":";array(r.grid);std::cout<<",\"isolated\":";array(r.isolated);
 std::cout<<",\"supported\":"<<r.supported<<",\"max_remove\":"<<r.maxRemove<<",\"max_deep\":"<<r.maxDeep<<",\"max_unprotected\":"<<r.maxUnprotected<<",\"max_deep_unprotected\":"<<r.maxDeepUnprotected<<",\"stereo_delta\":"<<r.stereoDelta<<",\"removal_snr\":"<<r.removalSNR<<",\"solo_snr\":"<<r.soloSNR<<",\"bypass\":"<<r.bypass<<",\"finite\":"<<(r.valid?1:0)<<",\"other_hash\":\""<<r.otherHash<<"\"}";
}
int main(int argc,char**argv){
 std::cout<<std::setprecision(9);uint32_t n=0,sr=0;
 while(std::cin.read((char*)&n,4)&&std::cin.read((char*)&sr,4)){
  if(n<8||n>sr*30)return 2;
  Audio a(2,std::vector<float>(n)),k=a,o=a;for(auto* p:{&a,&k,&o})for(auto&c:*p)if(!std::cin.read((char*)c.data(),4*n))return 3;
#ifdef KICK098_GATE_PROBE
  auto evidence=analyseKickPresence098(a,sr);
  if(argc>1&&std::strcmp(argv[1],"--gate-only")==0){std::cout<<"{\"allow\":"<<(evidence.allow?1:0)<<",\"max_score\":"<<evidence.maxScore<<",\"events\":";array(evidence.samples);std::cout<<"}"<<std::endl;continue;}
  auto base=run(a,k,o,sr,true);auto cand=evidence.allow?base:run(a,k,o,sr,false);
  std::cout<<"{\"allow\":"<<(evidence.allow?1:0)<<",\"max_score\":"<<evidence.maxScore<<",\"gate_events\":";array(evidence.samples);std::cout<<",\"base\":";print(base);std::cout<<",\"candidate\":";print(cand);std::cout<<"}"<<std::endl;
#else
  print(run(a,k,o,sr,true));std::cout<<std::endl;
#endif
 }
}
