#include "OffgridEngine.h"
#include "RhythmicContext.h"
#include "EventRegions.h"
#include "CreativeEngine.h"
#include <iostream>
#include <cmath>
#include <algorithm>
using namespace groove;
double maxErr(const Audio&a,const Audio&b){double e=0;for(size_t c=0;c<a.size();++c)for(size_t j=0;j<a[c].size();++j)e=std::max(e,std::abs(double(a[c][j])-b[c][j]));return e;}
bool finite(const Audio&a){return !a.empty()&&std::all_of(a.begin(),a.end(),[](auto& c){return std::all_of(c.begin(),c.end(),[](float v){return std::isfinite(v);});});}
int main(){
 uint32_t n=0,sr=0,ns=0;while(std::cin.read((char*)&n,4)&&std::cin.read((char*)&sr,4)&&std::cin.read((char*)&ns,4)){
  if(n<8||ns<8||n>sr*30||ns>sr*2)return 2;
  Audio a(2,std::vector<float>(n)),shot(2,std::vector<float>(ns));for(auto&c:a)if(!std::cin.read((char*)c.data(),4*n))return 3;for(auto&c:shot)if(!std::cin.read((char*)c.data(),4*ns))return 3;
  auto r=groupVisibleStems(a,sr,128,separateExperimental(a,sr,{},false,55,true));auto h=isolatedHits(r);markStructuralHits(h,sr,128);Settings s;s.bpm=128;s.strength=0;s.removeAmount=1;
  bool bypass=renderIsolated(a,r,h,sr,s)==a,good=r.valid,ids=true,grid=true;
  double worst=0.;int removed=0,transfers=0,otherCount=0,deepApplied=0;
  auto d=isolatedTargets(h,r,n,sr,s);RhythmicContext ctx;ctx.rebuild(h,d,n,sr,128,4);
  for(size_t i=0;i<h.size();++i){ids &= h[i].eventId!=0&&groove::eventRegion(h[i]).valid(n);for(size_t j=i+1;j<h.size();++j)ids&=h[i].eventId!=h[j].eventId;}
  auto swing=s;swing.strength=100;swing.swing=68;auto dest=isolatedTargets(h,r,n,sr,swing);for(size_t j=0;j<h.size();++j)if(structuralHit(h[j],sr,128))grid&=dest[j]==h[j].sample;
  for(auto inst:{Instrument::Unknown,Instrument::Clap,Instrument::ClapGhost,Instrument::HandDrum,Instrument::Shaker,Instrument::HiHat,Instrument::Tom})if(supportsInstrument(r,inst)){
    auto q=s;q.soloInstrument=inst;auto solo=renderIsolated(a,r,h,sr,q);q.soloInstrument=Instrument::All;q.removed[size_t(inst)]=true;
    auto rem=renderIsolated(a,r,h,sr,q);auto expected=a;for(size_t c=0;c<a.size();++c)for(size_t j=0;j<n;++j)expected[c][j]-=solo[c][j];worst=std::max(worst,maxErr(rem,expected));good&=finite(rem)&&finite(solo);++removed;
    q.protectOthers=false;q.deepRemove[size_t(inst)]=true;auto deep=renderIsolated(a,r,h,sr,q);good&=finite(deep);deepApplied+=maxErr(rem,deep)>1e-6;
    if(inst==Instrument::Unknown){otherCount++;auto hit=std::find_if(h.begin(),h.end(),[](auto& e){return e.instrument==Instrument::Unknown;});if(hit!=h.end()){auto edited=h;auto& e=edited[hit-h.begin()];e.instrument=Instrument::HandDrum;e.instrumentManual=true;good&=renderIsolated(a,r,edited,sr,s)==a;}}
    if(inst==Instrument::HandDrum||inst==Instrument::Shaker){auto p=transferPattern(a,sr,128,inst,&r);if(!p.hits.empty()){auto fit=fitPatternLength(p,4);auto g=renderPatternBank({shot},sr,130,fit);good&=finite(g)&&g[0].size()==size_t(std::lround(16*60./130*sr));++transfers;}}
  }
  auto sync=adaptTempo(a,sr,128,130,d);good&=finite(sync)&&sync[0].size()==size_t(std::lround(n*128./130));
  auto kick=s;kick.removeKick=true;kick.deepRemove[size_t(Instrument::Kick)]=true;kick.protectOthers=false;bool noKick=renderIsolated(a,r,h,sr,kick)==a&&!supportsInstrument(r,Instrument::Kick);
  std::cout<<"{\"bypass\":"<<bypass<<",\"finite\":"<<good<<",\"grid\":"<<grid<<",\"unique_ids\":"<<ids<<",\"no_kick\":"<<noKick<<",\"remove_checks\":"<<removed<<",\"max_remove_error\":"<<worst<<",\"transfers\":"<<transfers<<",\"others\":"<<otherCount<<",\"deep_changed\":"<<deepApplied<<"}"<<std::endl;
 }
}
