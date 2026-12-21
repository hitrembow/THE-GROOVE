#include "OffgridEngine.h"
#include "CreativeEngine.h"
#include <iostream>
#include <cstdint>
#include <cmath>
#include <algorithm>
using namespace groove;
double maxerr(const Audio&a,const Audio&b){double e=0;for(size_t c=0;c<a.size();++c)for(size_t j=0;j<a[c].size();++j)e=std::max(e,std::abs(double(a[c][j])-b[c][j]));return e;}
bool finite(const Audio&a){return !a.empty()&&std::all_of(a.begin(),a.end(),[](auto& c){return std::all_of(c.begin(),c.end(),[](float v){return std::isfinite(v);});});}
int main(){
 uint32_t n=0,sr=0,ns=0;while(std::cin.read((char*)&n,4)&&std::cin.read((char*)&sr,4)&&std::cin.read((char*)&ns,4)){
  if(n<8||ns<8||n>sr*30||ns>sr*2)return 2;
  Audio a(2,std::vector<float>(n)),shot(2,std::vector<float>(ns));
  for(auto& c:a)if(!std::cin.read((char*)c.data(),4*n))return 3;
  for(auto& c:shot)if(!std::cin.read((char*)c.data(),4*ns))return 3;
  auto r=groupVisibleStems(a,sr,128,separateExperimental(a,sr,{},false,55,true));auto h=isolatedHits(r);markStructuralHits(h,sr,128);Settings s;s.bpm=128;s.strength=0;s.removeAmount=1;s.protectOthers=false;
  bool bypass=renderIsolated(a,r,h,sr,s)==a,allFinite=true,grid=true,otherMarkers=true;int removeChecks=0,transfer=0,moved=0;double worst=0;
  for(auto inst:editingClasses)if(supportsInstrument(r,inst)){
    auto q=s;q.soloInstrument=inst;auto solo=renderIsolated(a,r,h,sr,q);q.soloInstrument=Instrument::All;q.removed[size_t(inst)]=true;if(inst==Instrument::Clap)q.removeClap=true;if(inst==Instrument::Kick)q.removeKick=true;
    auto rem=renderIsolated(a,r,h,sr,q);auto expected=a;for(size_t c=0;c<a.size();++c)for(size_t j=0;j<n;++j)expected[c][j]-=solo[c][j];worst=std::max(worst,maxerr(rem,expected));allFinite&=finite(rem)&&finite(solo);++removeChecks;
  }
  auto swing=s;swing.strength=100;swing.swing=68;auto dest=isolatedTargets(h,r,n,sr,swing);
  for(size_t j=0;j<h.size();++j)if(structuralHit(h[j],sr,128))grid&=dest[j]==h[j].sample;
  for(auto inst:{Instrument::HandDrum,Instrument::Shaker})if(supportsInstrument(r,inst)){
    auto p=transferPattern(a,sr,128,inst,&r);
    if(!p.hits.empty()){auto generated=renderPatternBank({shot},sr,128,p);if(finite(generated))++transfer;}
    auto v=h;auto it=std::find_if(v.begin(),v.end(),[&](const Hit& e){return e.instrument==inst;});if(it!=v.end()){it->manualMs=30;auto free=s;free.freeMode=true;free.manualEdit=true;auto d=isolatedTargets(v,r,n,sr,free);for(size_t j=0;j<v.size();++j)if(&v[j]!=&*it)otherMarkers&=d[j]==v[j].sample;auto o=renderIsolated(a,r,v,sr,free);allFinite&=finite(o);moved+=d[size_t(it-v.begin())]!=it->sample;}
  }
  auto gen=generatePattern(Instrument::HandDrum,4,.65,.5,.9,42);auto audio=renderPatternBank({shot},sr,128,gen);
  std::cout<<"{\"bypass\":"<<bypass<<",\"finite\":"<<allFinite<<",\"grid\":"<<grid<<",\"other_markers\":"<<otherMarkers<<",\"remove_checks\":"<<removeChecks<<",\"max_remove_error\":"<<worst<<",\"transfer\":"<<transfer<<",\"moved\":"<<moved<<",\"generate_finite\":"<<finite(audio)<<"}"<<std::endl;
 }
}
