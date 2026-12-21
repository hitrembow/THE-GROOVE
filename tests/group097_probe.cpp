#include "OffgridEngine.h"
#include "CreativeEngine.h"
#include <iostream>
#include <cstdint>
#include <cmath>
#include <algorithm>
using namespace groove;
double diff(const Audio& a,const Audio& b){if(a.size()!=b.size())return 1e9;double d=0;for(size_t c=0;c<a.size();++c){if(a[c].size()!=b[c].size())return 1e9;for(size_t j=0;j<a[c].size();++j)d=std::max(d,std::abs(double(a[c][j])-b[c][j]));}return d;}
double snr(const Audio& a,const Audio& b){double en=0,err=0;for(size_t c=0;c<a.size();++c)for(size_t i=0;i<a[c].size();++i){en+=double(b[c][i])*b[c][i];double d=a[c][i]-b[c][i];err+=d*d;}return 10*std::log10((en+1e-20)/(err+1e-20));}
double corr(const Audio& a){double u=0,v=0,w=0;if(a.size()!=2)return 0;for(size_t i=0;i<a[0].size();++i){double l=a[0][i],r=a[1][i];u+=l*l;v+=r*r;w+=l*r;}return w/std::sqrt(std::max(1e-30,u*v));}
int main(){
 uint32_t n=0;while(std::cin.read(reinterpret_cast<char*>(&n),4)){
  if(n<8||n>44100*4)return 2;
  Audio mix(2,std::vector<float>(n)),family=mix,other=mix;
  for(auto a:{&mix,&family,&other})for(auto&c:*a)if(!std::cin.read(reinterpret_cast<char*>(c.data()),4*n))return 3;
  auto orig=separateExperimental(mix,44100,{},true,65);
  auto group=groupHandDrumStems097(mix,44100,orig);
  float out[15]{};
  out[0]=supportsInstrument(group,Instrument::HandDrum)?1:0;
  bool same=true;
  for(size_t k=0;k<15;++k)if(k!=6&&k!=7){
   same&=orig.stems[k]==group.stems[k]&&orig.supported[k]==group.supported[k]&&orig.hits[k].size()==group.hits[k].size();
   for(size_t j=0;j<std::min(orig.hits[k].size(),group.hits[k].size());++j)same&=orig.hits[k][j].sample==group.hits[k][j].sample&&orig.hits[k][j].instrument==group.hits[k][j].instrument;
  }
  out[1]=same?1:0;
  auto hits=isolatedHits(group);Settings base;base.strength=0;base.humanize=0;
  auto bypass=renderIsolated(mix,group,hits,44100,base);out[2]=float(diff(bypass,mix));
  auto solo=base;solo.soloInstrument=Instrument::HandDrum;
  auto oldsolo=renderIsolated(mix,orig,isolatedHits(orig),44100,solo);auto newsolo=renderIsolated(mix,group,hits,44100,solo);
  out[3]=float(diff(oldsolo,newsolo));out[4]=float(std::abs(corr(oldsolo)-corr(newsolo)));
  auto rem=base;rem.protectOthers=false;rem.removed[size_t(Instrument::HandDrum)]=true;rem.removeAmount=1;
  auto removed=renderIsolated(mix,group,hits,44100,rem);Audio residual=mix;
  for(size_t c=0;c<mix.size();++c)for(size_t i=0;i<n;++i)residual[c][i]-=newsolo[c][i];
  out[5]=float(diff(removed,residual));out[6]=float(snr(oldsolo,family));out[7]=float(snr(newsolo,family));out[8]=float(snr(removed,other));
  Settings move=base;move.manualEdit=true;move.freeMode=true;move.applyTo=Instrument::HandDrum;
  int chosen=-1;for(int j=0;j<int(hits.size());++j)if(instrumentMatches(Instrument::HandDrum,hits[j].instrument)&&hits[j].sample>1000&&hits[j].sample<int(n)-1000){chosen=j;break;}
  if(chosen>=0){
    hits[chosen].manualMs=12;auto dest=isolatedTargets(hits,group,n,44100,move);
    out[9]=dest[chosen]!=hits[chosen].sample?1:0;out[10]=1;
    for(size_t j=0;j<hits.size();++j)if(!instrumentMatches(Instrument::HandDrum,hits[j].instrument)&&dest[j]!=hits[j].sample)out[10]=0;
    auto edited=renderIsolated(mix,group,hits,44100,move);bool finite=edited.size()==mix.size();for(auto& c:edited){finite&=c.size()==n;for(float v:c)finite&=std::isfinite(v);}out[11]=finite?1:0;
  }
  auto pat=transferPattern(mix,44100,128,Instrument::HandDrum,&group);out[12]=float(pat.hits.size());
  out[13]=float(orig.hits[6].size()+orig.hits[7].size());out[14]=float(group.hits[6].size()+group.hits[7].size());
  std::cout.write(reinterpret_cast<char*>(out),sizeof(out));std::cout.flush();
 }
}
