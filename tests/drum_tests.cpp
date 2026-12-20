#include "DrumEngine.h"
#ifdef NDEBUG
#undef NDEBUG
#endif
#include <algorithm>
#include <cassert>
#include <cmath>
#include <iostream>
#include <random>
using namespace groove;
namespace {
constexpr double pi=3.141592653589793;
double energy(const Audio& a){double e=0;for(auto&c:a)for(auto x:c)e+=x*x;return e;}
Audio sum(const Audio&a,const Audio&b,float scale=1){auto c=a;for(size_t k=0;k<c.size();++k)for(size_t j=0;j<c[k].size();++j)c[k][j]+=b[k][j]*scale;return c;}
}
int main(){
 const int sr=44100;double bpm=128,beat=sr*60/bpm;int n=int(8*beat);
 Audio kicks(2,std::vector<float>(n)),claps=kicks,hats=kicks;
 std::mt19937 rng(71);std::uniform_real_distribution<float> d(-1,1);
 std::vector<float> clap(int(sr*.11));double lp=0,slow=0;
 for(int j=0;j<int(clap.size());++j){double t=j/double(sr);double x=d(rng);lp=.65*lp+.35*x;slow=.97*slow+.03*x;
  double env=0;for(double start:{0.,.011,.023})if(t>=start)env+=std::exp(-(t-start)/.019);
  clap[j]=float(.45*(lp-slow)*env);}
 for(int k=0;k<8;++k){int p=int(std::lround(beat*k));double gain=.80+.03*(k%3);
  for(int j=0;j<int(sr*.17)&&p+j<n;++j){double t=j/double(sr);double ph=2*pi*(53*t+70*.016*(1-std::exp(-t/.016)));float x=float(gain*std::sin(ph)*std::exp(-t/.043));
    kicks[0][p+j]+=x;kicks[1][p+j]+=x*.96f;}
  if(k%2){int q=p+int(sr*.003);
   for(int j=0;j<int(clap.size())&&q+j<n;++j){claps[0][q+j]=clap[j]*(.8f+.03f*k);claps[1][q+j]=claps[0][q+j]*.92f;}}
  for(int h=0;h<4;++h){int q=p+int(beat*h/4)+int(sr*.006);
   double prev=0;for(int j=0;j<int(sr*.045)&&q+j<n;++j){double t=j/double(sr),x=d(rng);float v=float(.075*(x-prev)*std::exp(-t/.009));prev=x;hats[0][q+j]+=v;hats[1][q+j]+=-v*.72f;}}
 }
 auto audio=sum(sum(kicks,claps),hats);auto r=analyseGridDrums(audio,sr,bpm,true);
 std::cout<<"dedicated detections: kick "<<r.kicks<<" clap "<<r.claps<<"\n";
 auto noKick=removeGridDrums(audio,r,true,false),noClap=removeGridDrums(audio,r,false,true),both=removeGridDrums(audio,r,true,true);
 auto ratio=[&](Audio result,Audio target,Audio original){return 10*std::log10(energy(sum(result,target,-1))/energy(original)+1e-14);};
 double kr=ratio(noKick,sum(claps,hats),kicks),cr=ratio(noClap,sum(kicks,hats),claps),br=ratio(both,hats,sum(kicks,claps));
 std::cout<<"residual error relative to original target dB: kick "<<kr<<" clap "<<cr<<" combined "<<br<<"\n";
 assert(r.kicks>=7&&r.claps>=3);
 assert(kr<-8&&cr<-7&&br<-8);
 assert(removeGridDrums(audio,r,false,false)==audio);
 assert(both.size()==audio.size()&&both.front().size()==audio.front().size());
 for(auto& c:both)for(auto x:c)assert(std::isfinite(x));
 auto negative=analyseGridDrums(hats,sr,bpm,true);
 std::cout<<"hat-only false positives: "<<negative.kicks<<", "<<negative.claps<<"\n";
 assert(negative.kicks==0&&negative.claps==0);
 auto noKickFlag=analyseGridDrums(sum(claps,hats),sr,bpm,false);
 assert(noKickFlag.kicks==0&&noKickFlag.claps>=3);
 assert(removeGridDrums(hats,negative,true,true)==hats);
 std::cout<<"PASS: coherent kick/clap extraction, overlap, no-removal null, length, hat-only rejection and no-kick flag\n";
}
