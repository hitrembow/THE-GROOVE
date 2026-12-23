#include "GrooveEngine.h"
#include "OffgridEngine.h"
#include <cmath>
#include <iostream>
#include <cstdlib>
using namespace groove;
static void check(bool ok){if(!ok){std::cerr<<"diagnostics regression\n";std::exit(1);}}
int main(){
 for(double sr:{44100.,48000.,96000.})for(bool micro:{false,true})for(auto profile:{Profile::Auto,Profile::Hats,Profile::Shakers,Profile::Percussion})for(int kind=0;kind<4;++kind){
  Audio a(2,std::vector<float>(size_t(sr*.5)));
  for(int k=0;k<(kind==0?0:kind==1?1:kind==2?2:12);++k){
   int start=int(sr*(.05+k*(kind==2?.009:.027)));
   for(int j=0;j<int(sr*.012)&&start+j<int(a[0].size());++j)
    for(auto& ch:a)ch[start+j]+=float(std::exp(-j/(sr*.003))*std::cos(j*.37));
  }
  auto off=detect(a,sr,profile,55,micro);
  DetectDiagnostics d;d.finalHits=999;
  auto on=detect(a,sr,profile,55,micro,&d);
  check(off.size()==on.size()&&d.finalHits==on.size());
  for(size_t i=0;i<off.size();++i){
   const auto& x=off[i];const auto& y=on[i];
   check(x.sample==y.sample&&x.confidence==y.confidence&&x.bass==y.bass&&x.locked==y.locked&&x.manualMs==y.manualMs&&x.instrument==y.instrument&&x.instrumentConfidence==y.instrumentConfidence&&x.classPresence==y.classPresence&&x.regionBegin==y.regionBegin&&x.regionEnd==y.regionEnd&&x.eventId==y.eventId&&x.gain==y.gain&&x.customName==y.customName&&x.instrumentManual==y.instrumentManual&&x.gridProtected==y.gridProtected&&x.manualUnlock==y.manualUnlock&&x.deleted==y.deleted&&x.duplicate==y.duplicate&&x.intrinsicGridLock==y.intrinsicGridLock&&x.acousticSubtype==y.acousticSubtype&&x.regionFadeIn==y.regionFadeIn&&x.regionFadeOut==y.regionFadeOut&&x.sourceSlot==y.sourceSlot&&x.muted==y.muted&&x.manualPosition==y.manualPosition&&x.attackRms==y.attackRms&&x.gridOffsetMs==y.gridOffsetMs);
  }
  check(d.minSeparationConflicts==d.rejectedMinSeparation+d.replacedPreviousHit);
  if(kind==0)check(on.empty());
  if(kind==1)check(!on.empty());
  DetectDiagnostics policy;
  auto isolated=detect(a,sr,profile,55,micro,&policy,DetectionContext::IsolatedOneShot);
  check(isolated.size()+policy.suppressedOneShotReattacks==on.size());
  if(!on.empty())check(!isolated.empty()&&isolated.front().sample==on.front().sample);
  for(size_t k=1;k<isolated.size();++k){
   double gap=(isolated[k].sample-isolated[k-1].sample)*1000./sr;
   check(gap<30.||gap>89.);
  }
  Audio longAudio=a;for(auto& ch:longAudio)ch.resize(size_t(sr*2.1));
  auto longDefault=detect(longAudio,sr,profile,55,micro);
  auto longPolicy=detect(longAudio,sr,profile,55,micro,&policy,DetectionContext::IsolatedOneShot);
  check(policy.suppressedOneShotReattacks==0&&longDefault.size()==longPolicy.size());
  for(size_t k=0;k<longDefault.size();++k)check(longDefault[k].sample==longPolicy[k].sample&&longDefault[k].confidence==longPolicy[k].confidence);
  if(!on.empty()){
   int onset=on.front().sample,stop=onset+int(sr*.03);
   RecognitionDiagnostics rd;
   auto full=recogniseAt(a,sr,onset,int(a[0].size()));
   auto contextual=recogniseAt(a,sr,onset,stop,&rd,RecognitionWindow::IsolatedOneShot);
   check(full==contextual);
   auto longPlain=recogniseAt(longAudio,sr,onset,stop);
   auto longContext=recogniseAt(longAudio,sr,onset,stop,&rd,RecognitionWindow::IsolatedOneShot);
   check(longPlain==longContext);
  }
  for(size_t k=0;k<on.size();++k){
   int onset=on[k].sample,end=k+1<on.size()?on[k+1].sample:int(a[0].size());
   for(int stop:{end,int(a[0].size())}){
    RecognitionDiagnostics rd;
    auto plain=recogniseAt(a,sr,onset,stop);
    auto traced=recogniseAt(a,sr,onset,stop,&rd);
    check(plain==traced&&rd.finalStage==traced);
   }
  }
 }
}
