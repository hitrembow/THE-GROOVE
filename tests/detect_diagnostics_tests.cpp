#include "GrooveEngine.h"
#include "OffgridEngine.h"
#include "EventRegions.h"
#include <algorithm>
#include <cmath>
#include <iostream>
#include <cstdlib>
using namespace groove;
static void check(bool ok){if(!ok){std::cerr<<"diagnostics regression\n";std::exit(1);}}
static void swingOwnership(){
 const double sr=48000.;const int n=96000;
 Audio zero(2,std::vector<float>(n));
 NeuralSeparation r;r.valid=true;
 std::vector<Hit> hits;
 for(int k:{9,4,5,6}){
  r.supported[k]=true;r.stems[k]=zero;
  Hit h;h.sourceSlot=k;h.instrument=modelClasses[k];h.instrumentConfidence=1;
  h.sample=k==6?6000:24000;h.regionBegin=h.sample-100;h.regionEnd=h.sample+1000;
  for(auto& ch:r.stems[k])for(int j=h.regionBegin;j<h.regionEnd;++j)ch[j]=.01f;
  r.hits[k].push_back(h);hits.push_back(h);
 }
 for(int preset=0;preset<9;++preset)for(double swing:{50.,60.,75.}){
  Settings s;s.bpm=120;s.gridLock=true;s.independentTiming=true;s.globalTiming.preset=Preset(preset);s.globalTiming.swing=swing;s.globalTiming.strength=100;
  auto dest=isolatedTargets(hits,r,n,sr,s);
  for(size_t i=0;i<3;++i)check(dest[i]==hits[i].sample);
  auto reclassified=hits;reclassified[0].instrument=Instrument::Conga;
  check(isolatedTargets(reclassified,r,n,sr,s)[0]==hits[0].sample);
  auto mix=zero;for(int k:{9,4,5,6})for(size_t c=0;c<mix.size();++c)for(int j=0;j<n;++j)mix[c][j]+=r.stems[k][c][j];
  auto out=renderIsolated(mix,r,hits,sr,s);
  int delta=dest[3]-hits[3].sample;
  for(int j=hits[3].regionBegin;j<hits[3].regionEnd;++j)check(std::abs(out[0][j+delta]-.01f)<1e-6f);
  for(int j=23900;j<25000;++j)check(std::abs(out[0][j]-mix[0][j])<1e-6f);
 }
}
static void swingCollisions(){
 const double sr=48000.;const int n=96000;
 Audio zero(2,std::vector<float>(n));
 NeuralSeparation r;r.valid=true;r.supported[6]=true;r.stems[6]=zero;
 std::vector<Hit> hits;
 for(int sample:{6000,12000}){
  Hit h;h.sourceSlot=6;h.instrument=Instrument::Conga;h.instrumentConfidence=1;
  h.sample=sample;h.regionBegin=sample-100;h.regionEnd=sample+4500;
  hits.push_back(h);
  for(auto& ch:r.stems[6])for(int j=h.regionBegin;j<h.regionEnd;++j)ch[j]=.01f;
 }
 r.hits[6]=hits;
 for(int preset=0;preset<9;++preset)for(double swing:{50.,60.,75.}){
  Settings s;s.bpm=120;s.gridLock=true;s.independentTiming=true;
  s.globalTiming.preset=Preset(preset);s.globalTiming.swing=swing;s.globalTiming.strength=100;
  std::vector<SwingEventDiagnostic> diagnostics;
  auto dest=isolatedTargets(hits,r,n,sr,s,&diagnostics);
  check(dest==isolatedTargets(hits,r,n,sr,s)&&diagnostics.size()==2);
  for(size_t i=0;i<hits.size();++i){check(diagnostics[i].safeOffsetMs==(dest[i]-hits[i].sample)*1000./sr);check(diagnostics[i].regionBegin==hits[i].regionBegin&&diagnostics[i].regionEnd==hits[i].regionEnd);}
  int d0=dest[0]-hits[0].sample,d1=dest[1]-hits[1].sample;
  check(hits[0].regionEnd+d0<=hits[1].regionBegin+d1);
  auto out=renderIsolated(r.stems[6],r,hits,sr,s);
  for(size_t i=0;i<hits.size();++i)for(int j=hits[i].regionBegin;j<hits[i].regionEnd;++j)
   check(std::abs(out[0][j+dest[i]-hits[i].sample]-.01f)<1e-6f);
 }
 // Independent attacks separated by silence must survive acoustic grouping.
 Audio a=zero;
 std::vector<Hit> candidates;
 for(int sample:{6000,9000}){
  Hit h;h.sample=sample;h.instrument=Instrument::Clap;candidates.push_back(h);
  for(auto& ch:a)for(int j=0;j<480;++j)ch[sample+j]=float(.1*std::exp(-j/100.)*std::cos(j*.37));
 }
 buildEventRegions(a,sr,candidates,true);
 check(candidates.size()==2);
}
static void fourBongoDiagnostics(){
 const double sr=48000.;const int n=96000;
 NeuralSeparation r;r.valid=true;r.supported[7]=true;
 r.stems[7]=Audio(2,std::vector<float>(n));
 std::vector<Hit> hits;
 for(int i=0;i<4;++i){
  Hit h;h.eventId=i+1;h.instrument=Instrument::Bongo;h.acousticSubtype=Instrument::Bongo;h.sourceSlot=7;h.instrumentConfidence=1;
  h.sample=6000+i*12000;h.regionBegin=h.sample-100;h.regionEnd=h.sample+1000;hits.push_back(h);
 }
 r.hits[7]=hits;
 for(int preset=0;preset<9;++preset)for(double swing:{50.,60.,75.}){
  Settings s;s.bpm=120;s.gridLock=true;s.independentTiming=true;s.globalTiming.preset=Preset(preset);s.globalTiming.swing=swing;s.globalTiming.strength=100;
  std::vector<SwingEventDiagnostic> d;
  auto dest=isolatedTargets(hits,r,n,sr,s,&d);
  check(dest==isolatedTargets(hits,r,n,sr,s)&&d.size()==4);
  for(size_t i=0;i<4;++i)check(d[i].eventId==hits[i].eventId&&d[i].instrument==Instrument::Bongo&&d[i].appliedOffset==(dest[i]-hits[i].sample)*1000./sr);
 }
}
static void groupedHandDrumRegionsKeepFastAttacks(){
 const double sr=44100.;const int n=390000;
 Audio source(2,std::vector<float>(n));
 NeuralSeparation input;input.valid=true;input.adaptive=true;input.supported[6]=true;
 input.stems[6]=Audio(2,std::vector<float>(n));
 std::vector<Hit> hits;
 for(int sample:{19140,152680,179550,208320,238160,305360,356180}){
  Hit h;h.eventId=hits.size()+1;h.sample=sample;h.sourceSlot=6;
  h.instrument=Instrument::HandDrum;h.instrumentConfidence=1;
  hits.push_back(h);
  for(auto& channel:input.stems[6])
   for(int j=sample;j<std::min(n,sample+2200);++j)
    channel[j]+=.1f*float(std::exp(-(j-sample)/500.));
 }
 input.hits[6]=hits;
 auto expected=hits;
 buildEventRegions(input.stems[6],sr,expected,false);
 auto grouped=groupVisibleStems(source,sr,127,std::move(input));
 check(grouped.grouped&&grouped.hits[6].size()==expected.size());
 for(size_t i=0;i<expected.size();++i){
  check(grouped.hits[6][i].sample==expected[i].sample);
  check(grouped.hits[6][i].regionBegin==expected[i].regionBegin);
  check(grouped.hits[6][i].regionEnd==expected[i].regionEnd);
  check(grouped.hits[6][i].regionFadeIn==expected[i].regionFadeIn);
  check(grouped.hits[6][i].regionFadeOut==expected[i].regionFadeOut);
 }
}
static void groupedClapRegionsKeepFastAttacks(){
 const double sr=44100.;const int n=100000;
 Audio source(2,std::vector<float>(n));
 NeuralSeparation input;input.valid=true;input.adaptive=true;input.supported[4]=true;
 input.stems[4]=Audio(2,std::vector<float>(n));
 std::vector<Hit> hits;
 const int beat=int(std::lround(sr*60/127));
 for(int i=0;i<4;++i){
  const int sample=500+i*beat;
  Hit h;h.eventId=static_cast<std::uint64_t>(i+1);h.sample=sample;h.sourceSlot=4;
  h.instrument=Instrument::Clap;h.instrumentConfidence=1;hits.push_back(h);
  for(auto& channel:input.stems[4])
   for(int j=sample;j<std::min(n,sample+2200);++j)
    channel[j]+=.1f*float(std::exp(-(j-sample)/500.));
 }
 input.hits[4]=hits;
 auto expected=hits;
 buildEventRegions(input.stems[4],sr,expected,false);
 auto grouped=groupVisibleStems(source,sr,127,std::move(input));
 check(grouped.grouped&&grouped.hits[4].size()==expected.size());
 for(size_t i=0;i<expected.size();++i){
  check(grouped.hits[4][i].sample==expected[i].sample);
  check(grouped.hits[4][i].regionBegin==expected[i].regionBegin);
  check(grouped.hits[4][i].regionEnd==expected[i].regionEnd);
 }
}
static void residualCandidatesStayUnclassified(){
 const double sr=44100.;const int n=44100;
 Audio source(2,std::vector<float>(n));
 for(int onset:{4000,16000,28000})
  for(auto& channel:source)for(int j=0;j<800;++j)
   channel[size_t(onset+j)]=float(.5*std::exp(-j/120.)*std::cos(j*.2));
 NeuralSeparation input;input.valid=true;
 auto grouped=groupVisibleStems(source,sr,120,std::move(input));
 check(grouped.grouped&&grouped.supported[residualSlot]);
 check(grouped.stems[residualSlot]==source);
 check(!grouped.hits[residualSlot].empty());
 for(const auto& hit:grouped.hits[residualSlot])
  check(hit.instrument==Instrument::Unknown&&hit.instrumentConfidence==0);
}
static void groupedLabelsAndResidualOwnership(){
 const double sr=44100.;const int n=44100;
 Audio source(2,std::vector<float>(n));
 NeuralSeparation input;input.valid=true;input.adaptive=true;
 for(int slot:{6,7,8}){input.supported[slot]=true;input.stems[slot]=source;}
 for(int slot:{6,7,8}){
  const int onset=slot==6?5000:slot==7?18000:30000;
  Hit h;h.sample=onset;h.instrument=modelClasses[slot];
  h.instrumentConfidence=slot==6?.8f:slot==7?.7f:.9f;
  input.hits[slot].push_back(h);
  for(size_t c=0;c<source.size();++c)for(int j=0;j<800;++j){
   const float value=float(.5*std::exp(-j/120.)*std::cos(j*.2));
   source[c][size_t(onset+j)]=value;input.stems[slot][c][size_t(onset+j)]=value;
  }
 }
 auto grouped=groupVisibleStems(source,sr,120,std::move(input));
 check(grouped.supported[6]&&!grouped.supported[7]&&grouped.supported[residualSlot]);
 check(grouped.hits[6].size()==2);
 for(const auto& hit:grouped.hits[6]){
  check(hit.instrument==Instrument::HandDrum&&hit.sourceSlot==6);
  if(hit.sample==5000)check(hit.acousticSubtype==Instrument::Conga&&hit.instrumentConfidence==.8f);
  else {check(hit.sample==18000);check(hit.acousticSubtype==Instrument::Bongo&&hit.instrumentConfidence==.7f);}
 }
 check(!grouped.hits[residualSlot].empty());
 for(const auto& hit:grouped.hits[residualSlot])
  check(hit.instrument==Instrument::Unknown&&hit.instrumentConfidence==0&&hit.sourceSlot==residualSlot);
 check(std::any_of(grouped.hits[residualSlot].begin(),grouped.hits[residualSlot].end(),
  [](const Hit& hit){return std::abs(hit.sample-30000)<1000;}));
}
static void rawMatchIsUnambiguousAndOwned(){
  for(double sr:{44100.,48000.}){
   NeuralSeparation r;r.valid=true;r.grouped=true;r.supported[6]=true;r.supported[8]=true;r.supported[9]=true;
   auto target=[&](int slot,int sample,Instrument inst){
    Hit h;h.sample=sample;h.sourceSlot=slot;h.instrument=inst;h.instrumentConfidence=.7f;h.confidence=.7f;
    r.hits[size_t(slot)].push_back(h);
   };
   target(6,10000,Instrument::HandDrum);
   target(6,20000,Instrument::HandDrum);
   target(6,30000,Instrument::HandDrum);
   target(6,40000,Instrument::HandDrum);
   target(6,40020,Instrument::HandDrum);
   target(8,50000,Instrument::Unknown);
   target(9,60000,Instrument::Kick);
   auto makeRaw=[](int sample,Instrument inst,float confidence){
    Hit h;h.sample=sample;h.instrument=inst;h.instrumentConfidence=confidence;return h;
   };
   const int window=int(std::lround(sr*.008));
   std::vector<Hit> raw{makeRaw(10000+window,Instrument::Bongo,.9f),
    makeRaw(20000+window+1,Instrument::Conga,.9f),
    makeRaw(30000,Instrument::Bongo,.9f),makeRaw(30001,Instrument::Conga,.9f),
    makeRaw(40010,Instrument::Bongo,.9f),makeRaw(50000,Instrument::Timbale,.9f),
    makeRaw(60000,Instrument::Kick,.9f)};
   inheritRawClassification(r,raw,sr);
   const auto& hit=r.hits[6][0];
   check(hit.instrument==Instrument::HandDrum&&hit.acousticSubtype==Instrument::Bongo);
   check(hit.sourceSlot==6&&hit.instrumentConfidence==.7f&&hit.confidence==.7f);
   for(size_t i=1;i<r.hits[6].size();++i)
    check(r.hits[6][i].acousticSubtype==Instrument::Unknown);
   check(r.hits[8][0].instrument==Instrument::Unknown&&r.hits[8][0].acousticSubtype==Instrument::Unknown);
   check(r.hits[9][0].instrument==Instrument::Kick&&r.hits[9][0].acousticSubtype==Instrument::Unknown);
   raw[0].instrumentConfidence=.60f;
   inheritRawClassification(r,raw,sr);
   check(r.hits[6][0].instrumentConfidence==.60f&&r.hits[6][0].confidence==.60f);
   r.hits[6][0].instrumentManual=true;r.hits[6][0].acousticSubtype=Instrument::Unknown;
   inheritRawClassification(r,raw,sr);
   check(r.hits[6][0].acousticSubtype==Instrument::Unknown);
  }
}
static void swingChain177(){
 const double sr=44100.;const int n=100000;
 NeuralSeparation r;r.valid=true;r.supported[6]=true;
 r.stems[6]=Audio(2,std::vector<float>(n));
 std::vector<Hit> hits;
 // Odd subdivisions, equal requested offsets; adjacent ownership overlaps 177.
 for(int sample:{5513,16538,27563,38588}){
  Hit h;h.sourceSlot=6;h.instrument=Instrument::HandDrum;h.instrumentConfidence=1;
  h.sample=sample;h.regionBegin=sample-221;h.regionEnd=sample+11025-44;hits.push_back(h);
 }
 r.hits[6]=hits;
 Settings s;s.bpm=120;s.gridLock=true;s.independentTiming=true;
 s.globalTiming.preset=Preset::Straight;s.globalTiming.swing=65;s.globalTiming.strength=100;s.globalTiming.divisions=4;
 std::vector<SwingEventDiagnostic> d;
 auto dest=isolatedTargets(hits,r,n,sr,s,&d);
 check(dest==isolatedTargets(hits,r,n,sr,s)&&d.size()==4);
 for(size_t i=0;i<hits.size();++i){
  check(dest[i]>hits[i].sample);
  check(dest[i]-hits[i].sample==dest[0]-hits[0].sample);
  if(i)check(hits[i-1].regionEnd+dest[i-1]-hits[i-1].sample-(hits[i].regionBegin+dest[i]-hits[i].sample)==177);
 }
 hits.back().locked=true;
 dest=isolatedTargets(hits,r,n,sr,s,&d);
 for(size_t i=0;i<hits.size();++i)check(dest[i]==hits[i].sample);
}
int main(){
 residualCandidatesStayUnclassified();
 groupedLabelsAndResidualOwnership();
 rawMatchIsUnambiguousAndOwned();
 groupedHandDrumRegionsKeepFastAttacks();
 groupedClapRegionsKeepFastAttacks();
 swingChain177();
 fourBongoDiagnostics();
 swingOwnership();
 swingCollisions();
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
