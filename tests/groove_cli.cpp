// Portable float PCM stream: uint32 n, planar stereo, followed by onset/score records.
// --detect emits little-endian uint32 count then uint32 sample offsets.
// --presence emits 15 floats per input and uses the complete supplied window.
// The plugin's Generate class selector is limited to Conga / Bongo and Shaker / Tambourine.
#include "GrooveEngine.h"
#include "OffgridEngine.h"
#include "DrumEngine.h"
#include "BassSubDetector.h"
#include <iostream>
#include <cstdint>
#include <cstring>
#include <iomanip>
#include <algorithm>
#include <fstream>
#include <cmath>
#include <cstdlib>
#include <locale>

// Read RIFF PCM16/24/32 or IEEE float32, mono/stereo, at native rate.
static bool readSwingWav(const char* path,groove::Audio& a,double& sr){
 std::ifstream in(path,std::ios::binary);
 auto read=[&](unsigned char* p,size_t n){return bool(in.read(reinterpret_cast<char*>(p),n));};
 auto u16=[](const unsigned char* p){return uint32_t(p[0])|(uint32_t(p[1])<<8);};
 auto u32=[](const unsigned char* p){return uint32_t(p[0])|(uint32_t(p[1])<<8)|(uint32_t(p[2])<<16)|(uint32_t(p[3])<<24);};
 unsigned char head[12];if(!read(head,12)||std::memcmp(head,"RIFF",4)||std::memcmp(head+8,"WAVE",4))return false;
 uint32_t format=0,channels=0,rate=0,bits=0,align=0;std::streampos dataPos{};uint32_t dataSize=0;
 unsigned char chunk[8];
 while(read(chunk,8)){
  uint32_t size=u32(chunk+4);auto start=in.tellg();
  if(!std::memcmp(chunk,"fmt ",4)){
   unsigned char fmt[16];if(size<16||!read(fmt,16))return false;
   format=u16(fmt);channels=u16(fmt+2);rate=u32(fmt+4);align=u16(fmt+12);bits=u16(fmt+14);
  }else if(!std::memcmp(chunk,"data",4)){dataPos=start;dataSize=size;}
  if(format&&dataSize)break;
  in.seekg(start+std::streamoff(size)+std::streamoff(size&1));
 }
 if((channels!=1&&channels!=2)||rate<8000||rate>192000||
    !((format==1&&(bits==16||bits==24||bits==32))||(format==3&&bits==32))||
    align!=channels*(bits/8)||!align||dataSize%align)return false;
 uint32_t n=dataSize/align;if(n<8||n>rate*60u)return false;
 in.clear();in.seekg(dataPos);a.assign(2,std::vector<float>(n));sr=rate;
 for(uint32_t j=0;j<n;++j)for(uint32_t c=0;c<channels;++c){
  unsigned char b[4]{};if(!read(b,bits/8))return false;
  uint32_t raw=u32(b);float v=0;
  if(format==3)std::memcpy(&v,&raw,4);
  else {double scale=std::ldexp(1.,bits-1);double signedValue=raw>=scale?double(raw)-2*scale:double(raw);v=float(signedValue/scale);}
  if(!std::isfinite(v))return false;
  a[c][j]=v;if(channels==1)a[1][j]=v;
 }
 return true;
}
static int instrumentCsv(int argc,char** argv){
 using namespace groove;
 if(argc!=4){std::cerr<<"Usage: groove_cli --instrument-diagnostics input.wav BPM\n";return 2;}
 char* end=nullptr;double bpm=std::strtod(argv[3],&end);
 if(end==argv[3]||*end||!std::isfinite(bpm)||bpm<60||bpm>200){
  std::cerr<<"BPM must be between 60 and 200\n";return 2;
 }
 Audio a;double sr=0;
 if(!readSwingWav(argv[2],a,sr)){
  std::cerr<<"Unsupported or invalid WAV (mono/stereo PCM16/24/32 or float32, max 60 seconds)\n";return 3;
 }
 const auto evidence=analyseKickPresence099(a,sr);
 const bool allow=evidence.valid&&evidence.allow;
 auto hits=detect(a,sr,Profile::Auto,55);
 classifyInstruments(a,sr,hits,allow);
 auto drums=analyseGridDrums(a,sr,bpm,allow);
 applyGridLabels(hits,drums,sr);
 auto separated=separateAdaptive0102(a,sr,{},allow,55,12);
 if(!separated.valid){std::cerr<<"Separation unavailable at this sample rate or failed\n";return 4;}
 for(int k:{9,4}){
  const auto inst=modelClasses[size_t(k)];
  const int count=k==9?drums.removableKicks:drums.removableClaps;
  if(separated.supported[size_t(k)]||count<2)continue;
  separated.stems[size_t(k)]=k==9?drums.kick:drums.clap;
  for(const auto& event:drums.events)if(event.instrument==inst){
   Hit h;h.sample=event.sample;h.instrument=inst;h.confidence=event.confidence;
   h.instrumentConfidence=event.confidence;separated.hits[size_t(k)].push_back(h);
  }
  separated.supported[size_t(k)]=!separated.hits[size_t(k)].empty();
 }
 separated=groupVisibleStems(a,sr,bpm,std::move(separated));
 inheritRawClassification(separated,hits,sr);
 const auto isolated=isolatedHits(separated);
 std::cout.imbue(std::locale::classic());std::cout<<std::setprecision(9);
 std::cout<<"stage,sample,time_ms,slot,instrument,confidence,conga_score,bongo_score,kick_score,region_begin,region_end,acoustic_subtype\n";
 auto write=[&](const char* stage,const Hit& h,int slot){
  std::cout<<stage<<','<<h.sample<<','<<h.sample*1000./sr<<','<<slot<<','
           <<instrumentName(h.instrument)<<','<<h.instrumentConfidence<<','
           <<h.classPresence[6]<<','<<h.classPresence[7]<<','<<h.classPresence[9]<<','
           <<h.regionBegin<<','<<h.regionEnd<<','<<instrumentName(h.acousticSubtype)<<'\n';
 };
 for(const auto& h:hits)write("raw",h,-1);
 for(const auto& h:isolated)write("isolated",h,sourceSlotFor(separated,h));
 for(bool experimental:{false,true})for(const auto& region:detectBassSubRegions(a,sr,experimental)){
  Hit h;h.sample=region.begin;h.regionBegin=region.begin;h.regionEnd=region.end;
  write(experimental?"bass_beta":"bass_stable",h,-1);
 }
 std::cerr<<"sample_rate="<<sr<<" allow_kick="<<allow<<" raw="<<hits.size()
          <<" isolated="<<isolated.size()<<" residual_slot="<<residualSlot<<'\n';
 return std::cout?0:5;
}
static int onsetRejectCsv(int argc,char** argv){
 using namespace groove;
 if(argc!=3){std::cerr<<"Usage: groove_cli --onset-reject input.wav\n";return 2;}
 Audio a;double sr=0;
 if(!readSwingWav(argv[2],a,sr)){std::cerr<<"Unsupported or invalid WAV\n";return 3;}
 DetectDiagnostics diag;
 auto hits=detect(a,sr,Profile::Auto,55,false,&diag);
 std::cout.imbue(std::locale::classic());std::cout<<std::setprecision(9);
 std::cout<<"kind,sample,reason,ratio,needed\n";
 for(const auto& h:hits)std::cout<<"hit,"<<h.sample<<",accepted,"<<h.confidence<<",0\n";
 for(const auto& r:diag.rejectedOnsets){
  const char* why=r.reason==DetectRejection::GlobalThreshold?"global":r.reason==DetectRejection::LocalThreshold?"local":"min_separation";
  std::cout<<"rejected,"<<r.sample<<','<<why<<','<<r.ratio<<','<<r.needed<<'\n';
 }
 return std::cout?0:5;
}
static int swingCsv(int argc,char** argv){
 using namespace groove;
 if(argc!=6){std::cerr<<"Usage: groove_cli --swing-diagnostics input.wav BPM preset(0-8) swing(50-75)\n";return 2;}
 auto number=[](const char* p,double& v){char* end=nullptr;v=std::strtod(p,&end);return end!=p&&!*end&&std::isfinite(v);};
 double bpm,preset,swing;
 if(!number(argv[3],bpm)||!number(argv[4],preset)||!number(argv[5],swing)||bpm<=0||bpm>400||preset<0||preset>8||preset!=std::floor(preset)||swing<50||swing>75)return 2;
 Audio a;double sr=0;if(!readSwingWav(argv[2],a,sr)){std::cerr<<"Unsupported or invalid WAV (mono/stereo PCM16/24/32 or float32, max 60 seconds)\n";return 3;}
 auto r=groupVisibleStems(a,sr,bpm,separateAdaptive0102(a,sr,{},true,55,12));
 if(!r.valid){std::cerr<<"Separation failed\n";return 4;}
 auto hits=isolatedHits(r);markStructuralHits(hits,sr,bpm);
 Settings s;s.bpm=bpm;s.gridLock=true;s.lockKicks=true;s.lockClaps=false;s.independentTiming=true;
 s.globalTiming.preset=Preset(int(preset));s.globalTiming.swing=swing;s.globalTiming.strength=85;
 std::vector<SwingEventDiagnostic> d;auto dest=isolatedTargets(hits,r,int(a[0].size()),sr,s,&d);
 std::cout.imbue(std::locale::classic());std::cout<<std::setprecision(10);
 std::cout<<"event_id,slot,instrument,acoustic_subtype,onset_sample,destination_sample,onset_ms,destination_ms,requested_offset_ms,applied_offset_ms,blocked_reason,region_begin,region_end,collision_peer_onset,collision_peer_slot,overlap_before_samples,overlap_after_samples,safe_offset_ms\n";
 for(size_t i=0;i<hits.size();++i){
  const auto& h=hits[i];const auto& x=d[i];
  std::cout<<x.eventId<<','<<sourceSlotFor(r,h)<<','<<instrumentName(x.instrument)<<','<<instrumentName(x.acousticSubtype)<<','<<h.sample<<','<<dest[i]<<','<<h.sample*1000./sr<<','<<dest[i]*1000./sr<<','<<x.requestedOffset<<','<<x.appliedOffset<<','<<x.blockedReason<<','<<x.regionBegin<<','<<x.regionEnd<<','<<x.collisionPeerOnset<<','<<x.collisionPeerSlot<<','<<x.overlapBeforeSamples<<','<<x.overlapAfterSamples<<','<<x.safeOffsetMs<<'\n';
 }
 std::cerr<<"Events: "<<hits.size()<<"; sample rate: "<<sr<<"; BPM: "<<bpm<<"; preset: "<<preset<<"; swing: "<<swing<<'\n';
 return std::cout?0:5;
}
int main(int argc,char**argv){
 using namespace groove;
 if(argc>1&&std::strcmp(argv[1],"--instrument-diagnostics")==0)return instrumentCsv(argc,argv);
 if(argc>1&&std::strcmp(argv[1],"--swing-diagnostics")==0)return swingCsv(argc,argv);
 if(argc>1&&std::strcmp(argv[1],"--onset-reject")==0)return onsetRejectCsv(argc,argv);
 bool diagnostics=false;
 for(int i=1;i<argc;++i)if(std::strcmp(argv[i],"--diagnostics")==0)diagnostics=true;
 // Allow diagnostics before or after the existing mode.
 if(argc>1&&std::strcmp(argv[1],"--diagnostics")==0){--argc;++argv;}
 bool compare=argc>1&&std::strcmp(argv[1],"--compare-windows")==0;
 bool compareNormal=false, isolated=false;
 for(int i=2;i<argc;++i){if(std::strcmp(argv[i],"--detect-default")==0)compareNormal=true;if(std::strcmp(argv[i],"--isolated-one-shot")==0)isolated=true;}
 uint64_t inputIndex=0;
 bool presence=argc>1&&std::strcmp(argv[1],"--presence")==0;
 bool transfer=argc>1&&std::strcmp(argv[1],"--transfer")==0;
 bool candidate=argc>1&&std::strcmp(argv[1],"--candidate")==0;
 bool dense48=argc>1&&std::strcmp(argv[1],"--096-48")==0;
 bool dense96=argc>1&&std::strcmp(argv[1],"--096-96")==0;
 bool dense=argc>1&&(std::strcmp(argv[1],"--096")==0||dense48||dense96);
 bool denseScores=argc>1&&std::strcmp(argv[1],"--096-scores")==0;
 bool new48=argc>1&&std::strcmp(argv[1],"--097-48")==0;
 bool new96=argc>1&&std::strcmp(argv[1],"--097-96")==0;
 bool newDense=argc>1&&(std::strcmp(argv[1],"--097")==0||new48||new96);
 bool newScores=argc>1&&std::strcmp(argv[1],"--097-scores")==0;
 bool hand=argc>1&&std::strcmp(argv[1],"--095")==0;
 bool next=argc>1&&std::strcmp(argv[1],"--094")==0;
 bool normalDetect=argc>1&&std::strcmp(argv[1],"--detect-default")==0;
 if(argc>1&&std::strcmp(argv[1],"--thresholds")==0){for(auto c:modelClasses)std::cout<<recognitionThreshold(c)<<" ";return 0;}
 uint32_t n=0;
 while(std::cin.read(reinterpret_cast<char*>(&n),4)){
  if(n<8||n>44100u*60u)return 2;
  Audio a(2,std::vector<float>(n));
  for(auto& c:a)if(!std::cin.read(reinterpret_cast<char*>(c.data()),4*n))return 3;
  if(compare){
   DetectDiagnostics policyDiag;
   auto hits=detect(a,44100,Profile::Auto,compareNormal?55:65,!compareNormal);
   auto policyHits=isolated?detect(a,44100,Profile::Auto,compareNormal?55:65,!compareNormal,&policyDiag,DetectionContext::IsolatedOneShot):hits;
   std::cout<<std::setprecision(9);
   auto array=[](const Presence& p){std::cout<<"[";for(size_t k=0;k<p.size();++k){if(k)std::cout<<",";std::cout<<p[k];}std::cout<<"]";};
   auto record=[&](int onset,int end,RecognitionWindow window=RecognitionWindow::Default){
    RecognitionDiagnostics d;auto p=recogniseAt(a,44100,onset,end,&d,window);
    auto top=std::max_element(p.begin(),p.end())-p.begin();
    std::cout<<"{\"valid\":"<<(d.valid?"true":"false")<<",\"end\":"<<d.end<<",\"longerEnd\":"<<d.longerEnd<<",\"observesTail\":"<<(d.observesTail?"true":"false")<<",\"closed\":"<<d.closed<<",\"tailRatio\":"<<d.tailRatio<<",\"familyBlend\":";array(d.familyBlend);
    std::cout<<",\"subtypeStage\":";array(d.subtypeStage);
    std::cout<<",\"candidateStage\":";array(d.candidateStage);
    std::cout<<",\"finalStage\":";array(p);
    std::cout<<",\"topIndex\":"<<top<<",\"topRejected\":"<<(!d.valid||p[top]<recognitionThreshold(modelClasses[top])?"true":"false")<<",\"congaRejected\":"<<(!d.valid||p[6]<recognitionThreshold(modelClasses[6])?"true":"false")<<"}";
   };
   std::cout<<"{\"input\":"<<inputIndex++<<",\"frames\":"<<n<<",\"thresholds\":[";
   for(size_t k=0;k<modelClasses.size();++k){if(k)std::cout<<",";std::cout<<recognitionThreshold(modelClasses[k]);}
   std::cout<<"],\"events\":[";
   for(size_t k=0;k<hits.size();++k){if(k)std::cout<<",";int onset=hits[k].sample,end=k+1<hits.size()?hits[k+1].sample:int(n);
    std::cout<<"{\"onset_ms\":"<<onset*1000./44100<<",\"onset\":"<<onset<<",\"truncated\":";record(onset,end);
    std::cout<<",\"full\":";record(onset,int(n));std::cout<<"}";
   }
   std::cout<<"]";
   if(isolated){
    std::cout<<",\"suppressedOneShotReattacks\":"<<policyDiag.suppressedOneShotReattacks<<",\"policyEvents\":[";
    for(size_t k=0;k<policyHits.size();++k){
     if(k)std::cout<<",";
     int onset=policyHits[k].sample,end=k+1<policyHits.size()?policyHits[k+1].sample:int(n);
     std::cout<<"{\"onset\":"<<onset<<",\"onset_ms\":"<<onset*1000./44100<<",\"recognition\":";
     record(onset,end,RecognitionWindow::IsolatedOneShot);std::cout<<"}";
    }
    std::cout<<"]";
   }
   std::cout<<"}\n";
  }
  else if(newScores){auto v=handDrumFrameScores097(a,44100);uint32_t count=v.size();std::cout.write(reinterpret_cast<char*>(&count),4);std::cout.write(reinterpret_cast<char*>(v.data()),4*v.size());}
  else if(newDense){auto hits=detectHandDrum097(a,new48?48000:new96?96000:44100);uint32_t count=hits.size();std::cout.write(reinterpret_cast<char*>(&count),4);for(auto&h:hits){uint32_t t=h.sample;std::cout.write(reinterpret_cast<char*>(&t),4);}}
  else if(denseScores){auto v=handDrumFrameScores096(a,44100);uint32_t count=v.size();std::cout.write(reinterpret_cast<char*>(&count),4);std::cout.write(reinterpret_cast<char*>(v.data()),4*v.size());}
  else if(dense){auto hits=detectHandDrum096(a,dense48?48000:dense96?96000:44100);uint32_t count=hits.size();std::cout.write(reinterpret_cast<char*>(&count),4);for(auto&h:hits){uint32_t t=h.sample;std::cout.write(reinterpret_cast<char*>(&t),4);}}
  else if(hand){auto p=recogniseAt095Experimental(a,44100,0,n);std::cout.write(reinterpret_cast<char*>(p.data()),4*p.size());}
  else if(next){auto p=recogniseAt094Experimental(a,44100,0,n);std::cout.write(reinterpret_cast<char*>(p.data()),4*p.size());}
  else if(candidate||transfer){auto p=recogniseAt093Experimental(a,44100,0,n,transfer);std::cout.write(reinterpret_cast<char*>(p.data()),4*p.size());}
  else if(presence){auto p=recogniseAt(a,44100,0,n);std::cout.write(reinterpret_cast<char*>(p.data()),4*p.size());}
  else {DetectDiagnostics diag;auto hits=detect(a,44100,Profile::Auto,normalDetect?55:65,!normalDetect,diagnostics?&diag:nullptr);
   if(diagnostics)std::cerr<<"{"<<"\"framesAnalyzed\":"<<diag.framesAnalyzed<<",\"rejectedGlobalThreshold\":"<<diag.rejectedGlobalThreshold<<",\"rejectedNonPeak\":"<<diag.rejectedNonPeak<<",\"rejectedLocalThreshold\":"<<diag.rejectedLocalThreshold<<",\"rejectedEmptyContext\":"<<diag.rejectedEmptyContext<<",\"minSeparationConflicts\":"<<diag.minSeparationConflicts<<",\"rejectedMinSeparation\":"<<diag.rejectedMinSeparation<<",\"replacedPreviousHit\":"<<diag.replacedPreviousHit<<",\"acceptedNearReattack\":"<<diag.acceptedNearReattack<<",\"finalHits\":"<<diag.finalHits<<"}\n";uint32_t count=hits.size();std::cout.write(reinterpret_cast<char*>(&count),4);for(auto&h:hits){uint32_t t=h.sample;std::cout.write(reinterpret_cast<char*>(&t),4);}}
  std::cout.flush();
 }
}
