// Portable float PCM stream: uint32 n, planar stereo, followed by onset/score records.
// --detect emits little-endian uint32 count then uint32 sample offsets.
// --presence emits 15 floats per input and uses the complete supplied window.
#include "GrooveEngine.h"
#include "OffgridEngine.h"
#include <iostream>
#include <cstdint>
#include <cstring>
int main(int argc,char**argv){
 using namespace groove;
 bool diagnostics=false;
 for(int i=1;i<argc;++i)if(std::strcmp(argv[i],"--diagnostics")==0)diagnostics=true;
 // Allow diagnostics before or after the existing mode.
 if(argc>1&&std::strcmp(argv[1],"--diagnostics")==0){--argc;++argv;}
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
  if(newScores){auto v=handDrumFrameScores097(a,44100);uint32_t count=v.size();std::cout.write(reinterpret_cast<char*>(&count),4);std::cout.write(reinterpret_cast<char*>(v.data()),4*v.size());}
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
