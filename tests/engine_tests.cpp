#include "GrooveEngine.h"
#ifdef NDEBUG
#undef NDEBUG
#endif
#include <cassert>
#include <cmath>
#include <iostream>
#include <random>
using namespace groove;
int main(){
    assert(tempoHintFromFilename("Loop_128_Hats",1.875).value()==128);
    assert(!tempoHintFromFilename("Loop_128_Hats",2.3));
    assert(!tempoHintFromFilename("Loop_90_180_Hats",2.6666666667));
    assert(!tempoHintFromFilename("No-tempo",3.75));
    assert(tempoHintFromFilename("Reference_128BPM",1.933).value()==128);
    const int sr=48000,n=sr*2; Audio a(2,std::vector<float>(n));
    std::mt19937 rng(7);std::uniform_real_distribution<float>d(-1,1);
    // Eight alternating, naturally off-grid percussive bursts; stereo.
    std::vector<int> trueHits;
    for(int j=0;j<12;++j){
        int pos=5000+j*5625+(j%3)*120;trueHits.push_back(pos);
        for(int i=0;i<1200;++i){float v=d(rng)*std::exp(-i/210.f);a[0][pos+i]=v;a[1][pos+i]=v*.75f;}
    }
    auto hits=detect(a,sr,Profile::Hats,55);
    int matched=0;for(int p:trueHits)for(auto h:hits)if(std::abs(h.sample-p)<480){++matched;break;}
    std::cout<<"Synthetic hit detection: "<<matched<<"/"<<trueHits.size()<<"; detected "<<hits.size()<<"\n";
    assert(matched>=11&&hits.size()<=16);
    Settings s;s.preset=Preset::Straight;s.strength=100;s.swing=58;s.lockKicks=false;
    Hit off{int(60./128/4*sr),1,0,false,0};
    assert(std::abs(offsetMs(off,0,sr,s)-18.75)<.0001);
    s.strength=0;assert(render(a,hits,sr,s)==a);
    s.strength=100;auto out=render(a,hits,sr,s);assert(out.size()==a.size()&&out[0].size()==a[0].size()&&out!=a);
    s.freeMode=true;hits[0].manualMs=8;auto t=targets(hits,n,sr,s);assert(t[0]-hits[0].sample==384);
    hits[0].locked=true;t=targets(hits,n,sr,s);assert(t[0]==hits[0].sample);
    Audio silence(2,std::vector<float>(sr,0));assert(detect(silence,sr).empty());
    // Stereo antiphase source: the detector evaluates channels independently.
    Audio antiphase=a;for(size_t i=0;i<antiphase[0].size();++i)antiphase[1][i]=-antiphase[0][i];
    auto anti=detect(antiphase,sr,Profile::Shakers,55);
    int matchedAnti=0;for(int p:trueHits)for(auto h:anti)if(std::abs(h.sample-p)<480){++matchedAnti;break;}
    assert(matchedAnti>=11);
    std::cout<<"Antiphase stereo detection: "<<matchedAnti<<"/"<<trueHits.size()<<"\n";
    // A soft low/mid percussive burst with varying amplitude.
    Audio drums(1,std::vector<float>(n));std::vector<int> drumHits;
    for(int k=0;k<8;++k){int p=4000+k*10000;drumHits.push_back(p);
        for(int i=0;i<3600;++i){const float amp=k%2?.28f:.7f;drums[0][p+i]=amp*std::exp(-i/700.f)*(std::sin(i*.042f)+.25f*std::sin(i*.113f)+.12f*d(rng));}}
    auto dh=detect(drums,sr,Profile::Percussion,65);int dm=0;
    for(int p:drumHits)for(auto h:dh)if(std::abs(p-h.sample)<600){++dm;break;}
    std::cout<<"Synthetic low/mid drum hits: "<<dm<<"/"<<drumHits.size()<<"; detected "<<dh.size()<<"\n";
    assert(dm>=7);
    // Continuous textured loop. At a positive displacement the decay stretch
    // should not leave a run of all-zero output samples (v0.1 did).
    Audio texture(2,std::vector<float>(sr));
    for(int i=0;i<sr;++i){texture[0][i]=.2f+.1f*std::sin(i*.125f);texture[1][i]=-.6f*texture[0][i];}
    std::vector<Hit> marks={{0,1,0,false,0},{sr/4,1,0,false,0},{sr/2,1,0,false,28},{sr*3/4,1,0,false,0}};
    Settings f;f.freeMode=true;auto shifted=render(texture,marks,sr,f);int zero=0;
    for(int i=0;i<sr;++i){if(shifted[0][i]==0.f)++zero;assert(std::abs(shifted[1][i]+.6f*shifted[0][i])<1e-6f);}
    assert(zero==0);
    // When the very first transient is moved away from sample 0, leave the
    // intentional leading space rather than silently discarding that edit.
    marks[0].manualMs=8;auto moved=render(texture,marks,sr,f);
    assert(moved[0][0]==0&&moved[0][384]!=0);
    // A reference with known 16th swing and a common 25 ms phase offset.
    Audio reference(2,std::vector<float>(sr*4));
    const double sixteenth=60./128/4*sr;
    for(int k=0;k<32;++k){
        int p=int(std::lround(1200+k*sixteenth+(k%2?900:0)));
        for(int i=0;i<1300&&p+i<int(reference[0].size());++i){
            float v=d(rng)*std::exp(-i/195.f);
            reference[0][p+i]=v;reference[1][p+i]=v*.75f;
        }
    }
    auto map=extractGroove(reference,sr,128);
    std::cout<<"Extracted reference phase: "<<map.phaseMs<<" ms; odd timing: "<<map.offsets[1]*sixteenth*1000/sr<<" ms\n";
    assert(map.valid&&map.hitsUsed>=25);
    assert(std::abs(map.phaseMs-25)<8);
    assert(std::abs(map.offsets[1]*sixteenth*1000/sr-18.75)<8);
    Settings gf;gf.referenceMode=true;gf.reference=map;gf.bpm=128;gf.strength=100;gf.lockKicks=false;
    Hit straight{int(std::lround(sixteenth)),1,0,false,0};
    assert(std::abs(offsetMs(straight,0,sr,gf)-18.75)<8);
    gf.strength=0;assert(offsetMs(straight,0,sr,gf)==0);
    gf.strength=100; gf.reference={};assert(offsetMs(straight,0,sr,gf)==0);
    assert(!extractGroove(silence,sr,128).valid);
    assert(genreGroove(Preset::House2026).valid&&genreGroove(Preset::TechHouseGroove).valid);
    // Instrument labels are editable and can restrict processing to a family.
    std::vector<Hit> typed={{int(sixteenth),1,0,false,0,Instrument::HiHat,.9f,false},
                            {int(sixteenth*3),1,0,false,0,Instrument::Conga,.9f,false}};
    Settings fs;fs.bpm=128;fs.preset=Preset::Straight;fs.swing=60;fs.strength=100;fs.lockKicks=false;
    fs.applyTo=Instrument::HiHat;auto filtered=targets(typed,sr*2,sr,fs);
    assert(filtered[0]>typed[0].sample&&filtered[1]==typed[1].sample);
    fs.applyTo=Instrument::HandDrum;filtered=targets(typed,sr*2,sr,fs);
    assert(filtered[0]==typed[0].sample&&filtered[1]>typed[1].sample);
    assert(instrumentMatches(Instrument::TopPerc,Instrument::Shaker));
    assert(!instrumentMatches(Instrument::Conga,Instrument::Bongo));
    typed[0].instrumentManual=true;classifyInstruments(a,sr,typed);
    assert(typed[0].instrument==Instrument::HiHat);
    auto features=instrumentFeatures(a,sr,5000);
    for(double f:features)assert(std::isfinite(f));
    std::cout<<"PASS: tempo math, stereo shape, zero-strength null, free offset, lock, silence, continuous tail, first-hit edit and instrument filtering\n";
}
