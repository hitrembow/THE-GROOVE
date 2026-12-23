#include "CreativeEngine.h"
#include "PatternStats09.h"
#include "RhythmFamilies091.h"
#include "RhythmFamilies099.h"
#include <algorithm>
#include <cmath>
#include <random>
#include <numeric>
namespace groove {
namespace {
constexpr double PI=3.141592653589793;
float rmsAt(const Audio& a,int pos,int length){double e=0;int n=0;for(auto&c:a)for(int j=std::max(0,pos);j<std::min(int(c.size()),pos+length);++j){e+=double(c[j])*c[j];++n;}return n?float(std::sqrt(e/n)):0;}
bool valid(const Audio& a){return !a.empty()&&!a.front().empty()&&std::all_of(a.begin(),a.end(),[&](auto& c){return c.size()==a.front().size();});}
int modelIndex(Instrument inst){for(int i=0;i<int(modelClasses.size());++i)if(modelClasses[i]==inst)return i;return -1;}
}
RhythmPattern transferPattern(const Audio& a,double sr,double bpm,Instrument inst,const NeuralSeparation* sep){
 RhythmPattern p;if(!valid(a)||sr<=0||bpm<=0)return p;double beatSamples=sr*60/bpm;
 p.beats=std::max(1.,std::round(a.front().size()/beatSamples));
 std::vector<Hit> h;Audio grouped;const Audio* x=&a;
 if(inst!=Instrument::All&&sep&&sep->valid){
    grouped=Audio(a.size(),std::vector<float>(a[0].size()));bool found=false;
    for(size_t k=0;k<modelClasses.size();++k)if(sep->supported[k]&&instrumentMatches(inst,stemInstrument(*sep,k))&&sep->stems[k].size()==a.size()&&std::all_of(sep->stems[k].begin(),sep->stems[k].end(),[&](const auto& ch){return ch.size()==a[0].size();})){
        found=true;h.insert(h.end(),sep->hits[k].begin(),sep->hits[k].end());
        for(size_t c=0;c<a.size();++c)for(size_t q=0;q<a[c].size();++q)grouped[c][q]+=sep->stems[k][c][q];
    }
    if(!found)return p;x=&grouped;
 }
 else {h=detect(a,sr,Profile::Auto,75);classifyInstruments(a,sr,h,true);if(inst!=Instrument::All)h.erase(std::remove_if(h.begin(),h.end(),[&](auto& q){return !instrumentMatches(inst,q.instrument);}),h.end());}
 std::stable_sort(h.begin(),h.end(),[](auto& l,auto&r){return l.sample<r.sample;});
 float peak=0;for(auto& q:h){float v=rmsAt(*x,q.sample,int(.025*sr));if(q.sample/beatSamples>=p.beats||(!p.hits.empty()&&q.sample/beatSamples-p.hits.back().beat<(sep&&sep->grouped?1./beatSamples:inst==Instrument::HandDrum?.014*sr/beatSamples:.008)))continue;p.hits.push_back({q.sample/beatSamples,v,false});peak=std::max(peak,v);}
 if(peak>1e-8f)for(auto& q:p.hits)q.gain=std::clamp(q.gain/peak,.06f,1.f);
 return p;
}
RhythmPattern fitPatternLength(const RhythmPattern& in,int bars){
 RhythmPattern out;out.beats=std::clamp(bars,1,8)*4.;out.learned=in.learned;
 if(in.beats<=0||in.hits.empty())return out;
 for(double base=0;base<out.beats;base+=in.beats)for(auto h:in.hits){h.beat+=base;if(h.beat>=0&&h.beat<out.beats)out.hits.push_back(h);}
 return out;
}
RhythmPattern generatePattern(Instrument inst,int bars,double density,double complexity,double gr,uint32_t seed,const RhythmPattern& keep,int style){
 RhythmPattern p;p.beats=std::clamp(bars,1,8)*4;auto k=modelIndex(inst);p.learned=k>=0&&pattern09::sources[k]>=3;
 std::mt19937 rng(seed);std::uniform_real_distribution<double> u(0,1);std::normal_distribution<double> normal(0,1);density=std::clamp(density,0.,1.);complexity=std::clamp(complexity,0.,1.);gr=std::clamp(gr,0.,1.);
 for(auto hit:keep.hits)if(hit.locked&&hit.beat>=0&&hit.beat<p.beats)p.hits.push_back(hit);
 int fam=inst==Instrument::Shaker?0:(inst==Instrument::Conga||inst==Instrument::Bongo||inst==Instrument::HandDrum)?1:-1;
 if(fam>=0){
    p.learned=true;std::array<double,8> weights{};
    for(int c=0;c<8;++c){
       int b=(fam*8+c)*32;double density=0,micro=0;for(int j=0;j<32;++j){density+=rhythm099::probability[b+j];micro+=std::abs(rhythm099::offset[b+j])*rhythm099::probability[b+j];}
       micro/=std::max(1.,density);
       double bias=style==1?1.+4.*micro:style==2?1./(.15+micro):style==3?.3+density/10.:1.;
       weights[c]=rhythm099::weight[fam*8+c]*bias;
    }
    std::discrete_distribution<int> cluster(weights.begin(),weights.end());int cls=cluster(rng);
    for(int bar=0;bar<int(p.beats/4);++bar){
      if(bar>0&&complexity>.4&&u(rng)<complexity*.24)cls=cluster(rng);
      int base=(fam*8+cls)*32;
      std::array<int,32> order{};std::iota(order.begin(),order.end(),0);
      std::array<double,32> score{};for(int j=0;j<32;++j)score[j]=rhythm099::probability[base+j]+complexity*.16*(u(rng)-.5);
      std::stable_sort(order.begin(),order.end(),[&](int a,int b){return score[a]>score[b];});
      double typical=0;for(int j=0;j<32;++j)typical+=rhythm099::probability[base+j];
      int count=std::clamp(int(std::round(typical*(.48+1.05*density))),2,32);
      for(int ix=0;ix<count;++ix){
        int j=order[ix];double off=std::clamp(double(rhythm099::offset[base+j])*gr,-.46,.46);
        double beat=std::max(0.,bar*4+(j+off)/8.);
        if(beat>=p.beats||std::any_of(p.hits.begin(),p.hits.end(),[&](auto&h){return std::abs(h.beat-beat)<.035;}))continue;
        float gain=float(std::clamp(double(rhythm099::velocity[base+j])*(1.+(u(rng)-.5)*.12*complexity),.09,1.));
        p.hits.push_back({beat,gain,false});
      }
    }
 }else for(int j=0;j<int(p.beats*4);++j){int slot=j%16;int ix=std::max(0,k)*16+slot;double prob=p.learned?pattern09::probability[ix]:(slot%4==0?.22:slot%4==2?.70:.28);
   prob=std::clamp(prob*(.18+1.9*density)+complexity*.13,0.,.98);if(u(rng)>prob)continue;
   double offset=p.learned?pattern09::offset[ix]+pattern09::spread[ix]*.55*normal(rng):.10*normal(rng);offset=std::clamp(offset*gr,-.46,.46);double beat=std::max(0.,(j+offset)/4);if(std::any_of(p.hits.begin(),p.hits.end(),[&](auto&h){return std::abs(h.beat-beat)<.075;}))continue;
   float v=float(std::clamp((p.learned?pattern09::velocity[ix]:.76)*(1+(u(rng)-.5)*.62),.09,1.));p.hits.push_back({beat,v,false});}
 if(p.hits.empty())p.hits.push_back({.5,.7f,false});std::stable_sort(p.hits.begin(),p.hits.end(),[](auto&a,auto&b){return a.beat<b.beat;});return p;
}
Audio extractShot(const Audio& a,double sr,const NeuralSeparation* sep,Instrument inst){
 if(!valid(a)||sr<=0)return {};if(a[0].size()<sr*1.25)return a;
 if(!sep||!sep->valid||inst==Instrument::All)return {};int k=modelIndex(inst);if(k<0||!sep->supported[k]||sep->hits[k].empty())return {};
 auto& h=sep->hits[k];auto& s=sep->stems[k];int start=std::max(0,h[0].sample-int(.002*sr));int end=std::min(int(s[0].size()),start+int(sr*.7));if(h.size()>1)end=std::min(end,std::max(start+int(.02*sr),h[1].sample-int(.002*sr)));if(end<=start)return {};
 Audio out(s.size());for(size_t c=0;c<s.size();++c)out[c].assign(s[c].begin()+start,s[c].begin()+end);return out;
}
std::vector<Audio> slicePattern(const Audio& a,double sr,const std::vector<Hit>& hits){
 std::vector<Audio> out;if(!valid(a))return out;int n=int(a[0].size());for(size_t k=0;k<hits.size();++k){int start=std::clamp(hits[k].sample-int(.002*sr),0,n-1),end=k+1<hits.size()?std::clamp(hits[k+1].sample-int(.002*sr),start+1,n):n;Audio shot(a.size());for(size_t c=0;c<a.size();++c)shot[c].assign(a[c].begin()+start,a[c].begin()+end);out.push_back(std::move(shot));}return out;
}
Audio resampleShot(const Audio& a,double from,double to){if(!valid(a)||from<=0||to<=0)return {};if(std::abs(from-to)<.01)return a;int n=int(std::round(a[0].size()*to/from));if(n<=0||n>to*30)return {};Audio out(a.size(),std::vector<float>(n));double ratio=from/to,scale=std::max(1.,ratio);for(size_t c=0;c<a.size();++c)for(int j=0;j<n;++j){double pos=j*ratio,sum=0,w=0;int center=int(pos),radius=int(std::ceil(12*scale));for(int k=std::max(0,center-radius);k<std::min(int(a[c].size()),center+radius+1);++k){double z=(k-pos)/scale;if(std::abs(z)>12)continue;double h=(std::abs(z)<1e-8?1.:std::sin(PI*z)/(PI*z))*(.5+.5*std::cos(PI*z/12));sum+=h*a[c][k];w+=h;}out[c][j]=float(sum/std::max(.01,w));}return out;}
bool patternPhaseRisk(const Audio& shot,double sr,double bpm,const RhythmPattern& pat){
 if(!valid(shot)||sr<=0||bpm<=0)return false;int n=int(shot[0].size());
 for(size_t i=0;i<pat.hits.size();++i)for(size_t j=i+1;j<pat.hits.size();++j){
  int delta=int(std::lround((pat.hits[j].beat-pat.hits[i].beat)*60/bpm*sr));
  if(delta<=0||delta>=n)continue;int len=std::min(n-delta,int(.030*sr));if(len<8)continue;
  double xx=0,yy=0,xy=0;for(auto& c:shot)for(int k=0;k<len;k+=2){double a=c[k+delta]*pat.hits[i].gain,b=c[k]*pat.hits[j].gain;xx+=a*a;yy+=b*b;xy+=a*b;}
  if(xx>1e-10&&yy>1e-10&&std::min(xx,yy)/std::max(xx,yy)>.15&&xy/std::sqrt(xx*yy)<-.55)return true;
 }
 return false;
}
static void validateLoopSeam(Audio& loop,double sr){
 if(!valid(loop)||!std::isfinite(sr)||sr<8000||loop[0].size()<4)return;
 const size_t n=loop[0].size();
 float peak=0,jump=0;
 for(const auto& channel:loop){
  for(float sample:channel)peak=std::max(peak,std::abs(sample));
  jump=std::max(jump,std::abs(channel.front()-channel.back()));
 }
 if(jump<=std::max(1e-7f,peak*.001f))return;
 const size_t width=std::min(size_t(std::max(2,int(std::lround(sr*.005)))),n/2);
 if(width<2)return;
 for(auto& channel:loop){
  if(std::abs(channel.front())>1e-8f)
   for(size_t j=0;j<width;++j){
    const double phase=double(j)/(width-1);
    channel[j]*=float(.5-.5*std::cos(PI*phase));
   }
  if(std::abs(channel.back())>1e-8f)
   for(size_t j=0;j<width;++j){
    const double phase=double(width-1-j)/(width-1);
    channel[n-width+j]*=float(.5-.5*std::cos(PI*phase));
   }
 }
}
Audio renderPatternBank(const std::vector<Audio>& shots,double sr,double bpm,const RhythmPattern& pat,int exactSamples){
 if(shots.empty()||!valid(shots.front())||sr<8000||bpm<40||bpm>240||pat.beats<=0||pat.beats>32)return {};
 int n=exactSamples>0?exactSamples:int(std::round(pat.beats*60/bpm*sr));if(n<1||n>sr*45)return {};size_t ch=shots.front().size();for(auto& x:shots)if(valid(x))ch=std::max(ch,x.size());Audio out(ch,std::vector<float>(n));
 size_t idx=0;for(auto h:pat.hits){auto& shot=shots[h.voice>=0?size_t(h.voice)%shots.size():idx++%shots.size()];if(!valid(shot))continue;int len=int(shot[0].size()),lead=0;float maxPeak=0;for(auto& c:shot)for(float x:c)maxPeak=std::max(maxPeak,std::abs(x));if(maxPeak<1e-9)continue;
 for(int j=0;j<std::min(len,int(.025*sr));++j){bool found=false;for(auto& c:shot)if(std::abs(c[j])>=maxPeak*.025){found=true;break;}if(found){lead=j;break;}}
 int fadeIn=std::min(std::max(1,int(.0006*sr)),std::max(1,lead)),fadeOut=std::min(std::max(1,int(.010*sr)),std::max(1,len/4));
 int at=int(std::round(h.beat*60/bpm*sr))-lead;if(h.beat<0||h.beat>=pat.beats)continue;for(int j=0;j<len&&j<n;++j){int i=(at+j)%n;if(i<0)i+=n;double fi=j<fadeIn?.5-.5*std::cos(PI*j/fadeIn):1;double fo=j>=len-fadeOut?.5-.5*std::cos(PI*(len-1-j)/fadeOut):1;for(size_t c=0;c<ch;++c)out[c][i]+=float(shot[std::min(c,shot.size()-1)][j]*h.gain*fi*fo);}}
 validateLoopSeam(out,sr);return out;
}
Audio glueOutput(const Audio& a,double sr,double amount,float& gr){
 gr=0;if(!valid(a)||sr<=0||amount<=0)return a;
 Audio out=a;const double g=std::clamp(amount/100.,0.,1.);double power=0,peak=0;uint64_t count=0;
 // Linked detector with a gentle sidechain HPF. Estimate threshold on the
 // actual loop instead of the absolute peak, so quiet/dynamic percussion
 // still gets subtle glue. The audio itself is not filtered.
 std::vector<double> lp(a.size(),0);const double hp=std::exp(-2*PI*65/sr);
 std::vector<float> detector(a.front().size());
 for(size_t j=0;j<a[0].size();++j){double level=0;for(size_t c=0;c<a.size();++c){double x=a[c][j];lp[c]=hp*lp[c]+(1-hp)*x;level=std::max(level,std::abs(x-lp[c]));}detector[j]=float(level);peak=std::max(peak,level);power+=level*level;++count;}
 if(peak<1e-7)return a;
 const double rms=std::sqrt(power/std::max<uint64_t>(1,count));
 const double threshold=std::max(peak*.045,rms*std::pow(10.,-(1+4*g)/20.));
 const double attack=std::exp(-1./(.025*sr)),release=std::exp(-1./(.135*sr));
 double env=0,smooth=1,maxgr=0;
 // Prime envelope from the previous loop end to avoid a level jump at wrap.
 size_t warm=std::min(detector.size(),size_t(.35*sr));
 for(size_t j=detector.size()-warm;j<detector.size();++j){double level=detector[j];env=(level>env?attack:release)*env+(1-(level>env?attack:release))*level;}
 for(size_t j=0;j<a[0].size();++j){double level=detector[j];env=(level>env?attack:release)*env+(1-(level>env?attack:release))*level;double reduction=env>threshold?std::min(2.5*g,10*std::log10(env/threshold)):0;double target=std::pow(10.,-reduction/20.);smooth+=(target-smooth)*(1-(target<smooth?attack:release));double wetGain=(1-g)+smooth*g;maxgr=std::max(maxgr,-20*std::log10(std::max(1e-8,wetGain)));for(size_t c=0;c<a.size();++c)out[c][j]=float(a[c][j]*wetGain);}
 gr=float(maxgr);return out;
}
void preventOvers(Audio& a,float& reductionDb){float peak=0;for(auto& c:a)for(float x:c)peak=std::max(peak,std::abs(x));reductionDb=0;if(peak>0.999f){float gain=.999f/peak;reductionDb=-20*std::log10(gain);for(auto& c:a)for(float& x:c)x*=gain;}}
}
