#include "DrumEngine.h"
#include "OffgridEngine.h"
#include <algorithm>
#include <cmath>
#include <numeric>
#include <limits>
namespace groove {
namespace {
constexpr double pi=3.14159265358979323846;
template<class T>T clamp(T x,T a,T b){return std::max(a,std::min(b,x));}
bool valid(const Audio& a){return !a.empty()&&!a.front().empty()&&std::all_of(a.begin(),a.end(),[&](const auto& c){return c.size()==a.front().size();});}
Audio blank(const Audio& a){return Audio(a.size(),std::vector<float>(a.front().size(),0.f));}
double median(std::vector<double> x){if(x.empty())return 0;auto m=x.begin()+x.size()/2;std::nth_element(x.begin(),m,x.end());double v=*m;if(x.size()%2==0)v=(v+*std::max_element(x.begin(),m))*.5;return v;}
float read(const std::vector<float>& c,int p){return p>=0&&p<int(c.size())?c[size_t(p)]:0.f;}
// Zero-phase-ish offline two-pass one-pole. The identical filters are used
// in both alignment and source estimation, never on the untouched output.
Audio lowpass(const Audio& a,double sr,double hz){
    Audio b=a;double p=std::exp(-2*pi*hz/sr);
    for(auto& c:b){double z=0;for(auto& x:c){z=p*z+(1-p)*x;x=float(z);}z=0;for(auto it=c.rbegin();it!=c.rend();++it){z=p*z+(1-p)*(*it);*it=float(z);}}
    return b;
}
Audio band(const Audio& a,double sr,double lo,double hi){
    auto b=lowpass(a,sr,hi);
    if(lo>0){auto l=lowpass(a,sr,lo);for(size_t c=0;c<b.size();++c)for(size_t i=0;i<b[c].size();++i)b[c][i]-=l[c][i];}
    return b;
}
struct Energy {
    std::vector<double> p;
    explicit Energy(const Audio& a):p(a.front().size()+1){
        for(size_t i=0;i<a.front().size();++i){double e=0;for(const auto& c:a)e+=double(c[i])*c[i];p[i+1]=p[i]+e/a.size();}
    }
    double get(int a,int b)const{
        int n=int(p.size())-1;a=clamp(a,0,n);b=clamp(b,0,n);
        return (b>a?(p[b]-p[a])/(b-a):0);
    }
};
struct Candidate{int pos=0,beat=0;double strength=0,quality=0;};
std::vector<Candidate> findCandidates(const Audio& a,const Audio& filtered,double sr,double bpm,bool kick,double phase){
    Energy e(filtered),whole(a);int n=int(a.front().size());
    double beat=sr*60/bpm;
    int pre=std::max(1,int(sr*(kick?.016:.009))),post=std::max(1,int(sr*(kick?.024:.014)));
    int search=int(sr*(kick?.040:.035)),step=std::max(1,int(sr*.001));
    std::vector<Candidate> out;
    for(int q=0; q*beat+phase<n+search; ++q){
        if(!kick&&q%2==0)continue;
        int target=int(std::lround(q*beat+phase)),best=clamp(target,0,n-1);
        double value=-1;
        for(int p=std::max(0,target-search);p<=std::min(n-1,target+search);p+=step){
            double after=e.get(p,p+post),before=e.get(p-pre,p);
            double rise=std::max(0.,after-before*1.35);
            double dist=std::abs(p-target)/double(std::max(1,search));
            double score=rise*(1-.23*dist);
            if(score>value){value=score;best=p;}
        }
        double en=e.get(best,best+int(sr*.05)),all=whole.get(best,best+int(sr*.05));
        double preE=e.get(best-pre,best);
        auto feat=instrumentFeatures(a,sr,best);
        double low=std::pow(10.,feat[0]),mid=std::pow(10.,feat[2])+std::pow(10.,feat[3])+std::pow(10.,feat[4]);
        double highs=std::pow(10.,feat[5])+std::pow(10.,feat[6]);
        // A grid location is never sufficient. Require a convincing band attack,
        // meaningful energy, and a kick/clap-like frequency distribution.
        if(en<1.e-9||value<1.e-10||e.get(best,best+post)<preE*1.55+1.e-10)continue;
        if(kick){
            if(low<.76||en/(all+1.e-12)<.28||std::pow(10.,feat[8])>110)continue;
        }else{
            // A backbeat hat is not automatically a clap. Require substantial
            // body in the mid band, and no strong pitched low fundamental.
            const double body=std::pow(10.,feat[2])+std::pow(10.,feat[3]);
            if(mid<.48||low>.16||body<.19||mid<highs*1.12||en/(all+1.e-12)<.10)continue;
            if(feat[9]>.13||feat[10]<-2.7||std::pow(10.,feat[8])<550||std::exp(feat[7])>5100)continue;
            // Keep the dedicated engine independent of the experimental
            // model: validate tonal characteristics and recurrence below.
        }
        out.push_back({best,q,value,kick?low:mid});
    }
    if(out.empty())return out;
    std::vector<double> energies;for(auto c:out)energies.push_back(c.strength);
    double typical=median(energies);
    out.erase(std::remove_if(out.begin(),out.end(),[&](auto c){return c.strength<typical*.095;}),out.end());
    return out;
}
struct Match {int pos=0;double corr=0,gain=0;};
Match align(const Audio& a,int ref,int pos,int len,int range,int stride){
    auto eval=[&](int p){
        double xx=0,yy=0,xy=0;
        for(size_t c=0;c<a.size();++c)for(int j=0;j<len;j+=stride){
            double x=read(a[c],ref+j),y=read(a[c],p+j);
            xx+=x*x;yy+=y*y;xy+=x*y;
        }
        return Match{p,xy/std::sqrt(xx*yy+1.e-24),xy/(xx+1.e-20)};
    };
    Match best{pos,-1,0};
    int coarse=std::max(1,stride*2);
    for(int d=-range;d<=range;d+=coarse){auto m=eval(pos+d);if(m.corr>best.corr)best=m;}
    int p=best.pos;
    for(int d=-coarse;d<=coarse;++d){auto m=eval(p+d);if(m.corr>best.corr)best=m;}
    return best;
}
struct Extraction {Audio component;std::vector<DrumEvent> events;int removable=0;};
Extraction estimate(const Audio& source,const Audio& alignment,const std::vector<Candidate>& candidates,
                    double sr,bool kick,double bpm){
    Extraction result{blank(source),{},0};
    if(candidates.size()<2)return result; // no independent recurrence evidence
    int n=int(source.front().size());
    int len=std::max(32,int(sr*(kick?.082:.057))),tail=std::max(len,int(sr*(kick?.180:.115)));
    int pre=int(sr*.004),range=int(sr*(kick?.010:.012)),stride=std::max(1,int(sr/12000.));
    const double threshold=kick?.80:.68;
    std::vector<size_t> preferred;
    // Learn kick from beats 1/3 first to avoid subtracting the regular clap.
    for(size_t i=0;i<candidates.size();++i)if(!kick||candidates[i].beat%2==0)preferred.push_back(i);
    if(preferred.size()<2){preferred.resize(candidates.size());std::iota(preferred.begin(),preferred.end(),0);}
    // Limit expensive reference comparisons; use evenly spaced candidates.
    size_t refIdx=preferred.front();double bestScore=-1;
    size_t tries=std::min<size_t>(8,preferred.size());
    for(size_t k=0;k<tries;++k){
        size_t i=preferred[k*preferred.size()/tries];double score=0;
        for(size_t j:preferred){if(i==j)continue;auto m=align(alignment,candidates[i].pos,candidates[j].pos,len,range,stride);
            if(m.corr>=threshold)score+=m.corr;}
        if(score>bestScore){bestScore=score;refIdx=i;}
    }
    int ref=candidates[refIdx].pos;
    std::vector<Match> matches(candidates.size());
    std::vector<size_t> train;
    for(size_t j=0;j<candidates.size();++j){
        auto m=align(alignment,ref,candidates[j].pos,len,range,stride);matches[j]=m;
        if(m.corr>=threshold&&m.gain>.12&&m.gain<5.0&&
           std::find(preferred.begin(),preferred.end(),j)!=preferred.end())train.push_back(j);
    }
    if(train.size()<2)return result;
    if(!kick){
        const double beat=sr*60./bpm;
        int checked=0,similar=0;
        for(auto k:train){
            int p=int(std::lround(matches[k].pos-beat));
            if(p<0||p+len>=n)continue;
            auto m=align(alignment,ref,p,len,int(sr*.030),stride);
            ++checked;if(m.corr>.70&&m.gain>.22)++similar;
        }
        // Identical sample also playing on the preceding non-backbeat:
        // likely a repetitive top percussion rather than a dedicated clap.
        if(checked>=2&&similar*2>=checked)return result;
    }
    // Robust waveform estimate from independent repetitions, normalized by
    // projection gain. A changing shaker/bongo is mostly rejected by median.
    Audio templ(source.size(),std::vector<float>(size_t(pre+tail),0));
    std::vector<double> stack;stack.reserve(train.size());
    for(size_t c=0;c<source.size();++c)for(int j=-pre;j<tail;++j){
        stack.clear();for(size_t k:train)stack.push_back(read(source[c],matches[k].pos+j)/matches[k].gain);
        templ[c][size_t(j+pre)]=float(median(stack));
    }
    // A conservative spectral restriction avoids cancelling an unrelated
    // cymbal with the kick or destroying bass with a clap. Broad-band clap
    // removal retains the coherent mid/high original phase and stereo.
    if(kick)templ=lowpass(templ,sr,520);
    else{auto bass=lowpass(templ,sr,260);for(size_t c=0;c<templ.size();++c)for(size_t j=0;j<templ[c].size();++j)templ[c][j]-=bass[c][j];}
    int fadeIn=std::max(1,int(sr*.002)),fadeOut=std::max(1,int(sr*.017));
    for(size_t c=0;c<templ.size();++c)for(int j=0;j<int(templ[c].size());++j){
        double w=std::min({1.,double(j)/fadeIn,double(int(templ[c].size())-1-j)/fadeOut});
        templ[c][j]*=float(.5-.5*std::cos(pi*clamp(w,0.,1.)));
    }
    for(size_t i=0;i<candidates.size();++i){
        auto m=matches[i];
        if(m.corr<threshold||m.gain<.12||m.gain>5.)continue;
        // Project actual estimated component onto each mixture, so amplitude
        // changes do not leave a reversed-polarity ghost. Use bounded gain.
        double xy=0,xx=0;
        for(size_t c=0;c<source.size();++c)for(int j=pre;j<std::min(pre+len,int(templ[c].size()));j+=stride){
            int pos=m.pos+j-pre;if(pos<0||pos>=n)continue;
            double x=templ[c][size_t(j)],y=source[c][size_t(pos)];
            xx+=x*x;xy+=x*y;
        }
        double g=clamp(xy/(xx+1.e-20),m.gain*.65,m.gain*1.18);
        for(size_t c=0;c<source.size();++c)for(int j=0;j<int(templ[c].size());++j){
            int pos=m.pos+j-pre;if(pos>=0&&pos<n)result.component[c][size_t(pos)]+=float(g*templ[c][size_t(j)]);
        }
        result.events.push_back({clamp(m.pos,0,n-1),kick?Instrument::Kick:Instrument::Clap,float(clamp(m.corr,.0,1.)),true});
        ++result.removable;
    }
    // With no independent match the component is not safe to subtract.
    if(result.removable<2){result.component=blank(source);result.events.clear();result.removable=0;}
    return result;
}
Audio subtract(const Audio& a,const Audio& b){auto out=a;if(valid(b)&&a.size()==b.size()&&a.front().size()==b.front().size())for(size_t c=0;c<a.size();++c)for(size_t i=0;i<a[c].size();++i)out[c][i]-=b[c][i];return out;}
}
DrumAnalysis analyseGridDrums(const Audio& a,double sr,double bpm,bool allowKick){
    DrumAnalysis result;
    if(!valid(a)||!std::isfinite(sr)||sr<8000||sr>192000||!std::isfinite(bpm)||bpm<60||bpm>200)return result;
    result.kick=blank(a);result.clap=blank(a);
    Audio residual=a;
    if(allowKick){
        auto low=band(a,sr,0,180);
        auto candidates=findCandidates(a,low,sr,bpm,true,0);
        candidates.erase(std::remove_if(candidates.begin(),candidates.end(),[&](const Candidate& c){
            auto p=recogniseAt(a,sr,c.pos);
            return p[9]<.20f&&std::max({p[6],p[7],p[10]})>.85f;
        }),candidates.end());
        std::vector<double> offsets;
        for(auto c:candidates)offsets.push_back(c.pos-c.beat*sr*60./bpm);
        double phase=median(offsets);result.phaseMs=phase/sr*1000.;
        auto kick=estimate(a,low,candidates,sr,true,bpm);
        result.kick=std::move(kick.component);result.removableKicks=kick.removable;result.kicks=int(kick.events.size());
        result.events=std::move(kick.events);residual=subtract(a,result.kick);
    }
    auto mid=band(residual,sr,350,6500);
    auto candidates=findCandidates(residual,mid,sr,bpm,false,result.phaseMs*sr/1000.);
    // Do not label a repeated snare as a clap merely because it lies on 2 and 4.
    candidates.erase(std::remove_if(candidates.begin(),candidates.end(),[&](const Candidate& c){
        auto p=recogniseAt(residual,sr,c.pos);
        return (p[5]>.80f&&p[5]>p[4]+.25f) || (std::max(p[2],p[3])>.92f&&p[4]<.25f);
    }),candidates.end());
    auto clap=estimate(residual,mid,candidates,sr,false,bpm);
    result.clap=std::move(clap.component);result.removableClaps=clap.removable;result.claps=int(clap.events.size());
    result.events.insert(result.events.end(),clap.events.begin(),clap.events.end());
    std::sort(result.events.begin(),result.events.end(),[](auto a,auto b){return a.sample<b.sample;});
    return result;
}
Audio removeGridDrums(const Audio& a,const DrumAnalysis& d,bool kick,bool clap){
    auto out=a;if(!valid(a))return out;if(kick)out=subtract(out,d.kick);if(clap)out=subtract(out,d.clap);return out;
}
void applyGridLabels(std::vector<Hit>& hits,const DrumAnalysis& d,double sr){
    // Use one physical boundary for coincident hits; the dedicated event lanes
    // retain both sources. A kick wins the boundary so it remains locked.
    for(auto& e:d.events){
        auto it=std::min_element(hits.begin(),hits.end(),[&](auto a,auto b){return std::abs(a.sample-e.sample)<std::abs(b.sample-e.sample);});
        if(it!=hits.end()&&std::abs(it->sample-e.sample)<sr*.024){
            if(it->instrumentManual||(e.instrument==Instrument::Clap&&(it->instrument==Instrument::Kick || (it->instrument==Instrument::Snare&&it->instrumentConfidence>.80f))))continue;
            it->instrument=e.instrument;it->instrumentConfidence=e.confidence;
        }else{
            Hit h;h.sample=e.sample;h.confidence=e.confidence;h.instrument=e.instrument;h.instrumentConfidence=e.confidence;
            hits.push_back(h);
        }
    }
    std::sort(hits.begin(),hits.end(),[](const Hit& a,const Hit& b){return a.sample<b.sample;});
}
Audio removePercussionRegions(const Audio& a,const std::vector<Hit>& hits,double sr,const Settings& s,const DrumAnalysis& d){
    if(!valid(a)||sr<8000)return a;
    Audio out=a;int n=int(a.front().size());
    for(size_t i=0;i<hits.size();++i){
        auto h=hits[i];if(h.instrument==Instrument::Kick||h.instrument==Instrument::Clap||h.instrument==Instrument::All)continue;
        bool remove=false;
        for(int c=1;c<int(s.removed.size());++c)if(s.removed[size_t(c)]&&instrumentMatches(Instrument(c),h.instrument))remove=true;
        if(!remove||(!h.instrumentManual&&h.instrumentConfidence<.72f))continue;
        // Conservative neighbourhood: do not cut through a retained dedicated
        // kick/clap, including a decay still overlapping this hit.
        bool overlap=false;for(auto e:d.events){bool retained=e.instrument==Instrument::Kick?!s.removeKick:!s.removeClap;
            if(retained&&h.sample-e.sample>=-sr*.08&&h.sample-e.sample<sr*.10){overlap=true;break;}}
        if(overlap)continue;
        int start=clamp(h.sample-int(sr*.002),0,n),end=std::min(n,h.sample+int(sr*.080));
        if(i+1<hits.size())end=std::min(end,hits[i+1].sample-int(sr*.002));
        int fade=std::max(1,int(sr*.003));
        for(auto& c:out)for(int j=start;j<end;++j){
            double w=std::min({1.,(j-start)/double(fade),(end-1-j)/double(fade)});
            c[size_t(j)]*=float(1.-.5*(1.-std::cos(pi*clamp(w,0.,1.))));
        }
    }
    return out;
}
}
