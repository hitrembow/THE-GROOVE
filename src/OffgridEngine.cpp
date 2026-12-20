#include "OffgridEngine.h"
#include "RealDrumModel.h"
#include "RealMaskModel.h"
#include <cmath>
#include <algorithm>
#include <complex>
#include <numeric>
namespace groove {
namespace {
constexpr int N=2048,H=512,B=24,C=9;
using Complex=std::complex<float>;
using Spectrum=std::array<Complex,N>;
using Features=std::array<float,B>;
using Mask=std::array<std::array<float,C>,B>;
const auto window=[] {std::array<float,N> w{};for(int j=0;j<N;++j)w[j]=.5f-.5f*std::cos(6.28318530718f*j/(N-1));return w;}();
bool valid(const Audio& a,double sr){return std::isfinite(sr)&&sr>=8000&&sr<=192000&&!a.empty()&&!a[0].empty()&&std::all_of(a.begin(),a.end(),[&](const auto& c){return c.size()==a[0].size();});}
template<size_t Size> void fft(std::array<Complex,Size>& a,bool inv=false){
    constexpr int N=int(Size);
    for(int i=1,j=0;i<N;++i){int bit=N>>1;for(;j&bit;bit>>=1)j^=bit;j^=bit;if(i<j)std::swap(a[i],a[j]);}
    for(int l=2;l<=N;l<<=1){
        Complex root=std::polar(1.f,(inv?1.f:-1.f)*6.28318530718f/l);
        for(int i=0;i<N;i+=l){Complex w=1;for(int j=0;j<l/2;++j){Complex u=a[i+j],v=a[i+j+l/2]*w;a[i+j]=u+v;a[i+j+l/2]=u-v;w*=root;}}
    }
    if(inv)for(auto& x:a)x/=float(N);
}
auto bandMap(double sr){
    std::array<int,N> map{};for(int j=0;j<N;++j){double hz=std::min(j,N-j)*sr/N;map[j]=std::clamp(int(std::floor(24*std::log(std::max(35.,hz)/35.)/std::log(22050./35.))),0,23);}return map;
}
Features features(const Audio& a,int centre,const std::array<int,N>& bands,std::vector<Spectrum>* save=nullptr){
    Features out{};Spectrum f;
    for(size_t c=0;c<a.size();++c){
        for(int j=0;j<N;++j){int k=centre-N/2+j;f[j]=(k>=0&&k<int(a[c].size())?a[c][size_t(k)]:0.f)*window[j];}
        fft(f);for(int j=0;j<=N/2;++j)out[bands[j]]+=std::norm(f[j])/float(a.size());if(save)(*save)[c]=f;
    }
    float total=std::accumulate(out.begin(),out.end(),0.f);
    for(auto& x:out)x=std::log(std::max(x/(total+1.e-12f),1.e-7f));
    return out;
}
template<int D,int K,int J,int O>
std::array<float,O> logits(const std::array<float,D>& x,const float* mean,const float* scale,
 const float* w1,const float* b1,const float* w2,const float* b2,const float* w3,const float* b3){
    std::array<float,K> h{};std::array<float,J> z{};std::array<float,O> v{};
    std::copy(b1,b1+K,h.begin());std::copy(b2,b2+J,z.begin());std::copy(b3,b3+O,v.begin());
    for(int i=0;i<D;++i){float f=(x[i]-mean[i])/scale[i];for(int j=0;j<K;++j)h[j]+=f*w1[i*K+j];}
    for(auto& f:h)f=std::max(0.f,f);
    for(int i=0;i<K;++i)for(int j=0;j<J;++j)z[j]+=h[i]*w2[i*J+j];
    for(auto& f:z)f=std::max(0.f,f);
    for(int i=0;i<J;++i)for(int j=0;j<O;++j)v[j]+=z[i]*w3[i*O+j];
    return v;
}
float sigmoid(float x){return 1.f/(1.f+std::exp(-std::clamp(x,-18.f,18.f)));}
Mask predict(const Features& a,const Features& b,const Features& c){
    namespace m=real_mask_model;
    std::array<float,m::D> x{};std::copy(a.begin(),a.end(),x.begin());std::copy(b.begin(),b.end(),x.begin()+B);std::copy(c.begin(),c.end(),x.begin()+B*2);
    auto v=logits<m::D,m::K,m::J,m::O>(x,m::mean,m::scale,m::w1,m::b1,m::w2,m::b2,m::w3,m::b3);
    Mask r{};
    for(int i=0;i<B;++i){auto begin=v.begin()+i*C;float mx=*std::max_element(begin,begin+C),sum=0;for(int k=0;k<C;++k)sum+=(r[i][k]=std::exp(begin[k]-mx));for(auto& f:r[i])f/=sum;}
    return r;
}
constexpr int R=1024,RB=22,RL=11907;
constexpr std::array<int,8> starts{0,353,1058,1940,3263,5027,7673,10319};
static_assert(real_model::family::D==228 && real_model::subtype::D==228);
using RecFeatures=std::array<float,228>;
using Event=std::array<float,RL>;
Event eventWave(const Audio& a,double sr,int onset,int end){
    Event x{};const double ratio=sr/44100.;int n=std::clamp(int(std::ceil((end-onset)/ratio)),0,RL);
    size_t ch=0;double maxEnergy=-1;
    // Match training channel selection locally, avoiding phase cancellation.
    for(size_t c=0;c<a.size();++c){double en=0;for(int i=onset;i<end&&i<onset+int(.27*sr);++i)en+=double(a[c][i])*a[c][i];if(en>maxEnergy){maxEnergy=en;ch=c;}}
    for(int i=0;i<n;++i){double pos=onset+i*ratio;int j=int(pos);float f=float(pos-j);
        // Anti-alias on downsampling; linear interpolation otherwise.
        if(ratio>1.1){double sum=0,w=0;const int radius=8;for(int k=j-radius+1;k<=j+radius;++k)if(k>=onset&&k<end){double t=(k-pos)/ratio, z=3.141592653589793*t;
            double v=(std::abs(z)<1e-10?1.:std::sin(z)/z)*(.5+.5*std::cos(3.141592653589793*(k-pos)/radius));sum+=a[ch][k]*v;w+=v;}x[i]=float(sum/std::max(w,.1));}
        else x[i]=a[ch][std::min(j,end-1)]*(1-f)+a[ch][std::min(j+1,end-1)]*f;
    }
    int fade=std::min(n,80);for(int i=0;i<fade;++i)x[n-fade+i]*=float(fade-1-i)/std::max(1,fade-1);
    double en=0;for(int i=0;i<2205;++i)en+=double(x[i])*x[i];float rms=float(std::sqrt(en/2205));
    if(rms>1e-6f)for(auto& v:x)v/=rms;
    return x;
}
RecFeatures recognitionFeatures(const Event& x){
    static const auto win=[](){std::array<float,R> w{};for(int i=0;i<R;++i)w[i]=float(.5-.5*std::cos(6.283185307179586*i/(R-1)));return w;}();
    static const auto bm=[](){std::array<int,R/2+1> b{};for(int i=0;i<=R/2;++i)b[i]=std::clamp(int(std::floor(RB*std::log(std::max(65.,i*44100./R)/65.)/std::log(20000./65.))),0,RB-1);return b;}();
    RecFeatures out{};std::array<double,8> totals{};double maxTotal=1e-10;
    std::array<Complex,R> f{};
    for(size_t t=0;t<starts.size();++t){
        for(int i=0;i<R;++i)f[i]=x[starts[t]+i]*win[i];
        fft(f);
        double total=0,cent=0,logs=0;std::array<double,RB> power{};
        for(int i=0;i<=R/2;++i){double p=std::norm(f[i]);total+=p;cent+=p*i*44100./R;logs+=std::log(p+1e-12);power[bm[i]]+=p;}
        totals[t]=total;maxTotal=std::max(maxTotal,total);int o=int(t)*(RB+3);
        for(int i=0;i<RB;++i)out[o+i]=float(std::log10(std::max(power[i]/(total+1e-10),1e-7)));
        out[o+RB+1]=float(cent/(total+1e-10)/20000.);
        out[o+RB+2]=float(std::log10(std::max(std::exp(logs/(R/2+1))/(total/(R/2+1)+1e-12),1e-7)));
    }
    for(size_t t=0;t<starts.size();++t)out[t*(RB+3)+RB]=float(std::log10(std::max(totals[t]/maxTotal,1e-7)));
    std::array<double,28> env{};double peak=0;for(int t=0;t<28;++t){for(int i=0;i<176;++i)env[t]+=double(x[t*176+i])*x[t*176+i]/176.;peak=std::max(peak,env[t]);}
    for(int t=0;t<28;++t)out[200+t]=float(std::log10(std::max(env[t]/(peak+1e-12),1e-7)));
    return out;
}
}
float recognitionThreshold(Instrument inst){
    namespace m=real_model::family;
    size_t i=0;switch(inst){case Instrument::Shaker:i=1;break;case Instrument::Clap:i=2;break;case Instrument::Snare:i=3;break;case Instrument::Conga:i=4;break;case Instrument::Bongo:i=5;break;case Instrument::Timbale:i=6;break;default:break;}
    return std::max(.58f,m::threshold[i]);
}
Presence recogniseAt(const Audio& a,double sr,int onset,int nextOnset){
    if(!valid(a,sr)||onset<0||onset>=int(a[0].size()))return {};
    int end=nextOnset>onset?std::min(nextOnset,int(a[0].size())):std::min(int(a[0].size()),onset+int(.27*sr));
    auto x=eventWave(a,sr,onset,end);
    auto v=recognitionFeatures(x);
    namespace m=real_model::family;namespace u=real_model::subtype;
    auto family=logits<m::D,m::K,m::J,m::C>(v,m::mean,m::scale,m::w1,m::b1,m::w2,m::b2,m::w3,m::b3);
    auto subtype=logits<u::D,u::K,u::J,u::C>(v,u::mean,u::scale,u::w1,u::b1,u::w2,u::b2,u::w3,u::b3);
    Presence p{};for(size_t i=0;i<family.size();++i)p[i+2]=sigmoid(family[i]);
    float closed=sigmoid(subtype[0]);
    // Weak subtype evidence: an interrupted tail must never be treated as a
    // closed hat. Require sustained tail or natural choke plus network agreement.
    double peak=0,late=0;
    for(int i=0;i<4;++i){double en=0;for(int j=0;j<220;++j)en+=double(x[i*220+j])*x[i*220+j]/220.;peak=std::max(peak,en);}
    for(int i=3520;i<4410;++i)late+=double(x[i])*x[i]/890.;
    if(end-onset>=.100*sr&&late/(peak+1e-12)>.018)p[0]=p[2]*(1-closed);
    if(end-onset>=.100*sr&&late/(peak+1e-12)<.0025)p[1]=p[2]*closed;
    return p;
}
NeuralSeparation separateExperimental(const Audio& a,double sr,const std::function<bool(float)>& progress){
    NeuralSeparation r;if(!valid(a,sr))return r;
    int n=int(a[0].size()),count=(n+H-1)/H+1;
    auto bands=bandMap(sr);std::vector<Features> f(size_t(count),Features{});
    for(int t=0;t<count;++t){if(progress&&t%32==0&&!progress(.15f*t/count))return {};f[t]=features(a,t*H,bands);}
    for(auto& stem:r.stems)stem=Audio(a.size(),std::vector<float>(size_t(n),0.f));
    std::vector<float> norm(size_t(n),0.f);std::vector<Spectrum> s(a.size());Spectrum tmp;
    for(int t=0;t<count;++t){
        if(progress&&t%8==0&&!progress(.15f+.85f*t/count))return {};
        features(a,t*H,bands,&s);auto p=predict(f[std::max(0,t-1)],f[t],f[std::min(count-1,t+1)]);
        int base=t*H-N/2,lo=std::max(0,-base),hi=std::min(N,n-base);
        for(int j=lo;j<hi;++j)norm[size_t(base+j)]+=window[j]*window[j];
        // Soft masks share stereo phase. The unapportioned residual is kept
        // in the original rather than reconstructed; no resampling or clipping.
        for(int k=0;k<C;++k)for(size_t c=0;c<a.size();++c){
            for(int j=0;j<N;++j){float prob=p[bands[j]][k];double hz=std::min(j,N-j)*sr/N;float gate=float(std::clamp((hz-75.)/100.,0.,1.));tmp[j]=s[c][j]*std::max(0.f,(prob-.30f)/.70f)*gate;}
            fft(tmp,true);
            for(int j=lo;j<hi;++j)r.stems[k][c][size_t(base+j)]+=tmp[j].real()*window[j];
        }
    }
    for(auto& stem:r.stems)for(auto& ch:stem)for(int j=0;j<n;++j)ch[j]/=std::max(1.e-8f,norm[j]);
    r.valid=true;if(progress)progress(1);return r;
}
Audio removeNeural(const Audio& a,const NeuralSeparation& r,const Settings& s){
    Audio result=a;if(!r.valid||a.empty())return result;
    for(size_t k=0;k<C;++k){
        auto inst=modelClasses[k];bool remove=inst==Instrument::Clap?s.removeClap:s.removed[size_t(inst)]||(instrumentMatches(Instrument::HandDrum,inst)&&s.removed[size_t(Instrument::HandDrum)])||(instrumentMatches(Instrument::TopPerc,inst)&&s.removed[size_t(Instrument::TopPerc)]);
        if(!remove||r.stems[k].size()!=a.size())continue;
        for(size_t c=0;c<a.size();++c){if(r.stems[k][c].size()!=a[c].size())continue;for(size_t i=0;i<a[c].size();++i)result[c][i]-=r.stems[k][c][i];}
    }return result;
}
}
