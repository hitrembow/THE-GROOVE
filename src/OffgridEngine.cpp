#include "OffgridEngine.h"
#include "OffgridModel.h"
#include <cmath>
#include <algorithm>
#include <complex>
#include <numeric>
namespace groove {
namespace {
constexpr int N=2048,H=512,B=24,C=8;
using Complex=std::complex<float>;
using Spectrum=std::array<Complex,N>;
using Features=std::array<float,B>;
using Mask=std::array<std::array<float,C>,B>;
const auto window=[] {std::array<float,N> w{};for(int j=0;j<N;++j)w[j]=.5f-.5f*std::cos(6.28318530718f*j/(N-1));return w;}();
bool valid(const Audio& a,double sr){return std::isfinite(sr)&&sr>=8000&&sr<=192000&&!a.empty()&&!a[0].empty()&&std::all_of(a.begin(),a.end(),[&](const auto& c){return c.size()==a[0].size();});}
void fft(Spectrum& a,bool inv=false){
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
struct Prediction{Presence p{};Mask m{};};
Prediction predict(const Features& a,const Features& b,const Features& c){
    using namespace offgrid_model;
    std::array<float,K> h{};std::array<float,J> z{};std::array<float,O> v{};
    std::copy(b1,b1+K,h.begin());std::copy(b2,b2+J,z.begin());std::copy(b3,b3+O,v.begin());
    for(int i=0;i<D;++i){float f=((i<B?a[i]:i<2*B?b[i-B]:c[i-2*B])-mean[i])/scale[i];for(int j=0;j<K;++j)h[j]+=f*w1[i*K+j];}
    for(auto& f:h)f=std::max(0.f,f);
    for(int i=0;i<K;++i)for(int j=0;j<J;++j)z[j]+=h[i]*w2[i*J+j];
    for(auto& f:z)f=std::max(0.f,f);
    for(int i=0;i<J;++i)for(int j=0;j<O;++j)v[j]+=z[i]*w3[i*O+j];
    Prediction r;for(int k=0;k<C;++k)r.p[k]=1.f/(1.f+std::exp(-std::clamp(v[k],-18.f,18.f)));
    for(int i=0;i<B;++i){auto begin=v.begin()+C+i*C;float mx=*std::max_element(begin,begin+C),sum=0;for(int k=0;k<C;++k)sum+=(r.m[i][k]=std::exp(begin[k]-mx));for(auto& f:r.m[i])f/=sum;}
    return r;
}
}
Presence recogniseAt(const Audio& a,double sr,int onset){
    if(!valid(a,sr)||onset<0||onset>=int(a[0].size()))return {};
    const auto bands=bandMap(sr);const int centre=onset+int(sr*.010);
    return predict(features(a,centre-H,bands),features(a,centre,bands),features(a,centre+H,bands)).p;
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
        for(int k=0;k<7;++k)for(size_t c=0;c<a.size();++c){
            for(int j=0;j<N;++j)tmp[j]=s[c][j]*p.m[bands[j]][k];
            fft(tmp,true);
            for(int j=lo;j<hi;++j)r.stems[k][c][size_t(base+j)]+=tmp[j].real()*window[j];
        }
    }
    for(auto& stem:r.stems)for(auto& ch:stem)for(int j=0;j<n;++j)ch[j]/=std::max(1.e-8f,norm[j]);
    r.valid=true;if(progress)progress(1);return r;
}
Audio removeNeural(const Audio& a,const NeuralSeparation& r,const Settings& s){
    Audio result=a;if(!r.valid||a.empty())return result;
    for(size_t k=0;k<7;++k){
        auto inst=modelClasses[k];bool remove=inst==Instrument::Kick?s.removeKick:inst==Instrument::Clap?s.removeClap:s.removed[size_t(inst)]||(instrumentMatches(Instrument::HandDrum,inst)&&s.removed[size_t(Instrument::HandDrum)])||(instrumentMatches(Instrument::TopPerc,inst)&&s.removed[size_t(Instrument::TopPerc)]);
        if(!remove||r.stems[k].size()!=a.size())continue;
        for(size_t c=0;c<a.size();++c){if(r.stems[k][c].size()!=a[c].size())continue;for(size_t i=0;i<a[c].size();++i)result[c][i]-=r.stems[k][c][i];}
    }return result;
}
}
