// Simultaneous multi-family onsets, predicted from the source rather than
// the spectral leakage of a separated estimate. Shared 44.1k stereo frontend.
using AdaptiveFrame=std::array<float,6>;
std::vector<AdaptiveFrame> denseAdaptive0102(const Audio& a,double sr,bool ensemble,bool context,bool conservativeKick){
    namespace m=adaptive_onset0102;static_assert(m::D==HDF*HDCtx.size());
    if(!valid(a,sr)||a[0].size()<8||a[0].size()>size_t(sr*60))return {};
    auto x=analysis441096(a,sr);float peak=0;for(auto&c:x)for(float v:c){if(!std::isfinite(v))return {};peak=std::max(peak,std::abs(v));}
    if(peak<1.e-8f)return {};
    int T=(int(x[0].size())+HDHop-1)/HDHop+1;std::vector<HDFrame> fr(T);
    hdSpectrum096<512>(x,peak,fr,0);hdSpectrum096<2048>(x,peak,fr,33);
    std::vector<AdaptiveFrame> out(T);
    for(int t=0;t<T;++t){
        std::array<float,m::K> h{};std::array<float,m::J> z{};std::array<float,m::O> v{};
        std::copy(m::b1,m::b1+m::K,h.begin());std::copy(m::b2,m::b2+m::J,z.begin());std::copy(m::b3,m::b3+m::O,v.begin());
        int i=0;for(int d:HDCtx){const auto& f=fr[std::clamp(t+d,0,T-1)];for(float value:f){float q=std::clamp((value-m::mean[i])/m::scale[i],-20.f,20.f)*m::w1scale[0];for(int j=0;j<m::K;++j)h[j]+=q*m::w1[i*m::K+j];++i;}}
        for(int j=0;j<m::K;++j){float q=std::max(0.f,h[j])*m::w2scale[0];for(int k=0;k<m::J;++k)z[k]+=q*m::w2[j*m::J+k];}
        for(int j=0;j<m::J;++j){float q=std::max(0.f,z[j])*m::w3scale[0];for(int k=0;k<m::O;++k)v[k]+=q*m::w3[j*m::O+k];}
        for(int k=0;k<6;++k)out[t][k]=sigmoid(v[k]);
        if(ensemble){
            namespace rm=adaptive_relative0102;
            std::array<float,rm::K> rh{};std::array<float,rm::J> rz{};std::array<float,rm::O> rv{};
            std::copy(rm::b1,rm::b1+rm::K,rh.begin());std::copy(rm::b2,rm::b2+rm::J,rz.begin());std::copy(rm::b3,rm::b3+rm::O,rv.begin());
            int i=0;for(int d:HDCtx){const auto& f=fr[std::clamp(t+d,0,T-1)];
                for(int j=0;j<HDF;++j){float val=f[j];if(j%33!=32)val-=f[(j/33)*33+32];float q=std::clamp((val-rm::mean[i])/rm::scale[i],-20.f,20.f)*rm::w1scale[0];for(int c=0;c<rm::K;++c)rh[c]+=q*rm::w1[i*rm::K+c];++i;}}
            for(int j=0;j<rm::K;++j){float q=std::max(0.f,rh[j])*rm::w2scale[0];for(int k=0;k<rm::J;++k)rz[k]+=q*rm::w2[j*rm::J+k];}
            for(int j=0;j<rm::J;++j){float q=std::max(0.f,rz[j])*rm::w3scale[0];for(int k=0;k<rm::O;++k)rv[k]+=q*rm::w3[j*rm::O+k];}
            for(int k=0;k<6;++k)if(k!=0)out[t][k]=(1-rm::blend[k])*out[t][k]+rm::blend[k]*sigmoid(rv[k]);
        }
    }
    if(context){
        namespace cm=adaptive_context0102;
        auto raw=out;int n=int(raw.size());
        std::array<float,6> mean{},peak{},rms{};
        for(auto& q:raw)for(int k=0;k<6;++k){mean[k]+=q[k];peak[k]=std::max(peak[k],q[k]);rms[k]+=q[k]*q[k];}
        for(int k=0;k<6;++k){mean[k]/=n;rms[k]=std::sqrt(rms[k]/n);}
        auto mx=[&](int t,int k,int r){float v=0;for(int d=-r;d<=r;++d)v=std::max(v,raw[std::clamp(t+d,0,n-1)][k]);return v;};
        auto av=[&](int t,int k,int r){float v=0;for(int d=-r;d<=r;++d)v+=raw[std::clamp(t+d,0,n-1)][k];return v/(2*r+1);};
        for(int t=0;t<n;++t){
            std::array<float,cm::D> x{};int j=0;
            for(int k=0;k<6;++k)x[j++]=raw[t][k];
            for(int k=0;k<6;++k)x[j++]=mx(t,k,2);
            for(int k=0;k<6;++k)x[j++]=av(t,k,5);
            for(int k=0;k<6;++k)x[j++]=av(t,k,19);
            for(int d:{-90,-46,-23,23,46,90})for(int k=0;k<6;++k)x[j++]=mx(std::clamp(t+d,0,n-1),k,3);
            for(auto& v:{mean,peak,rms})for(float q:v)x[j++]=q;
            std::array<float,cm::K> h{};std::array<float,cm::J> z{};std::array<float,cm::O> v{};
            std::copy(cm::b1,cm::b1+cm::K,h.begin());std::copy(cm::b2,cm::b2+cm::J,z.begin());std::copy(cm::b3,cm::b3+cm::O,v.begin());
            for(int i=0;i<cm::D;++i){float q=std::clamp((x[i]-cm::mean[i])/cm::scale[i],-20.f,20.f)*cm::w1scale[0];for(int c=0;c<cm::K;++c)h[c]+=q*cm::w1[i*cm::K+c];}
            for(int i=0;i<cm::K;++i){float q=std::max(0.f,h[i])*cm::w2scale[0];for(int c=0;c<cm::J;++c)z[c]+=q*cm::w2[i*cm::J+c];}
            for(int i=0;i<cm::J;++i){float q=std::max(0.f,z[i])*cm::w3scale[0];for(int c=0;c<cm::O;++c)v[c]+=q*cm::w3[i*cm::O+c];}
            for(int k=0;k<6;++k){float q=raw[t][k]>=.07f?sigmoid(v[k]):0.f;if(k!=0||!conservativeKick)out[t][k]=(1-cm::blend[k])*raw[t][k]+cm::blend[k]*q;}
        }
    }
    return out;
}
std::vector<Hit> adaptiveHits0102(const std::vector<AdaptiveFrame>& p,int k,int n,double sr,bool ensemble,bool context,bool conservativeKick,double sensitivity){
    namespace m=adaptive_onset0102;namespace rm=adaptive_relative0102;namespace cm=adaptive_context0102;std::vector<int> idx,keep;
    float threshold=context&&(k!=0||!conservativeKick)?cm::threshold[k]:ensemble&&k!=0?rm::threshold[k]:m::threshold[k];int gap=context&&(k!=0||!conservativeKick)?cm::gap[k]:ensemble&&k!=0?rm::gap[k]:m::gap[k];
    threshold=std::clamp(threshold+float(.002*(55.-std::clamp(sensitivity,0.,100.))),.15f,.90f);
    for(int i=0;i<int(p.size());++i)if(p[i][k]>=threshold&&(i==0||p[i][k]>=p[i-1][k])&&(i+1==int(p.size())||p[i][k]>p[i+1][k]))idx.push_back(i);
    std::stable_sort(idx.begin(),idx.end(),[&](int a,int b){return p[a][k]>p[b][k];});
    for(int i:idx)if(std::none_of(keep.begin(),keep.end(),[&](int j){return std::abs(i-j)<gap;}))keep.push_back(i);
    std::sort(keep.begin(),keep.end());std::vector<Hit> out;
    for(int i:keep){int st=int(std::lround(i*HDHop*sr/44100.));if(st<0||st>=n)continue;Hit h{};h.sample=st;h.confidence=p[i][k];h.instrumentConfidence=p[i][k];out.push_back(h);}
    return out;
}
