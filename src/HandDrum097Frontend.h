// Isolated 0.9.7 research candidate; shares the 0.9.6 analysis frontend.
std::vector<float> dense097(const Audio& a,double sr){
    namespace m=handdrum097;static_assert(m::D==HDF*HDCtx.size());
    if(!valid(a,sr)||a[0].size()<8||a[0].size()>size_t(sr*60))return {};
    auto x=analysis441096(a,sr);float peak=0;for(auto&c:x)for(float v:c){if(!std::isfinite(v))return {};peak=std::max(peak,std::abs(v));}
    if(peak<1.e-8f)return {};
    int T=(int(x[0].size())+HDHop-1)/HDHop+1;std::vector<HDFrame> fr(T);
    hdSpectrum096<512>(x,peak,fr,0);hdSpectrum096<2048>(x,peak,fr,33);
    std::vector<float> out(T);
    for(int t=0;t<T;++t){
        std::array<float,m::H> h{};std::array<float,m::J> z{};std::copy(m::b1,m::b1+m::H,h.begin());std::copy(m::b2,m::b2+m::J,z.begin());
        int i=0;for(int d:HDCtx){const auto& f=fr[std::clamp(t+d,0,T-1)];for(float value:f){float v=std::clamp((value-m::mean[i])/m::scale[i],-20.f,20.f)*m::s1;for(int j=0;j<m::H;++j)h[j]+=v*m::w1[i*m::H+j];++i;}}
        for(int j=0;j<m::H;++j){float v=std::max(h[j],0.f)*m::s2;for(int k=0;k<m::J;++k)z[k]+=v*m::w2[j*m::J+k];}
        float p=m::b3[0];for(int j=0;j<m::J;++j)p+=std::max(z[j],0.f)*m::s3*m::w3[j];out[t]=sigmoid(p);
    }
    return out;
}
std::vector<Hit> denseHits097(const std::vector<float>& p,int n,double sr){
    namespace m=handdrum097;std::vector<int> idx,keep;
    for(int i=0;i<int(p.size());++i)if(p[i]>=m::threshold&&(i==0||p[i]>=p[i-1])&&(i+1==int(p.size())||p[i]>p[i+1]))idx.push_back(i);
    std::stable_sort(idx.begin(),idx.end(),[&](int a,int b){return p[a]>p[b];});
    for(int i:idx)if(std::none_of(keep.begin(),keep.end(),[&](int j){return std::abs(i-j)<m::gap;}))keep.push_back(i);
    std::sort(keep.begin(),keep.end());std::vector<Hit> out;
    for(int i:keep){int st=int(std::lround(i*HDHop*sr/44100.));if(st<0||st>=n)continue;Hit h{};h.sample=st;h.confidence=p[i];h.instrumentConfidence=p[i];h.instrument=Instrument::HandDrum;out.push_back(h);}
    return out;
}
