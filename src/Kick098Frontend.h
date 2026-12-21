// Dedicated research kick evidence only; uses the same stereo frontend.
std::vector<float> denseKick098(const Audio& a,double sr){
    namespace m=kick098;static_assert(m::D==HDF*HDCtx.size());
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
KickEvidence098 evidence098(const Audio& a,double sr){
    namespace m=kick098;KickEvidence098 r;auto p=denseKick098(a,sr);
    if(p.empty())return r;r.valid=true;r.maxScore=*std::max_element(p.begin(),p.end());
    std::vector<int> idx,keep;
    for(int i=0;i<int(p.size());++i)if(p[i]>=m::threshold&&(i==0||p[i]>=p[i-1])&&(i+1==int(p.size())||p[i]>p[i+1]))idx.push_back(i);
    std::stable_sort(idx.begin(),idx.end(),[&](int a,int b){return p[a]>p[b];});
    for(int i:idx)if(std::none_of(keep.begin(),keep.end(),[&](int j){return std::abs(i-j)<m::gap;}))keep.push_back(i);
    std::sort(keep.begin(),keep.end());
    for(int i:keep){int k=int(std::lround(i*HDHop*sr/44100.));if(k>=0&&k<int(a[0].size()))r.samples.push_back(k);}
    // Neither grid, filename nor low-frequency energy is by itself required
    // or sufficient. A single high-confidence hit can authorize analysis;
    // otherwise need two independently separated acoustic peaks.
    r.allow=r.maxScore>=m::strong||r.samples.size()>=2;
    return r;
}
