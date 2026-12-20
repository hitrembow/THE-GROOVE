#include "OffgridEngine.h"
#ifdef NDEBUG
#undef NDEBUG
#endif
#include <cassert>
#include <cmath>
#include <iostream>
using namespace groove;
int main(){
    for(double sr:{44100.,48000.}){
        Audio a(2,std::vector<float>(size_t(sr*.25)));
        for(int i=0;i<int(a[0].size());++i){double t=i/sr;
            a[0][i]=float(.5*std::sin(6.2831853*(55*t+60*.012*(1-std::exp(-t/.012))))*std::exp(-t/.055));
            a[1][i]=-.6f*a[0][i];
        }
        auto p=recogniseAt(a,sr,0);for(float v:p)assert(std::isfinite(v)&&v>=0&&v<=1);
        auto separation=separateExperimental(a,sr);assert(separation.valid);
        Settings s;assert(removeNeural(a,separation,s)==a);
        s.removeKick=true;assert(removeNeural(a,separation,s)==a);
        s.removed[size_t(Instrument::OpenHat)]=true;auto out=removeNeural(a,separation,s);
        double energy=0,newEnergy=0;
        for(size_t j=0;j<a[0].size();++j){assert(std::isfinite(out[0][j]));assert(std::abs(out[1][j]+.6f*out[0][j])<1e-4);energy+=a[0][j]*a[0][j];newEnergy+=out[0][j]*out[0][j];}
        std::cout<<"sr "<<sr<<" open hat estimate "<<p[0]<<" residual ratio "<<newEnergy/energy<<"\n";
        assert(out[0].size()==a[0].size());assert(newEnergy<=energy*1.001);
        assert(!separateExperimental(a,sr,[](float){return false;}).valid);
    }
    std::cout<<"PASS: native inference, finite estimates, stereo linkage, no-op null, cancellation, sample length\n";
}
