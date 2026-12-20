#include "GrooveEngine.h"
#include <iostream>
#include <cstdint>
using namespace groove;
// Tests only real WAV-derived audio supplied by the private evaluator.
int main(){uint32_t n=0,sr=0;while(std::cin.read((char*)&n,4)&&std::cin.read((char*)&sr,4)){
 Audio a(1,std::vector<float>(n));std::cin.read((char*)a[0].data(),n*4);
 auto h=detect(a,sr,Profile::Auto,55);classifyInstruments(a,sr,h,true);uint32_t count=h.size();std::cout.write((char*)&count,4);
 for(auto &v:h){uint32_t u[]={uint32_t(v.sample),uint32_t(v.instrument)};std::cout.write((char*)u,8);}
}}
