#include "OffgridEngine.h"
#include <iostream>
using namespace groove;
int main(){Audio a(1,std::vector<float>(11907));while(std::cin.read((char*)a[0].data(),a[0].size()*sizeof(float))){
 auto p=recogniseAt(a,44100,0,int(a[0].size()));std::cout.write((char*)p.data(),sizeof(p));
}}
