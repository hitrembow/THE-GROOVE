#include "OffgridEngine.h"
#include <iostream>
using namespace groove;
int main(){Audio a(1,std::vector<float>(11907));while(std::cin.read((char*)a[0].data(),11907*4)){auto p=recogniseAt(a,44100,0);std::cout.write((char*)p.data(),p.size()*4);}}
