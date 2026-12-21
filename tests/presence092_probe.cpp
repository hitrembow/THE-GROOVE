#include "OffgridEngine.h"
#include <iostream>
using namespace groove;
int main(){Audio a(2,std::vector<float>(21168));while(std::cin.read((char*)a[0].data(),21168*4)&&std::cin.read((char*)a[1].data(),21168*4)){auto p=recogniseAt(a,44100,0);std::cout.write((char*)p.data(),p.size()*4);}}
