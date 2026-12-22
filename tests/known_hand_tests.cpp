#include "KnownHandLoop.h"
#include <cassert>
#include <limits>
#include <iostream>
using namespace groove;
int main(){
    // Structural rejection checks only: no synthetic drum instruments.
    assert(!knownHandLoop({},44100,128,55).valid);
    Audio silence(2,std::vector<float>(44100,0.f));
    assert(!knownHandLoop(silence,44100,128,55).valid);
    auto malformed=silence;malformed[1].pop_back();assert(!knownHandLoop(malformed,44100,128,55).valid);
    auto invalid=silence;invalid[0][42]=std::numeric_limits<float>::quiet_NaN();
    assert(!knownHandLoop(invalid,44100,128,55).valid);
    assert(!knownHandLoop(silence,44100,0,55).valid);
    std::cout<<"Explicit single source validation: invalid/silent inputs rejected\n";
}
