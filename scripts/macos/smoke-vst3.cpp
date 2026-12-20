// macOS VST3 loader smoke test. Load the installed bundle using CoreFoundation,
// execute bundleEntry, obtain the VST3 factory then call bundleExit. No host bypasses.
#include <CoreFoundation/CoreFoundation.h>
#include <cstdio>
#include <cstring>
int main(int argc, char** argv) {
    if (argc != 2) return 1;
    auto url = CFURLCreateFromFileSystemRepresentation(nullptr,
      reinterpret_cast<const UInt8*>(argv[1]), std::strlen(argv[1]), true);
    auto bundle = url ? CFBundleCreate(nullptr, url) : nullptr;
    if (url) CFRelease(url);
    if (!bundle) { std::fprintf(stderr,"Cannot create CFBundle\n"); return 2; }
    CFErrorRef err = nullptr;
    if (!CFBundleLoadExecutableAndReturnError(bundle, &err)) {
        if (err) CFShow(err);
        std::fprintf(stderr,"Cannot load VST3 native executable\n"); return 3;
    }
    using Entry=bool(*)(CFBundleRef);
    using Exit=bool(*)();
    using Factory=void*(*)();
    auto entry=reinterpret_cast<Entry>(CFBundleGetFunctionPointerForName(bundle, CFSTR("bundleEntry")));
    auto exit=reinterpret_cast<Exit>(CFBundleGetFunctionPointerForName(bundle, CFSTR("bundleExit")));
    auto factory=reinterpret_cast<Factory>(CFBundleGetFunctionPointerForName(bundle, CFSTR("GetPluginFactory")));
    if(!entry||!exit||!factory) { std::fprintf(stderr,"Required ABI exports missing\n"); return 4; }
    if(!entry(bundle)) return 5;
    if(!factory()) return 6;
    std::puts("PASS: CFBundle load, VST3 bundleEntry, non-null GetPluginFactory");
    if(!exit()) return 7;
    // The factory can be retained by static JUCE objects until process exit.
    // Avoid force-unloading the library in this small smoke test.
    return 0;
}
