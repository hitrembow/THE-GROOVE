#ifdef NDEBUG
#undef NDEBUG
#endif
#include "EditorSessionSync.h"
#include <cassert>
#include <limits>

using namespace tgstate;

static Bytes wave(std::uint8_t sample) {
    Bytes b;
    tag(b,"RIFF");put(b,228,4);tag(b,"WAVE");tag(b,"fmt ");
    put(b,16,4);put(b,1,2);put(b,1,2);put(b,44100,4);put(b,132300,4);
    put(b,3,2);put(b,24,2);tag(b,"data");put(b,192,4);
    b.resize(236);b.back()=sample;
    return b;
}

static State session(std::uint8_t sample) {
    State s;
    s.wave=wave(sample);
    s.sessionJson="{\"emptySession\":false,\"editCounter\":1,\"activeTab\":0,"
        "\"sourceDisplayName\":\"loop\",\"sourceSampleRate\":44100,"
        "\"sourceFrameCount\":64,\"hits\":[]}";
    return s;
}

void testStatePersistenceBridge() {
    StatePersistenceBridge bridge;
    EditorSessionSync sync(bridge);
    auto parent=session(1),child=session(2);
    SavedTab tab;
    tab.index=1;tab.waveRef=0;
    assert(serialize(child,tab.data));
    parent.tabs.push_back(tab);
    auto original=sync.captureForHydration().revision;
    EditorSessionSync::Token committed;
    assert(sync.commitEdit(parent,original,&committed)==EditorSessionSync::Status::ok);
    assert(sync.isCurrent(committed)&&!sync.isCurrent(original));
    auto repeated=parent;
    repeated.sessionJson.replace(repeated.sessionJson.find("\"editCounter\":1"),15,"\"editCounter\":2");
    EditorSessionSync::Token next;
    assert(sync.commitEdit(repeated,committed,&next)==EditorSessionSync::Status::ok);
    assert(sync.isCurrent(next)&&!sync.isCurrent(committed));
    auto invalid=parent;
    invalid.tabs[0].data={1,2,3};
    assert(sync.commitEdit(invalid,next)==EditorSessionSync::Status::invalidState);
    assert(sync.isCurrent(next));
    Bytes saved;
    assert(bridge.save(saved)==StatePersistenceBridge::Status::ok);
    StatePersistenceBridge reopened;
    assert(reopened.restore(saved.data(),saved.size())==StatePersistenceBridge::Status::ok);
    std::array<State,2> children;
    std::array<bool,2> present{};
    assert(decodeSavedTabs(*reopened.capture().state,children,present));
    assert(present[1]&&children[1].wave==child.wave);
    assert(sync.commitEdit(parent,committed)==EditorSessionSync::Status::staleRevision);
    auto shared=parent;
    shared.tabs[0].waveRef=1;
    assert(serialize(parent,shared.tabs[0].data,true)==false);
    auto same=session(1);
    assert(serialize(same,shared.tabs[0].data,true));
    assert(sync.commitEdit(shared,next,&committed)==EditorSessionSync::Status::ok);
    shared.wave=wave(3);
    assert(sync.commitEdit(shared,committed,&next)==EditorSessionSync::Status::ok);
    assert(decodeSavedTabs(*bridge.capture().state,children,present));
    assert(children[1].wave==shared.wave);

    Stem stem;
    stem.id=0;stem.channels=1;stem.frames=64;stem.planar.assign(64,0.25f);
    shared.stems.push_back(stem);
    assert(sync.commitEdit(shared,next,&committed)==EditorSessionSync::Status::ok);
    assert(sync.commitEdit(shared,committed,&next)==EditorSessionSync::Status::ok);
    shared.stems[0].planar[10]=std::numeric_limits<float>::quiet_NaN();
    assert(sync.commitEdit(shared,next)==EditorSessionSync::Status::invalidState);
    shared.stems[0].planar[10]=std::numeric_limits<float>::infinity();
    assert(sync.commitEdit(shared,next)==EditorSessionSync::Status::invalidState);
    assert(sync.isCurrent(next));
    shared.stems[0].planar[10]=-0.5f;
    assert(sync.commitEdit(shared,next,&committed)==EditorSessionSync::Status::ok);
}
