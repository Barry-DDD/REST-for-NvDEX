#include <TRandom3.h>
#include <stdexcept>
///______________________________________________________________________________
///______________________________________________________________________________
///______________________________________________________________________________
///
///
///             RESTSoft : Software for Rare Event Searches with TPCs
///
///             TRestRawSignalAddNoiseProcess.cxx
///
///             February 2016: Javier Gracia
///_______________________________________________________________________________

#include "TRestRawSignalAddNoiseProcess.h"
using namespace std;

#include <TRestFFT.h>

#include <TFile.h>

ClassImp(TRestRawSignalAddNoiseProcess)
    //______________________________________________________________________________
    TRestRawSignalAddNoiseProcess::TRestRawSignalAddNoiseProcess() {
    Initialize();
}

//______________________________________________________________________________
TRestRawSignalAddNoiseProcess::TRestRawSignalAddNoiseProcess(char* cfgFileName) {
    Initialize();

    if (LoadConfigFromFile(cfgFileName) == -1) LoadDefaultConfig();

    PrintMetadata();
    // TRestRawSignalAddNoiseProcess default constructor
}

//______________________________________________________________________________
TRestRawSignalAddNoiseProcess::~TRestRawSignalAddNoiseProcess() {
    delete fOutputSignalEvent;
    delete fInputEvent;
    // TRestRawSignalAddNoiseProcess destructor
}

void TRestRawSignalAddNoiseProcess::LoadDefaultConfig() {
    SetName("addSignalNoiseProcess-Default");
    SetTitle("Default config");
    fNoiseMean = 0;

    fNoiseLevel = 1;
}

//______________________________________________________________________________
void TRestRawSignalAddNoiseProcess::Initialize() {
    SetSectionName(this->ClassName());
    fNoiseMean = 0;
    fNoiseLevel = 1;

    fInputSignalEvent = new TRestRawSignalEvent();
    fOutputSignalEvent = new TRestRawSignalEvent();

    fInputEvent = fInputSignalEvent;
    fOutputEvent = fOutputSignalEvent;
}

void TRestRawSignalAddNoiseProcess::LoadConfig(string cfgFilename, string name) {
    if (LoadConfigFromFile(cfgFilename, name) == -1) LoadDefaultConfig();
}

//______________________________________________________________________________
void TRestRawSignalAddNoiseProcess::InitProcess() {
    // Function to be executed once at the beginning of process
    // (before starting the process of the events)

    // Start by calling the InitProcess function of the abstract class.
    // Comment this if you don't want it.
    // TRestEventProcess::InitProcess();
}

//______________________________________________________________________________
void TRestRawSignalAddNoiseProcess::BeginOfEventProcess() { fOutputSignalEvent->Initialize(); }

//______________________________________________________________________________
TRestEvent* TRestRawSignalAddNoiseProcess::ProcessEvent(TRestEvent* evInput) {
    fInputSignalEvent = (TRestRawSignalEvent*)evInput;

    // cout<<"Number of signals "<< fInputSignalEvent->GetNumberOfSignals()<<
    // endl;

    if (fInputSignalEvent->GetNumberOfSignals() <= 0) return NULL;

    fOutputSignalEvent->Initialize();
    fOutputSignalEvent->SetEventInfo(fInputSignalEvent);
    const UInt_t seed = fSeed ? fSeed + static_cast<UInt_t>(evInput->GetID()) : 0;
    TRandom3 random(seed);
    for (int n = 0; n < fInputSignalEvent->GetNumberOfSignals(); ++n) {
        auto* input = fInputSignalEvent->GetSignal(n);
        TRestRawSignal noisy;
        noisy.SetSignalID(input->GetSignalID());
        for (int i = 0; i < input->GetNumberOfPoints(); ++i)
            noisy.AddPoint(input->GetData(i) + random.Gaus(fNoiseMean, fNoiseLevel));
        fOutputSignalEvent->AddSignal(noisy);
    }
    return fOutputSignalEvent;
}

//______________________________________________________________________________
void TRestRawSignalAddNoiseProcess::EndOfEventProcess() {}

//______________________________________________________________________________
void TRestRawSignalAddNoiseProcess::EndProcess() {
    // Function to be executed once at the end of the process
    // (after all events have been processed)

    // Start by calling the EndProcess function of the abstract class.
    // Comment this if you don't want it.
    // TRestEventProcess::EndProcess();
}

//______________________________________________________________________________
void TRestRawSignalAddNoiseProcess::InitFromConfigFile() {
    fNoiseMean = StringToDouble(GetParameter("noiseMean", "0"));
    fNoiseLevel = StringToDouble(GetParameter("noiseLevel", "1"));
    fSeed = StringToInteger(GetParameter("seed", "0"));
    if (!(fNoiseLevel >= 0)) throw std::invalid_argument("noiseLevel must be non-negative");
}
