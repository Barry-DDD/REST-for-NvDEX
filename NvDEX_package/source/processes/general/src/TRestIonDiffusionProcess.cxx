#include <stdexcept>
///______________________________________________________________________________
///______________________________________________________________________________
///
///
///             RESTSoft : Software for Rare Event Searches with TPCs
///
///             TRestIonDiffusionProcess.cxx
///
///
///             First implementation of Ion diffusion process into REST_v2
///             Date : Oct/2023
///             Author : H.Barry
///
///_______________________________________________________________________________

#include "TRestIonDiffusionProcess.h"
using namespace std;

ClassImp(TRestIonDiffusionProcess);

//______________________________________________________________________________
TRestIonDiffusionProcess::TRestIonDiffusionProcess() { Initialize(); }

//______________________________________________________________________________
TRestIonDiffusionProcess::TRestIonDiffusionProcess(char* cfgFileName) {
    Initialize();

    if (LoadConfigFromFile(cfgFileName)) LoadDefaultConfig();
}

//______________________________________________________________________________
TRestIonDiffusionProcess::~TRestIonDiffusionProcess() {
    delete fOutputHitsEvent;
    delete fRandom;
    delete fInputEvent;
}

void TRestIonDiffusionProcess::LoadDefaultConfig() {
    SetTitle("Default config");

    fElectricField = 1000;
    fAttachment = 0;
    fGasPressure = 1;
}

//______________________________________________________________________________
void TRestIonDiffusionProcess::Initialize() {
    SetSectionName(this->ClassName());

    fElectricField = 0;
    fAttachment = 0;
    fGasPressure = 1;

    fTransDiffCoeff = 0;
    fLonglDiffCoeff = 0;
    fWvalue = 32;
    settingCoeff = 0;

    fOutputHitsEvent = new TRestHitsEvent();
    fInputHitsEvent = new TRestHitsEvent();

    fOutputEvent = fOutputHitsEvent;
    fInputEvent = fInputHitsEvent;

    fGas = NULL;
    fReadout = NULL;

    fRandom = new TRandom3(fSeed);
}

void TRestIonDiffusionProcess::LoadConfig(string cfgFilename, string name) {
    if (LoadConfigFromFile(cfgFilename, name)) LoadDefaultConfig();
}

//______________________________________________________________________________
void TRestIonDiffusionProcess::InitProcess() {
    fGas = (TRestGas*)GetGasMetadata();
    if (fGasPressure <= 0) fGasPressure = fGas ? fGas->GetPressure() : 1.;

    if (!(fGasPressure > 0 && fElectricField > 0 && fTemperature > 0 && fWvalue > 0 &&
          fFano >= 0 && fSeF6Fraction >= 0 && fSeF6Fraction <= 1 &&
          fMobility6 > 0 && fMobility5 > 0))
        throw std::invalid_argument("Invalid ion diffusion parameters");
    fRandom->SetSeed(fSeed);

    fReadout = (TRestReadout*)GetReadoutMetadata();
    if (fReadout == NULL) {
        cout << "REST ERRORRRR : Readout has not been initialized" << endl;
        exit(-1);
    }
}

//______________________________________________________________________________
TRestEvent* TRestIonDiffusionProcess::ProcessEvent(TRestEvent* evInput) {
    fInputHitsEvent = (TRestHitsEvent*)evInput;
    fOutputHitsEvent->Initialize();
    fOutputHitsEvent->SetEventInfo(fInputHitsEvent);

    Int_t nHits = fInputHitsEvent->GetNumberOfHits();
    if (nHits <= 0) return NULL;

    // REST stores E in V/cm, distances in mm and deposited energy in keV.
    // Retain the original NvDEx thermal model, including its 273 K reference.
    const double thermalVoltage = 1.380e-23 * fTemperature / 1.602e-19;
    const double mobility[] = {fMobility6, fMobility5};
    double variancePerMm[2];
    for (int i = 0; i < 2; ++i) {
        const double velocity = mobility[i] * fTemperature / 273. * fElectricField / fGasPressure;
        const double diffusion = mobility[i] * thermalVoltage / fGasPressure;
        variancePerMm[i] = 20. * diffusion / velocity;
    }
    auto* hits = fInputHitsEvent->GetHits();
    for (int n = 0; n < nHits; ++n) {
        const double energy = hits->GetEnergy(n);
        if (!(energy > 0)) continue;
        const double x = hits->GetX(n), y = hits->GetY(n), z = hits->GetZ(n);
        const double time = hits->GetTime(n);
        double distance = -1;
        for (int p = 0; p < fReadout->GetNumberOfReadoutPlanes(); ++p) {
            auto* plane = fReadout->GetReadoutPlane(p);
            if (!plane->isZInsideDriftVolume(TVector3(x, y, z))) continue;
            distance = plane->GetDistanceTo(x, y, z);
            break;
        }
        if (distance < 0) continue;
        const double mean = energy * REST_Units::eV / fWvalue;
        const int count = static_cast<int>(fRandom->Gaus(mean, sqrt(fFano * mean)));
        const double sigma[] = {sqrt(variancePerMm[0] * distance), sqrt(variancePerMm[1] * distance)};
        for (int k = 0; k < count; ++k) {
            const int species = fRandom->Uniform() < fSeF6Fraction ? 0 : 1;
            const double width = sigma[species];
            const double dx = fRandom->Gaus(0, width);
            const double dy = fRandom->Gaus(0, width);
            const double dz = fRandom->Gaus(0, width);
            fOutputHitsEvent->AddHit(x + dx, y + dy, z + dz, fWvalue / REST_Units::eV,
                                     species, time, -1, -1);
        }
    }
    return fOutputHitsEvent;
}

//______________________________________________________________________________
void TRestIonDiffusionProcess::EndProcess() {}

//______________________________________________________________________________
void TRestIonDiffusionProcess::InitFromConfigFile() {
    // TODO add pressure units
    fGasPressure = StringToDouble(GetParameter("gasPressure", "-1"));
    fElectricField = GetDblParameterWithUnits("electricField", -1.);
    fWvalue = GetParameter("Wvalue", "").empty() || GetUnits("Wvalue").empty() ? StringToDouble(GetParameter("Wvalue", "32"))
                                         : GetDblParameterWithUnits("Wvalue") * REST_Units::eV;
    fTemperature = StringToDouble(GetParameter("temperature", "293.15"));
    fFano = StringToDouble(GetParameter("fanoFactor", "0.19"));
    fSeF6Fraction = StringToDouble(GetParameter("seF6Fraction", "0.666"));
    fMobility6 = StringToDouble(GetParameter("seF6Mobility", "0.466"));
    fMobility5 = StringToDouble(GetParameter("seF5Mobility", "0.503"));
    fAttachment = StringToDouble(GetParameter("attachment", "0"));
    fLonglDiffCoeff = StringToDouble(GetParameter("longitudinalDiffusionCoefficient", "-1"));
    if (fLonglDiffCoeff == -1)
        fLonglDiffCoeff = StringToDouble(GetParameter("longDiff", "-1"));
    else {
        warning << "longitudinalDiffusionCoeffient is now OBSOLETE! It will soon dissapear." << endl;
        warning << " Please use the shorter form of this parameter : longDiff" << endl;
    }

    fTransDiffCoeff = StringToDouble(GetParameter("transversalDiffusionCoefficient", "-1"));
    if (fTransDiffCoeff == -1)
        fTransDiffCoeff = StringToDouble(GetParameter("transDiff", "-1"));
    else {
        warning << "transversalDiffusionCoeffient is now OBSOLETE! It will soon dissapear." << endl;
        warning << " Please use the shorter form of this parameter : transDiff" << endl;
    }
    fMaxHits = StringToInteger(GetParameter("maxHits", "1000"));
    fSeed = StringToDouble(GetParameter("seed", "0"));
    fPoissonElectronExcitation = StringToBool(GetParameter("poissonElectronExcitation", "false"));
    fUnitElectronEnergy = StringToBool(GetParameter("unitElectronEnergy", "false"));
}
