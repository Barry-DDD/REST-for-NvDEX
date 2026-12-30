///______________________________________________________________________________
///______________________________________________________________________________
///______________________________________________________________________________
///
///
///             RESTSoft : Software for Rare Event Searches with TPCs
///
///             TRestElectronDiffusionProcess.h
///
///_______________________________________________________________________________

#ifndef RestCore_TRestIonDiffusionProcess
#define RestCore_TRestIonDiffusionProcess

#include <TRandom3.h>
#include <TRestGas.h>
#include <TRestHitsEvent.h>
#include <TRestReadout.h>

#include "TRestEventProcess.h"

class TRestIonDiffusionProcess : public TRestEventProcess {
   private:
#ifndef __CINT__
    TRestHitsEvent* fInputHitsEvent;   //!
    TRestHitsEvent* fOutputHitsEvent;  //!

    TRestGas* fGas;          //!
    TRestReadout* fReadout;  //!

    TRandom3* fRandom;  //!
#endif

    void InitFromConfigFile();

    void Initialize();

    void LoadDefaultConfig();

   protected:
    Double_t fElectricField;  // in V/cm
    Double_t fAttachment;     // in mm
    Double_t fGasPressure;    // in atm
    Double_t fWvalue = 32;  ///< eV
    Double_t fTemperature = 293.15;  ///< K
    Double_t fFano = 0.19;
    Double_t fSeF6Fraction = 0.666;
    Double_t fMobility6 = 0.466;  ///< cm2/(V s)
    Double_t fMobility5 = 0.503;  ///< cm2/(V s)
    Double_t fLonglDiffCoeff;  // in mm^0.5
    Double_t fTransDiffCoeff;  // in mm^0.5
    Bool_t fPoissonElectronExcitation;
    Bool_t fUnitElectronEnergy;

    Int_t fMaxHits;

    Double_t settingCoeff;

    Double_t fSeed = 0;

   public:
    void InitProcess();
    TRestEvent* ProcessEvent(TRestEvent* eventInput);
    void EndProcess();

    void LoadConfig(std::string cfgFilename, std::string name = "");

    void PrintMetadata() {
        BeginPrintProcess();

        metadata << " eField : " << fElectricField << " V/cm" << endl;
        metadata << " gas pressure : " << fGasPressure << " atm" << endl;

        // metadata << " Maximum number of hits : " << fMaxHits << endl;

        metadata << " W (eV): " << fWvalue << " Fano: " << fFano << " T (K): " << fTemperature << endl;
        metadata << " SeF6 fraction: " << fSeF6Fraction << " mobilities: " << fMobility6 << ", " << fMobility5 << endl;
        metadata << " seed : " << fSeed << endl;

        EndPrintProcess();
    }

    TString GetProcessName() { return (TString) "IonDiffusion"; }

    Double_t GetElectricField() { return fElectricField; }
    Double_t GetAttachmentCoefficient() { return fAttachment; }
    Double_t GetGasPressure() { return fGasPressure; }

    // Constructor
    TRestIonDiffusionProcess();
    TRestIonDiffusionProcess(char* cfgFileName);
    // Destructor
    ~TRestIonDiffusionProcess();

    ClassDef(TRestIonDiffusionProcess, 2);  // Template for a REST "event process" class inherited from
                                            // TRestEventProcess
};
#endif
