///______________________________________________________________________________
///______________________________________________________________________________
///______________________________________________________________________________
///
///
///             RESTSoft : Software for Rare Event Searches with TPCs
///
///             TRestSignalToHitsProcess.h
///
///_______________________________________________________________________________

#ifndef RestCore_TRestSignalToHitsProcess
#define RestCore_TRestSignalToHitsProcess

#include <TRestGas.h>
#include <TRestReadout.h>

#include <TRestHitsEvent.h>
#include <TRestSignalEvent.h>
#include <TRestFFT.h>

#include "TRestEventProcess.h"

class TRestSignalToHitsProcess : public TRestEventProcess {
   private:
#ifndef __CINT__
    TRestHitsEvent* fHitsEvent;      //!
    TRestSignalEvent* fSignalEvent;  //!

    TRestReadout* fReadout;  //!
    TRestGas* fGas;          //!
#endif

    void InitFromConfigFile();

    void Initialize();

    void LoadDefaultConfig();

   protected:
    Double_t fElectricField;  // V/cm
    Double_t fGasPressure;    // atm
    Double_t fDriftVelocity;  // mm/us
    Double_t fVelocity6 = 21.8923;  ///< cm/s
    Double_t fVelocity5 = 23.6305;  ///< cm/s
    Double_t fDiffusion6 = 0.00118;  ///< cm2/s
    Double_t fDiffusion5 = 0.00127;  ///< cm2/s
    Double_t fSamplingUs = 4000;
    Double_t fWvalue = 24.8;  ///< eV, legacy charge calibration
    Int_t fFittingWindow = 5, fBaselineSamples = 100, fMaxSamples = 0;
    Int_t fMinPeakSeparation = 10, fFitPadding = 100;
    Double_t fNoiseSigmaThreshold = 5;  ///< Minimum raw peak above the pedestal, in baseline RMS units.
    Double_t fPeakProminence = 0.05;
    Double_t fPeakThreshold = 0.2, fMergeThreshold = 0.1, fMinPeakHeight = 0;
    Double_t fLowPassHz = 50, fIntegralCalibration = 428.4553928611088;
    Double_t fChargeScale = 1.e4 / (221 * 1.602176634);
    Double_t fDecayUs = 1200000;
    Bool_t fCorrectTail = false;
    TString fPeakSearch = "height";
    Int_t fRiseHalfWindow = 8;  ///< samples on each side of a candidate
    TString fFilterType = "fft";
    TString fFitResponse = "response";
    TString fUnpairedPolicy = "skip";
    std::vector<int> FindPeaks(const std::vector<double>& samples) const;
    std::vector<double> RiseSignal(const std::vector<double>& samples) const;
    Double_t Pulse(Double_t x, Double_t center, Double_t width) const;
    bool FitPeaks(const std::vector<double>& samples, const std::vector<int>& peaks,
                  std::vector<double>& parameters) const;
    TVector2 fEnergyRange;    // keV

    TString fSignalToHitMethod;

   public:
    void InitProcess();
    void BeginOfEventProcess();
    TRestEvent* ProcessEvent(TRestEvent* eventInput);
    void EndOfEventProcess();
    void EndProcess();
    Double_t DriftDistanceCm(Double_t sampleDifference) const;
    Double_t fitFunction(Double_t *x, Double_t *par) const;
    Double_t fitFunction4Peaks(Double_t *x, Double_t *par) const;
   

    void LoadConfig(std::string cfgFilename, std::string name = "");

    void PrintMetadata() {
        BeginPrintProcess();

        metadata << "Electric field : " << fElectricField << " V/cm" << endl;
        metadata << "Gas pressure : " << fGasPressure << " atm" << endl;
        metadata << "Sampling (us): " << fSamplingUs << " W (eV): " << fWvalue << endl;
        metadata << "SeF6/SeF5 velocities (cm/s): " << fVelocity6 << ", " << fVelocity5 << endl;
        metadata << "SeF6/SeF5 diffusion (cm2/s): " << fDiffusion6 << ", " << fDiffusion5 << endl;
        metadata << "Baseline samples: " << fBaselineSamples << " cutoff (Hz): " << fLowPassHz << endl;
        metadata << "Noise threshold (sigma): " << fNoiseSigmaThreshold << endl;
        metadata << "Peak search: " << fPeakSearch << " half window (samples): " << fRiseHalfWindow << endl;
        metadata << "Peak threshold: " << fPeakThreshold << " separation: " << fMinPeakSeparation << endl;
        metadata << "Fit response: " << fFitResponse << " decay (us): " << fDecayUs << endl;
        metadata << "Fitting Window Size : " << fFittingWindow << endl;
        metadata << "Drift velocity : " << fDriftVelocity << " mm/us" << endl;
        metadata << "Signal to hits method : " << fSignalToHitMethod << endl;
        metadata << " All Deposited Energy Range : ( " << fEnergyRange.X() << ", " << fEnergyRange.Y() << " )" << endl;

        EndPrintProcess();
    }

    TString GetProcessName() { return (TString) "signalToHits"; }

    // Constructor
    TRestSignalToHitsProcess();
    TRestSignalToHitsProcess(char* cfgFileName);
    // Destructor
    ~TRestSignalToHitsProcess();

    ClassDef(TRestSignalToHitsProcess,
             6);  // Template for a REST "event process" class inherited from
                  // TRestEventProcess
};
#endif
