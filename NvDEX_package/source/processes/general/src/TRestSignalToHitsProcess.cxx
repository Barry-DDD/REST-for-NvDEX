#include <limits>
#include <stdexcept>
///______________________________________________________________________________
///______________________________________________________________________________
///______________________________________________________________________________
///
///
///             RESTSoft : Software for Rare Event Searches with TPCs
///
///             TRestSignalToHitsProcess.cxx
///
///             jan 2016:  Javier Galan
///_______________________________________________________________________________

#include "TRestSignalToHitsProcess.h"

#include <TRestDetectorSetup.h>
#include <TMath.h>
#include <TGraph.h>
#include <TF1.h>
#include <TFitResultPtr.h>
#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>
#include <vector>

using namespace std;

const double cmTomm = 10.;

ClassImp(TRestSignalToHitsProcess)
    //______________________________________________________________________________
    TRestSignalToHitsProcess::TRestSignalToHitsProcess()
{
    Initialize();
}

//______________________________________________________________________________
TRestSignalToHitsProcess::TRestSignalToHitsProcess(char *cfgFileName)
{
    Initialize();

    LoadConfig(cfgFileName);

    // TRestSignalToHitsProcess default constructor
}

//______________________________________________________________________________
TRestSignalToHitsProcess::~TRestSignalToHitsProcess()
{
    delete fHitsEvent;
    delete fInputEvent;
    // TRestSignalToHitsProcess destructor
}

void TRestSignalToHitsProcess::LoadDefaultConfig()
{
    SetName("signalToHitsProcess-Default");
    SetTitle("Default config");

    cout << "Signal to hits metadata not found. Loading default values" << endl;

    fElectricField = 1000;
    fGasPressure = 10;
    fEnergyRange.Set(2395.0, 2520.0);
}

void TRestSignalToHitsProcess::LoadConfig(std::string cfgFilename, std::string name)
{
    if (LoadConfigFromFile(cfgFilename, name))
        LoadDefaultConfig();

    // If the parameters have no value it tries to obtain it from detector setup

    if (fRunInfo && fElectricField == PARAMETER_NOT_FOUND_DBL)
    {
        TRestDetectorSetup *detSetup = (TRestDetectorSetup *)this->GetDetectorSetup();
        if (detSetup != NULL)
        {
            fElectricField = detSetup->GetFieldInVPerCm();
            cout << "SignalToHitsProcess : Obtainning electric field from detector "
                    "setup : "
                 << fElectricField << " V/cm" << endl;
        }
    }
}

//______________________________________________________________________________
void TRestSignalToHitsProcess::Initialize()
{
    SetSectionName(this->ClassName());

    fHitsEvent = new TRestHitsEvent();
    fSignalEvent = new TRestSignalEvent();

    fInputEvent = fSignalEvent;
    fOutputEvent = fHitsEvent;

    fDriftVelocity = 0;
    fGas = NULL;
    fReadout = NULL;
}

//______________________________________________________________________________
void TRestSignalToHitsProcess::InitProcess()
{
    // Function to be executed once at the beginning of process
    // (before starting the process of the events)

    // Start by calling the InitProcess function of the abstract class.
    // Comment this if you don't want it.
    // TRestEventProcess::InitProcess();

    fGas = (TRestGas *)this->GetGasMetadata();
    if (fGas != NULL && fSignalToHitMethod == "onlyIntegral")
    {
        if (fGasPressure <= 0)
            fGasPressure = fGas->GetPressure();
        else
            fGas->SetPressure(fGasPressure);

        if (fDriftVelocity <= 0)
            fDriftVelocity = fGas->GetDriftVelocity(fElectricField) * cmTomm;
    }


    fReadout = (TRestReadout *)this->GetReadoutMetadata();

    if (fReadout == NULL)
    {
        cout << "REST ERRORRRR : Readout has not been initialized" << endl;
        exit(-1);
    }
}

//______________________________________________________________________________
void TRestSignalToHitsProcess::BeginOfEventProcess() { fHitsEvent->Initialize(); }

//______________________________________________________________________________

Double_t TRestSignalToHitsProcess::DriftDistanceCm(Double_t sampleDifference) const {
    return sampleDifference * fSamplingUs * 1.e-6 / (1. / fVelocity6 - 1. / fVelocity5);
}

Double_t TRestSignalToHitsProcess::fitFunction(Double_t* x, Double_t* par) const {
    const double distance = DriftDistanceCm(par[3] - par[2]);
    if (distance <= 0) return 0;
    const double rate = 1.e6 / fSamplingUs;
    const double fast = std::sqrt(2 * fDiffusion5 * distance / fVelocity5) / fVelocity5 * rate;
    const double slow = std::sqrt(2 * fDiffusion6 * distance / fVelocity6) / fVelocity6 * rate;
    return par[0] * Pulse(x[0], par[2], fast) + par[1] * Pulse(x[0], par[3], slow);
}

Double_t TRestSignalToHitsProcess::Pulse(Double_t x, Double_t center, Double_t width) const {
    if (!(width > 0)) return 0;
    if (fFitResponse == "none") {
        if (std::abs(x - center) > 36 * width) return 0;
        return TMath::Gaus(x, center, width, true);
    }
    // A Gaussian arrival distribution convolved with a causal exponential response.
    const double tau = fDecayUs / fSamplingUs;
    const double dt = x - center - 0.5;
    const double ratio = width / tau;
    const double z = (ratio - dt / width) / std::sqrt(2.);
    if (z > 20) {
        // Avoid underflow when ROOT enables floating-point traps in its fitting thread.
        if (std::abs(dt) > 36 * width) return 0;
        const double offset = dt / width;
        return std::exp(-0.5 * offset * offset) / (2 * std::sqrt(TMath::Pi()) * z);
    }
    if (dt / tau - 0.5 * ratio * ratio > 650) return 0;
    return 0.5 * std::exp(0.5 * ratio * ratio - dt / tau) * std::erfc(z);
}

Double_t TRestSignalToHitsProcess::fitFunction4Peaks(Double_t* x, Double_t* par) const {
    return fitFunction(x, par) + fitFunction(x, par + 4);
}

std::vector<double> TRestSignalToHitsProcess::RiseSignal(const std::vector<double>& samples) const {
    // A previous charge deposit contributes only its decayed remainder at the right edge.
    // Subtract that remainder to measure the charge arriving within this interval.
    const int count = samples.size(), half = fRiseHalfWindow;
    std::vector<double> rise(count, 0.);
    if (half >= count / 2) return rise;
    const double decay = std::exp(-2. * half * fSamplingUs / fDecayUs);
    for (int i = half; i < count - half; ++i)
        rise[i] = samples[i + half] - decay * samples[i - half];
    return rise;
}

std::vector<int> TRestSignalToHitsProcess::FindPeaks(const std::vector<double>& waveform) const {
    const auto rise = fPeakSearch == "rise" ? RiseSignal(waveform) : std::vector<double>();
    const auto& samples = fPeakSearch == "rise" ? rise : waveform;
    const double maximum = *std::max_element(samples.begin(), samples.end());
    if (maximum <= 0 || maximum < fMinPeakHeight) return {};
    double threshold = std::max(fMinPeakHeight, maximum * fPeakThreshold);
    if (fPeakSearch == "rise" && fNoiseSigmaThreshold > 0) {
        // Estimate the noise in the same compensated observable, using only pretrigger samples.
        const int begin = fRiseHalfWindow;
        const int end = std::min(int(samples.size()), fBaselineSamples) - fRiseHalfWindow;
        if (end - begin >= 2) {
            const double mean = std::accumulate(samples.begin() + begin, samples.begin() + end, 0.) / (end - begin);
            double variance = 0;
            for (int i = begin; i < end; ++i) variance += (samples[i] - mean) * (samples[i] - mean);
            threshold = std::max(threshold, fNoiseSigmaThreshold * std::sqrt(variance / (end - begin)));
        }
    }
    std::vector<int> peaks;
    const int count = samples.size();
    for (int i = 0; i < count; ++i) {
        if (samples[i] < threshold || samples[i] <= 0) continue;
        const int left = std::max(0, i - fFittingWindow);
        const int right = std::min(count, i + fFittingWindow + 1);
        if (std::max_element(samples.begin() + left, samples.begin() + right) != samples.begin() + i) continue;
        const double leftMin = *std::min_element(samples.begin() + left, samples.begin() + i + 1);
        const double rightMin = *std::min_element(samples.begin() + i, samples.begin() + right);
        if (samples[i] - std::min(leftMin, rightMin) < fPeakProminence * maximum) continue;
        if (!peaks.empty() && i - peaks.back() < fMinPeakSeparation &&
            std::abs(samples[i] - samples[peaks.back()]) < fMergeThreshold * maximum) {
            if (samples[i] > samples[peaks.back()]) peaks.back() = i;
        } else {
            peaks.push_back(i);
        }
    }
    return peaks;
}

bool TRestSignalToHitsProcess::FitPeaks(const std::vector<double>& samples, const std::vector<int>& peaks,
                                        std::vector<double>& parameters) const {
    const int count = samples.size();
    const int left = std::max(0, peaks.front() - fFitPadding);
    const int right = std::min(count - 1, peaks.back() + fFitPadding);
    const int pairs = peaks.size() == 2 ? 1 : 2;
    if (right - left + 1 <= 4 * pairs) return false;
    TGraph graph;
    for (int i = left; i <= right; ++i) graph.SetPoint(i - left, i, samples[i]);
    TF1 model("restIonFit", [this, pairs](double* x, double* p) {
        return pairs == 1 ? fitFunction(x, p) : fitFunction4Peaks(x, p);
    }, left, right, 4 * pairs);
    model.AddToGlobalList(false);
    const double maximum = *std::max_element(samples.begin(), samples.end());
    for (int pair = 0; pair < pairs; ++pair) {
        const int begin = pair == 0 ? 0 : int(peaks.size()) - 2;
        const int a = peaks[begin], b = peaks[begin + 1];
        const double middle = (a + b) / 2.;
        const int offset = 4 * pair;
        for (int k = 0; k < 2; ++k) {
            const int index = begin + k, peak = peaks[index];
            double height = samples[peak];
            if (fPeakSearch == "rise") {
                const int leftEdge = std::max(0, peak - fRiseHalfWindow);
                const int rightEdge = std::min(count - 1, peak + fRiseHalfWindow);
                height = samples[rightEdge] - samples[leftEdge] *
                         std::exp(-(rightEdge - leftEdge) * fSamplingUs / fDecayUs);
            }
            if (fPeakSearch == "height" && fFitResponse == "response" && index > 0)
                height -= samples[peaks[index - 1]] * std::exp(-(peak - peaks[index - 1]) * fSamplingUs / fDecayUs);
            if (peaks.size() == 3 && index == 1) height *= 0.5;
            model.SetParameter(offset + k, std::max(height, 0.01 * maximum));
            model.SetParLimits(offset + k, 0., maximum * count);
            model.SetParameter(offset + 2 + k, peak);
            model.SetParLimits(offset + 2 + k, k == 0 ? left : middle, k == 0 ? middle : right);
        }
    }
    const TFitResultPtr result = graph.Fit(&model, "QNRWS");
    if (int(result) != 0) return false;
    parameters.assign(model.GetParameters(), model.GetParameters() + 4 * pairs);
    return true;
}

TRestEvent* TRestSignalToHitsProcess::ProcessEvent(TRestEvent* evInput) {
    fHitsEvent->Initialize();
    fSignalEvent = static_cast<TRestSignalEvent*>(evInput);
    fHitsEvent->SetEventInfo(fSignalEvent);
    for (int n = 0; n < fSignalEvent->GetNumberOfSignals(); ++n) {
        auto* signal = fSignalEvent->GetSignal(n);
        int count = signal->GetNumberOfPoints();
        if (fMaxSamples > 0) count = std::min(count, fMaxSamples);
        if (count < 2) continue;
        int planeID = -1, moduleID = -1, channelID = -1;
        fReadout->GetPlaneModuleChannel(signal->GetSignalID(), planeID, moduleID, channelID);
        if (channelID < 0) continue;
        auto* plane = fReadout->GetReadoutPlaneWithID(planeID);
        const double x = plane->GetX(moduleID, channelID), y = plane->GetY(moduleID, channelID);
        const double z = plane->GetPosition().Z(), direction = plane->GetPlaneVector().Z();
        std::vector<double> samples(count);
        for (int i = 0; i < count; ++i) samples[i] = signal->GetData(i);
        const int baselineCount = std::min(fBaselineSamples, count);
        const double baseline = baselineCount ? std::accumulate(samples.begin(), samples.begin() + baselineCount, 0.) /
                                                    baselineCount : 0.;
        for (auto& sample : samples) sample -= baseline;
        const auto maximum = std::max_element(samples.begin(), samples.end());
        if (*maximum <= 0 || *maximum < fMinPeakHeight) continue;
        if (fNoiseSigmaThreshold > 0) {
            if (baselineCount < 2) continue;
            const double variance = std::inner_product(samples.begin(), samples.begin() + baselineCount,
                                                       samples.begin(), 0.) / baselineCount;
            if (*maximum <= fNoiseSigmaThreshold * std::sqrt(variance)) continue;
        }
        double integral = std::accumulate(samples.begin(), samples.end(), 0.) / fIntegralCalibration;
        // The measured tail beyond the digitizer window is missing from the integral.
        if (fCorrectTail && fFitResponse == "response")
            integral += samples.back() * fDecayUs / (fSamplingUs * fIntegralCalibration);
        const auto addHit = [&](double distance, double energy) {
            if (!std::isfinite(distance) || distance < 0 || distance > plane->GetTotalDriftDistance() ||
                !std::isfinite(energy) || energy <= 0) return;
            fHitsEvent->AddHit(x, y, z + direction * distance, energy, 0, 0, moduleID, channelID);
        };
        const auto integrate = [&]() {
            if (fDriftVelocity <= 0) throw std::invalid_argument("Integral reconstruction requires driftVelocity");
            addHit(signal->GetTime(maximum - samples.begin()) * fDriftVelocity, integral);
        };
        if (fSignalToHitMethod == "onlyIntegral") {
            integrate();
            continue;
        }
        std::vector<double> filtered = samples;
        if (fLowPassHz > 0 && fLowPassHz < 0.5e6 / fSamplingUs && fFilterType == "gaussian") {
            // A symmetric Gaussian has no oscillatory sidelobes at sharp pulse edges.
            const double sigma = std::sqrt(std::log(2.)) * 1.e6 / (2 * TMath::Pi() * fLowPassHz * fSamplingUs);
            const int radius = int(std::min(double(count - 1), std::ceil(4 * sigma)));
            std::vector<double> kernel(radius + 1);
            for (int j = 0; j <= radius; ++j) kernel[j] = std::exp(-0.5 * j * j / (sigma * sigma));
            for (int i = 0; i < count; ++i) {
                double sum = 0, weight = 0;
                for (int j = std::max(0, i - radius); j <= std::min(count - 1, i + radius); ++j) {
                    const double w = kernel[std::abs(i - j)];
                    sum += w * samples[j];
                    weight += w;
                }
                filtered[i] = sum / weight;
            }
        } else if (fLowPassHz > 0 && fLowPassHz < 0.5e6 / fSamplingUs) {
            TRestSignal waveform;
            for (int i = 0; i < count; ++i) waveform.NewPoint(i, samples[i]);
            TRestFFT fft;
            fft.ForwardSignalFFT(&waveform, 0, 0);
            fft.ApplyLowPassFilter(std::max(1, int(std::ceil(fLowPassHz * count * fSamplingUs * 1.e-6))));
            fft.BackwardFFT();
            fft.GetSignal(&waveform);
            for (int i = 0; i < count; ++i) filtered[i] = waveform.GetData(i);
        }
        const auto peaks = FindPeaks(filtered);
        if (peaks.size() < 2 || peaks.size() > 4) {
            if (fUnpairedPolicy == "onlyIntegral") integrate();
            continue;
        }
        if (fSignalToHitMethod == "peakPair") {
            const int pairs = peaks.size() == 2 ? 1 : 2;
            for (int p = 0; p < pairs; ++p) {
                const int start = p == 0 ? 0 : peaks.size() - 2;
                addHit(DriftDistanceCm(peaks[start + 1] - peaks[start]) * cmTomm, integral / pairs);
            }
            continue;
        }
        std::vector<double> parameters;
        if (!FitPeaks(samples, peaks, parameters)) {
            if (fUnpairedPolicy == "onlyIntegral") integrate();
            continue;
        }
        for (size_t i = 0; i < parameters.size(); i += 4) {
            const double distance = DriftDistanceCm(parameters[i + 3] - parameters[i + 2]) * cmTomm;
            const double energy = (parameters[i] + parameters[i + 1]) * fChargeScale * fWvalue / 1000.;
            addHit(distance, energy);
        }
    }
    if (!fHitsEvent->GetNumberOfHits()) return nullptr;
    const double energy = fHitsEvent->GetTotalEnergy();
    return energy >= fEnergyRange.X() && energy <= fEnergyRange.Y() ? fHitsEvent : nullptr;
}

void TRestSignalToHitsProcess::EndOfEventProcess() {}

//______________________________________________________________________________
void TRestSignalToHitsProcess::EndProcess()
{
    // Function to be executed once at the end of the process
    // (after all events have been processed)

    // Start by calling the EndProcess function of the abstract class.
    // Comment this if you don't want it.
    // TRestEventProcess::EndProcess();
}

//______________________________________________________________________________
void TRestSignalToHitsProcess::InitFromConfigFile()
{
    fElectricField = GetDblParameterWithUnits("electricField");
    fGasPressure = StringToDouble(GetParameter("gasPressure", "-1"));
    fBaselineSamples = StringToInteger(GetParameter("baselineSamples", "100"));
    fMaxSamples = StringToInteger(GetParameter("maxSamples", "0"));
    fPeakProminence = StringToDouble(GetParameter("peakProminence", "0.05"));
    fPeakThreshold = StringToDouble(GetParameter("peakThreshold", "0.2"));
    fMergeThreshold = StringToDouble(GetParameter("mergeThresholdFraction", "0.1"));
    fNoiseSigmaThreshold = StringToDouble(GetParameter("noiseSigmaThreshold", "5"));
    if (!(fNoiseSigmaThreshold >= 0) || (fNoiseSigmaThreshold > 0 && fBaselineSamples < 2))
        throw std::invalid_argument("noiseSigmaThreshold requires at least two baseline samples");
    fMinPeakHeight = StringToDouble(GetParameter("minPeakHeight", "0"));
    fLowPassHz = StringToDouble(GetParameter("lowPassHz", "50"));
    fFilterType = GetParameter("filterType", "fft");
    if (fFilterType != "fft" && fFilterType != "gaussian")
        throw std::invalid_argument("filterType must be fft or gaussian");

    const auto scale = GetParameter("chargeScale", "");
    fChargeScale = scale.empty() ? 1.e4 / (221 * 1.602176634) : StringToDouble(scale);
    fFitResponse = GetParameter("fitResponse", "response");
    fUnpairedPolicy = GetParameter("unpairedPolicy", "skip");
    fDriftVelocity = StringToDouble(GetParameter("driftVelocity", "0")) * cmTomm;
    fSignalToHitMethod = GetParameter("method", "fitting");
    if (fSignalToHitMethod == "all") fSignalToHitMethod = "fitting";
    fSamplingUs = GetDblParameterWithUnits("sampling", 4000.);
    if (!(fSamplingUs > 0)) throw std::invalid_argument("sampling must be positive");
    // Legacy unitless values are bin counts. Explicit time units follow the ADC period.
    const auto asBins = [this](const char* name, int fallback) {
        const auto value = GetParameter(name, "");
        if (value.empty()) return fallback;
        const auto units = GetUnits(name);
        if (!units.empty() && !REST_Units::isTime(units.c_str()))
            throw std::invalid_argument(std::string(name) + " requires time units");
        const double bins = units.empty() ? StringToDouble(value) : GetDblParameterWithUnits(name) / fSamplingUs;
        if (!(bins >= 0 && bins <= std::numeric_limits<int>::max()))
            throw std::invalid_argument(std::string("Invalid interval: ") + name);
        return static_cast<int>(std::round(bins));
    };
    fFittingWindow = asBins("fittingWindow", 5);
    fMinPeakSeparation = asBins("minPeakSeparation", 10);
    fFitPadding = asBins("fitPadding", 100);
    fPeakSearch = GetParameter("peakSearch", "height");
    fRiseHalfWindow = asBins("riseHalfWindow", 8);
    if (fPeakSearch != "height" && fPeakSearch != "rise")
        throw std::invalid_argument("peakSearch must be height or rise");
    if (fPeakSearch == "rise" && (fRiseHalfWindow < 1 || fFitResponse != "response"))
        throw std::invalid_argument("rise search requires an exponential response and a positive half window");
    fVelocity6 = StringToDouble(GetParameter("seF6DriftVelocity", "21.8923"));
    fVelocity5 = StringToDouble(GetParameter("seF5DriftVelocity", "23.6305"));
    fDiffusion6 = StringToDouble(GetParameter("seF6Diffusion", "0.00118"));
    fDiffusion5 = StringToDouble(GetParameter("seF5Diffusion", "0.00127"));
    fWvalue = GetParameter("Wvalue", "").empty() || GetUnits("Wvalue").empty() ? StringToDouble(GetParameter("Wvalue", "24.8"))
                                         : GetDblParameterWithUnits("Wvalue") * REST_Units::eV;
    fDecayUs = GetDblParameterWithUnits("responseDecayTime", 300 * fSamplingUs);
    fCorrectTail = StringToBool(GetParameter("correctTail", "false"));
    const auto calibration = GetParameter("integralCalibration", "428.4553928611088");
    if (calibration == "auto") {
        const double gain = StringToDouble(GetParameter("responseGain", "1"));
        fIntegralCalibration = gain * fDecayUs / fSamplingUs;
    } else if (!calibration.empty()) {
        fIntegralCalibration = StringToDouble(calibration);
    }
    if (fSignalToHitMethod != "fitting" && fSignalToHitMethod != "peakPair" && fSignalToHitMethod != "onlyIntegral")
        throw std::invalid_argument("Unknown reconstruction method");
    if (fFitResponse != "response" && fFitResponse != "none")
        throw std::invalid_argument("fitResponse must be response or none");
    if (fUnpairedPolicy != "skip" && fUnpairedPolicy != "onlyIntegral")
        throw std::invalid_argument("unpairedPolicy must be skip or onlyIntegral");
    if (!(fSamplingUs > 0 && fWvalue > 0 && fFittingWindow >= 1 && fBaselineSamples >= 0 &&
          fMaxSamples >= 0 && fFitPadding >= 0 && fMinPeakSeparation >= 1 && fMinPeakHeight >= 0 &&
          fLowPassHz >= 0 && fPeakProminence >= 0 && fPeakProminence <= 1 && fPeakThreshold >= 0 && fPeakThreshold <= 1 && fMergeThreshold >= 0 &&
          fMergeThreshold <= 1 && fIntegralCalibration > 0 && fChargeScale > 0 && fDecayUs > 0) ||
        (fSignalToHitMethod != "onlyIntegral" && !(fVelocity5 > fVelocity6 && fVelocity6 > 0 &&
                                                  fDiffusion6 > 0 && fDiffusion5 > 0)))
        throw std::invalid_argument("Invalid signal reconstruction parameters");
    fEnergyRange = StringTo2DVector(GetParameter("EnergyRange", "(2395,2520)"));
    if (fEnergyRange.X() > fEnergyRange.Y()) throw std::invalid_argument("Invalid EnergyRange");
}
