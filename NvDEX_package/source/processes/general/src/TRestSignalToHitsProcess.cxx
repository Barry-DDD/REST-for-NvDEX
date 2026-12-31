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


namespace {
// NvDEx autoFitting. Times are sample indices, distances in this solver are mm.
// Every object below lives for a single event, with no global fit state.
struct IonTrace {
    int id, plane, module, channel;
    double x, y, z, direction, depth, noise, snr;
    vector<double> raw;
    vector<double> anchor;
};


struct IonReference {
    int neighbours = 0, count = 0;
    double fast = 0, slow = 0, origin = 0;
};

IonReference GetIonReference(const IonTrace& c, const vector<IonTrace>& traces, double ratio) {
    vector<pair<double, const IonTrace*> > nearby;
    vector<double> times;
    for (const auto& d : traces) {
        if (d.plane != c.plane || d.id == c.id || d.anchor.empty() || d.snr < 12) continue;
        const auto& p = d.anchor;
        const double fraction = p[0] / (p[0] + p[1]);
        if (fraction < .12 || fraction > .60) continue;
        times.push_back(p[2] - ratio * (p[3] - p[2]));
        const double distance = hypot(c.x - d.x, c.y - d.y);
        if (distance <= 24.01) nearby.emplace_back(distance, &d);
    }
    typedef pair<double, const IonTrace*> Neighbour;
    sort(nearby.begin(), nearby.end(), [](const Neighbour& a, const Neighbour& b) {
        if (a.first != b.first) return a.first < b.first;
        return a.second->id < b.second->id;
    });
    if (nearby.size() > 6) nearby.resize(6);
    IonReference result;
    result.count = times.size();
    result.neighbours = nearby.size();
    if (result.count < 3 && result.neighbours) times.clear();
    for (const auto& d : nearby) {
        const auto& p = d.second->anchor;
        result.fast += p[2];
        result.slow += p[3];
        if (result.count < 3) times.push_back(p[2] - ratio * (p[3] - p[2]));
    }
    if (result.neighbours) {
        result.fast /= result.neighbours;
        result.slow /= result.neighbours;
    }
    if (!times.empty()) {
        sort(times.begin(), times.end());
        const size_t n = times.size();
        result.origin = .5 * (times[n / 2] + times[(n - 1) / 2]);
    }
    return result;
}

struct IonSolution {
    double t[4] = {}, a[4] = {};
    double rss = numeric_limits<double>::infinity();
    double charge(int j = 0) const { return a[j] + a[j + 1]; }
    double gap(int j = 0) const { return t[j + 1] - t[j]; }
};

class IonWaveformFit {
    const IonTrace& trace;
    const IonReference ref;
    const double dt, tau, v5, v6, d5, d6, mm;
    const int first, last;
    int lo, hi, peak;
    double norm;
    vector<double> decay, xy, gram;
    struct Column {
        int start, end;
        double tail, dot;
        vector<double> edge;
    } columns[4];

    // The two models share the same interval. Cache the exponential tail
    // products so only the Gaussian transition needs an erfc evaluation.
    void prepare() {
        lo = max(0, peak - 220);
        hi = min(int(trace.raw.size()), peak + 400);
        norm = 0;
        decay.resize(hi);
        xy.resize(hi + 1);
        gram.resize(hi + 1);
        for (int k = hi - 1; k >= lo; --k) {
            decay[k] = exp(-(k - lo) / tau);
            norm += trace.raw[k] * trace.raw[k];
            xy[k] = xy[k + 1] + decay[k] * trace.raw[k];
            gram[k] = gram[k + 1] + decay[k] * decay[k];
        }
    }

    void makeColumn(Column& c, double time, double width) {
        c.start = max(lo, int(floor(time + .5 - 9 * width)));
        c.end = min(hi, int(ceil(time + .5 + 9 * width)));
        c.edge.resize(c.end - c.start);
        c.tail = exp(.5 * pow(width / tau, 2) + (time + .5 - lo) / tau);
        c.dot = c.tail * xy[c.end];
        for (int k = c.start; k < c.end; ++k) {
            const double z = (width / tau - (k - time - .5) / width) / sqrt(2.);
            const double value = .5 * c.tail * decay[k] * erfc(z);
            c.edge[k - c.start] = value;
            c.dot += value * trace.raw[k];
        }
    }

    double product(const Column& a, const Column& b) const {
        const int end = max(a.end, b.end);
        double total = gram[end] * a.tail * b.tail;
        for (int k = max(a.start, b.start); k < end; ++k)
            total += (k < a.end ? a.edge[k - a.start] : a.tail * decay[k]) *
                     (k < b.end ? b.edge[k - b.start] : b.tail * decay[k]);
        return total;
    }

    // Variable projection: for fixed times solve the nonnegative amplitude
    // problem. At most four components, so all active subsets are inexpensive.
    void evaluate(IonSolution& fit, int n) {
        fit.rss = numeric_limits<double>::infinity();
        for (int j = 0; j < n; j += 2) {
            const double length = fit.gap(j) * mm / cmTomm;
            if (length < .1 || length > trace.depth / cmTomm ||
                fit.t[j] < max(first - 2, lo + 2) || fit.t[j + 1] > min(last, hi - 8)) return;
            makeColumn(columns[j], fit.t[j], sqrt(2 * d5 * length / v5) / v5 / dt);
            makeColumn(columns[j + 1], fit.t[j + 1], sqrt(2 * d6 * length / v6) / v6 / dt);
        }
        double matrix[4][4];
        for (int i = 0; i < n; ++i)
            for (int j = 0; j <= i; ++j)
                matrix[i][j] = matrix[j][i] = product(columns[i], columns[j]);
        for (int mask = (1 << n) - 1; mask > 0; --mask) {
            int index[4], m = 0;
            for (int i = 0; i < n; ++i)
                if (mask & (1 << i)) index[m++] = i;
            double mat[4][5], amplitude[4] = {};
            for (int i = 0; i < m; ++i) {
                for (int j = 0; j < m; ++j) mat[i][j] = matrix[index[i]][index[j]];
                mat[i][m] = columns[index[i]].dot;
            }
            bool valid = true;
            for (int i = 0; i < m; ++i) {
                if (mat[i][i] < 1.e-9) { valid = false; break; }
                for (int j = i + 1; j < m; ++j) {
                    const double factor = mat[j][i] / mat[i][i];
                    for (int k = i + 1; k <= m; ++k) mat[j][k] -= factor * mat[i][k];
                }
            }
            if (!valid) continue;
            double cost = norm;
            for (int i = m - 1; i >= 0; --i) {
                double b = mat[i][m];
                for (int j = i + 1; j < m; ++j) b -= mat[i][j] * amplitude[index[j]];
                const double u = b / mat[i][i];
                if (u < 0) { valid = false; break; }
                amplitude[index[i]] = u;
                cost -= u * columns[index[i]].dot;
            }
            if (!valid) continue;
            if (cost < fit.rss) {
                fit.rss = cost;
                copy(amplitude, amplitude + 4, fit.a);
            }
            if (m == n) break;
        }
    }

    IonSolution optimize(IonSolution fit, int n) {
        evaluate(fit, n);
        if (!isfinite(fit.rss)) return fit;
        for (double step : {3., 1., .35, .12, .04, .013, .004}) {
            for (int iteration = 0; iteration < 5; ++iteration) {
                const double initial = fit.rss;
                for (int i = 0; i < n; ++i) {
                    IonSolution up = fit, down = fit;
                    up.t[i] += step;
                    down.t[i] -= step;
                    evaluate(up, n);
                    evaluate(down, n);
                    if (up.rss < fit.rss) fit = up;
                    if (down.rss < fit.rss) fit = down;
                }
                if (initial - fit.rss < 1.e-7) break;
            }
        }
        return fit;
    }

    double mismatch(const IonSolution& fit, int j) const {
        if (!ref.count) return 0;
        return fit.gap(j) * mm - cmTomm * dt * v6 * (fit.t[j + 1] - ref.origin);
    }

    double score(const IonSolution& fit, int n) const {
        double value = fit.rss / (trace.noise * trace.noise);
        for (int j = 0; j < n; j += 2) {
            const double signal = n == 2 ? trace.snr : fit.charge(j) / trace.noise;
            const double fraction = fit.a[j] / fit.charge(j);
            value += pow(max(1., signal / 20), 2) *
                     (min(pow(mismatch(fit, j) / 24., 2), 100.) + 5 * pow((fraction - .334) / .12, 2));
        }
        return value;
    }

    bool preferTwo(const IonSolution& single, const IonSolution& two) const {
        const double gain = (single.rss - two.rss) / (trace.noise * trace.noise);
        // Include the 12 ms boundary even when subtracting two large fitted times
        // loses a few ulps. This tolerance is far below the 0.004-bin search step.
        const double separation = abs(two.t[3] - two.t[1]);
        if (gain <= 4 * log(double(hi - lo)) || separation < 3. - 1.e-9) return false;
        if (min(two.charge(), two.charge(2)) <= 5 * trace.noise ||
            *min_element(two.a, two.a + 4) <= trace.noise) return false;
        const double dz = (mismatch(two, 0) * two.charge() + mismatch(two, 2) * two.charge(2)) /
                          (two.charge() + two.charge(2));
        return abs(dz) < 15;
    }

   public:
    IonWaveformFit(const IonTrace& c, const IonReference& reference, double samplingUs, double decayUs,
                   double fastV, double slowV, double fastD, double slowD, int pretrigger)
        : trace(c), ref(reference), dt(samplingUs * 1.e-6), tau(decayUs / samplingUs),
          v5(fastV), v6(slowV), d5(fastD), d6(slowD), mm(cmTomm * dt / (1 / v6 - 1 / v5)),
          first(max(4, pretrigger - 2)),
          last(min(int(c.raw.size()) - 50, pretrigger + int(ceil(c.depth / (cmTomm * v6 * dt))) + 20)) {}

    // NvDEx first-deposit trigger. Only initial guesses use smoothing.
    int solve(IonSolution& best) {
        if (last - first < 24) return 0;
        const vector<double>& x = trace.raw;
        vector<double> rise(last + 1);
        double maximum = -numeric_limits<double>::infinity();
        const int span = trace.snr < 12 ? 50 : 5;
        peak = first;
        for (int b = first; b <= last; ++b) {
            const double value = accumulate(x.begin() + b, x.begin() + b + span, 0.);
            if (value > maximum) { peak = b; maximum = value; }
            for (int j = -1; j <= 1; ++j)
                rise[b] += (j == 0 ? .6 : .2) * (x[b + j + 3] - exp(-6 / tau) * x[b + j - 3]);
        }
        if (trace.snr < 12 && ref.neighbours && abs(peak - ref.slow) > 145)
            peak = min(last, max(first, int(round(ref.slow))));
        prepare();
        vector<int> indices, top;
        for (int k = max(first, peak - 185); k <= min(last, peak + 80); ++k) indices.push_back(k);
        sort(indices.begin(), indices.end(), [&](int a, int b) { return rise[a] > rise[b]; });
        for (int k : indices) {
            bool separate = true;
            for (int other : top) if (abs(k - other) < 6) separate = false;
            if (separate) top.push_back(k);
            if (top.size() == 4) break;
        }
        if (top.size() < 2) return 0;
        const double t = top[0] - .5, u = top[1] - .5;
        const double ratio = v6 / (v5 - v6);
        const double maxGap = min(141.9, trace.depth / mm);
        const auto gap = [&](double v) { return min(maxGap, max(.8, (v - ref.origin) / (ratio + 1))); };
        double bestScore = numeric_limits<double>::infinity();
        const auto single = [&](double a, double b) {
            IonSolution fit;
            fit.t[0] = a;
            fit.t[1] = b;
            fit = optimize(fit, 2);
            if (!isfinite(fit.rss) || !(fit.charge() > 0)) return;
            const double value = score(fit, 2);
            if (value < bestScore) { best = fit; bestScore = value; }
        };
        single(min(t, u), max(t, u));
        single(t - 7, t);
        single(peak - 3, peak + 1);
        if (ref.neighbours) single(ref.fast, ref.slow);
        if (ref.count) {
            single(t - gap(t), t);
            single(peak - gap(peak), peak);
            single(t, t + min(maxGap, gap(t) * (ratio + 1) / ratio));
        }
        if (!isfinite(bestScore)) single(max(peak - 6, first - 2), min(last, peak + 2));
        if (!isfinite(bestScore)) return 0;

        IonSolution two;
        double twoScore = numeric_limits<double>::infinity();
        const auto pairFit = [&](double a, double b, double c, double d) {
            IonSolution fit;
            fit.t[0] = a;
            fit.t[1] = b;
            fit.t[2] = c;
            fit.t[3] = d;
            fit = optimize(fit, 4);
            if (!isfinite(fit.rss) || !(fit.charge() > 0 && fit.charge(2) > 0)) return;
            const double value = score(fit, 4);
            if (value < twoScore) { two = fit; twoScore = value; }
        };
        const double a = best.t[0], b = best.t[1];
        for (double delta : {2., 6., 15.}) pairFit(a - delta, b - delta, a + delta, b + delta);
        if (top.size() == 4) {
            vector<int> p = top;
            sort(p.begin(), p.end());
            pairFit(p[0] - .5, p[1] - .5, p[2] - .5, p[3] - .5);
            pairFit(p[0] - .5, p[2] - .5, p[1] - .5, p[3] - .5);
        }
        if (ref.count) {
            pairFit(t - gap(t), t, u - gap(u), u);
            for (size_t m = 1; m < min(top.size(), size_t(3)); ++m) {
                const double v = top[m] - .5;
                pairFit(a, b, v - gap(v), v);
            }
        }
        if (isfinite(twoScore) && preferTwo(best, two)) {
            best = two;
            return 2;
        }
        return 1;
    }
};
}  // namespace

TRestEvent* TRestSignalToHitsProcess::ProcessEvent(TRestEvent* evInput) {
    fHitsEvent->Initialize();
    fSignalEvent = static_cast<TRestSignalEvent*>(evInput);
    fHitsEvent->SetEventInfo(fSignalEvent);
    const bool automatic = fSignalToHitMethod == "autoFitting";
    vector<IonTrace> traces;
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
        if (automatic) {
            IonTrace c;
            c.id = signal->GetSignalID();
            c.plane = planeID;
            c.module = moduleID;
            c.channel = channelID;
            c.depth = plane->GetTotalDriftDistance();
            c.x = x;
            c.y = y;
            c.z = z;
            c.direction = direction;
            c.noise = sqrt(inner_product(samples.begin(), samples.begin() + baselineCount,
                                         samples.begin(), 0.) / baselineCount);
            // Keep exact noiseless test pulses usable without dividing by zero.
            c.noise = max(c.noise, 1.e-9);
            c.snr = *maximum / c.noise;
            c.raw.swap(samples);

            // Pass 1: obtain references before fitting any neighbour-dependent signal.
            // Changing the short search window must not affect the next channel.
            if (c.snr >= 12 && (peaks.size() == 1 || peaks.size() == 2)) {
                const auto anchor = [&](const vector<int>& p, bool shortWindow) {
                    vector<double> f;
                    if (p.size() != 2 || !FitPeaks(c.raw, p, f) || f.size() != 4) return false;
                    const double depth = DriftDistanceCm(f[3] - f[2]) * cmTomm;
                    if (!(depth > 0 && depth <= c.depth && f[0] + f[1] > 0)) return false;
                    const double fraction = f[0] / (f[0] + f[1]);
                    if (shortWindow && !(fraction > .18 && fraction < .52)) return false;
                    c.anchor.swap(f);
                    return true;
                };
                if (peaks.size() == 2) {
                    anchor(peaks, false);
                } else {
                    struct RestoreWindow {
                        int& setting;
                        int previous;
                        ~RestoreWindow() { setting = previous; }
                    } restore = {fRiseHalfWindow, fRiseHalfWindow};
                    for (int half : {3, 2, 4}) {
                        fRiseHalfWindow = half;
                        if (anchor(FindPeaks(filtered), true)) break;
                    }
                }
            }
            traces.push_back(std::move(c));
            continue;
        }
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
    // Pass 2: all eligible signals compete, including zero/one-peak traces.
    for (const auto& trace : traces) {
        const auto ref = GetIonReference(trace, traces, fVelocity6 / (fVelocity5 - fVelocity6));
        IonWaveformFit fitter(trace, ref, fSamplingUs, fDecayUs, fVelocity5, fVelocity6,
                              fDiffusion5, fDiffusion6, fBaselineSamples);
        IonSolution solution;
        const int pairs = fitter.solve(solution);
        for (int j = 0; j < 2 * pairs; j += 2) {
            const double distance = DriftDistanceCm(solution.gap(j)) * cmTomm;
            const double en = solution.charge(j) * fChargeScale * fWvalue / 1000.;
            if (!isfinite(distance) || !isfinite(en) || !(en > 0)) continue;
            fHitsEvent->AddHit(trace.x, trace.y, trace.z + trace.direction * distance,
                               en, 0, 0, trace.module, trace.channel);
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
    if (fSignalToHitMethod != "autoFitting" && fSignalToHitMethod != "fitting" &&
         fSignalToHitMethod != "peakPair" && fSignalToHitMethod != "onlyIntegral")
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
    // The search and selection thresholds were validated in 4 ms bins.
    if (fSignalToHitMethod == "autoFitting" &&
        (fFitResponse != "response" || fFilterType != "gaussian" || fPeakSearch != "rise" ||
         abs(fSamplingUs - 4000.) > .001 || fBaselineSamples < 2 || fDecayUs < 2 * fSamplingUs))
        throw std::invalid_argument("autoFitting expects 4 ms sampling, gaussian/rise search, a pretrigger "
                                    "baseline and an exponential response with decay >= 2 samples");
    fEnergyRange = StringTo2DVector(GetParameter("EnergyRange", "(2395,2520)"));
    if (fEnergyRange.X() > fEnergyRange.Y()) throw std::invalid_argument("Invalid EnergyRange");
}
