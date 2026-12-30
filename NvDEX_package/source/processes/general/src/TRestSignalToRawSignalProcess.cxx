#include <stdexcept>
#include <algorithm>
/*************************************************************************
 * This file is part of the REST software framework.                     *
 *                                                                       *
 * Copyright (C) 2016 GIFNA/TREX (University of Zaragoza)                *
 * For more information see http://gifna.unizar.es/trex                  *
 *                                                                       *
 * REST is free software: you can redistribute it and/or modify          *
 * it under the terms of the GNU General Public License as published by  *
 * the Free Software Foundation, either version 3 of the License, or     *
 * (at your option) any later version.                                   *
 *                                                                       *
 * REST is distributed in the hope that it will be useful,               *
 * but WITHOUT ANY WARRANTY; without even the implied warranty of        *
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the          *
 * GNU General Public License for more details.                          *
 *                                                                       *
 * You should have a copy of the GNU General Public License along with   *
 * REST in $REST_PATH/LICENSE.                                           *
 * If not, see http://www.gnu.org/licenses/.                             *
 * For the list of contributors see $REST_PATH/CREDITS.                  *
 *************************************************************************/

//////////////////////////////////////////////////////////////////////////
/// TRestSignalToRawSignalProcess transforms a
/// TRestSignalEvent into a TRestRawSignalEvent. The TRestSignalEvent
/// contains signal data built with arbitrary times and their corresponding
/// data values (time, data). The data inside a TRestRawSignal losses
/// precision on the time definition, and it is just a data array with a
/// fixed number of data points. Therefore, the time between two consecutive
/// data points in a raw signal event must be kept constant.
///
/// This process produces the sampling of a TRestSignalEvent into a
/// TRestRawSignalEvent. TRestSignal contains Float_t data values, while
/// TResRawSignal contains Short_t values. Thats why there might be some
/// information loss when transferring the signal data to the raw-signal data.
/// To minimize the impact, the maximum data value of the output signals should
/// be high enough, and adjusted to the maximum value of a Short_t, being
/// this value 32768. The *gain* parameter may serve to re-adjust the
/// amplitude of the output data array.
///
/// \warning If the value assigned to a data point in the output rawsignal
/// event exceeds 32768 it will cause an overflow, and the event data will
/// be corrupted. If the verboseLevel of the process is warning, an output
/// message will prevent the user. The event status will be invalid.
///
/// The input signal contains arbitrary times expressed in microseconds.
/// In order to produce the binning, a time window must be defined. The
/// parameter *triggerMode* will allow to define how we choose the time
/// start (corresponding to the bin 0 in the raw signal), and time end
/// (corresponding to the last bin in the raw signal).
///
/// The trigger mode will fix the time the signal starts, while the
/// *sampling* time parameter (in microseconds) and the number of points
/// per signal, *Npoints*, will fix the time end. A *triggerDelay*
/// parameter allows to shift the time measured in number of samples, from
/// the definition obtained using the *triggerMode* parameter.
///
/// The following list describes the different parameters that can be
/// used in this process.
///
/// * **sampling**: It is the sampling time of the resulting raw signal
/// output data. Time units must be specified (ns, us, ms)".
///
/// * **Npoints**: The number of points of the resulting raw signals.
///
/// * **triggerMode**: It defines how the start time is fixed. The
/// different options are:
///
///   - *firstDeposit*: The first time deposit found in the event
///     will correspond to the bin 0.
///   - *integralThreshold*: An integral window with size **Npoints/2**
///     will start to scan the input signal event from the first time
///     deposit. The time at which the value of this integral is above
///     the value provided at the **integralThreshold** parameter will
///     be defined as the center of the acquisition window.
///
/// * **integralThreshold**: It defines the value to be used in the
///     triggerThreshold method. This parameter is not used otherwise.
///
///
/// ![An ilustration of the integralThreshold trigger definition for a NLDBD
/// event. tStart and tEnd define the acquision window, centered on the time
/// when the signal integral is above the threshold defined. tStart has been
/// shifted by a triggerDelay = 60samples*200ns](trigger.png)
///
///
/// * **triggerDelay**: The time start obtained by the trigger mode
/// definition can be shifted using this parameter. The shift is
/// measured in number of bins from the output signal.
///
/// * **gain**: Each data point from the resulting raw signal will be
/// multiplied by this factor before performing the conversion to
/// Short_t. Each value in the raw output signal should be between
/// -32768 and 32768, resulting event data will be corrupted otherwise.
/// The state of the event will be set to false fOk=false.
///
///
///--------------------------------------------------------------------------
///
/// RESTsoft - Software for Rare Event Searches with TPCs
///
/// History of developments:
///
/// 2017-November: First implementation of signal to rawsignal conversion.
///             Javier Galan
///
/// \class      TRestSignalToRawSignalProcess
/// \author     Javier Galan
///
/// <hr>
///
#include "TRestSignalToRawSignalProcess.h"
using namespace std;

ClassImp(TRestSignalToRawSignalProcess)

    ///////////////////////////////////////////////
    /// \brief Default constructor
    ///
    TRestSignalToRawSignalProcess::TRestSignalToRawSignalProcess()
{
    Initialize();
}

///////////////////////////////////////////////
/// \brief Constructor loading data from a config file
///
/// If no configuration path is defined using TRestMetadata::SetConfigFilePath
/// the path to the config file must be specified using full path, absolute or
/// relative.
///
/// The default behaviour is that the config file must be specified with
/// full path, absolute or relative.
///
/// \param cfgFileName A const char* giving the path to an RML file.
///
TRestSignalToRawSignalProcess::TRestSignalToRawSignalProcess(char *cfgFileName)
{
    Initialize();

    LoadConfig(cfgFileName);
}

///////////////////////////////////////////////
/// \brief Default destructor
///
TRestSignalToRawSignalProcess::~TRestSignalToRawSignalProcess()
{
    delete fInputEvent;
    delete fOutputRawSignalEvent;
}

///////////////////////////////////////////////
/// \brief Function to load the default config in absence of RML input
///
void TRestSignalToRawSignalProcess::LoadDefaultConfig()
{
    SetName("signalToRawSignalProcess-Default");
    SetTitle("Default config");

    cout << "Signal to hits metadata not found. Loading default values" << endl;

    fSampling = 1;
    fNPoints = 512;
    fTriggerMode = "firstDeposit";
    fTriggerDelay = 50;
}

///////////////////////////////////////////////
/// \brief Function to load the configuration from an external configuration
/// file.
///
/// If no configuration path is defined in TRestMetadata::SetConfigFilePath
/// the path to the config file must be specified using full path, absolute or
/// relative.
///
/// \param cfgFileName A const char* giving the path to an RML file.
/// \param name The name of the specific metadata. It will be used to find the
/// correspondig TRestGeant4AnalysisProcess section inside the RML.
///
void TRestSignalToRawSignalProcess::LoadConfig(std::string cfgFilename, std::string name)
{
    if (LoadConfigFromFile(cfgFilename, name))
        LoadDefaultConfig();
}

///////////////////////////////////////////////
/// \brief Function to initialize input/output event members and define the
/// section name
///
void TRestSignalToRawSignalProcess::Initialize()
{
    SetSectionName(this->ClassName());

    fInputSignalEvent = new TRestSignalEvent();
    fOutputRawSignalEvent = new TRestRawSignalEvent();

    fInputEvent = fInputSignalEvent;
    fOutputEvent = fOutputRawSignalEvent;
}

///////////////////////////////////////////////
/// \brief Function including required initialization before each event starts
/// to process.
///
void TRestSignalToRawSignalProcess::BeginOfEventProcess() { fOutputRawSignalEvent->Initialize(); }

///////////////////////////////////////////////
/// \brief The main processing event function
///
TRestEvent *TRestSignalToRawSignalProcess::ProcessEvent(TRestEvent *evInput)
{
    fInputSignalEvent = (TRestSignalEvent *)evInput;

    fOutputRawSignalEvent->Initialize();
    if (fInputSignalEvent->GetNumberOfSignals() <= 0)
    {
        cout << "TRestSignalToRawSignalProcess: abnormal numbers of signals. ("
             << fInputSignalEvent->GetNumberOfSignals() << ")" << endl;
        return NULL;
    }

    if (GetVerboseLevel() >= REST_Debug)
        fOutputRawSignalEvent->PrintEvent();

    fOutputRawSignalEvent->SetID(fInputSignalEvent->GetID());
    fOutputRawSignalEvent->SetSubID(fInputSignalEvent->GetSubID());
    fOutputRawSignalEvent->SetTimeStamp(fInputSignalEvent->GetTimeStamp());
    fOutputRawSignalEvent->SetSubEventTag(fInputSignalEvent->GetSubEventTag());

    const double first = fInputSignalEvent->GetMinTime();
    double trigger = first;
    if (fTriggerMode == "fixed") trigger = fTriggerTime;
    if (fTriggerMode == "integralThreshold") {
        const double window = fTriggerWindow * fSampling;
        const double last = fInputSignalEvent->GetMaxTime();
        bool triggered = false;
        for (double t = first - window + fSampling; t <= last; t += fSampling) {
            if (fInputSignalEvent->GetIntegralWithTime(t, t + window) <= fIntegralThreshold) continue;
            trigger = std::max(first, t);
            triggered = true;
            break;
        }
        if (!triggered) return nullptr;
    }
    const double tStart = trigger - fTriggerDelay * fSampling;
    const double tEnd = tStart + fNPoints * fSampling;
    for (int n = 0; n < fInputSignalEvent->GetNumberOfSignals(); n++)
    {
        std::vector<double> sData(fNPoints, 0.);
        TRestSignal *sgnl = fInputSignalEvent->GetSignal(n);
        Int_t signalID = sgnl->GetSignalID();

        for (int m = 0; m < sgnl->GetNumberOfPoints(); m++)
        {
            Double_t t = sgnl->GetTime(m);
            Double_t d = sgnl->GetData(m);
            if (GetVerboseLevel() >= REST_Debug)
                cout << "Sample : " << m << " T : " << t << " D : " << d << endl;

            if (t < tStart || t >= tEnd) continue;
            const int bin = static_cast<int>((t - tStart) / fSampling);
            if (bin >= 0 && bin < fNPoints) sData[bin] += fGain * d;
        }

        TRestRawSignal rSgnl;
        rSgnl.SetSignalID(signalID);
        for (int x = 0; x < fNPoints; x++)
        {
            const double value = sData[x];
            if (value < fAdcMin || value > fAdcMax) fOutputRawSignalEvent->SetOK(false);
            rSgnl.AddPoint(std::max(fAdcMin, std::min(fAdcMax, value)));
        }
        fOutputRawSignalEvent->AddSignal(rSgnl);
    }
    // cout << " ! " << fInputSignalEvent->GetIntegral() << " ! " << fOutputRawSignalEvent->GetIntegral()
    // <<endl;
    // cout<<"totalData = "<<totalData<<endl;
    // cout<<"totalValue = "<<totalValue<<endl;
    // cout<<"totalPoint = "<<totalPoint<<endl;
    // cout<<"test2"<<endl;
    return fOutputRawSignalEvent;
}

///////////////////////////////////////////////
/// \brief Function reading input parameters from the RML
/// TRestSignalToRawSignalProcess metadata section
///
void TRestSignalToRawSignalProcess::InitFromConfigFile()
{
    fSampling = GetDblParameterWithUnits("sampling", 1.);
    fNPoints = StringToInteger(GetParameter("Npoints", "512"));
    fTriggerMode = GetParameter("triggerMode", "firstDeposit");
    fTriggerTime = GetDblParameterWithUnits("triggerTime", 0.);
    fTriggerDelay = StringToInteger(GetParameter("triggerDelay", "100"));
    fGain = StringToDouble(GetParameter("gain", "100"));
    fIntegralThreshold = StringToDouble(GetParameter("integralThreshold", "1229"));
    fTriggerWindow = StringToInteger(GetParameter("triggerWindow", std::to_string(std::max(1, fNPoints / 2)).c_str()));
    fAdcMin = StringToDouble(GetParameter("adcMin", "-32768"));
    fAdcMax = StringToDouble(GetParameter("adcMax", "32767"));
    if (!(fSampling > 0 && fNPoints > 0 && fTriggerDelay >= 0 && fTriggerDelay < fNPoints &&
          fTriggerWindow > 0 && fTriggerWindow <= fNPoints && fAdcMin < fAdcMax && fGain > 0) ||
        (fTriggerMode != "firstDeposit" && fTriggerMode != "integralThreshold" && fTriggerMode != "fixed"))
        throw std::invalid_argument("Invalid digitizer parameters");
}
