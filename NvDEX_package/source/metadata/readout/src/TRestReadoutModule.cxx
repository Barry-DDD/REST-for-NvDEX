#include <algorithm>
#include <limits>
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
///
/// This class stores the readout module geometrical description, module
/// position, orientation, and size. It contains a vector of
/// TRestReadoutChannel with the definition of the readout channels
/// existing in the readout module.
///
///--------------------------------------------------------------------------
///
/// RESTsoft - Software for Rare Event Searches with TPCs
///
/// History of developments:
///
/// 2015-aug:  First concept.
///            Javier Galan
///
/// \class      TRestReadoutModule
/// \author     Javier Galan
///
/// <hr>
///

#include "TRestReadoutModule.h"

#include "unistd.h"
using namespace std;

ClassImp(TRestReadoutModule)
    ///////////////////////////////////////////////
    /// \brief Default TRestReadoutModule constructor
    ///
    TRestReadoutModule::TRestReadoutModule() {
    Initialize();
}

///////////////////////////////////////////////
/// \brief Default TRestReadoutModule destructor
///
TRestReadoutModule::~TRestReadoutModule() {}

///////////////////////////////////////////////
/// \brief TRestReadoutModule initialization
///
void TRestReadoutModule::Initialize() {
    fReadoutChannel.clear();
    fModuleID = -1;

    fModuleOriginX = 0;
    fModuleOriginY = 0;

    fHexagonal = false;
    fModuleSizeX = 0;
    fModuleSizeY = 0;

    fModuleRotation = 0;

    fMaximumDaqId = -1;
    fMininimumDaqId = -1;

    fTolerance = 1.e-6;

    showWarnings = false;
}

///////////////////////////////////////////////
/// \brief Initializes the max and min values for the daq channel number
///
void TRestReadoutModule::SetMinMaxDaqIDs() {
    Int_t maxID = GetChannel(0)->GetDaqID();
    Int_t minID = GetChannel(0)->GetDaqID();
    for (int ch = 0; ch < this->GetNumberOfChannels(); ch++) {
        Int_t daqID = GetChannel(ch)->GetDaqID();
        if (daqID > maxID) maxID = daqID;

        if (daqID < minID) minID = daqID;
    }

    fMaximumDaqId = maxID;
    fMininimumDaqId = minID;
}

///////////////////////////////////////////////
/// \brief Starts the readout mapping initialization. This process
/// is computationally expensive but it greatly optimizes the FindChannel
/// process later on.
///
void TRestReadoutModule::DoReadoutMapping(Int_t nodes) {
    ///////////////////////////////////////////////////////////////////////////////
    // We initialize the mapping readout net to sqrt(numberOfPixels)
    // However this might not be good for readouts where the pixels are
    // assymmetric
    // /////////////////////////////////////////////////////////////////////////////
    Int_t totalNumberOfPixels = 0;
    for (int ch = 0; ch < this->GetNumberOfChannels(); ch++)
        totalNumberOfPixels += GetChannel(ch)->GetNumberOfPixels();
    if (nodes == 0) {
        nodes = TMath::Sqrt(totalNumberOfPixels);
    }

    if (nodes <= 0 || fModuleSizeX <= 0 || fModuleSizeY <= 0) return;
    fMapping.Initialize(nodes, nodes, fModuleSizeX, fModuleSizeY);
    fCandidates.clear();
    fCandidates.resize(size_t(nodes) * nodes);
    // A cell is a lookup hint. Include rotated pixels even when their centers share a cell.
    for (int ch = 0; ch < GetNumberOfChannels(); ++ch) {
        for (int px = 0; px < GetChannel(ch)->GetNumberOfPixels(); ++px) {
            auto* pixel = GetChannel(ch)->GetPixel(px);
            TVector2 low = pixel->GetVertex(0), high = low;
            for (int v = 1; v < pixel->GetNumberOfVertices(); ++v) {
                const TVector2 p = pixel->GetVertex(v);
                low.Set(std::min(low.X(), p.X()), std::min(low.Y(), p.Y()));
                high.Set(std::max(high.X(), p.X()), std::max(high.Y(), p.Y()));
            }
            for (int i = fMapping.GetNodeX(low.X()); i <= fMapping.GetNodeX(high.X()); ++i)
                for (int j = fMapping.GetNodeY(low.Y()); j <= fMapping.GetNodeY(high.Y()); ++j)
                {
                    auto& cell = fCandidates[i * nodes + j];
                    if (cell.empty() || cell.back() != ch) cell.push_back(ch);
                    if (!fMapping.isNodeSet(i, j)) fMapping.SetNode(i, j, ch, px);
                }
        }
    }
}

///////////////////////////////////////////////
/// \brief Determines if a given *daqID* number is in the range of the module
///
Bool_t TRestReadoutModule::isDaqIDInside(Int_t daqID) {
    if (daqID >= fMininimumDaqId && daqID <= fMaximumDaqId) return true;
    return false;
}

///////////////////////////////////////////////
/// \brief Returns the channel index corresponding to the absolute coordinates
/// (absX, absY), but relative to the readout plane coordinate system.
///
/// The readout mapping (see TRestReadoutMapping) is used to help finding
/// the pixel where coordinates absX and absY fall in.
///
Int_t TRestReadoutModule::FindChannel(Double_t absX, Double_t absY) {
    if (!isInside(absX, absY)) return -1;

    const TVector2 local = TransformToModuleCoordinates(absX, absY);
    // A ROOT file stores the grid, but its transient candidate list must be rebuilt once.
    if (fCandidates.empty() && GetNumberOfChannels() > 0) DoReadoutMapping(fMapping.GetNumberOfNodesX());
    if (!fCandidates.empty()) {
        const int i = fMapping.GetNodeX(local.X()), j = fMapping.GetNodeY(local.Y());
        const auto& cell = fCandidates[i * fMapping.GetNumberOfNodesY() + j];
        for (int ch : cell)
            if (isInsideChannel(ch, absX, absY)) return ch;
    }
    return -1;
}

///////////////////////////////////////////////
/// \brief Determines if the position *x,y* relative to the readout
/// plane are inside this readout module.
///
Bool_t TRestReadoutModule::isInside(Double_t x, Double_t y) {
    TVector2 v(x, y);
    return isInside(v);
}

///////////////////////////////////////////////
/// \brief Determines if the position TVector2 *pos* relative to the readout
/// plane are inside this readout module.
///
Bool_t TRestReadoutModule::isInside(TVector2 pos) {
    const TVector2 local = TransformToModuleCoordinates(pos);
    if (!fHexagonal)
        return local.X() >= 0 && local.X() < fModuleSizeX && local.Y() >= 0 && local.Y() < fModuleSizeY;
    return ContainsLocal(local, 1.e-9);
}

///////////////////////////////////////////////
/// \brief Determines if the position *x,y* is found in any of the pixels
/// of the readout *channel* index given.
///
Bool_t TRestReadoutModule::isInsideChannel(Int_t channel, Double_t x, Double_t y) {
    TVector2 pos(x, y);

    return isInsideChannel(channel, pos);
}

///////////////////////////////////////////////
/// \brief Determines if the position TVector2 *pos* is found in any of the
/// pixels of the readout *channel* index given.
///
Bool_t TRestReadoutModule::isInsideChannel(Int_t channel, TVector2 pos) {
    pos = TransformToModuleCoordinates(pos);
    for (int idx = 0; idx < GetChannel(channel)->GetNumberOfPixels(); idx++)
        if (GetChannel(channel)->GetPixel(idx)->isInside(pos)) return true;
    return false;
}

///////////////////////////////////////////////
/// \brief Determines if the position *x,y* is found at a specific *pixel* id
/// inside the readout *channel* given.
///
Bool_t TRestReadoutModule::isInsidePixel(Int_t channel, Int_t pixel, Double_t x, Double_t y) {
    TVector2 pos(x, y);

    if (channel < 0 || pixel < 0) return false;

    return isInsidePixel(channel, pixel, pos);
}

///////////////////////////////////////////////
/// \brief Determines if the position TVector2 *pos* is found at a specific
/// *pixel* id inside the readout *channel* given.
///
Bool_t TRestReadoutModule::isInsidePixel(Int_t channel, Int_t pixel, TVector2 pos) {
    if (channel < 0 || pixel < 0) return false;

    pos = TransformToModuleCoordinates(pos);
    if (GetChannel(channel)->GetPixel(pixel)->isInside(pos)) return true;
    return false;
}

///////////////////////////////////////////////
/// \brief Creates a TVector2 with shortest norm going from the given position
/// *pos* to the module.
///  It can be seen as the vector to add to move from the position to the
///  closest border of the module.
///
TVector2 TRestReadoutModule::GetDistanceToModule(TVector2 pos) {
    if (isInside(pos)) return TVector2();
    TVector2 nearest;
    double best = std::numeric_limits<double>::max();
    for (int v = 0; v < GetNumberOfVertices(); ++v) {
        const TVector2 start = GetVertex(v), edge = GetVertex(v + 1) - start;
        if (edge.Mod2() == 0) continue;
        const double fraction = std::max(0., std::min(1., ((pos - start) * edge) / edge.Mod2()));
        const TVector2 delta = start + fraction * edge - pos;
        if (delta.Mod2() < best) {
            best = delta.Mod2();
            nearest = delta;
        }
    }
    return nearest;
}

///////////////////////////////////////////////
/// \brief Returns any of the pixel vertex position for a given *channel* and
/// *pixel* indexes.
///
/// \param vertex A value between 0-3 definning the vertex position to be
/// returned
///
TVector2 TRestReadoutModule::GetPixelVertex(Int_t channel, Int_t pixel, Int_t vertex) {
    TVector2 pixPosition = GetChannel(channel)->GetPixel(pixel)->GetVertex(vertex);

    pixPosition = pixPosition.Rotate(fModuleRotation * TMath::Pi() / 180.);
    pixPosition = pixPosition + TVector2(fModuleOriginX, fModuleOriginY);
    return pixPosition;
}

///////////////////////////////////////////////
/// \brief Returns the center pixel position for a given *channel* and
/// *pixel* indexes.
///
/// \param vertex A value between 0-3 definning the vertex position to be
/// returned
///
TVector2 TRestReadoutModule::GetPixelCenter(Int_t channel, Int_t pixel) {
    TVector2 pixCenter = GetChannel(channel)->GetPixel(pixel)->GetCenter();

    pixCenter = pixCenter.Rotate(fModuleRotation * TMath::Pi() / 180.);
    pixCenter = pixCenter + TVector2(fModuleOriginX, fModuleOriginY);
    return pixCenter;
}

///////////////////////////////////////////////
/// \brief Returns the pixel type for a given *channel* and
/// *pixel* indexes.
///
/// \param vertex A boolean that is true if the pixel is triangular, false
/// otherwise
///
Bool_t TRestReadoutModule::GetPixelTriangle(Int_t channel, Int_t pixel) {
    Bool_t type = GetChannel(channel)->GetPixel(pixel)->GetTriangle();

    return type;
}

TVector2 TRestReadoutModule::GetPixelOrigin(TRestReadoutPixel* pix) { return GetPixelVertex(pix, pix->IsHexagonal() ? 2 : 0); }

TVector2 TRestReadoutModule::GetPixelVertex(TRestReadoutPixel* pix, Int_t vertex) {
    TVector2 pixPosition = pix->GetVertex(vertex);
    pixPosition = pixPosition.Rotate(fModuleRotation * TMath::Pi() / 180.);
    pixPosition = pixPosition + TVector2(fModuleOriginX, fModuleOriginY);
    return pixPosition;
}

TVector2 TRestReadoutModule::GetPixelCenter(TRestReadoutPixel* pix) {
    return GetPhysicalCoordinates(pix->GetCenter());
}

Bool_t TRestReadoutModule::GetPixelTriangle(TRestReadoutPixel* pix) { return pix->GetTriangle(); }

///////////////////////////////////////////////
/// \brief Returns the coordinates of the specified vertex index *n*. The
/// physical coordinates relative to the readout plane are returned, including
/// rotation.
///
/// \param n A value between 0-3 definning the vertex position to be returned
///
Bool_t TRestReadoutModule::ContainsLocal(TVector2 p, Double_t tolerance) const {
    const double x = std::abs(p.X() - fModuleSizeX / 2);
    const double y = std::abs(p.Y() - fModuleSizeY / 2);
    if (x > fModuleSizeX / 2 + tolerance || y > fModuleSizeY / 2 + tolerance) return false;
    return !fHexagonal || x + y / sqrt(3.) <= fModuleSizeX / 2 + tolerance;
}

TVector2 TRestReadoutModule::GetVertex(int n) const {
    const double w = fModuleSizeX, h = fModuleSizeY;
    const TVector2 rect[] = {{0, 0}, {w, 0}, {w, h}, {0, h}};
    const TVector2 hex[] = {{w/4, 0}, {3*w/4, 0}, {w, h/2}, {3*w/4, h}, {w/4, h}, {0, h/2}};
    const TVector2 local = (fHexagonal ? hex : rect)[n % GetNumberOfVertices()];
    return TVector2(fModuleOriginX, fModuleOriginY) + local.Rotate(fModuleRotation * TMath::DegToRad());
}

void TRestReadoutModule::AddChannel(TRestReadoutChannel& rChannel) {
    if (showWarnings) {
        for (int i = 0; i < rChannel.GetNumberOfPixels(); ++i) {
            auto* pixel = rChannel.GetPixel(i);
            for (int v = 0; v < pixel->GetNumberOfVertices(); ++v) {
                if (ContainsLocal(pixel->GetVertex(v), fTolerance)) continue;
                cout << "REST Warning (AddChannel) pixel outside module: channel " << fReadoutChannel.size()
                     << ", pixel " << i << ", vertex " << v << endl;
                break;
            }
        }
    }
    fCandidates.clear();
    fReadoutChannel.push_back(rChannel);
}

///////////////////////////////////////////////
/// \brief Not implemented
///
void TRestReadoutModule::Draw() {}

///////////////////////////////////////////////
/// \brief Prints the module details and channels if *fullDetail* is enabled.
///
void TRestReadoutModule::Print(Int_t DetailLevel) {
    if (DetailLevel >= 0) {
        cout << "-- Readout module : " << GetModuleID() << endl;
        cout << "----------------------------------------------------------------" << endl;
        cout << "-- Origin position : X = " << fModuleOriginX << " mm "
             << " Y : " << fModuleOriginY << " mm" << endl;
        cout << "-- Size : X = " << fModuleSizeX << " Y : " << fModuleSizeY << endl;
        cout << "-- Rotation : " << fModuleRotation << " degrees" << endl;
        cout << "-- Total channels : " << GetNumberOfChannels() << endl;
        cout << "++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++" << endl;

        for (int n = 0; n < GetNumberOfChannels(); n++) fReadoutChannel[n].Print(DetailLevel - 1, n);
    }
}
