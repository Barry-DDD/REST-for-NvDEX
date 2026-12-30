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
/// This class stores the readout pixel geometrical description, origin
/// position, orientation, and size. A readout pixel is the most elementary
/// component of a readout used to construct a readout channel.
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
/// \class      TRestReadoutPixel
/// \author     Javier Galan
///
/// <hr>
///

double delta = 1.e-6;

#include "TRestReadoutPixel.h"
using namespace std;

ClassImp(TRestReadoutPixel)
    ///////////////////////////////////////////////
    /// \brief TRestReadoutPixel default constructor
    ///
    TRestReadoutPixel::TRestReadoutPixel() {
    Initialize();
}

///////////////////////////////////////////////
/// \brief TRestReadoutPixel default destructor
///
TRestReadoutPixel::~TRestReadoutPixel() {}

///////////////////////////////////////////////
/// \brief Initializes the pixel members
///
void TRestReadoutPixel::Initialize() {
    fPixelOriginX = fPixelOriginY = fPixelSizeX = fPixelSizeY = fRotation = 0;
    fTriangle = fIsStrip = false;
    fHexagonal = true;
}

TVector2 TRestReadoutPixel::GetCenter() const {
    const TVector2 local = GetTriangle() ? TVector2(fPixelSizeX / 3, fPixelSizeY / 3)
                          : IsHexagonal() ? TVector2(fPixelSizeX / 2, sqrt(3.) * fPixelSizeX / 2)
                                          : TVector2(fPixelSizeX / 2, fPixelSizeY / 2);
    return GetOrigin() + local.Rotate(fRotation * TMath::DegToRad());
}

TVector2 TRestReadoutPixel::GetVertex(int n) const {
    const double x = fPixelSizeX;
    const double y = fPixelSizeY;
    const double h = sqrt(3.) * x / 2;
    // Keep the original NvDEx hexagon numbering, with the RML origin at vertex 2.
    const TVector2 hex[] = {{0, 2*h}, {-x/2, h}, {0, 0}, {x, 0}, {1.5*x, h}, {x, 2*h}};
    const TVector2 rect[] = {{0, 0}, {x, 0}, {x, y}, {0, y}};
    const TVector2 triangle[] = {{0, 0}, {x, 0}, {0, y}};
    const TVector2* vertices = GetTriangle() ? triangle : IsHexagonal() ? hex : rect;
    return GetOrigin() + vertices[n % GetNumberOfVertices()].Rotate(fRotation * TMath::DegToRad());
}

Bool_t TRestReadoutPixel::isInside(Double_t x, Double_t y) {
    return isInside(TVector2(x, y));
}

Bool_t TRestReadoutPixel::isInside(TVector2 pos) {
    const TVector2 local = TransformToPixelCoordinates(pos);
    const double x = local.X(), y = local.Y();
    const double eps = 1.e-9;
    if (IsHexagonal()) {
        const double h = sqrt(3.) * fPixelSizeX / 2;
        const double dx = std::abs(x - fPixelSizeX / 2), dy = std::abs(y - h);
        return dy <= h + eps && dx + dy / sqrt(3.) <= fPixelSizeX + eps;
    }
    if (x < -eps || y < -eps || x > fPixelSizeX + eps || y > fPixelSizeY + eps) return false;
    return !GetTriangle() || x / fPixelSizeX + y / fPixelSizeY <= 1 + eps;
}

TVector2 TRestReadoutPixel::TransformToPixelCoordinates(TVector2 p) {
    TVector2 pos(p.X() - fPixelOriginX, p.Y() - fPixelOriginY);
    pos = pos.Rotate(-fRotation * TMath::Pi() / 180.);
    return pos;
}

///////////////////////////////////////////////
/// \brief Prints on screen the pixel details, origin, size, rotation
///
void TRestReadoutPixel::Print(int index) {
    cout << "      ## Pixel : " << index << " position : (" << GetOriginX() << "," << GetOriginY()
         << ") mm size : (" << GetSizeX() << "," << GetSizeY() << ") mm rotation : " << fRotation
         << " degrees"
         << " type : ";
    if (fTriangle)
        cout << "triangle" << endl;
    else
        cout << "rectangle" << endl;
}
