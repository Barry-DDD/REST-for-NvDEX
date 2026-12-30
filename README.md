# NνDEx SeF6 simulation and reconstruction

This development branch contains a detector-specific version of REST and a small
example of negative-ion transport and Topmetal waveform reconstruction. It is
not a frozen production run or a benchmark of detector performance.

- [Simulation source](NvDEX_package/) including the REST and restG4 extensions
- [SeF6 example](workspace/SeF6/) with the 8 mm readout, GDML geometry and RML configuration
- [REST software license](NvDEX_package/LICENCE)

The inherited version header identifies REST v2.2.10 and a later upstream
[development revision](https://github.com/rest-for-physics/framework/commit/640ccac275c108a7bfed501b5a0bb5904b0296b4).
Use the **local Git commit** to identify this derivative. Save the active RML,
GDML, input generator settings, seeds, dependencies and analysis scripts with
each run. The REST version string cannot identify local changes.

## Building

Use a Linux environment with the ROOT and Geant4 environment scripts loaded,
including the Geant4 datasets for the configured physics lists. The reference
environment used ROOT 6.20/00, Geant4 10.2.3 and Garfield. Use compatible
C++11 dependencies. From a clean checkout, set up the Garfield include and
library paths for the local installation and build in a separate directory:

~~~bash
mkdir build-sef6
cd build-sef6
cmake ../NvDEX_package -DINSTALL_PREFIX="$PWD/install" -DREST_G4=ON -DREST_GARFIELD=ON
cmake --build . --target install -- -j2
source "$PWD/install/thisREST.sh"
cd ..
~~~

See the [example instructions](workspace/SeF6/README.md) for a three-event
test. The example was exercised with an existing installation. The legacy
workspace files outside the SeF6 directory and the other analysis projects
are independent of this example.
