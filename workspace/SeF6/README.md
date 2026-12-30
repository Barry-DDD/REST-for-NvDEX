# SeF6 detector-response example

Run these commands from the root of the checkout after loading the REST, ROOT,
Geant4 and Garfield environments. Choose a new working directory each time.
Python 3 prepares the input files without experimental data.

~~~bash
python3 workspace/SeF6/prepare_example.py /tmp/sef6-example
cd /tmp/sef6-example
restManager --c NvDEX_Meta_8192_fixed.rml --o NvDEX_Meta_8192_fixed.root
restG4 testG4.rml
restManager --c IonSimu_SeF6.rml --i test.root --o response.root
~~~

Check that Geant4 reports three simulated events and the process runner
reports three processed events. The final file is response.root.
The explicit metadata output name matters because the simulation loads it
by name. The example uses an identity map for 8192 channel IDs.

## Inputs and limitations

- Geometry/main.gdml includes the local geometry.gdml and materials.xml.
- NvDEX_Meta_8192_fixed.rml defines the effective hexagonal cells.
- testG4.rml is a transport configuration template. The preparation script
  replaces the external DECAY0 input with three synthetic pairs of electrons,
  sets the event count to three and widens the stored energy interval for the
  test. It leaves the templates in the checkout unchanged.
- IonSimu_SeF6.rml configures negative-ion transport, readout, digitization,
  shaping, noise and fitting. Inspect the active parameters before a run.
  The example uses stochastic processes. No fixed output spectrum is expected.

For a physics run, provide the appropriate generator file and decoding map,
review the event count and selection cuts, use explicit random seeds where
available, and record all run settings. The synthetic pairs are a software
test only. They do not model a physical double-beta spectrum.
