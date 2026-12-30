"""Prepare a small, synthetic SeF6 test in a NEW directory, without user data."""
from pathlib import Path
import math
import shutil
import sys

if len(sys.argv) != 2:
    raise SystemExit("Usage: python3 prepare_example.py NEW_DIRECTORY")
src = Path(__file__).resolve().parent
dest = Path(sys.argv[1]).resolve()
dest.mkdir(parents=True, exist_ok=False)
shutil.copytree(str(src / 'Geometry'), str(dest / 'Geometry'),
                ignore=shutil.ignore_patterns('*.gdml_'))
for name in ('IonSimu_SeF6.rml', 'NvDEX_Meta_8192_fixed.rml'):
    shutil.copyfile(str(src / name), str(dest / name))
(dest / 'decodingfile.dec').write_text(''.join('{} {}\n'.format(i, i) for i in range(8192)))

# Back-to-back electrons with 1.499 MeV kinetic energy each. This is a
# deterministic input-format fixture, not a physics event generator.
zs = (-300, 0, 300)
p = math.sqrt(1.499 * (1.499 + 2 * 0.511))
with (dest / 'fixture.dat').open('w') as out:
    out.write('First event and full number of events:\n1 {}\n'.format(len(zs)))
    for i, z in enumerate(zs, 1):
        out.write('{} 0 2\n'.format(i))
        for px in (p, -p):
            out.write('3 {:.9f} 0 0 0 0 0 {}\n'.format(px, z))
config = (src / 'testG4.rml').read_text()
for before, after in [('Se82_0nubb_gs_randomZ.dat', 'fixture.dat'),
                      ('name="Nevents" value="10000"', 'name="Nevents" value="3"'),
                      ('value="(2.98,3.01)"', 'value="(0,3.1)"')]:
    if config.count(before) != 1:
        raise ValueError('Update the example for the new testG4.rml: ' + before)
    config = config.replace(before, after)
(dest / 'testG4.rml').write_text(config)
print('Prepared ' + str(dest))
