"""Generate the perimeter observer's static sag surface from net mechanics."""

import argparse
import json
from pathlib import Path

from omni_drones.planning.net_dynamics import perimeter_sag


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    spans = (.45,.55,.65,.75,.85,.95,1.05,1.15,1.25,1.35)
    masses = (0.,.10,.20,.30)
    table = [[[round(perimeter_sag(across,along,mass),7) for along in spans]
              for across in spans] for mass in masses]
    parameters = dict(spans_m=spans,masses_kg=masses,sag_m=table,mode_hz=[2.6,2.3],damping_ratio=.80,
                      tilt_participation=.30,force_participation=.70,vertical_compliance_m=.012,
                      contact=dict(unload_n=1.3,stretch_m_s=.24,slowdown_m_s=.8))
    with args.output.open('x') as stream:
        json.dump(parameters,stream,separators=(',',':'))
        stream.write(chr(10))


if __name__=='__main__':
    main()
