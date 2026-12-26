"""Build a headless coefficient exporter without editing the upstream checkout."""

import argparse
from pathlib import Path
import shutil
import subprocess
import tempfile


CACHE = Path.home() / '.cache/marts'
REVISION = 'bd4c850c72570d97e7aa41f3b376a56df1d89d98'


def build(source, binary):
    if not source.exists():
        subprocess.run(['git', 'clone', 'https://github.com/WwwangJJ/MARTS-Planner-Lib.git', source], check=True)
        subprocess.run(['git', '-C', source, 'checkout', '--detach', REVISION], check=True)
    revision = subprocess.check_output(['git', '-C', source, 'rev-parse', 'HEAD'], text=True).strip()
    if revision != REVISION:
        raise ValueError(f'Expected MARTS-Planner-Lib {REVISION}, found {revision}')
    code = (source / 'src/global_planning.cpp').read_text(encoding='utf-8-sig')
    code = code.replace('#include "gcopter/sfc_gen.hpp"', '').replace('#include <opencv2/opencv.hpp>', '#include <iomanip>\n#include <chrono>')
    code = code[:code.index('struct RealtimeViewer')] + code[code.index('void setInitLoadWayPts'):]
    code = code[:code.index('auto t_start')] + '''
            std::ofstream output("coefficients.txt");
            output << std::setprecision(17);
            for (const auto &trajectory : optTrajs) {
                for (const auto &piece : trajectory) {
                    output << piece.getDuration() << " " << Eigen::Map<const Eigen::RowVectorXd>(piece.getCoeffMat().data(), 24) << "\\n";
                }
            }
            if (!output) throw std::runtime_error("Coefficient export failed");
        }
}
''' + code[code.index('int run_planning('):]
    binary.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as directory:
        headers = Path(directory) / 'gcopter'
        headers.mkdir()
        minco = (source / 'include/gcopter/minco.hpp').read_text()
        if 'trajs.clear();\n            trajs.reserve(dN + 1);' not in minco:
            raise ValueError('Review upstream MINCO output allocation before building')
        (headers / 'minco.hpp').write_text(minco.replace('trajs.reserve(dN + 1);', 'trajs.resize(dN + 1);'))
        optimizer = (source / 'include/gcopter/gcopter.hpp').read_text()
        step = 'step = T(i) * integralFrac;'
        if optimizer.count(step) != 1 or optimizer.count('s1 = j * step;') != 1:
            raise ValueError('Review upstream quadrature step initialization')
        optimizer = optimizer.replace(step, '').replace('s1 = j * step;', step + '\n                    s1 = j * step;')
        optimizer = optimizer.replace('violaDisQ = clearence - dist;', '')
        marker = 'smoothFactor = smoothingFactor;'
        if optimizer.count(marker) != 1:
            raise ValueError('Review upstream initial state setup')
        (headers / 'gcopter.hpp').write_text(optimizer.replace(marker, '''
            std::ifstream boundary("boundary.txt");
            if (boundary) {
                for (int order = 0; order < 4; ++order) {
                    for (int axis = 0; axis < 3; ++axis) boundary >> headPVAL(axis, order);
                    for (int axis = 0; axis < 3 * droneN; ++axis) boundary >> headPVAQ(order, axis);
                }
                if (!boundary) throw std::runtime_error("Invalid initial state");
            }
            ''' + marker))
        unit = Path(directory) / 'export.cpp'
        unit.write_text(code)
        subprocess.run([shutil.which('clang++') or 'g++', '-std=c++17', '-O3', '-DNDEBUG',
                        '-I/usr/include/eigen3', '-I', directory, '-I', source / 'include', unit, '-lyaml-cpp', '-o', binary], check=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=CACHE / 'lib')
    parser.add_argument('--binary', type=Path, default=CACHE / 'export')
    arguments = parser.parse_args()
    build(arguments.source, arguments.binary)
