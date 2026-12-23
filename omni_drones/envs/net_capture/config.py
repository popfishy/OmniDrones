# MIT License
#
# Copyright (c) 2026 Jiaqi Yang, University of Defense Technology
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.


from dataclasses import dataclass

from omni_drones.robots import RobotCfg


@dataclass
class NetCaptureCfg(RobotCfg):
    num_drones: int = 4
    net_rows: int = 3
    net_cols: int = 3
    net_spacing: float = 0.5
    rope_links: int = 12
    rope_link_length: float = 0.06
    rope_link_radius: float = 0.02
    rope_link_mass: float = 0.01
    drone_attachment_offset: tuple[float, float, float] = (0.0, 0.0, -0.06)
    node_mass: float = 0.01
    corner_mass: float = 0.02
    solver_position_iteration_count: int = 8
    solver_velocity_iteration_count: int = 2

    def __post_init__(self):
        if self.num_drones not in (4, 6):
            raise ValueError("num_drones must be 4 or 6.")
