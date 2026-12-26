"""Independent PhysX nodes, with a tension-only force on every grid edge."""

from omni_drones.envs.net_capture.tree_utils import NetCaptureTreeGroup
from omni_drones.planning.net_dynamics import tension


class MassSpringNet(NetCaptureTreeGroup):
    independent_nodes = True

    def initialize(self, prim_paths_expr=None, track_contact_forces=False):
        super().initialize(prim_paths_expr, track_contact_forces)
        edges = self.visual_edge_indices.reshape(-1, 2)
        self.virtual_edge_i, self.virtual_edge_j = edges.unbind(1)
        self.num_physical_edges = 0
        self.num_virtual_edges = len(edges)

    def edge_force(self, distance, relative_speed):
        return tension(distance - self.net_spacing, relative_speed,
                       self.virtual_edge_stiffness, self.virtual_edge_damping)
