import os
from math import fabs

from compas.colors import Color
from compas.colors import ColorMap
from compas.datastructures import Mesh
from compas.datastructures import Network
from compas.itertools import remap_values

from jax_fdm.datastructures import FDNetwork
from jax_fdm.visualization import Viewer

from fourf import DATA

# ==========================================================================
# Import datastructures
# ==========================================================================

DELETE_FIXED_EDGES = False

FILE_IN = os.path.abspath(os.path.join(DATA, "tripod_network_dual_spine_3d.json"))
FILE_IN = os.path.abspath(os.path.join(DATA, "tripod_network_dual_3d_full_step_5.json"))
network = FDNetwork.from_json(FILE_IN)

FILE_IN = os.path.abspath(os.path.join(DATA, "tripod_network_dual_3d.json"))
network_final = FDNetwork.from_json(FILE_IN)

# ==========================================================================
# Create 2D projection network for shadow effect
# ==========================================================================

network_2d = network.copy()
network_2d.nodes_attribute("z", 0.0)

# ==========================================================================
# Create mesh for visualization
# ==========================================================================

cycles = network.find_cycles()
vertices = {vkey: network.node_coordinates(vkey) for vkey in network.nodes()}
mesh = Mesh.from_vertices_and_faces(vertices, cycles)
mesh.delete_face(0)
mesh.cull_vertices()

# ==========================================================================
# Delete doubly supported edges on the ground, if any
# ==========================================================================

if DELETE_FIXED_EDGES:
    ZTOL = 0.1
    deletable = []
    for edge in network.edges():
        u, v = edge
        if network.is_node_support(u) and network.is_node_support(v):
            if network.node_attribute(u, "z") < ZTOL and network.node_attribute(v, "z") < ZTOL:
                deletable.append(edge)

    for u, v in deletable:
        network.delete_edge(u, v)

# ==========================================================================
# Static equilibrium
# ==========================================================================

# network = fdm(network)
network.print_stats()

# ==========================================================================
# Visualization
# ==========================================================================

edges = list(network.edges())
forces = [fabs(network.edge_force(edge)) for edge in edges]
forces_final = [fabs(network_final.edge_force(edge)) for edge in network_final.edges()]

# edge colors
cmap = ColorMap.from_mpl("viridis")
ratios = remap_values(forces, original_min=0.0, original_max=max(forces_final))
edgecolor = {edge: cmap(ratio) for edge, ratio in zip(edges, ratios)}

# edge widths
WIDTH_MIN, WIDTH_MAX = 0.001, 0.07
widths = remap_values(forces, WIDTH_MIN, WIDTH_MAX, original_min=0.0, original_max=max(forces_final))
edgewidth = {edge: width for edge, width in zip(edges, widths)}

# viz
viewer = Viewer(width=1200, height=900, show_grid=False)

viewer.add(network,
           edgecolor=edgecolor,
           edgewidth=edgewidth,
           show_reactions=False,
           show_loads=False,
           loadscale=1.0)

viewer.add(network_2d.copy(cls=Network),
           edgewidth=0.5,
           edgecolor=Color.grey(),
           show_points=False)

viewer.add(mesh,
           show_points=False,
           show_lines=False,
           opacity=0.4)

viewer.show()
