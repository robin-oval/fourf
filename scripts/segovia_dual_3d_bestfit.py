# the essentials
import os

import numpy as np

# compas
from compas.colors import Color
from compas.datastructures import Mesh

# jax fdm
from jax_fdm.datastructures import FDNetwork
from jax_fdm.equilibrium import constrained_fdm
from jax_fdm.goals import NodePointGoal
from jax_fdm.losses import Loss
from jax_fdm.losses import SquaredError
from jax_fdm.optimization import LBFGSB
from jax_fdm.parameters import EdgeForceDensityParameter
from jax_fdm.visualization import Viewer
from scipy.spatial.distance import directed_hausdorff

# fourf
from fourf import DATA

# ==========================================================================
# Parameters
# ==========================================================================

# controls
EXPORT = False
VIEW = True

# brick hollow properties
BRICK_HOLLOW_THICKNESS = 0.025  # [m]
BRICK_HOLLOW_LAYERS = 2  # 2 [-]
BRICK_HOLLOW_DENSITY = 11.0  # [kN/m3]

# brick solid properties
BRICK_SOLID_THICKNESS = 0.04  # [m]
BRICK_SOLID_LAYERS = 1  # [-]
BRICK_SOLID_DENSITY = 18.0  # [kN/m3]

# white mortar properties
MORTAR_THICKNESS = 0.012  # [m]
MORTAR_LAYERS = 2
MORTAR_DENSITY = 19.0  # [kN/m3]

# vertical area load (approximated self-weight) [kN/m2]
BRICK_HOLLOW_PZ = BRICK_HOLLOW_DENSITY * BRICK_HOLLOW_THICKNESS * BRICK_HOLLOW_LAYERS
BRICK_SOLID_PZ = BRICK_SOLID_DENSITY * BRICK_SOLID_THICKNESS * BRICK_SOLID_LAYERS
MORTAR_PZ = MORTAR_DENSITY * MORTAR_THICKNESS * MORTAR_LAYERS
PZ = BRICK_HOLLOW_PZ + BRICK_SOLID_PZ + MORTAR_PZ

print(f"Area load: {PZ:.2f} [kN/m2] (Brick hollow:  {BRICK_HOLLOW_PZ:.2f} [kN/m2]\tBrick solid:  {BRICK_SOLID_PZ:.2f} [kN/m2]\tMortar {MORTAR_PZ:.2f} [kN/m2])")

ZTOL = 0.2

# optimization
QMIN, QMAX = -20.0, -0.0  # min and max force densities
optimizer = LBFGSB   # the optimization algorithm
error = SquaredError
MAXITER = 10000  # optimizer maximum iterations
TOL = 1e-6  # optimizer tolerance

# point goal weights
W_XY = 1.0
W_Z = 1.0

# ==========================================================================
# Import target mesh
# ==========================================================================

FILE_IN = os.path.abspath(os.path.join(DATA, "tripod_mesh_dual_3d.json"))
mesh = Mesh.from_json(FILE_IN)

FILE_IN = os.path.abspath(os.path.join(DATA, "tripod_network_dual_3d.json"))
network = FDNetwork.from_json(FILE_IN)

# ==========================================================================
# Update network
# ==========================================================================

for node in network.nodes():
    vertex_area = mesh.vertex_area(node)
    network.node_load(node, load=[0.0, 0.0, vertex_area * PZ * -1.0])

# ==========================================================================
# Add bracing edges
# ==========================================================================

bracing_edges = []
for fkey in mesh.faces():
    vertices = mesh.face_vertices(fkey)
    if len(vertices) != 4:
        continue
    a, b, c, d = vertices
    edge = network.add_edge(a, c)
    network.edge_forcedensity(edge, -0.1)
    edge = network.add_edge(b, d)
    network.edge_forcedensity(edge, -0.1)

# ==========================================================================
# Delete supported edges
# ==========================================================================

# deletable = []
# for edge in network.edges():
#     u, v = edge
#     if network.is_node_support(u) and network.is_node_support(v):
#         deletable.append(edge)
# for u, v in deletable:
#     network.delete_edge(u, v)

# ==========================================================================
# Define optimization parameters
# ==========================================================================

parameters = []
for edge in network.edges():
    parameter = EdgeForceDensityParameter(edge, QMIN, QMAX)
    parameters.append(parameter)

# spine_nodes = []
# for node in network.nodes_supports():
#     x, y, z = network.node_coordinates(node)
#     if z < 0.1:
#         continue
#     spine_nodes.append(node)
#     parameter = NodeAnchorZParameter(node, z - ztol, z + ztol)
#     parameters.append(parameter)

# ==========================================================================
# Define goals
# ==========================================================================

# edge lengths
goals = []
for node in network.nodes_free():
    point = network.node_coordinates(node)
    goals.append(NodePointGoal(node, target=point))

# for node in spine_nodes:
#     goals.append(NodeResidualForceGoal(node, target=0.0))

# ==========================================================================
# Combine error functions and regularizer into custom loss function
# ==========================================================================

error = error(goals, alpha=1.0)
loss = Loss(error)

# ==========================================================================
# Form-find network
# ==========================================================================

network0 = network.copy()

# ==========================================================================
# Solve constrained form-finding problem
# ==========================================================================

network = constrained_fdm(network,
                          optimizer=optimizer(),
                          loss=loss,
                          parameters=parameters,
                          maxiter=MAXITER,
                          tol=TOL)

# ==========================================================================
# Delete edges at the supports
# ==========================================================================

# deletable = []
# for u, v in network.edges():
#     if u in supports and v in supports:
#         deletable.append((u, v))

# for u, v in deletable:
#     network.delete_edge(u, v)

# network = fdm(network)

# ==========================================================================
# Export JSON
# ==========================================================================

if EXPORT:
    filepath = os.path.join(DATA, "tripod_network_bestfit_subd_3d.json")
    network.to_json(filepath)
    for vkey in mesh.vertices():
        xyz = network.node_coordinates(vkey)
        mesh.vertex_attributes(vkey, "xyz", xyz)
    filepath = os.path.join(DATA, "tripod_mesh_bestfit_subd_3d.json")
    mesh.to_json(filepath)
    print("\nExported network and mesh JSON files!")

# ==========================================================================
# Hausdorff distance
# ==========================================================================

u = np.array([network0.node_coordinates(node) for node in network0.nodes()])
v = np.array([network.node_coordinates(node) for node in network.nodes()])
directed_u = directed_hausdorff(u, v)[0]
directed_v = directed_hausdorff(v, u)[0]
hausdorff = max(directed_u, directed_v)

print(f"Hausdorff distances: U: {directed_u:.2f}\tV: {directed_v:.2f}\tUV: {round(hausdorff, 2)}")

# ==========================================================================
# Report stats
# ==========================================================================

network.print_stats()

# ==========================================================================
# Visualization
# ==========================================================================

if VIEW:
    viewer = Viewer(width=1600, height=900, show_grid=False)

    viewer.config.renderer.backgroundcolor = Color(0.1, 0.1, 0.1)  # change background to black

    # best-fit network
    viewer.add(network,
               edgewidth=(0.001, 0.1),
               edgecolor="fd",
               show_loads=False,
               loadscale=1.0)

    # target network
    # viewer.add(network0.copy(cls=Network),
    #            show_points=False,
    #            linewidth=1.0,
    #            edgecolor=Color.grey().darkened())

    # # draw lines between best-fit and target networks
    # for node in network.nodes():
    #     pt = network.node_coordinates(node)
    #     line = Line(pt, network0.node_coordinates(node))
    #     viewer.add(line, linecolor=Color.grey())

    # show le crème
    viewer.show()
