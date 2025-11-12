import math
from scipy import ndimage
import numpy as np
import matplotlib.pyplot as plt
import networkx as nx
from networkx.readwrite import json_graph
import json

def get_graph_from_prediction(space_mask, door_mask, classes, image_dim=1024, graph_dim=32, include_doors=False):
    classmap={idx+1:cls for idx, cls in enumerate(classes)}
    #calculate patches (node coverage) and assign pixels to node
    patch_size = image_dim // graph_dim
    
    y_patches = np.arange(image_dim) // patch_size
    x_patches = np.arange(image_dim) // patch_size

    pixel_to_graph_node_map = y_patches[:, np.newaxis] * graph_dim + x_patches[np.newaxis, :]
    
    instance_pos={}
    instance_coords={}
    instance_labels={}
    instance_to_graph_nodes= {}

    #idenitify room instances
    for room_id, name in classmap.items():
        class_mask= (space_mask == room_id)
        #morphological opening to remove small, noisy islands of pixels.
        class_mask = ndimage.binary_opening(class_mask, iterations=2)

        labeled_array, num_instances=ndimage.label(class_mask)

        if num_instances > 0:
            print(f"Found {num_instances} instance(s) of '{name}' (ID: {room_id})")
        
        for i in range(1, num_instances+1):
            instance_id= (room_id, i)
            instance_mask = (labeled_array == i)

            y_coords, x_coords = np.where(instance_mask)

            MINIMUM_PIXEL_AREA = 100 # Filter noise, small areas
            if len(y_coords) < MINIMUM_PIXEL_AREA:
                continue

            y_mean= int(y_coords.mean())
            x_mean= int(x_coords.mean())

            instance_pos[instance_id]=(x_mean, y_mean)
            instance_coords[instance_id]=(x_coords, y_coords)
            instance_labels[instance_id]=name
            #assign instance to one or mulitple graph nodes (a node can be assigned to multiple instances)
            instance_to_graph_nodes[instance_id] = np.unique(pixel_to_graph_node_map[instance_mask])

    instance_ids=list(instance_pos.keys())
    num_instances=len(instance_ids)

    instance_adj_matrix, doors_pos, probes_A, probes_B=get_adj_matrix(door_mask, instance_coords, classes, include_doors=include_doors)

    return instance_adj_matrix, instance_ids, instance_pos, instance_labels, doors_pos, probes_A, probes_B

def get_adj_matrix(door_mask, space_instances_coords, classes, error=5, probe_distance=30, include_doors=False):

    labeled_array, num_instances=ndimage.label(door_mask)
    num_space_instances=len(space_instances_coords)

    if include_doors:
        adj_matrix = np.zeros((num_space_instances+num_instances, num_space_instances+num_instances))
    else:
        adj_matrix = np.zeros((num_space_instances, num_space_instances))
    doors_pos={}
    probes_A = {}
    probes_B = {}

    for i in range(1, num_instances+1):
        door_instance= (labeled_array == i)
        y_coords, x_coords = np.where(door_instance)
  
        #filter small patches of door
        if len(y_coords)< 20:
            continue

        min_x=min(x_coords)
        max_x=max(x_coords)
        min_y=min(y_coords)
        max_y=max(y_coords)

        A = (min_x, min_y) #corners of bounding box
        B = (max_x, min_y)
        # C = (max_x, max_y)
        D = (min_x, max_y)
        X= (int(x_coords.mean()), int(y_coords.mean())) #center

        doors_pos[i]=X
        print(f'Door {i} - area: {len(y_coords)} - pos: {X}')

        delta= dist(A,B) - dist(A,D)

        probe_A = (0,0)
        probe_B = (0,0)

        if delta > 0+error:
            print("case 1")
            probe_A=(X[0], X[1]+probe_distance)
            probe_B=(X[0], X[1]-probe_distance)

        elif delta < 0-error:
            print("case 2")
            probe_A=(X[0]+probe_distance, X[1])
            probe_B=(X[0]-probe_distance, X[1])

        else:
            print("Door instance", i, "pos:", X, "CASE 3")
            y_left, y_right, x_up = -1,-1,-1
            for i in range(len(x_coords)):
                if x_coords[i]==min_x :
                    y_left=y_coords[i]
                elif x_coords[i]==max_x:
                    y_right=y_coords[i]

                if y_coords[i]==min_y :
                    x_up=x_coords[i]

            left= (min_x, y_left)
            up= (x_up, min_y)
            right = (max_x, y_right)
            #check which side is shorter and calculate its slope
            slope=0
            if dist(up, left) <= dist (up, right):
                slope=(min_y-y_left)/(x_up-min_x)
            else:
                slope=(min_y-y_right)/(x_up-max_x)
            print("x:", min_x, max_x, 'y:', min_y, max_y)
            print("y_left", y_left, "y_right", y_right, "x_up", x_up)
            print("L", left, "R", right, "U", up)
            print("Slope",slope)

            probe_A= find_new_point(X, slope, probe_distance, direction=1)
            probe_B= find_new_point(X, slope, probe_distance, direction=-1)

        probe_A = (int(probe_A[0]), int(probe_A[1]))
        probe_B = (int(probe_B[0]), int(probe_B[1]))

        probes_A[i]=probe_A
        probes_B[i]=probe_B

        list_A = [id for id, coords in space_instances_coords.items() 
            if np.any((coords[0] == probe_A[0]) & (coords[1] == probe_A[1]))]
        list_B = [id for id, coords in space_instances_coords.items() 
            if np.any((coords[0] == probe_B[0]) & (coords[1] == probe_B[1]))]

        if not list_A or not list_B:
            continue

        instanceA = list_A[0]
        instanceB = list_B[0]
        
        idx_list = list(space_instances_coords.keys())

        if instanceA!=instanceB:
            idx_A=idx_list.index(instanceA)
            idx_B=idx_list.index(instanceB)
            if include_doors:
                print(f'NEW EDGE: {classes[instanceA[0]-1]}{instanceA[1]}  - {classes[instanceB[0]-1]}{instanceB[1]}')
                adj_matrix[idx_A, num_space_instances+i]=1
                adj_matrix[num_space_instances+i, idx_A]=1
                adj_matrix[num_space_instances+i, idx_B]=1
                adj_matrix[idx_B, num_space_instances+i]=1
            else:
                print(f'NEW EDGE: {classes[instanceA[0]-1]}{instanceA[1]}  - {classes[instanceB[0]-1]}{instanceB[1]}')
                adj_matrix[idx_A, idx_B]=1
                adj_matrix[idx_B, idx_A]=1
        
    
    return adj_matrix, doors_pos, probes_A, probes_B

#linear algebra helper functions
def dist(p1, p2):
  """
  Calculates the Euclidean distance between two points (p1 and p2).
  Points are expected to be tuples or lists, e.g., (x, y).
  """
  return np.linalg.norm(np.array(p1) - np.array(p2))

def find_new_point(p1, slope, distance, direction=1):
    """
    Finds a new 2D point from a starting point, slope, and distance.

    Args:
        p1 (tuple): The starting point (x1, y1).
        slope (float or None): The slope of the line. Use None for a vertical line.
        distance (float): The distance to the new point.
        direction (int): The direction along the line (1 or -1). Defaults to 1.

    Returns:
        tuple: The new point (x2, y2).
    """
    x1, y1 = p1

    if slope is None:  # Handle vertical line
        delta_x = 0
        delta_y = direction * distance
    else:
        # Calculate the change in x and y
        delta_x = direction * (distance / math.sqrt(1 + slope**2))
        delta_y = slope * delta_x

    # Calculate the new point
    x2 = x1 + delta_x
    y2 = y1 + delta_y
    
    return (x2, y2)

def draw(ax, space_mask, door_mask, door_ax, include_doors=False):

    wall_filt_np=space_mask.cpu().numpy()

    room_graph, room_ids, room_pos, room_names, doors_pos, probes_A, probes_B=get_graph_from_prediction(
        wall_filt_np, 
        door_mask, 
        ['A', 'H', 'E', 
        'S', 'P', 'B'],
        include_doors=include_doors)
    
    G_rooms = nx.from_numpy_array(room_graph)
    relabel_mapping = {i: room_ids[i] for i in range(len(room_ids))}
    if include_doors:
        relabel_mapping[6]='D'
    G_rooms = nx.relabel_nodes(G_rooms, relabel_mapping, copy=False)
    
    #Color the nodes:
    cmap = plt.get_cmap('tab10')
    color_map = {
        'A': cmap(0),
        'H': cmap(1),
        'E': cmap(2),
        'S': cmap(3),
        'P': cmap(4),
        'B': cmap(5),
        'D': cmap(6)
    }
    default_color = 'gray'

    node_color_list = []
    for node in G_rooms.nodes():
        if room_names[node]:
            class_name = room_names[node]
        else:
            class_name='D'
        node_color_list.append(color_map.get(class_name, default_color))
    
    if include_doors:
        nx.draw(
                G_rooms,
                ax=ax,
                pos=room_pos+doors_pos,
                labels=room_names+['D'],
                with_labels=True,
                node_color=node_color_list,
                node_size=1000,    
                edgecolors='black',
                edge_color='black',
                width=2.0,         
                font_size=16,       
                font_weight='bold'
            )
    else:
        nx.draw(
                G_rooms,
                ax=ax,
                pos=room_pos,
                labels=room_names,
                with_labels=True,
                node_color=node_color_list,
                node_size=1000,    
                edgecolors='black',
                edge_color='black',
                width=2.0,         
                font_size=16,       
                font_weight='bold'
            )
    
    G_doors = nx.Graph()
    G_doors.add_nodes_from(doors_pos.keys())
    door_labels = {node: str(node) for node in G_doors.nodes()}
    nx.draw(
        G_doors,
        ax=door_ax,
        pos=doors_pos,
        labels=door_labels,
        with_labels=True,
        node_size=100,
        node_color='red',
        font_size=8,
        font_color='white'
    )

    G_probes_A = nx.Graph()
    G_probes_A.add_nodes_from(probes_A.keys())
    door_labels = {node: 'A'+str(node) for node in G_probes_A.nodes()}
    nx.draw(
        G_probes_A,
        ax=door_ax,
        pos=probes_A,
        labels=door_labels,
        with_labels=True,
        node_size=40,
        node_color='magenta',
        font_size=4,
        font_color='white'
    )

    G_probes_B = nx.Graph()
    G_probes_B.add_nodes_from(probes_B.keys())
    door_labels = {node: 'B'+str(node) for node in G_probes_B.nodes()}
    nx.draw(
        G_probes_B,
        ax=door_ax,
        pos=probes_B,
        labels=door_labels,
        with_labels=True,
        node_size=40,
        node_color='green',
        font_size=4,
        font_color='white'
    )
    
def print_graph_json_safe(G, node_positions, node_labels):
    """
    Prepares a NetworkX graph for JSON serialization by converting all attributes
    and node IDs into JSON-compatible data types.

    Args:
        G (nx.Graph): The graph to process.
        node_positions (dict): Dictionary mapping node IDs to (x, y) positions.
        node_labels (dict): Dictionary mapping node IDs to string labels.
        
    Returns:
        nx.Graph: A new graph with all attributes converted to JSON-safe types.
    """
    # Create a new graph to avoid modifying the original
    H = nx.Graph()

    # Process nodes
    for node, data in G.nodes(data=True):
        # Convert the tuple node ID to a string for universal compatibility
        node_id_str = str(node)
        
        # Get attributes and convert types
        label = node_labels.get(node, "")
        pos = node_positions.get(node, (0, 0))
        
        H.add_node(node_id_str,
                    label=str(label),
                    x=int(pos[0]),  # Convert numpy.int64 to native Python int
                    y=int(pos[1]),
                    original_id=str(node) # Keep track of the original tuple ID
                    )
        
    # Process edges
    for u, v, data in G.edges(data=True):
        u_str = str(u)
        v_str = str(v)
        
        weight = data.get('weight', 0.0)
        
        H.add_edge(u_str, v_str,
                    weight=float(weight) # Convert numpy.float64 to native Python float
                    )

    graph_dict= json_graph.node_link_data(H)
    graph_json= json.dumps (graph_dict, indent=4)
    with open("output/graph_response.json", "w") as f:
        f.write(graph_json)

