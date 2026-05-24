

LOCATION_TYPES = ["Residential", "Hospital", "School", "Industrial", "PowerPlant", "AmbulanceDepot"]

GRID_SIZE = 10  # 10x10 = 100 nodes


class Node:
    def __init__(self, node_id, row, col):
        self.node_id = node_id
        self.row = row
        self.col = col
        self.location_type = None
        self.population_density = 0
        self.risk_index = 0.0
        self.accessibility = True
        self.crime_risk_label = None   
        self.cost_multiplier = 1.0     

    def __repr__(self):
        return f"Node({self.node_id}, {self.location_type}, ({self.row},{self.col}))"


class Edge:
    def __init__(self, node_a, node_b, base_cost=1.0):
        self.node_a = node_a
        self.node_b = node_b
        self.base_cost = base_cost
        self.is_blocked = False

    def effective_cost(self):
        if self.is_blocked:
            return float('inf')
        multiplier = max(
            self.node_a.cost_multiplier,
            self.node_b.cost_multiplier
        )
        return self.base_cost * multiplier

    def other(self, node_id):
        if self.node_a.node_id == node_id:
            return self.node_b
        return self.node_a

    def __repr__(self):
        return f"Edge({self.node_a.node_id} <-> {self.node_b.node_id}, cost={self.base_cost}, blocked={self.is_blocked})"


class CityGraph:
    def __init__(self, grid_size=GRID_SIZE):
        self.grid_size = grid_size
        self.nodes = {}      
        self.adjacency = {}  
        self._build_nodes()

    def _build_nodes(self):
        for row in range(self.grid_size):
            for col in range(self.grid_size):
                node_id = row * self.grid_size + col
                node = Node(node_id, row, col)
                self.nodes[node_id] = node
                self.adjacency[node_id] = []

    def get_node(self, row, col):
       
        if 0 <= row < self.grid_size and 0 <= col < self.grid_size:
            return self.nodes[row * self.grid_size + col]
        return None

    def get_edge(self, node_id_a, node_id_b):
    
        for edge in self.adjacency.get(node_id_a, []):
            if edge.other(node_id_a).node_id == node_id_b:
                return edge
        return None

    def add_edge(self, node_id_a, node_id_b):

        existing = self.get_edge(node_id_a, node_id_b)
        if existing is not None:
            return existing

        node_a = self.nodes[node_id_a]
        node_b = self.nodes[node_id_b]

        if node_a.location_type == "Residential" or node_b.location_type == "Residential":
            base_cost = 0.8
        else:
            base_cost = 1.0

        edge = Edge(node_a, node_b, base_cost)
        self.adjacency[node_id_a].append(edge)
        self.adjacency[node_id_b].append(edge)
        return edge

    def block_road(self, node_id_a, node_id_b):

        edge = self.get_edge(node_id_a, node_id_b)
        if edge is None:
            return False
        edge.is_blocked = True
        return True

    def unblock_road(self, node_id_a, node_id_b):
        edge = self.get_edge(node_id_a, node_id_b)
        if edge is None:
            return False
        edge.is_blocked = False
        return True

    def set_road_blocked(self, node_id_a, node_id_b, blocked=True):
        edge = self.get_edge(node_id_a, node_id_b)
        if edge is None:
            return False
        edge.is_blocked = blocked
        return True

    def are_adjacent(self, node_id_a, node_id_b):
        node_a = self.nodes[node_id_a]
        node_b = self.nodes[node_id_b]
        return abs(node_a.row - node_b.row) + abs(node_a.col - node_b.col) == 1

    def get_neighbors(self, node_id):
        neighbors = []
        for edge in self.adjacency[node_id]:
            if not edge.is_blocked:
                neighbor = edge.other(node_id)
                if neighbor.accessibility:
                    neighbors.append((neighbor, edge.effective_cost()))
        return neighbors

    def get_all_edges(self):
        seen = set()
        edges = []
        for node_id, edge_list in self.adjacency.items():
            for edge in edge_list:
                key = tuple(sorted([edge.node_a.node_id, edge.node_b.node_id]))
                if key not in seen:
                    seen.add(key)
                    edges.append(edge)
        return edges

    def get_nodes_by_type(self, location_type):

        return [n for n in self.nodes.values() if n.location_type == location_type]

    def get_grid_neighbors(self, node_id):
        node = self.nodes[node_id]
        directions = [(-1, 0), (1, 0), (0, -1), (0, 1)]
        neighbors = []
        for dr, dc in directions:
            neighbor = self.get_node(node.row + dr, node.col + dc)
            if neighbor:
                neighbors.append(neighbor)
        return neighbors

    def update_risk(self, node_id, label, multiplier):
        node = self.nodes[node_id]
        node.crime_risk_label = label
        node.cost_multiplier = multiplier

    def bfs_distance(self, start_id, target_type):
        from collections import deque
        visited = set()
        queue = deque([(start_id, 0)])
        while queue:
            current_id, dist = queue.popleft()
            if current_id in visited:
                continue
            visited.add(current_id)
            if self.nodes[current_id].location_type == target_type:
                return dist
            for neighbor in self.get_grid_neighbors(current_id):
                if neighbor.node_id not in visited:
                    queue.append((neighbor.node_id, dist + 1))
        return float('inf')

    def shortest_path_distance(self, start_id, end_id):
        from collections import deque
        visited = set()
        queue = deque([(start_id, 0)])
        while queue:
            current_id, dist = queue.popleft()
            if current_id in visited:
                continue
            visited.add(current_id)
            if current_id == end_id:
                return dist
            for neighbor, _ in self.get_neighbors(current_id):
                if neighbor.node_id not in visited:
                    queue.append((neighbor.node_id, dist + 1))
        return float('inf')

    def summary(self):
        type_counts = {}
        for node in self.nodes.values():
            t = node.location_type or "Unassigned"
            type_counts[t] = type_counts.get(t, 0) + 1
        print("=== City Graph Summary ===")
        print(f"Grid: {self.grid_size}x{self.grid_size} ({len(self.nodes)} nodes)")
        print(f"Total edges: {len(self.get_all_edges())}")
        for t, count in sorted(type_counts.items()):
            print(f"  {t}: {count}")