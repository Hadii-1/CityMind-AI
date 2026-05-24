# challenge2_mst.py
# Challenge 2: Road Network Optimization using Kruskal's MST + safety edge

from city_graph import CityGraph
from challenge1_csp import CSPLayoutSolver
from collections import deque


class UnionFind:
    """Union-Find (Disjoint Set) for Kruskal's cycle detection."""
    def __init__(self, nodes):
        self.parent = {n: n for n in nodes}
        self.rank   = {n: 0  for n in nodes}

    def find(self, x):
        if self.parent[x] != x:
            self.parent[x] = self.find(self.parent[x])
        return self.parent[x]

    def union(self, x, y):
        rx, ry = self.find(x), self.find(y)
        if rx == ry:
            return False
        if self.rank[rx] < self.rank[ry]:
            rx, ry = ry, rx
        self.parent[ry] = rx
        if self.rank[rx] == self.rank[ry]:
            self.rank[rx] += 1
        return True


class MSTRoadBuilder:
    def __init__(self, city_graph):
        self.graph       = city_graph
        self.mst_edges   = []
        self.safety_edge = None

    # ── Step 1: Candidate edges ───────────────────────────────────────────────

    def _build_candidate_edges(self):
        """Connect every accessible node to its 4 grid neighbours."""
        added = set()
        for node in self.graph.nodes.values():
            if not node.accessibility:
                continue
            for neighbor in self.graph.get_grid_neighbors(node.node_id):
                if not neighbor.accessibility:
                    continue
                key = tuple(sorted([node.node_id, neighbor.node_id]))
                if key not in added:
                    added.add(key)
                    self.graph.add_edge(node.node_id, neighbor.node_id)

    # ── Step 2: Kruskal's MST ─────────────────────────────────────────────────

    def _kruskal(self):
        """
        Sort all edges by base_cost. Add cheapest edge that does not
        create a cycle (Union-Find) until all accessible nodes connected.
        """
        accessible = [n.node_id for n in self.graph.nodes.values() if n.accessibility]
        uf = UnionFind(accessible)
        mst = []
        for edge in sorted(self.graph.get_all_edges(), key=lambda e: e.base_cost):
            a, b = edge.node_a.node_id, edge.node_b.node_id
            if not self.graph.nodes[a].accessibility:
                continue
            if not self.graph.nodes[b].accessibility:
                continue
            if uf.union(a, b):
                mst.append(edge)
        return mst

    # ── Step 3: Safety requirement ────────────────────────────────────────────

    def _bfs_path_nodes(self, start_id, end_id, active_keys):
        """
        BFS over active_keys edges. Returns the list of node IDs on the
        shortest path from start to end, or [] if unreachable.
        """
        parent = {start_id: None}
        queue  = deque([start_id])
        while queue:
            cur = queue.popleft()
            if cur == end_id:
                break
            for edge in self.graph.adjacency[cur]:
                key = tuple(sorted([edge.node_a.node_id, edge.node_b.node_id]))
                if key not in active_keys:
                    continue
                nb = edge.other(cur)
                if nb.accessibility and nb.node_id not in parent:
                    parent[nb.node_id] = cur
                    queue.append(nb.node_id)

        if end_id not in parent:
            return []

        path, cur = [], end_id
        while cur is not None:
            path.append(cur)
            cur = parent[cur]
        path.reverse()
        return path

    def _bfs_reachable(self, start_id, end_id, active_keys):
        """BFS reachability check using only edges in active_keys."""
        visited = set()
        queue   = deque([start_id])
        while queue:
            cur = queue.popleft()
            if cur in visited:
                continue
            visited.add(cur)
            if cur == end_id:
                return True
            for edge in self.graph.adjacency[cur]:
                key = tuple(sorted([edge.node_a.node_id, edge.node_b.node_id]))
                if key not in active_keys:
                    continue
                nb = edge.other(cur)
                if nb.accessibility and nb.node_id not in visited:
                    queue.append(nb.node_id)
        return False

    def _has_two_independent_paths(self, h_id, d_id, active_keys):
        """
        Two edge-independent paths exist if removing any single edge
        still leaves hospital and depot connected.
        """
        for key in list(active_keys):
            if not self._bfs_reachable(h_id, d_id, active_keys - {key}):
                return False
        return True

    def _find_primary_pair(self):
        """Return the Hospital-Depot pair with shortest Manhattan distance."""
        hospitals = self.graph.get_nodes_by_type("Hospital")
        depots    = self.graph.get_nodes_by_type("AmbulanceDepot")
        if not hospitals or not depots:
            return None, None
        best_h, best_d, best_dist = None, None, float('inf')
        for h in hospitals:
            for d in depots:
                dist = abs(h.row - d.row) + abs(h.col - d.col)
                if dist < best_dist:
                    best_dist, best_h, best_d = dist, h, d
        return best_h, best_d

    def _force_safety_edge(self, h_id, d_id, mst_keys):
        """
        Guarantee a second independent path between hospital and depot.

        Strategy:
        1. Find the MST path from hospital to depot.
        2. For each consecutive triple (path[i], path[i+1], path[i+2]),
           check if path[i] and path[i+2] are grid-adjacent. If so,
           adding that edge creates a bypass around path[i+1], giving
           two independent paths.
        3. If no grid-adjacent triple exists, find any two nodes on the
           path that are grid-adjacent and not yet directly connected,
           and add that edge.
        4. Last resort: directly connect the hospital and depot if they
           are grid-adjacent, or connect them through their closest
           accessible neighbour.
        """
        path = self._bfs_path_nodes(h_id, d_id, mst_keys)
        if not path:
            return False

        # Try bypass: path[i] <-> path[i+2]
        for i in range(len(path) - 2):
            a_id   = path[i]
            b_id   = path[i + 2]
            a_node = self.graph.nodes[a_id]
            b_node = self.graph.nodes[b_id]
            if abs(a_node.row - b_node.row) + abs(a_node.col - b_node.col) == 1:
                new_edge = self.graph.add_edge(a_id, b_id)
                ck       = tuple(sorted([a_id, b_id]))
                if self._has_two_independent_paths(h_id, d_id, mst_keys | {ck}):
                    self.safety_edge = new_edge
                    return True
                self.graph.adjacency[a_id].remove(new_edge)
                self.graph.adjacency[b_id].remove(new_edge)

        # Try any two non-adjacent path nodes that are grid-adjacent
        for i in range(len(path)):
            for j in range(i + 2, len(path)):
                a_id   = path[i]
                b_id   = path[j]
                a_node = self.graph.nodes[a_id]
                b_node = self.graph.nodes[b_id]
                if abs(a_node.row - b_node.row) + abs(a_node.col - b_node.col) == 1:
                    existing_key = tuple(sorted([a_id, b_id]))
                    if existing_key in mst_keys:
                        continue
                    new_edge = self.graph.add_edge(a_id, b_id)
                    ck       = tuple(sorted([a_id, b_id]))
                    if self._has_two_independent_paths(h_id, d_id, mst_keys | {ck}):
                        self.safety_edge = new_edge
                        return True
                    self.graph.adjacency[a_id].remove(new_edge)
                    self.graph.adjacency[b_id].remove(new_edge)

        # Last resort: connect hospital directly to its nearest accessible
        # grid neighbour that is also on the path to the depot
        for nb in self.graph.get_grid_neighbors(h_id):
            if not nb.accessibility:
                continue
            existing_key = tuple(sorted([h_id, nb.node_id]))
            if existing_key in mst_keys:
                continue
            new_edge = self.graph.add_edge(h_id, nb.node_id)
            ck       = tuple(sorted([h_id, nb.node_id]))
            if self._has_two_independent_paths(h_id, d_id, mst_keys | {ck}):
                self.safety_edge = new_edge
                return True
            self.graph.adjacency[h_id].remove(new_edge)
            self.graph.adjacency[nb.node_id].remove(new_edge)

        return False

    # ── Step 4: Prune ─────────────────────────────────────────────────────────

    def _prune_to_mst(self):
        """Block every edge not in the MST (and not the safety edge)."""
        keep = {tuple(sorted([e.node_a.node_id, e.node_b.node_id])) for e in self.mst_edges}
        if self.safety_edge:
            keep.add(tuple(sorted([
                self.safety_edge.node_a.node_id,
                self.safety_edge.node_b.node_id
            ])))
        for edge in self.graph.get_all_edges():
            key = tuple(sorted([edge.node_a.node_id, edge.node_b.node_id]))
            if key not in keep:
                edge.is_blocked = True

    # ── Main Build ────────────────────────────────────────────────────────────

    def build(self):
        print("\nStarting road network builder (Kruskal's MST)...")

        for node in self.graph.nodes.values():
            if node.location_type is None:
                node.accessibility = False

        self._build_candidate_edges()
        print(f"  Candidate edges built: {len(self.graph.get_all_edges())}")

        self.mst_edges = self._kruskal()
        total_cost     = sum(e.base_cost for e in self.mst_edges)
        print(f"  MST complete: {len(self.mst_edges)} roads, total cost = {total_cost:.1f}")

        hospital, depot = self._find_primary_pair()
        if hospital is None or depot is None:
            print("  WARNING: No Hospital or Ambulance Depot found — safety check skipped")
        else:
            h_id, d_id = hospital.node_id, depot.node_id
            mst_keys   = {
                tuple(sorted([e.node_a.node_id, e.node_b.node_id]))
                for e in self.mst_edges
            }

            if self._has_two_independent_paths(h_id, d_id, mst_keys):
                print(f"  Safety check PASSED: two independent paths already exist between "
                      f"Hospital({hospital.row},{hospital.col}) "
                      f"and Depot({depot.row},{depot.col})")
            else:
                added = self._force_safety_edge(h_id, d_id, mst_keys)
                if added:
                    sa, sb = self.safety_edge.node_a, self.safety_edge.node_b
                    print(f"  Safety edge added: ({sa.row},{sa.col}) <-> ({sb.row},{sb.col}), "
                          f"cost = {self.safety_edge.base_cost}")
                    print(f"  Two independent paths guaranteed between "
                          f"Hospital({hospital.row},{hospital.col}) "
                          f"and Depot({depot.row},{depot.col})")
                else:
                    print("  WARNING: Safety edge could not be added — "
                          "no accessible grid-adjacent node pair found on hospital-depot path")

        self._prune_to_mst()
        active = [e for e in self.graph.get_all_edges() if not e.is_blocked]
        print(f"  Final road network: {len(active)} active roads")
        return self.mst_edges, self.safety_edge

    def print_road_network(self):
        print("\n=== Road Network ===")
        symbols = {
            "Hospital": "H", "School": "S", "Industrial": "I",
            "PowerPlant": "P", "AmbulanceDepot": "A",
            "Residential": ".", None: " "
        }
        for row in range(self.graph.grid_size):
            line = ""
            for col in range(self.graph.grid_size):
                node  = self.graph.get_node(row, col)
                line += symbols.get(node.location_type, "?")
                if col < self.graph.grid_size - 1:
                    right = self.graph.get_node(row, col + 1)
                    connected = any(
                        not e.is_blocked
                        and e.other(node.node_id).node_id == right.node_id
                        for e in self.graph.adjacency[node.node_id]
                    )
                    line += "-" if connected else " "
            print(line)
        active_cost = sum(
            e.base_cost for e in self.graph.get_all_edges() if not e.is_blocked
        )
        print(f"\nTotal active road cost: {active_cost:.1f}")


if __name__ == "__main__":
    graph = CityGraph()

    solver = CSPLayoutSolver(graph)
    solver.solve()

    builder = MSTRoadBuilder(graph)
    builder.build()
    builder.print_road_network()
    graph.summary()