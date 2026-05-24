

import heapq
from city_graph import CityGraph
from challenge1_csp import CSPLayoutSolver
from challenge2_mst import MSTRoadBuilder
from challenge3_ga import run_ga

def manhattan_distance(graph, node_id, goal_id):

    node = graph.nodes[node_id]
    goal = graph.nodes[goal_id]

    return 0.8 * (abs(node.row - goal.row) + abs(node.col - goal.col))

def astar(graph, start_id, goal_id):

    
    if start_id == goal_id:
        return [start_id], 0.0

    
    h_start = manhattan_distance(graph, start_id, goal_id)


    open_list = []
    heapq.heappush(open_list, (h_start, 0.0, start_id, [start_id]))


    closed_set = set()
    best_g = {start_id: 0.0}

    while open_list:
        f_score, g_score, current_id, path = heapq.heappop(open_list)

    
        if current_id in closed_set:
            continue
        closed_set.add(current_id)

  
        if current_id == goal_id:
            return path, g_score

        # Expand neighbors
        for neighbor, edge_cost in graph.get_neighbors(current_id):
            neighbor_id = neighbor.node_id

            if neighbor_id in closed_set:
                continue

            # Calculate new g score
            new_g = g_score + edge_cost
            if new_g < best_g.get(neighbor_id, float('inf')):
                best_g[neighbor_id] = new_g

                h = manhattan_distance(graph, neighbor_id, goal_id)
                new_f = new_g + h
                new_path = path + [neighbor_id]

                heapq.heappush(open_list, (new_f, new_g, neighbor_id, new_path))

    
    return None, float('inf')


def is_path_valid(graph, path):
    if path is None or len(path) < 2:
        return True

    for i in range(len(path) - 1):
        current_id = path[i]
        next_id    = path[i + 1]

       
        road_found = False
        for edge in graph.adjacency[current_id]:
            if edge.other(current_id).node_id == next_id:
                if edge.is_blocked:
                    return False    # road exists but is blocked
                road_found = True
                break

        if not road_found:
            return False    # no road between these nodes at all

    return True


def get_team_start(graph):
    depots = graph.get_nodes_by_type("AmbulanceDepot")
    if not depots:
        return None
    return depots[0]


def get_civilians(graph):

    return graph.get_nodes_by_type("Residential")


def order_civilians(graph, start_id, civilians):

    if not civilians:
        return []

    unvisited = list(civilians)
    ordered   = []
    current   = start_id

    while unvisited:
        # Find the nearest unvisited civilian by Manhattan distance
        nearest = min(
            unvisited,
            key=lambda c: manhattan_distance(graph, current, c.node_id)
        )
        ordered.append(nearest.node_id)
        current = nearest.node_id
        unvisited.remove(nearest)

    return ordered


def log_event(step, message, event_log):
    entry = f"[Step {step:>3}] {message}"
    event_log.append(entry)




def simulate(graph, num_steps=20, block_events=None, max_civilians=None):
    if block_events is None:
        block_events = {}

    event_log = []


    start_node = get_team_start(graph)
    if start_node is None:
        log_event(0, "ERROR: No Ambulance Depot found. Run Challenge 1 first.", event_log)
        return event_log

    all_civilians = get_civilians(graph)
    if not all_civilians:
        log_event(0, "ERROR: No Residential nodes found. Run Challenge 1 first.", event_log)
        return event_log
    if max_civilians is not None:
        all_civilians = all_civilians[:max_civilians]

    # Order civilians by nearest-neighbor from the depot
    civilian_order = order_civilians(graph, start_node.node_id, all_civilians)

    log_event(0, f"Team starts at Depot Node {start_node.node_id} "
                 f"({start_node.row},{start_node.col})", event_log)
    log_event(0, f"Civilians to rescue: {len(civilian_order)}", event_log)
    log_event(0, f"Visit order: {civilian_order}", event_log)

   

    current_position  = start_node.node_id   
    current_path      = []                   
    path_index        = 0                    
    civilian_queue    = list(civilian_order) 
    rescued           = []                   
    total_cost        = 0.0                  
    replanning_count  = 0                    

    
    if civilian_queue:
        next_target = civilian_queue[0]
        current_path, path_cost = astar(graph, current_position, next_target)

        if current_path is None:
            log_event(0, f"WARNING: No path to first civilian {next_target}. "
                         f"Will retry later.", event_log)
            current_path = []
        else:
            log_event(0, f"Initial route planned to Node {next_target}: "
                         f"{current_path} (cost={path_cost:.2f})", event_log)

        path_index = 0

    

    for step in range(1, num_steps + 1):

        log_event(step, f"Team at Node {current_position} "
                        f"({graph.nodes[current_position].row},"
                        f"{graph.nodes[current_position].col}) "
                        f"-- type: {graph.nodes[current_position].location_type}",
                  event_log)

        

        if step in block_events:
            blocked_a, blocked_b = block_events[step]

            # Only block if the road actually exists
            success = graph.block_road(blocked_a, blocked_b)

            if success:
                log_event(step, f"ROAD BLOCKED: Node {blocked_a} <-> Node {blocked_b} "
                                f"(flood/accident)", event_log)

                
                if not is_path_valid(graph, current_path):
                    log_event(step, "Current path is now invalid -- replanning with A*",
                              event_log)

                    if civilian_queue:
                        next_target = civilian_queue[0]
                        new_path, new_cost = astar(graph, current_position, next_target)
                        replanning_count += 1

                        if new_path is None:
                            log_event(step, f"WARNING: No path found to Node {next_target} "
                                            f"after block. Civilian unreachable for now.",
                                      event_log)
                            current_path = []
                            path_index   = 0
                        else:
                            current_path = new_path
                            path_index   = 0
                            log_event(step, f"New route to Node {next_target}: "
                                            f"{current_path} (cost={new_cost:.2f})",
                                      event_log)
            else:
                log_event(step, f"Block event at step {step}: road between "
                                f"Node {blocked_a} and Node {blocked_b} not found.",
                          event_log)

   

        if current_path and path_index + 1 < len(current_path):
            next_node_id = current_path[path_index + 1]
            road_open = False
            move_cost = 0.0
            for edge in graph.adjacency[current_position]:
                if edge.other(current_position).node_id == next_node_id:
                    if not edge.is_blocked:
                        road_open = True
                        move_cost = edge.effective_cost()
                    break

            if road_open:
                # Move to next node
                current_position  = next_node_id
                path_index       += 1
                total_cost       += move_cost

                log_event(step, f"Moved to Node {current_position} "
                                f"(road cost={move_cost:.2f}, "
                                f"total cost={total_cost:.2f})", event_log)

                # Check if we reached the current target civilian
                if civilian_queue and current_position == civilian_queue[0]:
                    rescued_node = civilian_queue.pop(0)
                    rescued.append(rescued_node)

                    log_event(step, f"*** CIVILIAN RESCUED at Node {rescued_node} "
                                    f"({graph.nodes[rescued_node].row},"
                                    f"{graph.nodes[rescued_node].col}) ***", event_log)
                    log_event(step, f"Total rescued: {len(rescued)}, "
                                    f"Remaining: {len(civilian_queue)}", event_log)
                    
                    if civilian_queue:
                        next_target = civilian_queue[0]
                        current_path, path_cost = astar(graph, current_position, next_target)
                        path_index = 0

                        if current_path is None:
                            log_event(step, f"WARNING: No path to next civilian "
                                            f"Node {next_target}.", event_log)
                            current_path = []
                        else:
                            log_event(step, f"Route planned to next civilian "
                                            f"Node {next_target}: "
                                            f"{current_path} (cost={path_cost:.2f})",
                                      event_log)
                    else:
                        log_event(step, "All assigned civilians rescued!", event_log)
                        current_path = []

            else:

                log_event(step, f"Cannot move -- road to Node {next_node_id} "
                                f"is blocked. Replanning...", event_log)

                if civilian_queue:
                    next_target  = civilian_queue[0]
                    current_path, path_cost = astar(graph, current_position, next_target)
                    path_index   = 0
                    replanning_count += 1

                    if current_path is None:
                        log_event(step, f"WARNING: No path to Node {next_target}.",
                                  event_log)
                        current_path = []
                    else:
                        log_event(step, f"Replanned route: {current_path} "
                                        f"(cost={path_cost:.2f})", event_log)

        elif not civilian_queue:
            # All civilians rescued -- nothing left to do
            log_event(step, "Mission complete -- no more civilians to rescue.", event_log)

        else:
            # Path is empty but civilians remain -- try replanning
            if civilian_queue:
                next_target = civilian_queue[0]
                log_event(step, f"No active path -- attempting to plan route "
                                f"to Node {next_target}", event_log)

                current_path, path_cost = astar(graph, current_position, next_target)
                path_index = 0
                replanning_count += 1

                if current_path is None:
                    log_event(step, f"WARNING: Still no path to Node {next_target}.",
                              event_log)
                    current_path = []
                else:
                    log_event(step, f"Route found: {current_path} "
                                    f"(cost={path_cost:.2f})", event_log)

    log_event(num_steps, "=== SIMULATION COMPLETE ===", event_log)
    log_event(num_steps, f"Civilians rescued   : {len(rescued)} / {len(civilian_order)}",
              event_log)
    log_event(num_steps, f"Rescued nodes       : {rescued}", event_log)
    log_event(num_steps, f"Total travel cost   : {total_cost:.2f}", event_log)
    log_event(num_steps, f"Times A* replanned  : {replanning_count}", event_log)

    return event_log



def print_simulation_log(event_log):

    print("\n=== Emergency Routing Simulation Log ===\n")
    for entry in event_log:
        print(entry)
    print()


def print_path_on_grid(graph, path, blocked_roads=None):

    if path is None:
        print("No path to display.")
        return

    path_set    = set(path)
    blocked_set = set(blocked_roads) if blocked_roads else set()

    symbols = {
        "Hospital"       : "H",
        "School"         : "S",
        "Industrial"     : "I",
        "PowerPlant"     : "P",
        "AmbulanceDepot" : "A",
        "Residential"    : ".",
        None             : " "
    }

    print("\n=== A* Path on City Grid (path = *) ===")
    for row in range(graph.grid_size):
        line = ""
        for col in range(graph.grid_size):
            node = graph.get_node(row, col)
            if node.node_id in path_set:
                line += "* "
            elif node.node_id in blocked_set:
                line += "X "
            else:
                line += symbols.get(node.location_type, "?") + " "
        print(line)

    print("H=Hospital  S=School  I=Industrial  P=PowerPlant")
    print("A=AmbulanceDepot  .=Residential  *=Path  X=Blocked")




if __name__ == "__main__":

    
    graph = CityGraph()

   
    print("Running Challenge 1 (CSP Layout)...")
    solver = CSPLayoutSolver(graph)
    solver.solve()

   
    print("\nRunning Challenge 2 (MST Roads)...")
    builder = MSTRoadBuilder(graph)
    builder.build()


    print("\nRunning Challenge 3 (GA Ambulance Placement)...")
    best_chromosome, best_fitness, distance_cache = run_ga(graph)
    if best_chromosome:
        print(f"Ambulances placed at nodes: {best_chromosome}")
        print(f"Worst-case response time: {best_fitness} hops")
    print("\nRunning Challenge 4 (A* Emergency Routing Simulation)...")

    block_events = {
        5 : (16, 17),   
        10: (45, 46),   
        15: (90, 91),
    }


    event_log = simulate(
        graph,
        num_steps=20,
        block_events=block_events,
        max_civilians=5
    )


    print_simulation_log(event_log)

  
    depot = get_team_start(graph)
    civilians = get_civilians(graph)
    if depot and civilians:
        example_path, example_cost = astar(graph, depot.node_id, civilians[0].node_id)
        print(f"\nExample A* path from Depot to first civilian:")
        print(f"Path: {example_path}")
        print(f"Cost: {example_cost:.2f}")
        print_path_on_grid(graph, example_path)