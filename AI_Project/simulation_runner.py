# simulation_runner.py
#
# This file runs the full 20-step simulation from Challenge 4.
# It is called from the GUI when the user clicks "Run Simulation".
#
# What it does:
#   1. Picks random roads to block/flood at random steps during the simulation
#   2. Runs 20 steps -- at each step the ambulance moves one node
#   3. When a road blocks, A* replans from current position automatically
#   4. Returns the event log so the GUI can display it live
#
# How random blocking works:
#   - We look at all active edges in the graph
#   - Pick between 3 and 6 of them randomly
#   - Assign each one a random step between step 3 and step 17
#   - Half are marked as "block" (fire), half as "flood" (water)
#   - This guarantees the ambulance will have to replan multiple times
#     so path-changing is clearly visible in the GUI

import random
from challenge4 import (
    astar, is_path_valid, get_team_start,
    get_civilians, order_civilians, log_event
)


# =============================================================================
# RANDOM BLOCK EVENT GENERATOR
# =============================================================================

def generate_random_block_events(graph, num_events=None, num_steps=20):
    """
    Randomly selects roads to block or flood during the simulation.

    Parameters
    ----------
    graph      : CityGraph -- the shared city graph (after Challenge 2)
    num_events : int or None -- how many roads to block total.
                 If None, picks a random number between 3 and 6.
    num_steps  : int -- total simulation steps (so events fit within it)

    Returns
    -------
    block_events : dict { step: (node_id_a, node_id_b, event_type) }
                   event_type is "block" or "flood"

    Notes
    -----
    Events are spread across steps 3 to num_steps-3 so the ambulance
    has time to start moving before the first block and time to finish
    after the last one.
    """
    if num_events is None:
        num_events = random.randint(3, 6)

    # Collect all active (non-blocked) edges
    seen = set()
    active_edges = []
    for nid, edges in graph.adjacency.items():
        for edge in edges:
            a = edge.node_a.node_id
            b = edge.node_b.node_id
            key = (min(a, b), max(a, b))
            if key not in seen and not edge.is_blocked:
                seen.add(key)
                active_edges.append((a, b))

    if not active_edges:
        return {}

    # Pick random edges (no duplicates)
    num_events  = min(num_events, len(active_edges))
    chosen      = random.sample(active_edges, num_events)

    # Spread events across the simulation timeline
    # Avoid steps 1-2 (too early) and last 2 steps (too late to matter)
    earliest = 3
    latest   = max(earliest + 1, num_steps - 3)
    steps    = sorted(random.sample(range(earliest, latest + 1), num_events))

    # Alternate between block and flood so both types are demonstrated
    event_types = []
    for i in range(num_events):
        event_types.append("flood" if i % 2 == 0 else "block")
    random.shuffle(event_types)

    block_events = {}
    for i, step in enumerate(steps):
        a, b     = chosen[i]
        etype    = event_types[i]
        block_events[step] = (a, b, etype)

    return block_events


# =============================================================================
# MAIN SIMULATION RUNNER
# =============================================================================

def run_simulation(graph, ambulances,
                   num_steps=20,
                   max_civilians=8,
                   on_step=None,
                   on_block=None,
                   on_rescue=None,
                   on_replan=None):
    """
    Runs the 20-step emergency routing simulation with random road blocks.

    This function is designed to be called from the GUI. It accepts
    optional callback functions so the GUI can update in real time
    as each event happens.

    Parameters
    ----------
    graph         : CityGraph -- shared city graph
    ambulances    : list of node IDs where ambulances are placed (from GA)
    num_steps     : int -- number of simulation steps to run (default 20)
    max_civilians : int or None -- max civilians to rescue.
                    None = rescue all Residential nodes.
    on_step       : callable(step, current_pos, path, log_entry)
                    Called every step so GUI can redraw.
    on_block      : callable(step, node_a, node_b, event_type, log_entry)
                    Called when a road is blocked or flooded.
    on_rescue     : callable(step, node_id, total_rescued, log_entry)
                    Called when a civilian is rescued.
    on_replan     : callable(step, new_path, log_entry)
                    Called when A* replans a route.

    Returns
    -------
    result : dict with keys:
        "event_log"    : list of strings (full log)
        "rescued"      : list of rescued node IDs
        "total_cost"   : float
        "replan_count" : int
        "block_events" : dict of what was blocked at what step
    """
    event_log = []

    # ------------------------------------------------------------------
    # SETUP
    # ------------------------------------------------------------------

    depot = get_team_start(graph)
    if depot is None:
        log_event(0, "ERROR: No Ambulance Depot found.", event_log)
        return _result(event_log, [], 0.0, 0, {})

    all_civilians = get_civilians(graph)
    if not all_civilians:
        log_event(0, "ERROR: No Residential nodes found.", event_log)
        return _result(event_log, [], 0.0, 0, {})

    if max_civilians is not None:
        all_civilians = all_civilians[:max_civilians]

    civilian_order = order_civilians(graph, depot.node_id, all_civilians)

    log_event(0, f"SIMULATION START", event_log)
    log_event(0, f"Depot: Node {depot.node_id} ({depot.row},{depot.col})", event_log)
    log_event(0, f"Civilians to rescue: {len(civilian_order)}", event_log)

    # Generate random block/flood events
    block_events = generate_random_block_events(graph, num_steps=num_steps)
    log_event(0, f"Random road events planned: {len(block_events)}", event_log)
    for step, (a, b, etype) in sorted(block_events.items()):
        log_event(0, f"  Step {step}: {etype} road {a}<->{b}", event_log)

    # State
    current_pos    = depot.node_id
    civilian_queue = list(civilian_order)
    rescued        = []
    total_cost     = 0.0
    replan_count   = 0
    path_index     = 0

    # Find nearest ambulance to start from
    # (the ambulance closest to first civilian starts moving)
    best_amb  = depot.node_id
    best_dist = float('inf')
    for amb in ambulances:
        if civilian_queue:
            from challenge4 import manhattan_distance
            d = manhattan_distance(graph, amb, civilian_queue[0])
            if d < best_dist:
                best_dist = d
                best_amb  = amb
    current_pos = best_amb

    # Plan first route
    current_path = []
    if civilian_queue:
        current_path, _ = astar(graph, current_pos, civilian_queue[0])
        if current_path is None:
            log_event(0, f"WARNING: No initial path to node {civilian_queue[0]}.", event_log)
            current_path = []
        else:
            log_event(0, f"First route: {current_pos} -> {civilian_queue[0]} "
                         f"({len(current_path)} steps)", event_log)

    # Track which ambulance is moving (for GUI to update icon)
    active_ambulance = best_amb

    # ------------------------------------------------------------------
    # 20-STEP LOOP
    # ------------------------------------------------------------------

    for step in range(1, num_steps + 1):

        entry = f"Step {step}: Ambulance at node {current_pos}"
        log_event(step, entry, event_log)

        if on_step:
            on_step(step, current_pos, current_path, event_log[-1])

        # ---- ROAD EVENT AT THIS STEP ----
        if step in block_events:
            a, b, etype = block_events[step]
            success = graph.block_road(a, b)

            if success:
                msg = f"{'FLOOD' if etype == 'flood' else 'BLOCK'}: road {a}<->{b}"
                log_event(step, msg, event_log)

                if on_block:
                    on_block(step, a, b, etype, event_log[-1])

                # Check if active path is now broken
                if current_path and not is_path_valid(graph, current_path):
                    log_event(step, "Path broken! Replanning with A*...", event_log)

                    if civilian_queue:
                        new_path, _ = astar(graph, current_pos, civilian_queue[0])
                        replan_count += 1

                        if new_path is None:
                            log_event(step, "No alternative path found.", event_log)
                            current_path = []
                        else:
                            current_path = new_path
                            path_index   = 0
                            msg2 = f"Replanned! New path length: {len(new_path)}"
                            log_event(step, msg2, event_log)
                            if on_replan:
                                on_replan(step, new_path, event_log[-1])

        # ---- MOVE ONE STEP ----
        if not current_path or path_index + 1 >= len(current_path):
            # Reached end of path or no path
            if civilian_queue and current_pos == civilian_queue[0]:
                # Just arrived at target -- rescue handled below
                pass
            elif civilian_queue:
                # No path left but civilians remain -- try replanning
                new_path, _ = astar(graph, current_pos, civilian_queue[0])
                replan_count += 1
                if new_path:
                    current_path = new_path
                    path_index   = 0
                    log_event(step, f"Re-routed to node {civilian_queue[0]}", event_log)
                else:
                    log_event(step, f"Cannot reach node {civilian_queue[0]}", event_log)
            else:
                log_event(step, "All civilians rescued. Mission complete!", event_log)
                break
        else:
            # Move to next node in path
            next_id   = current_path[path_index + 1]
            cost      = 0.0
            road_open = False

            for edge in graph.adjacency[current_pos]:
                if edge.other(current_pos).node_id == next_id:
                    if not edge.is_blocked:
                        road_open = True
                        cost = edge.effective_cost()
                    break

            if road_open:
                old_pos     = current_pos
                current_pos = next_id
                path_index += 1
                total_cost += cost

                # Update ambulance position in list for GUI
                if active_ambulance in ambulances:
                    ambulances[ambulances.index(active_ambulance)] = current_pos
                active_ambulance = current_pos

                log_event(step, f"Moved {old_pos} -> {current_pos} "
                               f"(cost={cost:.2f})", event_log)
            else:
                # Road closed mid-move
                log_event(step, f"Road to {next_id} closed. Replanning...", event_log)
                if civilian_queue:
                    new_path, _ = astar(graph, current_pos, civilian_queue[0])
                    replan_count += 1
                    if new_path:
                        current_path = new_path
                        path_index   = 0
                        log_event(step, f"Replanned to {civilian_queue[0]}", event_log)
                        if on_replan:
                            on_replan(step, new_path, event_log[-1])

        # ---- CHECK RESCUE ----
        if civilian_queue and current_pos == civilian_queue[0]:
            rescued_node = civilian_queue.pop(0)
            rescued.append(rescued_node)
            msg = f"*** RESCUED node {rescued_node}! Total: {len(rescued)} ***"
            log_event(step, msg, event_log)

            if on_rescue:
                on_rescue(step, rescued_node, len(rescued), event_log[-1])

            # Plan route to next civilian
            if civilian_queue:
                new_path, _ = astar(graph, current_pos, civilian_queue[0])
                if new_path:
                    current_path = new_path
                    path_index   = 0
                    log_event(step, f"Next target: node {civilian_queue[0]}", event_log)
                else:
                    log_event(step, f"No path to next civilian {civilian_queue[0]}", event_log)
                    current_path = []

    # ------------------------------------------------------------------
    # SUMMARY
    # ------------------------------------------------------------------

    log_event(num_steps, "=== SIMULATION COMPLETE ===", event_log)
    log_event(num_steps, f"Rescued: {len(rescued)} / {len(civilian_order)}", event_log)
    log_event(num_steps, f"Total cost: {total_cost:.2f}", event_log)
    log_event(num_steps, f"A* replanned: {replan_count} times", event_log)

    return _result(event_log, rescued, total_cost, replan_count, block_events)


def _result(event_log, rescued, total_cost, replan_count, block_events):
    return {
        "event_log"    : event_log,
        "rescued"      : rescued,
        "total_cost"   : total_cost,
        "replan_count" : replan_count,
        "block_events" : block_events,
    }
