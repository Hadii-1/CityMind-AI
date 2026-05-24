
import random
import heapq
from city_graph import CityGraph
from challenge1_csp import CSPLayoutSolver
from challenge2_mst import MSTRoadBuilder


POPULATION_SIZE   = 60    
NUM_GENERATIONS   = 150   
MUTATION_RATE     = 0.15  
ELITE_COUNT       = 5     
TOURNAMENT_SIZE   = 4     
NUM_AMBULANCES    = 3     



def build_distance_cache(graph, ambulance_candidates, citizen_nodes):
    cache = {}
    for amb_node in ambulance_candidates:
        cache[amb_node.node_id] = dijkstra_all_costs(graph, amb_node.node_id)
    return cache


def dijkstra_all_costs(graph, start_id):
    distances = {start_id: 0.0}
    heap = [(0.0, start_id)]

    while heap:
        current_cost, current_id = heapq.heappop(heap)
        if current_cost > distances.get(current_id, float('inf')):
            continue

        for neighbor, edge_cost in graph.get_neighbors(current_id):
            new_cost = current_cost + edge_cost
            if new_cost < distances.get(neighbor.node_id, float('inf')):
                distances[neighbor.node_id] = new_cost
                heapq.heappush(heap, (new_cost, neighbor.node_id))

    return distances


def fitness(chromosome, citizen_nodes, distance_cache):
    worst_case = 0

    for citizen in citizen_nodes:
        cid = citizen.node_id
        best = float('inf')

        for amb_id in chromosome:
            dist_map = distance_cache.get(amb_id, {})
            d = dist_map.get(cid, float('inf'))
            if d < best:
                best = d

        if best == float('inf'):
            return float('inf')   

        if best > worst_case:
            worst_case = best

    return worst_case


def generate_population(candidates, size):
    population = []
    candidate_ids = [n.node_id for n in candidates]

    for _ in range(size):
        chromosome = random.sample(candidate_ids, NUM_AMBULANCES)
        population.append(chromosome)

    return population

def tournament_selection(population, fitness_scores):
    contestants = random.sample(range(len(population)), TOURNAMENT_SIZE)
    best_idx = min(contestants, key=lambda i: fitness_scores[i])
    return population[best_idx]


def crossover(parent_a, parent_b, candidate_ids):

    split = random.randint(1, NUM_AMBULANCES - 1)
    child = parent_a[:split] + parent_b[split:]

    # Fix duplicates
    seen = set()
    duplicates = []
    for i, gene in enumerate(child):
        if gene in seen:
            duplicates.append(i)
        else:
            seen.add(gene)

    if duplicates:
        unused = [nid for nid in candidate_ids if nid not in seen]
        random.shuffle(unused)
        for idx in duplicates:
            if unused:
                child[idx] = unused.pop()
            else:
                child[idx] = random.choice(candidate_ids)

    return child

def mutate(chromosome, candidate_ids):

    mutated = chromosome[:]
    for i in range(NUM_AMBULANCES):
        if random.random() < MUTATION_RATE:
            choices = [nid for nid in candidate_ids if nid not in mutated]
            if choices:
                mutated[i] = random.choice(choices)
    return mutated


def run_ga(graph):

    citizen_nodes = graph.get_nodes_by_type("Residential")
    if not citizen_nodes:
        print("WARNING: No Residential nodes found. Run Challenge 1 first.")
        return None, float('inf')

    ambulance_candidates = [
        n for n in graph.nodes.values()
        if n.accessibility
        and n.location_type is not None
        and len(graph.get_neighbors(n.node_id)) > 0
    ]

    if len(ambulance_candidates) < NUM_AMBULANCES:
        print("ERROR: Not enough accessible nodes to place ambulances.")
        return None, float('inf')

    candidate_ids = [n.node_id for n in ambulance_candidates]

    print(f"\nStarting GA Ambulance Placement...")
    print(f"  Citizens (Residential nodes): {len(citizen_nodes)}")
    print(f"  Valid placement nodes: {len(ambulance_candidates)}")
    print(f"  Population size: {POPULATION_SIZE}")
    print(f"  Generations: {NUM_GENERATIONS}")

    print("  Pre-computing weighted distances (this takes a moment)...")
    distance_cache = build_distance_cache(graph, ambulance_candidates, citizen_nodes)
    print("  Distance cache ready.")
    population = generate_population(ambulance_candidates, POPULATION_SIZE)

    best_chromosome = None
    best_fitness    = float('inf')

    for generation in range(NUM_GENERATIONS):

        # Score every chromosome
        fitness_scores = [
            fitness(chrom, citizen_nodes, distance_cache)
            for chrom in population
        ]

        # Track overall best
        gen_best_idx   = min(range(len(population)), key=lambda i: fitness_scores[i])
        gen_best_score = fitness_scores[gen_best_idx]

        if gen_best_score < best_fitness:
            best_fitness    = gen_best_score
            best_chromosome = population[gen_best_idx][:]

        # Print progress every 25 generations
        if generation % 25 == 0 or generation == NUM_GENERATIONS - 1:
            avg = sum(s for s in fitness_scores if s != float('inf')) / max(1, len(fitness_scores))
            print(f"  Gen {generation:>4}: best={best_fitness}, avg={avg:.1f}")

    
        sorted_indices = sorted(range(len(population)), key=lambda i: fitness_scores[i])
        new_population = [population[i][:] for i in sorted_indices[:ELITE_COUNT]]

    
        while len(new_population) < POPULATION_SIZE:
            parent_a = tournament_selection(population, fitness_scores)
            parent_b = tournament_selection(population, fitness_scores)
            child    = crossover(parent_a, parent_b, candidate_ids)
            child    = mutate(child, candidate_ids)
            new_population.append(child)

        population = new_population

    return best_chromosome, best_fitness, distance_cache



def print_placement_result(graph, best_chromosome, best_fitness):
    print("\n=== Ambulance Placement Result ===")

    if best_chromosome is None:
        print("No valid placement found.")
        return

    print(f"Worst-case weighted response cost: {best_fitness:.2f}")
    print(f"Ambulance positions:")
    for i, node_id in enumerate(best_chromosome):
        node = graph.nodes[node_id]
        print(f"  Ambulance {i+1}: Node {node_id} at ({node.row},{node.col}) "
              f"— type: {node.location_type}")

    # Grid display
    amb_positions = set(best_chromosome)
    symbols = {
        "Hospital": "H", "School": "S", "Industrial": "I",
        "PowerPlant": "P", "AmbulanceDepot": "A",
        "Residential": ".", None: " "
    }

    print("\n=== City Grid with Ambulances (@) ===")
    for row in range(graph.grid_size):
        line = ""
        for col in range(graph.grid_size):
            node = graph.get_node(row, col)
            if node.node_id in amb_positions:
                line += "@ "
            else:
                line += symbols.get(node.location_type, "?") + " "
        print(line)

    print("\nH=Hospital  S=School  I=Industrial  P=PowerPlant")
    print("A=AmbulanceDepot  .=Residential  @=Ambulance  ' '=Unassigned")



def print_coverage_stats(graph, best_chromosome, citizen_nodes, distance_cache):

    print("\n=== Coverage Statistics ===")

    thresholds = [3, 5, 8, 10]
    total_citizens = len(citizen_nodes)

    for t in thresholds:
        covered = 0
        for citizen in citizen_nodes:
            cid = citizen.node_id
            nearest = min(
                distance_cache.get(amb_id, {}).get(cid, float('inf'))
                for amb_id in best_chromosome
            )
            if nearest <= t:
                covered += 1
        pct = (covered / total_citizens * 100) if total_citizens > 0 else 0
        print(f"  Within {t:>2} hops: {covered}/{total_citizens} citizens ({pct:.1f}%)")


# ── Entry Point ────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    # Step 1: Build the shared graph
    graph = CityGraph()

    # Step 2: Run Challenge 1 (CSP layout)
    solver = CSPLayoutSolver(graph)
    solver.solve()
    solver.print_grid()

    # Step 3: Run Challenge 2 (MST roads)
    builder = MSTRoadBuilder(graph)
    builder.build()

    # Step 4: Run Challenge 3 (GA ambulance placement)
    best_chromosome, best_fitness,distance_cache  = run_ga(graph)

    # Step 5: Show results
    print_placement_result(graph, best_chromosome, best_fitness)

    # Step 6: Coverage breakdown
    if best_chromosome:
        citizen_nodes = graph.get_nodes_by_type("Residential")
        ambulance_candidates = [
            n for n in graph.nodes.values()
            if n.accessibility and n.location_type is not None
            and len(graph.get_neighbors(n.node_id)) > 0
        ]
        # distance_cache = build_distance_cache(graph, ambulance_candidates, citizen_nodes)
        print_coverage_stats(graph, best_chromosome, citizen_nodes, distance_cache)