

import pygame
import sys
import os
import time
import random
import numpy as np
from PIL import Image

from city_graph import CityGraph
from challenge1_csp import CSPLayoutSolver
from challenge2_mst import MSTRoadBuilder
from challenge3_ga import run_ga
from challenge5 import run_challenge5
from challenge4 import astar, is_path_valid, manhattan_distance
from simulation_runner import run_simulation


GRID_N       = 10         
UI_W         = 290        
STATUS_H     = 32         
MIN_CELL     = 40         
FPS          = 30

# Road line drawing
ROAD_COLOR       = (160, 155, 145)  
ROAD_WIDTH       = 6                
PATH_COLOR       = (255, 210,  40)  
PATH_WIDTH       = 8
BLOCKED_COLOR    = (210,  40,  40)  
FLOOD_COLOR      = ( 40, 120, 220)   

# Colors
C_BG         = ( 58, 110,  55)  
C_UI         = ( 20,  20,  32)
C_UI_BDR     = ( 55,  55,  80)
C_STATUS     = ( 12,  12,  22)
C_WHITE      = (255, 255, 255)
C_DIM        = (120, 120, 150)
C_YELLOW     = (255, 210,  50)
C_RED        = (255,  70,  70)
C_GREEN      = ( 70, 210,  95)
C_BLUE       = ( 70, 155, 255)
C_ORANGE     = (255, 145,  40)
C_BTN        = ( 38,  38,  58)
C_BTN_HVR   = ( 58,  58,  88)
C_BTN_ON    = ( 25, 120, 195)
C_BTN_RED   = (145,  30,  30)
C_BTN_GRN   = ( 30, 115,  50)
C_BTN_BDR   = ( 75,  75, 108)

# Sprite scale factor: how much of the cell each building takes
BUILD_FRAC   = 0.82    # buildings fill 82% of cell
AMB_FRAC     = 0.78    # ambulance fills 78% of cell
POLICE_FRAC  = 0.38    # police icon fills 38% of cell
FIRE_FRAC    = 0.50    # fire icon fills 50% of cell


def pil_to_pygame(pil_img):
    raw  = pil_img.tobytes()
    surf = pygame.image.fromstring(raw, pil_img.size, "RGBA")
    return surf.convert_alpha()


def load_sprites(folder):
    sprites = {}
    if not os.path.isdir(folder):
        print(f"Sprite folder not found: {folder}")
        return sprites

    for fname in sorted(os.listdir(folder)):
        if not fname.lower().endswith(".png"):
            continue

        base = fname[:-4]
        # Strip numeric prefix if present (e.g. "123456_house" -> "house")
        if "_" in base:
            parts = base.split("_")
            if parts[0].isdigit():
                base = "_".join(parts[1:])
        key = base

        try:
            pil = Image.open(os.path.join(folder, fname)).convert("RGBA")
            arr = np.array(pil, dtype=np.uint8)
            # Any pixel with R<25, G<25, B<25 = black background -> transparent
            mask = (arr[:,:,0] < 25) & (arr[:,:,1] < 25) & (arr[:,:,2] < 25)
            arr[mask, 3] = 0
            sprites[key] = pil_to_pygame(Image.fromarray(arr, "RGBA"))
            print(f"  Sprite loaded: {key}")
        except Exception as e:
            print(f"  Failed to load {fname}: {e}")

    return sprites


class Button:
    def __init__(self, rect, label, base_col=None):
        self.rect    = pygame.Rect(rect)
        self.label   = label
        self.base    = base_col or C_BTN
        self.active  = False
        self.hovered = False

    def draw(self, surf, font):
        col = C_BTN_ON if self.active else (C_BTN_HVR if self.hovered else self.base)
        pygame.draw.rect(surf, col,      self.rect, border_radius=7)
        pygame.draw.rect(surf, C_BTN_BDR, self.rect, 1, border_radius=7)
        t = font.render(self.label, True, C_WHITE)
        surf.blit(t, (
            self.rect.centerx - t.get_width()  // 2,
            self.rect.centery - t.get_height() // 2
        ))

    def update(self, pos):
        self.hovered = self.rect.collidepoint(pos)

    def hit(self, pos):
        return self.rect.collidepoint(pos)


class CityMindGUI:

    def __init__(self, sprite_folder="."):
        pygame.init()
        # Background music
        pygame.mixer.init()
        try:
            pygame.mixer.music.load(os.path.join(sprite_folder, "Sound.mp3"))
            pygame.mixer.music.set_volume(0.9)
            pygame.mixer.music.play(-1)   # -1 = loop forever
        except Exception as e:
            print(f"Could not load background music: {e}")

        # Start in a sensible window size that fits most screens
        self.screen = pygame.display.set_mode((1280, 860), pygame.RESIZABLE)
        pygame.display.set_caption("CityMind - Urban Intelligence System")
        self.clock  = pygame.time.Clock()
        self.fullscreen = False

        self.fn_sm = pygame.font.SysFont("Consolas", 11)
        self.fn_md = pygame.font.SysFont("Consolas", 13)
        self.fn_lg = pygame.font.SysFont("Consolas", 15, bold=True)
        self.fn_xl = pygame.font.SysFont("Consolas", 19, bold=True)
        self.fn_hg = pygame.font.SysFont("Consolas", 24, bold=True)

        print("Loading sprites...")
        self.raw = load_sprites(sprite_folder)
        print(f"Loaded {len(self.raw)} sprites: {list(self.raw.keys())}")

        # City and simulation state
        self.graph          = None
        self.ambulances     = []
        self.predictions    = {}
        self.deployment     = {}
        self.police_nodes   = set()
        self.distance_cache = {}
        self.ambulance_home = []
        self.tree_map       = {}

        self.emergency_target = None
        self.ambulance_node   = None
        self.active_ambulance_pos = None 
        self.current_path     = []
        self.path_index       = 0
        self.rescued          = []
        self.rescue_team_node = None   
        self.total_cost       = 0.0
        self.replan_count     = 0
        self.sim_step         = 0
        self.auto_step        = False
        self.last_step_t      = 0.0
        self.step_delay       = 0.6

        # Full 20-step simulation state
        self.sim_running      = False   # True while Run Simulation is active
        self.sim_events       = {}      # block events for this sim run
        self.sim_queue        = []      # civilians left to rescue in sim
        self.sim_path         = []      # current A* path in sim
        self.sim_path_idx     = 0
        self.sim_pos          = None    # current ambulance node in sim
        self.sim_last_t       = 0.0
        self.sim_step_delay   = 0.7     # seconds between sim steps
        self.sim_cur_step     = 0
        self.sim_total_steps  = 20
        self.sim_rescued      = []

        self.blocked_roads = set()
        self.flooded_roads = set()

        self.mode       = "none"
        self.crime_view = False
        self.log        = []
        self.blink      = 0.0
        self.cell      = 56
        self.grid_ox   = 0
        self.grid_oy   = 0
        self.grid_pw   = 0   # grid panel pixel width
        self.grid_ph   = 0   # grid panel pixel height

        self._build_city()
        self._recalc_layout()
        self._make_buttons()


    def _recalc_layout(self):
        sw, sh = self.screen.get_size()
        self.grid_pw = sw - UI_W
        self.grid_ph = sh - STATUS_H

        cell_w = self.grid_pw // GRID_N
        cell_h = self.grid_ph // GRID_N
        self.cell = max(MIN_CELL, min(cell_w, cell_h))

       
        total_w = self.cell * GRID_N
        total_h = self.cell * GRID_N
        self.grid_ox = (self.grid_pw - total_w) // 2
        self.grid_oy = (self.grid_ph - total_h) // 2

        
        self._prescale()

    def _prescale(self):
        c  = self.cell
        bs = max(10, int(c * BUILD_FRAC))
        am = max(10, int(c * AMB_FRAC))
        ps = max(8,  int(c * POLICE_FRAC))
        fs = max(8,  int(c * FIRE_FRAC))

        def sc(key, sz):
            s = self.raw.get(key)
            if s is None:
                return None
            return pygame.transform.smoothscale(s, (sz, sz))

        self.spr = {
            "grass"    : sc("grasstile",      c),
            "house"    : sc("house",          bs),
            "hospital" : sc("hospital",       bs),
            "school"   : sc("school",         bs),
            "industry" : sc("industry",       bs),
            "power"    : sc("powerplant",     bs),
            "depot"    : sc("depot",          bs),
            "ambulance": sc("ambulance",      am),
            "police"   : sc("policeOfficer",  ps),
            "fire"     : sc("fire",           fs),
            "tree1"    : sc("tree1",          bs - 6),
            "tree2"    : sc("tree2",          bs - 6),
            "hroad"    : sc("horizontalroad", c),
            "vroad"    : sc("verticleroad",   c),
            "rescueteam": sc("RescueTeam",    am),
        }

    def _make_buttons(self):
        sw, sh = self.screen.get_size()
        bx = sw - UI_W + 12
        bw = UI_W - 24
        bh = 36

        # Mode buttons at top of panel
        self.btn_block = Button((bx, 108, bw, bh), "Block Road")
        self.btn_flood = Button((bx, 150, bw, bh), "Flood Road")
        self.btn_emrg  = Button((bx, 192, bw, bh), "Emergency")
        self.btn_crime = Button((bx, 234, bw, bh), "Crime View")
        self.btn_auto  = Button((bx, 276, bw, bh), "Auto Step",      C_BTN_GRN)

        # Simulation and reset pinned to BOTTOM of panel
        self.btn_reset = Button((bx, sh - STATUS_H - 48,  bw, bh), "Reset City",     C_BTN_RED)
        self.btn_sim   = Button((bx, sh - STATUS_H - 92,  bw, bh), "Run Simulation", (60, 40, 140))

        self.mode_btns = [self.btn_block, self.btn_flood, self.btn_emrg]
        self.all_btns  = [
            self.btn_block, self.btn_flood, self.btn_emrg,
            self.btn_crime, self.btn_auto, self.btn_sim, self.btn_reset
        ]

    def _build_city(self):
        print("\n=== Building City ===")
        self.graph = CityGraph()

        print("Challenge 1: CSP Layout...")
        CSPLayoutSolver(self.graph).solve()

        print("Challenge 2: MST Road Network...")
        MSTRoadBuilder(self.graph).build()

        print("Challenge 5: Crime Risk ML...")
        self.predictions, self.deployment, _, _ = run_challenge5(self.graph)
        self.police_nodes = set()
        for nodes in self.deployment.values():
            for nid in nodes:
                self.police_nodes.add(nid)

        print("Challenge 3: GA Ambulance Placement...")
        res = run_ga(self.graph)
        self.ambulances     = res[0] if res[0] else []
        self.distance_cache = res[2] if len(res) > 2 else {}
        self.ambulance_home = list(self.ambulances)
        self.emergency_target = None
        self.ambulance_node   = None
        self.active_ambulance_pos = None
        self.current_path     = []
        self.path_index       = 0
        self.rescued          = []
        self.total_cost       = 0.0
        self.replan_count     = 0
        self.sim_step         = 0
        self.auto_step        = False
        self.blocked_roads    = set()
        self.flooded_roads    = set()
        self.mode             = "none"
        self.crime_view       = False

        self.sim_running     = False
        self.sim_events      = {}
        self.sim_queue       = []
        self.sim_path        = []
        self.sim_path_idx    = 0
        self.sim_pos         = None
        self.sim_cur_step    = 0
        self.sim_rescued     = []
        self.rescue_team_node = None

       
        rng = random.Random(sum(id(n) for n in self.graph.nodes.values()))
        self.tree_map = {}
        for nid, node in self.graph.nodes.items():
            if node.location_type is None:
                self.tree_map[nid] = rng.choice(
                    ["tree1", "tree2", "tree1", None, None, None]
                )

        self._log("City ready! Choose Emergency then click a house.")

    def _reset(self):
        self._log("=== RESETTING CITY ===")
        self._build_city()
        if self.btn_auto:
            self.btn_auto.active  = False
            self.btn_crime.active = False
            for b in self.mode_btns:
                b.active = False


    def _log(self, msg):
        self.log.append(msg)
        if len(self.log) > 400:
            self.log = self.log[-400:]
        print(msg)

    def _node_center(self, nid):
      
        n = self.graph.nodes[nid]
        x = self.grid_ox + n.col * self.cell + self.cell // 2
        y = self.grid_oy + n.row * self.cell + self.cell // 2
        return (x, y)

    def _node_tl(self, nid):
    
        n = self.graph.nodes[nid]
        x = self.grid_ox + n.col * self.cell
        y = self.grid_oy + n.row * self.cell
        return (x, y)

    def _click_to_node(self, px, py):
      
        lx = px - self.grid_ox
        ly = py - self.grid_oy
        col = lx // self.cell
        row = ly // self.cell
        if 0 <= row < GRID_N and 0 <= col < GRID_N and lx >= 0 and ly >= 0:
            return row * GRID_N + col
        return None

    def _ekey(self, a, b):
        return (min(a, b), max(a, b))

    def _nearest_ambulance(self, target):
        best, bd = None, float('inf')
        for a in self.ambulance_home:   # always measure from GA positions
            d = manhattan_distance(self.graph, a, target)
            if d < bd:
                bd, best = d, a
        return best

    def _draw_sprite(self, surf, key, cx, cy, size=None):
        spr = self.spr.get(key)
        if spr is None:
            return
        if size is not None:
            spr = pygame.transform.smoothscale(spr, (size, size))
        w, h = spr.get_size()
        surf.blit(spr, (cx - w // 2, cy - h // 2))



    def _handle_grid_click(self, nid):
        node = self.graph.nodes[nid]

        if self.mode == "emergency":
            if node.location_type != "Residential":
                self._log("Emergency: click a house (green node).")
                return
            self.emergency_target = nid
            amb = self._nearest_ambulance(nid)
            if amb is None:
                self._log("No ambulances found.")
                return
            self.ambulance_node       = amb          # which ambulance was picked
            self.active_ambulance_pos = amb          # start icon at home position
            path, _ = astar(self.graph, amb, nid)
            if path is None:
                self._log(f"No path found to node {nid}.")
                return
            self.current_path = path
            self.path_index   = 0
            self.auto_step    = True
            self.btn_auto.active = True
            self.last_step_t  = time.time()
            self._log(
                f"Emergency at node {nid}! Ambulance {amb} dispatched. "
                f"Path: {len(path)} steps."
            )

        elif self.mode == "block":
            self._toggle_road(nid, flood=False)

        elif self.mode == "flood":
            self._toggle_road(nid, flood=True)

    def _toggle_road(self, nid, flood):
        label      = "flooded" if flood else "blocked"
        target_set = self.flooded_roads if flood else self.blocked_roads

        # If any road from this node is already in target_set -> remove it
        for edge in self.graph.adjacency[nid]:
            nb  = edge.other(nid).node_id
            key = self._ekey(nid, nb)
            if key in target_set:
                edge.is_blocked = False
                target_set.discard(key)
                self._log(f"Road {nid}<->{nb} un-{label}.")
                self._replan_if_needed()
                return
        open_edges = [e for e in self.graph.adjacency[nid] if not e.is_blocked]
        if not open_edges:
            self._log(f"Node {nid} has no open roads to {label}.")
            return

        edge = open_edges[0]
        nb   = edge.other(nid).node_id
        key  = self._ekey(nid, nb)
        edge.is_blocked = True
        target_set.add(key)
        self._log(f"Road {nid}<->{nb} {label}.")
        self._replan_if_needed()

    def _replan_if_needed(self):
        if not self.current_path:
            return
        if is_path_valid(self.graph, self.current_path):
            return
        if self.ambulance_node is None or self.emergency_target is None:
            return
        cur = self.current_path[self.path_index]
        new_path, _ = astar(self.graph, cur, self.emergency_target)
        self.replan_count += 1
        if new_path is None:
            self._log("Path broken. No alternative route.")
            self.current_path = []
            self.auto_step    = False
            self.btn_auto.active = False
        else:
            self.current_path = new_path
            self.path_index   = 0
            self._log(f"Path replanned! New length: {len(new_path)} steps.")


    def _do_step(self):

        if not self.current_path:
            return

        if self.path_index + 1 >= len(self.current_path):
            if self.emergency_target is not None:
                self.rescued.append(self.emergency_target)
                self._log(
                    f"*** RESCUED node {self.emergency_target}! "
                    f"Total rescued: {len(self.rescued)} ***"
                )
            self.emergency_target = None
            self.current_path     = []
            self.auto_step        = False
            self.btn_auto.active  = False

          
            self.ambulances = list(self.ambulance_home)
            self.ambulance_node = None
            self._log("Ambulance returned to base.")
            return

        cur     = self.current_path[self.path_index]
        next_id = self.current_path[self.path_index + 1]
        cost      = 0.0
        road_open = False
        for edge in self.graph.adjacency[cur]:
            if edge.other(cur).node_id == next_id:
                if not edge.is_blocked:
                    road_open = True
                    cost = edge.effective_cost()
                break

        if not road_open:
            # Road blocked since last frame -- replan now
            new_path, _ = astar(self.graph, cur, self.emergency_target)
            self.replan_count += 1
            if new_path is None:
                self._log("Blocked while moving. No alternative.")
                self.auto_step = False
                self.btn_auto.active = False
                self.current_path = []
            else:
                self.current_path = new_path
                self.path_index   = 0
                self._log(f"Mid-move replan! New path: {len(new_path)} steps.")
            return

        # Move one step
       
        old = cur
        self.path_index           += 1
        self.ambulance_node        = next_id
        self.active_ambulance_pos  = next_id   # move the icon
        self.total_cost           += cost
        self.sim_step             += 1



        self._log(
            f"Step {self.sim_step}: {old} -> {next_id} "
            f"cost={cost:.2f} total={self.total_cost:.2f}"
        )

        # Arrived?
        if self.emergency_target is not None and next_id == self.emergency_target:
            self.rescued.append(self.emergency_target)
            self._log(
                f"*** RESCUED node {self.emergency_target}! "
                f"Total rescued: {len(self.rescued)} ***"
            )
            self.emergency_target = None
            self.current_path     = []
            self.auto_step        = False
            self.btn_auto.active  = False

        
            self.ambulances           = list(self.ambulance_home)
            self.ambulance_node       = None
            self.active_ambulance_pos = None
            self._log("Ambulance returned to base.")


    def _start_simulation(self):

        from simulation_runner import generate_random_block_events
        from challenge4 import manhattan_distance

     
        self.auto_step        = False
        self.btn_auto.active  = False
        self.current_path     = []
        self.emergency_target = None
        self.rescue_team_node = None

 
        for key in list(self.blocked_roads | self.flooded_roads):
            a, b = key
            for edge in self.graph.adjacency[a]:
                if edge.other(a).node_id == b:
                    edge.is_blocked = False
        self.blocked_roads = set()
        self.flooded_roads = set()

        # Generate random events
        self.sim_events = generate_random_block_events(
            self.graph, num_steps=self.sim_total_steps
        )
        self._log(f"Simulation: {len(self.sim_events)} random road events planned.")
        for step, (a, b, etype) in sorted(self.sim_events.items()):
            self._log(f"  Step {step}: {etype.upper()} road {a}<->{b}")
        all_civ = self.graph.get_nodes_by_type("Residential")

   
        depot_nodes = self.graph.get_nodes_by_type("AmbulanceDepot")
        if depot_nodes:
            depot_id = depot_nodes[0].node_id
        elif self.ambulances:
            depot_id = self.ambulances[0]
        else:
            self._log("ERROR: No depot or ambulance found.")
            return
        unvisited = list(all_civ)
        ordered   = []
        current   = depot_id
        while unvisited:
            nearest = min(
                unvisited,
                key=lambda c: manhattan_distance(self.graph, current, c.node_id)
            )
            ordered.append(nearest.node_id)
            current = nearest.node_id
            unvisited.remove(nearest)

        self.sim_queue = ordered[:10]


        best_amb, best_d = None, float('inf')
        for amb in self.ambulances:
            d = manhattan_distance(self.graph, amb, depot_id)
            if d < best_d:
                best_d, best_amb = d, amb
        self.sim_pos          = depot_id
        self.rescue_team_node = depot_id
        self.ambulance_node   = None  

        self.sim_cur_step = 0
        self.sim_rescued  = []
        self.sim_path     = []
        self.sim_path_idx = 0
        self.sim_running  = True
        self.sim_last_t   = time.time()
        self.btn_sim.active = True

        self._log(f"Team starts at Depot node {depot_id}.")
        self._log(f"Civilians to rescue: {len(self.sim_queue)}")
        self._log(f"Visit order: {self.sim_queue}")

        if self.sim_queue:
            path, _ = astar(self.graph, self.sim_pos, self.sim_queue[0])
            if path:
                self.sim_path     = path
                self.sim_path_idx = 0
                self.current_path = path
                self._log(f"Route: depot -> node {self.sim_queue[0]} "
                          f"({len(path)} steps)")
            else:
                self._log(f"WARNING: No path from depot to node {self.sim_queue[0]}")

    def _tick_simulation(self):
        if not self.sim_running:
            return

        self.sim_cur_step += 1
        step = self.sim_cur_step


        self.sim_step = step


        if step in self.sim_events:
            a, b, etype = self.sim_events[step]
            success = self.graph.block_road(a, b)
            if success:
                key = (min(a, b), max(a, b))
                if etype == "flood":
                    self.flooded_roads.add(key)
                else:
                    self.blocked_roads.add(key)
                self._log(f"Sim Step {step}: {etype.upper()} road {a}<->{b}")

                # Replan if path broken
                if self.sim_path and not is_path_valid(self.graph, self.sim_path):
                    if self.sim_pos and self.sim_queue:
                        new_path, _ = astar(self.graph, self.sim_pos, self.sim_queue[0])
                        self.replan_count += 1
                        if new_path:
                            self.sim_path     = new_path
                            self.sim_path_idx = 0
                            self.current_path = new_path  # show in GUI
                            self._log(f"Sim Step {step}: Replanned! {len(new_path)} steps")
                        else:
                            self._log(f"Sim Step {step}: No alternative path!")
                            self.sim_path = []

   
        if self.sim_path and self.sim_path_idx + 1 < len(self.sim_path):
            next_id   = self.sim_path[self.sim_path_idx + 1]
            cost      = 0.0
            road_open = False

            for edge in self.graph.adjacency[self.sim_pos]:
                if edge.other(self.sim_pos).node_id == next_id:
                    if not edge.is_blocked:
                        road_open = True
                        cost = edge.effective_cost()
                    break

            if road_open:
                old = self.sim_pos
                self.rescue_team_node = next_id
                self.sim_pos          = next_id
                self.sim_path_idx    += 1
                self.total_cost      += cost
                self._log(f"Sim Step {step}: {old} -> {next_id} cost={cost:.2f}")
            else:
                # Replan
                if self.sim_pos and self.sim_queue:
                    new_path, _ = astar(self.graph, self.sim_pos, self.sim_queue[0])
                    self.replan_count += 1
                    if new_path:
                        self.sim_path     = new_path
                        self.sim_path_idx = 0
                        self.current_path = new_path
                        self._log(f"Sim Step {step}: Road closed mid-move, replanned!")
                    else:
                        self.sim_path = []

        # Keep GUI path in sync with simulation path
        self.current_path = self.sim_path

        if self.sim_queue and self.sim_pos == self.sim_queue[0]:
            rescued_id = self.sim_queue.pop(0)
            self.sim_rescued.append(rescued_id)
            self.rescued.append(rescued_id)
            self._log(f"Sim Step {step}: *** RESCUED {rescued_id}! "
                      f"Total: {len(self.sim_rescued)} ***")

            # Plan next route
            if self.sim_queue:
                new_path, _ = astar(self.graph, self.sim_pos, self.sim_queue[0])
                if new_path:
                    self.sim_path     = new_path
                    self.sim_path_idx = 0
                    self.current_path = new_path
                    self._log(f"Sim: next target node {self.sim_queue[0]}")
                else:
                    self.sim_path = []

        # ---- CHECK END ----
        if step >= self.sim_total_steps or not self.sim_queue:
            self.sim_running    = False
            self.btn_sim.active = False
            self.current_path   = []
            self.rescue_team_node = None
            self._log(f"=== SIMULATION DONE: {len(self.sim_rescued)} rescued, "
                      f"cost={self.total_cost:.2f}, replans={self.replan_count} ===")

    def _draw_all(self):
        sw, sh = self.screen.get_size()
        gw = sw - UI_W   


        pygame.draw.rect(self.screen, C_BG, pygame.Rect(0, 0, gw, sh - STATUS_H))

 
        grass = self.spr.get("grass")
        if grass:
            for row in range(GRID_N):
                for col in range(GRID_N):
                    x = self.grid_ox + col * self.cell
                    y = self.grid_oy + row * self.cell
                    self.screen.blit(grass, (x, y))
        seen = set()
        for nid, edges in self.graph.adjacency.items():
            for edge in edges:
                a = edge.node_a.node_id
                b = edge.node_b.node_id
                key = self._ekey(a, b)
                if key in seen:
                    continue
                seen.add(key)

                na = self.graph.nodes[a]
                nb = self.graph.nodes[b]
                ca = self._node_center(a)
                cb = self._node_center(b)
                mx = (ca[0] + cb[0]) // 2
                my = (ca[1] + cb[1]) // 2
                horizontal = (na.row == nb.row)
                road_sprite = self.spr.get("hroad" if horizontal else "vroad")

                if road_sprite:
                    rw, rh = road_sprite.get_size()
                    self.screen.blit(road_sprite, (mx - rw // 2, my - rh // 2))
                else:
                    pygame.draw.line(self.screen, ROAD_COLOR, ca, cb, ROAD_WIDTH)

                if edge.is_blocked:
                    col = FLOOD_COLOR if key in self.flooded_roads else BLOCKED_COLOR
                    pygame.draw.line(self.screen, col, ca, cb, ROAD_WIDTH + 4)

                if edge.is_blocked and key not in self.flooded_roads:
                    fs = max(18, int(self.cell * 0.56))
                    fire = self.spr.get("fire")
                    if fire:
                        f2 = pygame.transform.smoothscale(fire, (fs, fs))
                        self.screen.blit(f2, (mx - fs // 2, my - fs // 2))
                    else:
                        pygame.draw.circle(self.screen, (255, 120, 0), (mx, my), fs // 2)

                if edge.is_blocked and key in self.flooded_roads:
                    for i in range(3):
                        pygame.draw.arc(
                            self.screen, (135, 210, 255),
                            pygame.Rect(mx - 18 + i * 12, my - 7, 22, 12),
                            0, 3.14159, 3
                        )
 
        if len(self.current_path) >= 2:
            pts = [self._node_center(n) for n in self.current_path]
            pygame.draw.lines(self.screen, PATH_COLOR, False, pts, PATH_WIDTH)
            for pt in pts:
                pygame.draw.circle(self.screen, PATH_COLOR, pt, 5)
            # Draw small arrow direction markers along path
            for i in range(len(pts) - 1):
                ax, ay = pts[i]
                bx, by = pts[i + 1]
                mx = (ax + bx) // 2
                my = (ay + by) // 2
                pygame.draw.circle(self.screen, (255, 255, 255), (mx, my), 3)


        spr_map = {
            "Hospital"       : "hospital",
            "School"         : "school",
            "Industrial"     : "industry",
            "PowerPlant"     : "power",
            "AmbulanceDepot" : "depot",
            "Residential"    : "house",
        }
        
        fallback = {
            "Hospital"       : (220,  50,  50),
            "School"         : ( 50, 130, 220),
            "Industrial"     : (100, 100, 110),
            "PowerPlant"     : (220, 140,  30),
            "AmbulanceDepot" : ( 40,  60, 180),
            "Residential"    : ( 80, 160,  90),
        }

        path_set = set(self.current_path)
        c        = self.cell
        bs       = max(10, int(c * BUILD_FRAC))
        pad      = (c - bs) // 2

        for nid, node in self.graph.nodes.items():
            lt  = node.location_type
            tlx, tly = self._node_tl(nid)
            cx  = tlx + c // 2
            cy  = tly + c // 2

            
            if lt is None:
                tk = self.tree_map.get(nid)
                if tk:
                    ts = self.spr.get(tk)
                    if ts:
                        tw, th = ts.get_size()
                        self.screen.blit(ts, (cx - tw // 2, cy - th // 2))
                continue

      
            if lt == "Residential" and self.crime_view:
                lbl = self.predictions.get(nid, "Low")
                ov_col = (
                    (220, 50,  50, 120) if lbl == "High" else
                    (220, 175, 40,  90) if lbl == "Medium" else
                    ( 50, 200, 80,  50)
                )
                ov = pygame.Surface((c, c), pygame.SRCALPHA)
                ov.fill(ov_col)
                self.screen.blit(ov, (tlx, tly))

            # Yellow glow under path nodes
            if nid in path_set:
                hl = pygame.Surface((c, c), pygame.SRCALPHA)
                hl.fill((255, 220, 0, 60))
                self.screen.blit(hl, (tlx, tly))

            # Emergency target pulsing ring
            if nid == self.emergency_target:
                pulse = int(self.blink * 5) % 2
                rc    = (255, 75, 25) if pulse else (255, 200, 60)
                pygame.draw.rect(
                    self.screen, rc,
                    pygame.Rect(tlx + 2, tly + 2, c - 4, c - 4), 3
                )

            # Draw building sprite or fallback rect
            skey = spr_map.get(lt)
            spr  = self.spr.get(skey) if skey else None
            if spr:
                sw2, sh2 = spr.get_size()
                self.screen.blit(spr, (cx - sw2 // 2, cy - sh2 // 2))
            else:
                fc = fallback.get(lt, (80, 80, 80))
                pygame.draw.rect(
                    self.screen, fc,
                    pygame.Rect(tlx + pad, tly + pad, bs, bs),
                    border_radius=4
                )

            # Police officer on crime view
            if nid in self.police_nodes and self.crime_view:
                ps = self.spr.get("police")
                if ps:
                    pw, ph = ps.get_size()
                    self.screen.blit(ps, (tlx + c - pw - 2, tly + 2))

      
        blink_on = int(self.blink * 3) % 2 == 0
        am_size  = max(12, int(self.cell * AMB_FRAC))
        aspr     = self.spr.get("ambulance")
        for amb in self.ambulance_home:
            if amb == self.ambulance_node and self.active_ambulance_pos is not None:
                continue 
            cx, cy = self._node_center(amb)
            if aspr:
                a2 = pygame.transform.smoothscale(aspr, (am_size, am_size))
                self.screen.blit(a2, (cx - am_size // 2, cy - am_size // 2))
            else:
                r = max(8, self.cell // 2 - 4)
                pygame.draw.circle(self.screen, C_WHITE, (cx, cy), r)
                pygame.draw.circle(self.screen, (220, 40, 40), (cx, cy), r, 2)

        # Draw the active (moving) ambulance icon at its current position
        if self.active_ambulance_pos is not None:
            cx, cy = self._node_center(self.active_ambulance_pos)
            if aspr:
                a2 = pygame.transform.smoothscale(aspr, (am_size, am_size))
                if blink_on:
                    tint = pygame.Surface((am_size, am_size), pygame.SRCALPHA)
                    tint.fill((255, 255, 80, 100))
                    a2.blit(tint, (0, 0), special_flags=pygame.BLEND_RGBA_ADD)
                self.screen.blit(a2, (cx - am_size // 2, cy - am_size // 2))
            else:
                r = max(8, self.cell // 2 - 4)
                pygame.draw.circle(self.screen, (255, 255, 80) if blink_on else C_WHITE, (cx, cy), r)
                pygame.draw.circle(self.screen, (220, 40, 40), (cx, cy), r, 2)

        if self.rescue_team_node is not None:
            cx, cy   = self._node_center(self.rescue_team_node)
            rt_size  = max(12, int(self.cell * AMB_FRAC))
            rt_spr   = self.spr.get("rescueteam")
            blink_on = int(self.blink * 3) % 2 == 0
            if rt_spr:
                rt2 = pygame.transform.smoothscale(rt_spr, (rt_size, rt_size))
                if blink_on:
                    tint = pygame.Surface((rt_size, rt_size), pygame.SRCALPHA)
                    tint.fill((255, 80, 80, 100))
                    rt2.blit(tint, (0, 0), special_flags=pygame.BLEND_RGBA_ADD)
                self.screen.blit(rt2, (cx - rt_size // 2, cy - rt_size // 2))
            else:
                
                r = max(8, self.cell // 2 - 4)
                pygame.draw.circle(self.screen, (220, 40, 40), (cx, cy), r)
                pygame.draw.rect(self.screen, C_WHITE,
                    pygame.Rect(cx - r//4, cy - r*2//3, r//2, r*4//3))
                pygame.draw.rect(self.screen, C_WHITE,
                    pygame.Rect(cx - r*2//3, cy - r//4, r*4//3, r//2))
        grid_rect = pygame.Rect(
            self.grid_ox, self.grid_oy,
            self.cell * GRID_N, self.cell * GRID_N
        )
        pygame.draw.rect(self.screen, C_UI_BDR, grid_rect, 2)

    def _draw_ui(self):
        sw, sh = self.screen.get_size()
        gw = sw - UI_W

        # Panel background
        pygame.draw.rect(self.screen, C_UI, pygame.Rect(gw, 0, UI_W, sh))
        pygame.draw.line(self.screen, C_UI_BDR, (gw, 0), (gw, sh), 2)

        x  = gw + 12
        bw = UI_W - 24

        # Title
        t1 = self.fn_hg.render("CITY", True, (90, 175, 255))
        t2 = self.fn_hg.render("MIND", True, (255, 205, 60))
        self.screen.blit(t1, (x, 10))
        self.screen.blit(t2, (x + t1.get_width() + 5, 10))
        sub = self.fn_sm.render("Urban Intelligence System", True, C_DIM)
        self.screen.blit(sub, (x, 42))

        pygame.draw.line(self.screen, C_UI_BDR, (gw + 8, 60), (sw - 8, 60), 1)

        # Mode hint
        self.screen.blit(
            self.fn_md.render("INTERACTION MODE", True, C_DIM), (x, 68))
        hints = {
            "block"    : "Click node -> block/unblock road",
            "flood"    : "Click node -> flood/unflood road",
            "emergency": "Click a HOUSE to send ambulance",
            "none"     : "Select a mode below",
        }
        self.screen.blit(
            self.fn_sm.render(hints.get(self.mode, ""), True, (185, 175, 90)),
            (x, 86)
        )

        # Buttons
        for btn in self.all_btns:
            btn.draw(self.screen, self.fn_md)

        # Divider after buttons
        dy = self.btn_auto.rect.bottom + 10
        pygame.draw.line(self.screen, C_UI_BDR, (gw + 8, dy), (sw - 8, dy), 1)

        # Stats
        sy = dy + 8
        rows = [
            ("Step",     str(self.sim_step),               C_WHITE),
            ("Rescued",  str(len(self.rescued)),            C_GREEN),
            ("Cost",     f"{self.total_cost:.2f}",          C_YELLOW),
            ("Replans",  str(self.replan_count),            C_BLUE),
            ("Ambuls",   str(len(self.ambulances)),         C_WHITE),
            ("Mode",     self.mode.upper(),                 C_YELLOW),
            ("Crime",    "ON" if self.crime_view else "OFF",
                         C_GREEN if self.crime_view else C_DIM),
            ("AutoStep", "ON" if self.auto_step  else "OFF",
                         C_GREEN if self.auto_step  else C_DIM),
        ]
        # Stop stats before the sim button (which is above reset)
        stats_limit = self.btn_sim.rect.top - 8
        for lbl, val, col in rows:
            if sy + 17 > stats_limit:
                break
            self.screen.blit(self.fn_sm.render(f"{lbl}:", True, C_DIM),  (x,      sy))
            self.screen.blit(self.fn_md.render(val,       True, col),    (x + 82, sy))
            sy += 17

        # Divider before legend
        pygame.draw.line(self.screen, C_UI_BDR, (gw + 8, sy + 4), (sw - 8, sy + 4), 1)
        ly = sy + 10
        legend = [
            ((220,  50,  50), "Hospital"),
            (( 50, 130, 220), "School"),
            ((100, 100, 110), "Industrial"),
            ((220, 140,  30), "Power Plant"),
            (( 40,  60, 180), "Depot"),
            (( 80, 160,  90), "House"),
            (ROAD_COLOR,      "Open Road"),
            (BLOCKED_COLOR,   "Blocked Road"),
            (FLOOD_COLOR,     "Flooded Road"),
            (PATH_COLOR,      "A* Path"),
            ((220,  50,  50), "High Crime"),
            ((220, 175,  40), "Med Crime"),
            (( 50, 200,  80), "Low Crime"),
        ]
        legend_limit = self.btn_sim.rect.top - 8
        if ly + 14 < legend_limit:
            self.screen.blit(self.fn_sm.render("LEGEND:", True, C_DIM), (x, ly))
            ly += 14
            for lc, ltxt in legend:
                if ly + 14 > legend_limit:
                    break
                pygame.draw.rect(self.screen, lc, pygame.Rect(x, ly + 2, 11, 11))
                self.screen.blit(self.fn_sm.render(ltxt, True, C_DIM), (x + 16, ly))
                ly += 14
        log_limit = self.btn_sim.rect.top - 8
        if ly + 13 < log_limit:
            pygame.draw.line(self.screen, C_UI_BDR,
                (gw + 8, ly + 4), (sw - 8, ly + 4), 1)
            ly += 10
            avail = log_limit - ly
            maxl  = max(1, avail // 13)
            for line in self.log[-maxl:]:
                disp = line if len(line) <= 32 else line[:30] + ".."
                lc = (
                    C_GREEN  if "RESCUED" in line or "***" in line else
                    C_RED    if "WARNING" in line or "broken" in line.lower() else
                    C_YELLOW if "eplan"   in line else
                    C_BLUE   if "flood"   in line.lower() else
                    C_ORANGE if "block"   in line.lower() else
                    C_DIM
                )
                self.screen.blit(self.fn_sm.render(disp, True, lc), (x, ly))
                ly += 13
                if ly >= log_limit:
                    break
        pygame.draw.line(
            self.screen, C_UI_BDR,
            (gw + 8, self.btn_sim.rect.top - 8),
            (sw - 8, self.btn_sim.rect.top - 8), 1
        )
        self.btn_sim.draw(self.screen, self.fn_lg)
        self.btn_reset.draw(self.screen, self.fn_lg)

    def _draw_status(self):
        sw, sh = self.screen.get_size()
        gw     = sw - UI_W
        bar    = pygame.Rect(0, sh - STATUS_H, gw, STATUS_H)
        pygame.draw.rect(self.screen, C_STATUS, bar)
        pygame.draw.line(self.screen, C_UI_BDR,
                         (0, sh - STATUS_H), (gw, sh - STATUS_H), 1)
        items = [
            f"  Step:{self.sim_step}",
            f"  Rescued:{len(self.rescued)}",
            f"  Cost:{self.total_cost:.1f}",
            f"  Replans:{self.replan_count}",
            f"  Mode:{self.mode.upper()}",
            f"     [F11]=Fullscreen  [R]=Reset  [SPACE]=AutoStep  [ESC]=Quit",
        ]
        sx = 0
        for item in items:
            col = C_DIM if "[" in item else C_WHITE
            t   = self.fn_sm.render(item, True, col)
            self.screen.blit(
                t, (sx, sh - STATUS_H + (STATUS_H - t.get_height()) // 2)
            )
            sx += t.get_width()

    def _handle_events(self):
        sw, sh = self.screen.get_size()
        gw     = sw - UI_W
        mp     = pygame.mouse.get_pos()

        for btn in self.all_btns:
            btn.update(mp)

        for ev in pygame.event.get():
            if ev.type == pygame.QUIT:
                return False

            if ev.type == pygame.VIDEORESIZE:
                # Window was resized -- recalculate everything
                self._recalc_layout()
                self._make_buttons()

            if ev.type == pygame.KEYDOWN:
                if ev.key == pygame.K_ESCAPE:
                    return False

                if ev.key == pygame.K_F11:
                    self.fullscreen = not self.fullscreen
                    if self.fullscreen:
                        self.screen = pygame.display.set_mode(
                            (0, 0), pygame.FULLSCREEN
                        )
                    else:
                        self.screen = pygame.display.set_mode(
                            (1280, 860), pygame.RESIZABLE
                        )
                    self._recalc_layout()
                    self._make_buttons()

                if ev.key == pygame.K_r:
                    self._reset()

                if ev.key == pygame.K_SPACE:
                    self.auto_step = not self.auto_step
                    self.btn_auto.active = self.auto_step
                    if self.auto_step:
                        self.last_step_t = time.time()
                    self._log(
                        "Auto-step " + ("ON" if self.auto_step else "OFF")
                    )

            if ev.type == pygame.MOUSEBUTTONDOWN and ev.button == 1:
                p = ev.pos

                if self.btn_reset.hit(p):
                    self._reset()
                    continue
                if self.btn_block.hit(p):
                    self._set_mode("block")
                    continue
                if self.btn_flood.hit(p):
                    self._set_mode("flood")
                    continue
                if self.btn_emrg.hit(p):
                    self._set_mode("emergency")
                    continue
                if self.btn_crime.hit(p):
                    self.crime_view = not self.crime_view
                    self.btn_crime.active = self.crime_view
                    self._log(
                        "Crime view " + ("ON" if self.crime_view else "OFF")
                    )
                    continue
                if self.btn_auto.hit(p):
                    self.auto_step = not self.auto_step
                    self.btn_auto.active = self.auto_step
                    if self.auto_step:
                        self.last_step_t = time.time()
                    self._log(
                        "Auto-step " + ("ON" if self.auto_step else "OFF")
                    )
                    continue

                if self.btn_sim.hit(p):
                    if self.sim_running:
                        # Stop simulation
                        self.sim_running    = False
                        self.btn_sim.active = False
                        self.current_path   = []
                        self._log("Simulation stopped by user.")
                    else:
                        self._start_simulation()
                    continue

                # Grid click (only left of the UI panel)
                if p[0] < gw and p[1] < sh - STATUS_H:
                    nid = self._click_to_node(p[0], p[1])
                    if nid is not None:
                        self._handle_grid_click(nid)

        return True

    def _set_mode(self, mode):
        # Toggle off if already active
        self.mode = "none" if self.mode == mode else mode
        for btn in self.mode_btns:
            btn.active = False
        mmap = {
            "block"    : self.btn_block,
            "flood"    : self.btn_flood,
            "emergency": self.btn_emrg,
        }
        if self.mode in mmap:
            mmap[self.mode].active = True
        self._log(f"Mode: {self.mode.upper()}")

    def run(self):
        running = True
        while running:
            dt = self.clock.tick(FPS) / 1000.0
            self.blink += dt

            running = self._handle_events()
            if self.auto_step and self.current_path and not self.sim_running:
                now = time.time()
                if now - self.last_step_t >= self.step_delay:
                    self._do_step()
                    self.last_step_t = now
            if self.sim_running:
                now = time.time()
                if now - self.sim_last_t >= self.sim_step_delay:
                    self._tick_simulation()
                    self.sim_last_t = now
            self._draw_all()
            self._draw_ui()
            self._draw_status()

            pygame.display.flip()

        pygame.quit()
        sys.exit()

def run_gui(sprite_folder="."):
    app = CityMindGUI(sprite_folder=sprite_folder)
    app.run()


if __name__ == "__main__":
    folder = os.path.dirname(os.path.abspath(__file__))
    run_gui(sprite_folder=folder)