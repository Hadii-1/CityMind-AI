# CityMind - Urban Intelligence System

## Overview

CityMind is an AI-powered urban emergency response simulation developed using Python and Pygame.
The system combines multiple Artificial Intelligence techniques to simulate a smart city capable of:

* Generating optimized city layouts
* Building efficient road networks
* Predicting crime risk zones
* Deploying police strategically
* Optimizing ambulance placement using Genetic Algorithms
* Performing dynamic A* emergency routing
* Handling road blockages and flooding in real time
* Replanning routes automatically during disasters

The project visualizes all systems in an interactive graphical simulation environment.

---

# Features

## Smart City Generation

The city is automatically generated on a 10x10 grid using Constraint Satisfaction Problem (CSP) techniques to place:

* Residential Areas
* Hospitals
* Schools
* Industrial Zones
* Power Plants
* Ambulance Depots

---

## Road Network Optimization

Roads are generated using a Minimum Spanning Tree (MST) algorithm to ensure:

* Connectivity across the city
* Reduced construction cost
* Efficient navigation

---

## AI Ambulance Deployment

A Genetic Algorithm (GA) is used to determine optimal ambulance locations across the city for faster emergency response.

---

## Dynamic A* Pathfinding

The emergency response system uses the A* Search Algorithm to:

* Find shortest emergency routes
* Navigate around blocked roads
* Recalculate paths dynamically when disasters occur

---

## Crime Prediction System

Machine Learning-based crime prediction categorizes residential areas into:

* High Crime
* Medium Crime
* Low Crime

Police officers are automatically deployed to high-risk zones.

---

## Disaster Simulation

The simulation supports dynamic environmental events including:

* Road blockages
* Flooded roads
* Real-time route disruption
* Automatic replanning

---

## Interactive GUI

The graphical interface includes:

* Full city visualization
* Animated ambulance movement
* Rescue team visualization
* Crime heatmap overlays
* Real-time simulation logs
* Fullscreen support
* Responsive window resizing
* Sound effects and background music

---

# AI Concepts Used

| Challenge           | Technique                             |
| ------------------- | ------------------------------------- |
| City Layout         | Constraint Satisfaction Problem (CSP) |
| Road Network        | Minimum Spanning Tree (MST)           |
| Ambulance Placement | Genetic Algorithm                     |
| Emergency Routing   | A* Search Algorithm                   |
| Crime Prediction    | Machine Learning                      |
| Dynamic Navigation  | Real-Time Replanning                  |

---

# Technologies Used

* Python
* Pygame
* NumPy
* PIL (Python Imaging Library)

---

# Project Structure

```text
project/
│
├── gui.py
├── city_graph.py
├── challenge1_csp.py
├── challenge2_mst.py
├── challenge3_ga.py
├── challenge4.py
├── challenge5.py
├── simulation_runner.py
├── main.py
│
├── assets/
│   ├── sprites
│   ├── music
│   └── textures
│
└── README.md
```

---

# Installation

## 1. Clone the Repository

```bash
git clone <repository-link>
cd CityMind
```

---

## 2. Install Dependencies

```bash
pip install pygame numpy pillow
```

---

# Running the Project

Run the main file:

```bash
python main.py
```

---

# Controls

| Key/Button     | Function                       |
| -------------- | ------------------------------ |
| Block Road     | Toggle road blockage           |
| Flood Road     | Toggle flooded road            |
| Emergency      | Dispatch ambulance             |
| Crime View     | Toggle crime heatmap           |
| Auto Step      | Automatic movement             |
| Run Simulation | Start full disaster simulation |
| R              | Reset city                     |
| F11            | Fullscreen                     |
| ESC            | Exit                           |

---

# Simulation Workflow

1. Generate smart city layout
2. Build optimized road network
3. Predict crime zones
4. Deploy ambulances and police
5. Trigger emergency events
6. Run A* pathfinding
7. Block/flood roads dynamically
8. Replan routes automatically
9. Rescue civilians in real time

---

# Highlights

* Real-time AI decision making
* Dynamic disaster handling
* Live path replanning
* Integrated multiple AI domains
* Interactive visualization system
* Fully event-driven simulation

---

# Future Improvements

Possible future enhancements include:

* Traffic simulation
* Multiple ambulances operating simultaneously
* Advanced machine learning models
* Real-time weather system
* Database integration
* Multiplayer coordination
* Reinforcement learning for routing optimization

---

# Authors

Developed as an Artificial Intelligence / Smart City Simulation Project using Python and Pygame.

---

# License

This project is for educational and academic purposes.
