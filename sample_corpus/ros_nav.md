# Mobile Robot Path Planning & Dynamic Obstacle Avoidance

## Global Planning Benchmark
On 40x40 corridor, 60x60 warehouse, and 80x80 dense-obstacle occupancy grids (0.2 m/cell), 8-connected corner-safe A* with Octile heuristic achieves 4.84x average speedup over Dijkstra (6.96x on 60x60 warehouse: 1.589 ms vs 11.061 ms) with 82.87% fewer expanded nodes and 0.0 m optimality gap.

## Vectorized DWA Local Control
Across 20 dynamic warehouse episodes (3 moving obstacles per episode), vectorized kinematic DWA achieves 100.0% collision-free safety and 90.0% goal success rate at 120.5 Hz (8.30 ms/step).
Head-on collision traps are solved by +1.5 s dynamic obstacle forward-horizon expansion and arc-length lookahead.

## Modern C++17 Performance Port
Porting A*, Dijkstra, and DWA to Modern C++17 with CMake yields 0.000000 m path deviation versus Python while accelerating A* by 29.23x (0.0716 ms), Dijkstra by 37.61x (0.2308 ms), and DWA by 4.39x to 613.1 Hz, verified by 5 C++17 unit tests and 6 pytest tests.
