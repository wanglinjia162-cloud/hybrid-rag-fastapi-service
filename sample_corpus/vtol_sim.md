# Tail-Sitter Vector-Thrust VTOL 6DOF Simulation

## Airframe & Propulsion
The LLJ1.0 twin-turbine tail-sitter VTOL prototype has a takeoff mass of 8.1647 kg, static thrust of 75 N per thruster, thrust-to-weight ratio of 1.87, and hover throttle near 0.53.
Actuator dynamics use first-order lag models with rotor spool constant tau_spool = 0.15 s and servo time constant 0.03 s.

## Attitude & Aerodynamics
To avoid Euler-angle gimbal lock during vertical hover, dual-frame attitude transformations between multicopter frame B_mc and fixed-wing frame B_fw are applied.
Full-angle-of-attack stall blending uses stall angle 18 deg with cos(alpha) reverse-flow suppression.

## PX4 Mixing & Swarm Simulation
PX4 8-channel mixing maps CH3/CH4 differentially for Pitch in hover and elevator control in cruise, registered as SITL airframe 1046 and HITL airframe 13201, with transition airspeeds VT_ARSP_BLEND = 10 m/s and VT_ARSP_TRANS = 15 m/s.
In UE5 urban 5v5 multi-agent simulation across 42 buildings, Hungarian assignment plus QP collision avoidance (minimizing deviation from v_ref under safety distance d_safe) completes rendezvous in 29.15 s.
