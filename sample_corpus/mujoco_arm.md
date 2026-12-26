# MuJoCo 6-DOF Robotic Arm Trajectory & Torque Control

## Adaptive Levenberg-Marquardt DLS-IK
Built on MuJoCo 4.2.0 with a 6-DOF MJCF robotic arm model, adaptive Levenberg-Marquardt damped least-squares inverse kinematics with residual-scaled nullspace regularization converges on 30/30 random reachable targets (100% success) with 0.0259 mm mean error in 8.9 iterations (1.787 ms).

## 500 Hz Dynamics Feedforward Control
Under 500 Hz torque control with C2 quintic Cartesian trajectories, inverse-dynamics qfrc_bias gravity and Coriolis feedforward PD reduces 3D tracking RMS error by 88.68% (36.488 mm down to 4.131 mm) in 22.03 us per control step.
Under a 10 N step payload disturbance, gravity-compensated PID reduces RMS error by 75.14% (46.031 mm to 11.442 mm), verified by 5 pytest tests at 96% coverage.
