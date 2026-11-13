"""OpenArm bimanual tabletop scene for ISDN5240 in plain Isaac Sim 6.1.

layout.py      verified table and object layout (kinematic checks of 2026-10-31)
kinematics.py  URDF forward kinematics and a damped least-squares IK (no Isaac dependency)
isaac_scene.py stage construction, articulation control and camera rendering (needs SimulationApp)
scripts/       runnable checks; see run_isaac.sh for the launch wrapper
"""
