"""Adapted TCP supervisor helper: prints the TCP position.

Runs on the separate "position" robot in the FK-check worlds. It reads the DEF TCP
node relative to DEF ARM with getPose(ARM), which is the same method used by
controllers/webots_arm.py to measure the TCP. Change from the provided version:
it prints once per second instead of every time step.
"""

from controller import Supervisor

PRINT_EVERY_S = 1.0

robot = Supervisor()
timestep = int(robot.getBasicTimeStep())

arm = robot.getFromDef("ARM")
if arm is None:
    print("ERROR: Could not find DEF ARM")
    exit()

# First try the global DEF lookup, then the first node in the arm's tcpSlot.
tcp = robot.getFromDef("TCP")
if tcp is None:
    print("Could not find global DEF TCP. Trying ARM.tcpSlot instead...")
    tcp_slot = arm.getField("tcpSlot")
    if tcp_slot is None:
        print("ERROR: ARM has no field called tcpSlot.")
        exit()
    if tcp_slot.getCount() == 0:
        print("ERROR: ARM.tcpSlot exists but is empty. Add a TCP marker inside tcpSlot [ ... ].")
        exit()
    tcp = tcp_slot.getMFNode(0)

print("TCP node found.")
last_print = -PRINT_EVERY_S

while robot.step(timestep) != -1:
    if robot.getTime() - last_print < PRINT_EVERY_S:
        continue
    last_print = robot.getTime()

    x, y, z = tcp.getPosition()
    print(f"TCP in world frame: x={x:.3f}, y={y:.3f}, z={z:.3f}")

    # 4x4 homogeneous transform of the TCP relative to ARM, row-major:
    # [R00 R01 R02 Tx, R10 R11 R12 Ty, R20 R21 R22 Tz, 0 0 0 1]
    pose = tcp.getPose(arm)
    print(f"TCP in ARM frame: x={pose[3]:.4f}, y={pose[7]:.4f}, z={pose[11]:.4f}")
