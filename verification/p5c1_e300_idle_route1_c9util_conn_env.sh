# P5C1e300_idle_route1 (idle UAVs controlled by the agent + routing DVP target 1% package)
# + quality-based C9 penalty, weight 1.0
# + direct connectivity penalty shared by the UAVs that can close the gap (weight 2), and the matching
#   connectivity observation (see UAV_HRL_verify/verify_connectivity.py).
source /c/Users/admin/Desktop/112503003/verification_20261210/p5c1_e300_idle_route1_env.sh
export UAV_VERIFY_C9_MODE=utility UAV_VERIFY_C9_WEIGHT=1.0
export UAV_VERIFY_CONN_PENALTY=shared UAV_VERIFY_CONN_WEIGHT=2.0 UAV_VERIFY_CONN_OBS=1
