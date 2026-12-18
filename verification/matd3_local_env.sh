# MATD3 baseline with individual rewards: identical to the best version (P5C1e300_idle_route1_c9util_conn)
# except that every UAV's twin critics see the global state and the actions of all UAVs.
source "$(dirname -- "${BASH_SOURCE[0]}")/p5c1_e300_idle_route1_c9util_conn_env.sh"
export UAV_VERIFY_MARL=matd3_local
