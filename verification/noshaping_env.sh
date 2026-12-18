# Best version (P5C1e300_idle_route1_c9util_conn) without any reward shaping: the FOV, COM and connectivity
# potentials are all off. Direct penalties (quality-based C9, COM range, shared connectivity) and the
# connectivity observation stay on.
source "$(dirname -- "${BASH_SOURCE[0]}")/p5c1_e300_idle_route1_c9util_conn_env.sh"
export UAV_VERIFY_PBRS=0 UAV_VERIFY_PBRS_CONN=0
