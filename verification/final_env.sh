# Final candidate: best version without reward shaping (NoShaping_e300) + per-UAV routing reward
# (bits delivered in a slot are split over the UAVs that handled each packet, as in the movement layer).
source "$(dirname -- "${BASH_SOURCE[0]}")/noshaping_env.sh"
export UAV_VERIFY_ROUTE_LOCAL_REWARD=1
