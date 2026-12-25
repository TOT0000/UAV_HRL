# Final version with the movement-layer delay dual unified with the routing layer:
# relative-error update mu <- max(0, mu + 0.13*clip((DVP-1%)/1%, -1, 3)) and delay cost mu * b_bar * V in Mbit
# (b_bar = 3105 bit, i.e. scale 1/b_bar = 322.0612 violations per cost unit), as lambda_cost in the routing layer.
source "$(dirname -- "${BASH_SOURCE[0]}")/final_env.sh"
export UAV_VERIFY_DUAL_RELATIVE=1 UAV_VERIFY_TD3_ETA=0.13 UAV_VERIFY_TD3_SCALE=322.0612
