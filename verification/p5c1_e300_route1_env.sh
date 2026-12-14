# P5C target 1% (300-episode exploration decay, 300 episodes) + the P7 routing package:
# routing DVP target 1%, relative-error lambda_cost update (eta 0.13, cap 3), routing reward in Mbit,
# cost term scaled by b-bar. The movement layer keeps the original P5C settings (absolute update, mu*V/10).
source /c/Users/admin/Desktop/112503003/verification_20261210/p5c1_e300_env.sh
export UAV_VERIFY_ROUTE_TARGET=0.01 UAV_VERIFY_ROUTE_ETA=0.13 UAV_VERIFY_ROUTE_DUAL_RELATIVE=1
export UAV_VERIFY_ROUTE_COST_UNIT=0.003105 UAV_VERIFY_ROUTING_REWARD_BITS_PER_UNIT=1000000
