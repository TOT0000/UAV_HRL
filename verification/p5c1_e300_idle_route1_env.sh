# P5C target 1% (300-episode exploration decay, 300 episodes) + idle UAVs controlled by the agent
# + the P7 routing package (routing DVP target 1%, relative lambda_cost update eta 0.13 cap 3,
# routing reward in Mbit, cost term scaled by b-bar). Movement layer keeps original P5C settings.
source /c/Users/admin/Desktop/112503003/verification_20261210/p5c1_e300_route1_env.sh
export UAV_VERIFY_IDLE_AGENT=1
