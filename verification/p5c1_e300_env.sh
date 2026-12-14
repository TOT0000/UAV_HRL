# P5C target 1% re-run for 300 episodes with both exploration schedules decayed over 300 episodes.
# Same switches as the original P5C_target1_fixed run (periodic 20 s reassignment, original delay-cost units
# and absolute dual update, routing target 5%), plus the exploration / episode overrides.
for v in $(env | grep -o '^UAV_VERIFY_[A-Z0-9_]*'); do unset "$v"; done
export UAV_VERIFY_FACTORED=1 UAV_VERIFY_FACTORED_ATTRIB=1 UAV_VERIFY_PBRS=1 UAV_VERIFY_PBRS_CONN=1
export UAV_VERIFY_MU_TARGET=0.01 UAV_VERIFY_LOCK_MIN_BITS=1
export UAV_VERIFY_EXPLORATION_DECAY_EPISODES=300 UAV_VERIFY_EPISODES=300
