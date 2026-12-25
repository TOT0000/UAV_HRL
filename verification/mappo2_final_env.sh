# MAPPO baseline, corrected for bounded continuous actions: initial std 0.2 (the TD3 starting exploration noise)
# and no entropy bonus. Everything else identical to mappo_final_env.sh.
source "$(dirname -- "${BASH_SOURCE[0]}")/mappo_final_env.sh"
export UAV_VERIFY_MAPPO_INIT_STD=0.2 UAV_VERIFY_MAPPO_ENTROPY=0
