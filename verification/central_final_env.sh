# central_td3 baseline on the final version: identical to final_env.sh except for the movement-layer architecture
# (see UAV_HRL_verify/verify_baselines.py).
source "$(dirname -- "${BASH_SOURCE[0]}")/final_env.sh"
export UAV_VERIFY_MARL=central_td3
