# MATD3 baseline on the final version: identical to final_env.sh except that every UAV's twin critics see the
# global state and the actions of all UAVs (individual rewards, parameter-shared actor and critic).
source "$(dirname -- "${BASH_SOURCE[0]}")/final_env.sh"
export UAV_VERIFY_MARL=matd3_local
