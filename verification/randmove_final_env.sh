# Random trajectory-planning layer: uniform random movement for the whole training run (the movement learner is
# never updated); routing (Safe-DDQN, per-UAV reward) and task assignment are trained/run as in final_env.sh.
# Evaluations use the same uniform random movement (UAV_VERIFY_EVAL_RANDOM_MOVEMENT=1).
source "$(dirname -- "${BASH_SOURCE[0]}")/final_env.sh"
export UAV_VERIFY_TRAIN_RANDOM_MOVEMENT=1 UAV_VERIFY_EVAL_RANDOM_MOVEMENT=1
