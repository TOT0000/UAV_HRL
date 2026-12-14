# P8 switch set = P7 full, but task reassignment = new_roi_periodic (20 s) with the original
# sustained-COM-outage fallback; the P7 degradation trigger is off.
source /c/Users/admin/Desktop/112503003/verification_20261210/p7_env.sh
export UAV_VERIFY_TRIGGER_MODE=new_roi_periodic
export UAV_VERIFY_P7_TRIGGER=0
unset UAV_VERIFY_P7_NO_DELIVERY
