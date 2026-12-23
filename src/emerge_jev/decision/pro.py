"""Canonical observable PRO state shared by the V2 dataset and Harness."""
from .state import observable, version


def pro_state(state):
    robots = state["robot"]["robots"]
    if isinstance(robots, list):
        if len(robots) != 1:
            raise ValueError("PRO requires one robot")
        robot = robots[0]
    else:
        robot, = robots.values()
    robot = observable({k: robot[k] for k in ("type", "eef_pose", "gripper_qpos", "control") if k in robot})
    if not robot:
        raise ValueError("No PRO robot observations")
    snapshot = {"robots": {"libero_mujoco": robot}}
    history = []
    for item in state["recent_history"][-4:]:
        action = item.get("action", item.get("tool"))
        if action == "execute_robot_action":
            action = "execute_policy"
        entry = {"action": action, "failed": bool(item.get("failed"))}
        for key in ("location_outcome", "verification_outcome"):
            if key in item:
                entry[key] = item[key]
        history.append(entry)
    return {**state, "robot": snapshot, "state_version": version(snapshot), "recent_history": history}
