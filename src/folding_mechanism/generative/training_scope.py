"""Exclude reserved tasks and topologies from the training data."""


def allowed_training(row, division):
    held_roles = set(division["test_topologies"]) | set(division["validation_archive_roles"])
    held_tasks = {tuple(x) for x in division["test_tasks"]} | {tuple(division["validation_task"])}
    task = (row["target_fold_angle_deg"], row["H"])
    return (not held_roles.intersection({row["role_graph_id"], row.get("source_role_graph_id")})
            and task not in held_tasks and tuple(row.get("parent_task", task)) not in held_tasks)
