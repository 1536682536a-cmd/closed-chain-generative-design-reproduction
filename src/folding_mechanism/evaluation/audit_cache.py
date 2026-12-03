"""Share only completed frozen reduction decisions, outside the search clock."""
from collections import Counter
from contextlib import closing
import sqlite3
from unittest.mock import patch

from folding_mechanism.paths import default_work_dir
from folding_mechanism.physics import corpus as physics
from .online_engine import Budget as OriginalBudget
from folding_mechanism.generative import repair_guidance

DATABASE = default_work_dir() / "reduction_cache.sqlite3"
# The archived physics-constructor ID omits the chosen input stroke.
ARCHIVE_BOUND_SOURCES={"guided_initial","guided_flow_repair","local_refinement"}


def archived_key(task, candidate):
    return f"{task[0]}:{task[1]}:{candidate}"


def connect():
    conn=sqlite3.connect(DATABASE,timeout=30)
    conn.execute("PRAGMA busy_timeout=30000")
    return conn


def initialize(archived_trials=()):
    with closing(connect()) as db, db:
        db.execute("PRAGMA journal_mode=WAL")
        db.execute("CREATE TABLE IF NOT EXISTS decisions "
                   "(namespace TEXT, key TEXT, reducible INTEGER, status TEXT, PRIMARY KEY(namespace,key))")
        resolved, conflicting = {}, set()
        for trial in archived_trials:
            for row in trial["observations"]:
                candidate=row.get("candidate_id")
                is_reducible=row.get("reducible")
                if (row["candidate_source"] not in ARCHIVE_BOUND_SOURCES or type(is_reducible) is not bool
                        or (not is_reducible and not row["qualifies"])):
                    continue
                key=archived_key(trial["task"],candidate)
                if key in resolved and resolved[key]!=is_reducible:
                    conflicting.add(key)
                resolved[key]=is_reducible
        db.executemany("INSERT OR IGNORE INTO decisions VALUES ('archived',?,?,?)",
          [(key,int(flag),"SEALED_Prior_FIX_V2_DECISION") for key,flag in resolved.items() if key not in conflicting])
    return len(resolved)-len(conflicting)


class CachedBudget(OriginalBudget):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.review_record=None
        self.projection_stats=Counter()

    def instrument(self):
        stack=super().instrument()
        original=physics.physical_review.review_frames
        def observe(record,*args,**kwargs):
            previous=self.review_record
            self.review_record=record
            try:
                return original(record,*args,**kwargs)
            finally:
                self.review_record=previous
        stack.enter_context(patch.object(physics.physical_review,"review_frames",observe))
        solve_guide=repair_guidance.solve_guide
        solve_closure=physics.constructor.solve_guided_closure
        active_guide=False
        reached=0
        def observed_closure(*args,**kwargs):
            nonlocal reached
            if active_guide:
                reached+=1
            return solve_closure(*args,**kwargs)

        def observed_guide(*args,**kwargs):
            nonlocal active_guide, reached
            active_guide, reached=True, 0
            try:
                record=solve_guide(*args,**kwargs)
                self.projection_stats.update(guide_trials=1, guide_svd_calls=reached,
                                             admitted=int(record is not None))
                return record
            finally:
                active_guide=False

        stack.enter_context(patch.object(physics.constructor,"solve_guided_closure",observed_closure))
        stack.enter_context(patch.object(repair_guidance,"solve_guide",observed_guide))
        return stack

    def bounded_reduction(self,function,*args,**kwargs):
        if self.review_record is None or not args:
            return super().bounded_reduction(function,*args,**kwargs)
        record=self.review_record
        task=(record["task"]["target_fold_angle_deg"],record["task"]["aircraft"]["H"])
        key=physics.identity([physics.task_key(record["task"]),args[0].signature,record["drive_pair"],
                              record["delta_deg"],record["id"]])
        with closing(connect()) as db, db:
            row=db.execute("SELECT reducible,status FROM decisions WHERE namespace='online' AND key=?",(key,)).fetchone()
            if row is None and record.get("candidate_source") in ARCHIVE_BOUND_SOURCES:
                row=db.execute("SELECT reducible,status FROM decisions WHERE namespace='archived' AND key=?",
                               (archived_key(task,record["id"]),)).fetchone()
        if row is not None:
            self.charge("reduction_cache_hit")
            return {"status":row[1],"reducible":bool(row[0]),"trials":[]}
        result=super().bounded_reduction(function,*args,**kwargs)
        if type(result.get("reducible")) is bool:
            with closing(connect()) as db, db:
                db.execute("INSERT OR IGNORE INTO decisions VALUES ('online',?,?,?)",
                           (key,int(result["reducible"]),result["status"]))
        return result
