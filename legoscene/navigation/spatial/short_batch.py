"""Resumable quota collection across scenes. Index by scene plus ordered XYZ endpoints."""
import argparse
import math
import os
import shutil
import collections
import contextlib
import fcntl
from pathlib import Path
import time
import traceback

from .collection import capture, endpoint_key, fingerprint, save
from .io import read, read_lines, identity, file_hash, seal, write, write_lines
from .pipeline import load_tasks
from ..locomotion.run import resources


@contextlib.contextmanager
def ledger(root):
    with (root/"ledger.lock").open("a") as stream:
        fcntl.flock(stream.fileno(),fcntl.LOCK_EX)
        path = root/"ledger.json"
        db = read(path) if path.exists() else {"records":{}, "active":{}, "problems":[]}
        yield db
        save(path,db)
        targets=read(root/"settings.json")["targets"]
        summary={}
        for k,n in targets.items():
            rows=[r for r in db["records"].values() if r["action"]==k]
            done=sum(r["state"]=="success" for r in rows)
            summary[k]=dict(target=n, eligible=done, routes=len(rows),
                first_success=sum(r["attempts"][0].get("physical_status")=="success" for r in rows if r.get('attempts')),
                arrived=sum(r["attempts"][-1].get("physical_status")=="success" for r in rows if r.get('attempts')),
                attempts=sum(len(r.get("attempts",())) for r in rows),
                failures=dict(collections.Counter(r["reason"] for r in rows if r["state"]!="success")),
                by_scene=dict(collections.Counter(r["scene"] for r in rows if r["state"]=="success")))
        for group in summary.values():
            n=group['routes']
            group['arrived_rate']=group['arrived']/n if n else None
            group['eligible_rate']=group['eligible']/n if n else None
        save(root/"progress.json",dict(updated=time.time(),groups=summary,
             active=db["active"],technical_errors=len(db["problems"]),
             complete=all(v["eligible"]==v["target"] for v in summary.values())))


def alignment(task):
    """Total entry and exit heading differences, independent of the scene axes."""
    points=task["route"]["waypoints"]
    yaw=[math.atan2(b[1]-a[1],b[0]-a[0]) for a,b in zip(points,points[1:])]
    if len(yaw)<2:
        return 0.
    return abs(math.remainder(yaw[1]-yaw[0],2*math.pi))+abs(math.remainder(yaw[-1]-yaw[-2],2*math.pi))


def uphill_variant(src,task,speed):
    """Change only a simulation speed in an independently sealed plan."""
    if task["task"]!="upstairs" or task.get("collection_profile")!="action" or not 0.<speed<=1.:
        raise ValueError("Expected a supported short ascent speed")
    dest=src.parent/f'cruise_{speed:.3f}'/src.name
    if not dest.exists():
        _,report,items=load_tasks(src)
        pending=dest.parent/('.preparing_'+str(os.getpid())+'_'+str(time.time_ns()))
        pending.mkdir(parents=True)
        for r in items:
            r["forward_speed_m_s"]=speed
        write_lines(pending/"episodes.jsonl",items)
        if (src/'planning_paths.jsonl').exists():
            shutil.copy2(src/'planning_paths.jsonl',pending/'planning_paths.jsonl')
        report.pop("identity")
        report['input_sha256'][str(src/'sampling_report.json')]=file_hash(src/'sampling_report.json')
        report['input_sha256'][str(src/'episodes.jsonl')]=file_hash(src/'episodes.jsonl')
        report.update(episodes_sha256=file_hash(pending/'episodes.jsonl'),sim_ascent_speed_m_s=speed)
        write(pending/'sampling_report.json',seal(report))
        pending.rename(dest)
    return dest


def select(root,db,gpu,settings):
    if gpu in db["active"]:
        return db["active"][gpu]
    used=set(db["records"])|{v["key"] for v in db["active"].values()}
    active=collections.Counter(v["action"] for v in db["active"].values())
    done=collections.Counter(r["action"] for r in db["records"].values() if r["state"]=="success")
    calls=collections.Counter((r["action"],r["scene"]) for r in list(db["records"].values())+list(db["active"].values()))
    # Rotate by task and scene, preserving the pseudorandom ordering inside each pool.
    groups=settings["gpu_tasks"].get(gpu,[])
    groups=[k for k in groups if done[k]+active[k]<settings["targets"][k]]
    if not groups:
        return None
    counts=collections.Counter(r["action"] for r in db["records"].values())
    for k in sorted(set(groups),key=lambda k:((counts[k]+active[k])/groups.count(k),groups.index(k))):
        folders=[]
        for folder in settings["scenes"][k]:
            count=calls[k,folder]
            folders.append((count/settings.get("scene_weights",{}).get(k,{}).get(folder,1.),folder))
        for _,scene in sorted(folders,key=lambda v:v[0]):
            for marker in sorted((root/'pools'/k/scene).glob('*/complete.json')):
                meta=read(marker)
                if not meta['count']: continue
                taskdir=Path(meta['plan'])
                pool=read_lines(taskdir/'episodes.jsonl')
                if k=='upstairs':
                    # Prefer a short, aligned landing; keep random order for equivalent pairs.
                    pool.sort(key=lambda t:round(alignment(t),1))
                for task in pool:
                    # An endpoint pair cannot be admitted twice under a different seed.
                    key=identity([k,*endpoint_key(task)])
                    if key in used or key in settings.get("excluded_trials",[]): continue
                    if task["task"]!=k or task["scene_id"]!=scene: raise ValueError("pool mismatch")
                    if k=='upstairs':
                        if alignment(task)>settings.get("max_ascent_turn",math.inf):
                            continue
                        taskdir=uphill_variant(taskdir,task,settings['uphill_speed'])
                    job=dict(key=key,action=k,scene=scene,plan=str(taskdir),id=task["episode_id"],
                             seed=meta['seed'],route=fingerprint(task),started=time.time())
                    db["active"][gpu]=job
                    return job
    return None


def run_one(root,gpu,session=None):
    settings=read(root/"settings.json")
    if settings.get("targets", {}).get("under_table"):
        raise ValueError("Under-table routes are for geometric planning only")
    if not (session and session.active) and not resources(int(gpu))['idle']:
        return "busy"
    with ledger(root) as db:
        job=select(root,db,gpu,settings)
    if not job:
        return "waiting"
    print(time.strftime('%F %T'),gpu,job['action'],job['scene'],job['id'],job['key'][:10],flush=True)
    p=Path(job["plan"])
    _,_,tasks=load_tasks(p)
    task,=[t for t in tasks if t["episode_id"]==job["id"]]
    assert fingerprint(task)==job["route"]
    result=capture((p,task),int(gpu),dict(language="zh",retries=0,timeout_s=900,session=session))
    if result.get('state')=='success' and not (result.get('quality',{}).get('accepted') and result.get('source')):
        raise ValueError('Refusing unverified admission')
    row={**job, **{k:v for k,v in result.items() if k!="key"}, "ended":time.time()}
    with ledger(root) as db:
        assert db['active'][gpu]['key']==job['key']
        if result["state"]=="error":
            db['problems'].append(dict(key=job['key'],reason=row.get("reason"),ended=row['ended']))
            failures=sum(p['key']==job['key'] for p in db['problems'])
            if failures<3:
                print("Retry technical failure",result.get("reason"),flush=True)
                return "retry"
        assert job['key'] not in db['records']
        db['records'][job['key']]=row
        del db['active'][gpu]
    print(time.strftime('%F %T'),row["state"],row.get("reason"),flush=True)
    return row['state']


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--gpu',type=int,required=True)
    args=parser.parse_args()
    root=args.root.resolve()
    gpu=str(args.gpu)
    from ..locomotion.session import Session
    worker=Session()
    with contextlib.closing(worker), (root/f"gpu{gpu}.lock").open("a") as lock:
        fcntl.flock(lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
        while not (root/"pause").exists():
            if (root/f"pause{gpu}").exists():
                return
            try:
                if (root/"progress.json").exists() and read(root/"progress.json")["complete"]:
                    return
                shared=read(root/'settings.json').get("reuse_isaac",False)
                if not shared or worker.completed>=worker.size:
                    worker.close()
                status=run_one(root,gpu,worker if shared else None)
                if status in ("busy","waiting","retry","error"):
                    worker.close()
                    time.sleep(25)
            except Exception:
                worker.close()
                traceback.print_exc()
                time.sleep(30)


if __name__=="__main__":
    main()
