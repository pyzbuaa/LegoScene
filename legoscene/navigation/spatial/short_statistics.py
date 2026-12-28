"""Report terminal endpoint pairs separately from attempts and validated exports."""
from collections import Counter
import time


def summarize(db, checked, targets):
    """Use all terminal routes, including technical errors, without counting retries twice."""
    records=db["records"]
    for key,item in checked.items():
        src=records.get(key)
        if (not src or src["state"]!="success" or item["scene"]!=src["scene"]
                or item["task"]!=src["action"] or item["key"]!=key):
            raise ValueError("Published index differs from the capture ledger")
    def counts(pairs):
        n=len(pairs)
        rows=[v for _,v in pairs]
        attempts=[v.get("attempts",[]) for v in rows]
        arrivals=sum(bool(a) and a[-1].get("physical_status")=="success" for a in attempts)
        admitted=sum(key in checked for key,_ in pairs)
        eligible=sum(v["state"]=="success" for v in rows)
        failed=Counter(v.get("reason") or v["state"] for v in rows if v["state"]!="success")
        return dict(routes=n,attempts=sum(map(len,attempts)),arrived=arrivals,
            first_arrived=sum(bool(a) and a[0].get("physical_status")=="success" for a in attempts),
            validated=admitted,awaiting_export=eligible-admitted,
            arrived_rate=arrivals/n if n else None,validated_rate=admitted/n if n else None,
            failures=dict(failed),
            quality_reasons=dict(Counter(q for v in rows for q in v.get("quality",{}).get("reasons",[]))))
    pairs=list(records.items())
    def grouping(pairs):
        return {k:counts([(key,v) for key,v in pairs if v["action"]==k]) for k in targets}
    scenes=sorted({r["scene"] for r in records.values()})
    return dict(updated=time.time(),overall=counts(pairs),by_action=grouping(pairs),
        by_scene={s:grouping([(key,v) for key,v in pairs if v["scene"]==s]) for s in scenes},
        targets=targets,active=len(db["active"]),technical_events=len(db.get("problems",[])))
