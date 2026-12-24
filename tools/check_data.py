"""Ask the source of every dataset whether the file is still there. Nothing is downloaded beyond the first kilobyte of each.

    pixi run test-data                 all datasets
    pixi run test-data pbmc3k bsa_mzml only some

ok           the file is there and has the expected size
gone         the source says it does not exist: choose a new source or a new dataset
changed      it exists with another size: the checksum will refuse it
unreachable  no answer from this machine (offline, blocked host, server down): try again or from another network
"""
import sys
import time

from seqlab import data

if __name__ == "__main__":
    names = sys.argv[1:] or list(data.registry().index); count = {}
    for name in names:
        r = data.reachable(name); count[r["state"]] = count.get(r["state"], 0) + 1
        if r["state"] != "ok" or len(names) <= 20: print(f"{r['state']:12s} {name:28s} {r['reason']}", flush=True)
        time.sleep(0.2)
    if not sys.argv[1:]:
        from seqlab import api
        for r in api.requests_used():
            s = api.reachable(r["url"], r["params"] or None, r.get("headers")); count[s["state"]] = count.get(s["state"], 0) + 1; names.append(r["url"])
            if s["state"] != "ok": print(f"{s['state']:12s} {api.full_url(r['url'], r['params'] or None)[:90]}  {s['reason']}", flush=True)
    print("\n" + ", ".join(f"{v} {k}" for k, v in sorted(count.items())) + f" of {len(names)} datasets and web requests.")
    sys.exit(1 if count.get("gone") or count.get("changed") else 0)
