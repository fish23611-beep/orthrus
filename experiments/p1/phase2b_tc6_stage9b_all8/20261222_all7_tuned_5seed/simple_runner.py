import fcntl, json, os, shutil, subprocess, sys, time, traceback
from protocol import D, manifest, read, save
import core

gpu = int(sys.argv[1])
mask = ["0-7,16-23", "8-15,24-31"][gpu]
os.environ.update(CUDA_VISIBLE_DEVICES=str(gpu), OMP_NUM_THREADS="4", MKL_NUM_THREADS="4",
                  OPENBLAS_NUM_THREADS="4", NUMEXPR_NUM_THREADS="4")
jobs = {x["cell_id"]: x for x in read(D/"dispatch.json")}
need = {k: core.MIN_VRAM_MIB.get((x["method"], x["dataset"]), 3000) for k,x in jobs.items()}
order = sorted(jobs, key=need.get, reverse=gpu == 0)
claim = D/"claim.lock"
pause = D/"pause_gpu0"
print(core.now_iso(), "simple_runner", gpu, os.getpid())
prev = read(claim)["in_progress"].get(str(gpu))
while True:
    paused = gpu == 0 and pause.exists()
    free = core.gpu_free_mib(gpu)
    path = D/"cells"/str(prev)/"STATUS.json"
    finished = prev and path.exists() and read(path)["status"] == "DONE"
    with claim.open("r+") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        start = time.perf_counter()
        state = json.load(fh)
        active = state["in_progress"]
        active.pop(str(gpu), None)
        if finished:
            state["remaining"].remove(prev)
        remaining = set(state["remaining"])
        cid = next((k for k in order if k in remaining and k not in active.values()
                    and need[k] <= free - (1500 if gpu == 0 else 500)), None)
        if paused: cid = None
        if cid:
            active[str(gpu)] = cid
        if prev or cid:
            fh.seek(0)
            fh.write(json.dumps(state))
            fh.truncate()
    prev = cid
    if paused: break
    if not remaining:
        if gpu == 1:
            subprocess.run([sys.executable, "-c", "from summarize_all8_tuned_5seed import _run_summarize_locked as summarize; summarize()"], cwd=D, check=True)
        break
    if not cid:
        time.sleep(10)
        continue
    print(core.now_iso(), "claim", cid, free, need[cid], round((time.perf_counter()-start)*1000,2), "ms")
    x = jobs[cid]
    c = D/"cells"/cid
    try:
        if (c/"STATUS.json").exists() and read(c/"STATUS.json")["status"] == "DONE":
            continue
        if not core.run_one_cell(x, gpu, mask, manifest):
            continue
        t = read(c/"phase_telemetry.json")["training"]
        save(c/"STATUS.json", dict(status="DONE", cell_id=cid, path=str(c), source=x["source"],
             selection_mode="min_val_loss" if any(v is not None for v in t.get("val_loss_history",{}).values()) else "last_epoch",
             selected_epoch=t["selected_epoch"], total_epochs=len(t["train_epoch_times_s"]),
             configured_epochs=x["num_epochs"], num_submodels=t.get("num_submodels")))
    except Exception:
        traceback.print_exc()
    finally:
        for p in (D/"work_art"/cid, core.DUCKDB_SHM_BASE/cid, D/"tmp"/f"gpu{gpu}"):
            shutil.rmtree(p, ignore_errors=True)
