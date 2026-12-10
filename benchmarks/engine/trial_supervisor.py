"""Linux worker supervision. Wall timeout is not a measured fit time."""
import json, subprocess, time
from pathlib import Path
from trial_checkpoint import TrialStore
from adaptive_cap_search import MAX_TRIAL_WALL_S


def supervise(cmd, env, job, *, adaptive, emit=print, wall_limit=MAX_TRIAL_WALL_S, max_restarts=32):
    job=Path(job); active=job/'active_trial.json'; log=job/'worker.log'
    for attempt in range(max_restarts+1):
        active.unlink(missing_ok=True)
        with log.open('a') as f, log.open('r') as reader:
            reader.seek(0,2)
            proc=subprocess.Popen(cmd,env=env,stdout=f,stderr=subprocess.STDOUT)
            timeout=None
            def drain():
                for line in reader:
                    if any(x in line for x in (' BEGIN ', ' complete ', ' cap ', 'TRIAL_REUSE', 'TRIAL_BEGIN', 'RESUME SKIP', 'Triton audit', 'WARNING:', 'PROGRESS ')):
                        emit(line.rstrip(),flush=True)
            try:
                while proc.poll() is None:
                    drain()
                    if adaptive and active.exists():
                        try: state=json.loads(active.read_text())
                        except FileNotFoundError: state=None
                        if state and time.monotonic()-state['start_monotonic']>wall_limit:
                            timeout=state;proc.kill();proc.wait();break
                    time.sleep(.5)
                drain()
            finally:
                if proc.poll() is None:proc.kill();proc.wait()
            if timeout is None:return proc.returncode
            ident=timeout['identity']; store=TrialStore(timeout['root'],ident);cap=timeout['cap']
            # If the worker had just committed a valid measurement before kill, keep it.
            if store.load(cap) is None:
                store.save(cap,dict(censored=True,elapsed_ms=None,official_early_stop=False,
                                    actual_iterations=None,operational_wall_limit_s=wall_limit),[])
            active.unlink(missing_ok=True)
            msg=f'WATCHDOG {ident["method"]} {ident["dataset"]} {ident["seed"]} {ident["init"]} cap={cap} wall>{wall_limit:g}s; restarting worker ({attempt+1})'
            f.write(msg+'\n');f.flush();emit(msg,flush=True)
    return 124
