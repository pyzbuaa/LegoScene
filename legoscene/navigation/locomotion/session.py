"""Private stdin/stdout link for a bounded headless Isaac worker per GPU."""
import json
import os
from pathlib import Path
import select
import subprocess
import time

MARK=b'LEGOSCENE_EPISODE_SAVED '


class Session:
    def __init__(self, size=16):
        self.size=size
        self.process=None
        self.device=None
        self.completed=0

    @property
    def active(self):
        return self.process is not None and self.process.poll() is None

    def close(self):
        p,self.process=self.process,None
        if p is None:
            return
        if p.stdin:
            try:
                p.stdin.close()
            except BrokenPipeError:
                pass
        try:
            p.wait(timeout=15)
        except subprocess.TimeoutExpired:
            p.terminate()
            try:
                p.wait(timeout=12)
            except subprocess.TimeoutExpired:
                p.kill()
                p.wait()
        finally:
            p.stdout.close()

    def render(self,command,project,env,log,timeout):
        if command[1:3]!=["-m","legoscene.navigation.locomotion.run"]:
            raise ValueError("Unexpected renderer module")
        if "--headless" not in command or "--allow-shared-gpu" in command:
            raise ValueError("Series collection requires an exclusive, headless GPU")
        args=command[3:]+['--stop-on-recovery']
        device=env["CUDA_VISIBLE_DEVICES"]
        key=(device,str(project),str(command[0]))
        if not self.active or self.device!=key or self.completed>=self.size:
            self.close()
            self.process=subprocess.Popen(command[:3]+args+['--stream-plans'],env=env,cwd=project,
                stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
                start_new_session=True,bufsize=0)
            self.device=key
            self.completed=0
        else:
            self.process.stdin.write((json.dumps(args)+'\n').encode())
        proc=self.process
        dest=Path(args[args.index("--output")+1]).resolve()
        expected=MARK+str(dest).encode()
        until=time.monotonic()+timeout
        pending=b''
        try:
            while True:
                left=until-time.monotonic()
                if left<=0 or not select.select([proc.stdout],[],[],max(0,left))[0]:
                    raise TimeoutError("No completed physics episode within the configured budget")
                chunk=os.read(proc.stdout.fileno(),65536)
                if not chunk:
                    raise RuntimeError(f"Isaac worker exited before saving {dest}")
                log.buffer.write(chunk)
                log.flush()
                lines=(pending+chunk).split(b'\n')
                pending=lines.pop()
                if expected in lines:
                    self.completed+=1
                    return 0
        except BaseException:
            self.close()
            raise


def run_many(first,app,parse,simulate):
    """Reuse the launcher. Every new recording still gets a fresh physics stage."""
    import gc
    import sys
    import torch
    import isaaclab.sim as sim_utils
    from isaaclab.sensors import RayCaster
    args=first
    while True:
        if (args.mode!='collect' or not args.run or not args.headless or args.allow_shared_gpu
                or args.physical_gpu!=first.physical_gpu or args.gpu!=first.gpu
                or args.isaaclab_root!=first.isaaclab_root or not args.output):
            raise ValueError("Series device or mode changed")
        simulate(args,app)
        print(MARK.decode()+str(args.output.resolve()),flush=True)
        line=sys.stdin.readline()
        if not line:
            return
        argv=json.loads(line)
        if not isinstance(argv,list) or not all(isinstance(v,str) for v in argv):
            raise ValueError("Expected a renderer argument list")
        args=parse(argv)
        sim=sim_utils.SimulationContext.instance()
        sim.clear_all_callbacks()
        sim.clear_instance()
        sim.stop()
        del sim
        gc.collect()
        sim_utils.create_new_stage()
        # RayCaster indexes meshes by USD prim path, which is reused by other
        # scenes. A new stage must never reuse the previous scene's Warp mesh.
        RayCaster.meshes.clear()
        app.update()
        gc.collect()
        torch.cuda.empty_cache()
