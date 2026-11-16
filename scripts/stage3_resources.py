"""Process CPU/RSS, own GPU SM and whole-card sampling for bounded measurements."""
import gc,json,os,sys
from pathlib import Path
import subprocess,threading,time


class ResourceMonitor:
    def __init__(self,output,gpu=1):
        self.output=Path(output);self.gpu=gpu;self.state={};self.stop=threading.Event()
        self.thread=threading.Thread(target=self.run,daemon=True)
    def __enter__(self):
        self.gc_started=None;gc.callbacks.append(self.gc_event)
        self.thread.start();return self
    def __exit__(self,*args):
        self.stop.set();self.thread.join(timeout=10)
        gc.callbacks.remove(self.gc_event)
    def gc_event(self,phase,info):
        if info.get('generation')!=2:return
        if phase=='start':
            frame=sys._getframe(1);stack=[]
            for _ in range(5):
                if frame is None:break
                stack.append((frame.f_code.co_filename,frame.f_code.co_name,frame.f_lineno));frame=frame.f_back
            self.gc_started=(time.perf_counter(),time.time(),dict(self.state),stack)
        elif self.gc_started is not None:
            started,unix,state,stack=self.gc_started;self.gc_started=None
            row=dict(start_unix=unix,seconds=time.perf_counter()-started,**state,**info,stack=stack)
            with (self.output/'gc_samples.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
    def run(self):
        while not self.stop.is_set():
            begin=time.time()
            pmon=subprocess.run(['nvidia-smi','pmon','-i',str(self.gpu),'-s','um','-c','1'],capture_output=True,text=True).stdout
            card=subprocess.run(['nvidia-smi','-i',str(self.gpu),'--query-gpu=utilization.gpu,memory.used,power.draw','--format=csv,noheader,nounits'],capture_output=True,text=True).stdout.strip()
            apps=subprocess.run(['nvidia-smi','-i',str(self.gpu),'--query-compute-apps=pid,used_memory','--format=csv,noheader,nounits'],capture_output=True,text=True).stdout.strip()
            ticks=os.sysconf('SC_CLK_TCK');threads=[]
            for task in Path('/proc/self/task').iterdir():
                try:
                    stat=(task/'stat').read_text().rsplit(')',1)[1].split();threads.append((int(task.name),(int(stat[11])+int(stat[12]))/ticks))
                except OSError:pass
            status=Path('/proc/self/status').read_text().splitlines()
            own=[]
            for line in pmon.splitlines():
                f=line.split()
                if len(f)>4 and f[1]==str(os.getpid()):own.append(None if f[3]=='-' else float(f[3]))
            row=dict(start_unix=begin,end_unix=time.time(),pid=os.getpid(),**self.state,card=card,own_sm_percent=own,
                     compute_processes=apps,threads=threads,process_cpu_seconds=time.process_time(),
                     rss_kib=int(next(v for v in status if v.startswith('VmRSS:')).split()[1]))
            with (self.output/'resources.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
            self.stop.wait(1)
