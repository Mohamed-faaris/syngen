#!/usr/bin/env python3
"""Isolated CPU/RAM/GPU-activity measurements for SynGen renderer processes.

Jetson Orin uses unified memory. The script reports renderer-process peak RSS
and system RAM deltas; it does not invent a discrete per-process VRAM metric.
tegrastats GR3D utilization is recorded where available.
"""
from __future__ import annotations
import argparse, csv, json, os, re, select, subprocess, sys, time
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]


def read_status(pid):
    values={}
    try:
        for line in Path(f'/proc/{pid}/status').read_text().splitlines():
            if line.startswith(('VmRSS:','VmHWM:')):
                key,val=line.split(':',1); values[key]=int(val.strip().split()[0])
    except (OSError,ValueError): pass
    return values


def process_tree(pid):
    result={pid}; pending=[pid]
    while pending:
        current=pending.pop()
        try: children=Path(f'/proc/{current}/task/{current}/children').read_text().split()
        except OSError: children=[]
        for child in children:
            child=int(child)
            if child not in result: result.add(child); pending.append(child)
    return result


def process_start_ticks(pid):
    try:
        stat=Path(f'/proc/{pid}/stat').read_text()
        fields=stat.rsplit(')',1)[1].split()
        return int(fields[19])  # field 22: process start time since boot
    except (OSError,ValueError,IndexError):
        return None


def detached_renderer_processes(start_ticks):
    """Track Blender processes that BlenderProc launches in a new session."""
    if start_ticks is None:
        return set()
    found=set()
    for entry in Path('/proc').iterdir():
        if not entry.name.isdigit():
            continue
        pid=int(entry.name)
        try:
            current_start=process_start_ticks(pid)
            if current_start is None or current_start < start_ticks:
                continue
            cmdline=(entry/'cmdline').read_bytes().replace(b'\x00',b' ').decode('utf-8','ignore').lower()
            if 'blender' in cmdline or 'blenderproc' in cmdline:
                found.add(pid)
        except OSError:
            continue
    return found


def mem_available_kb():
    try:
        for line in Path('/proc/meminfo').read_text().splitlines():
            if line.startswith('MemAvailable:'): return int(line.split()[1])
    except OSError: pass
    return None


def parse_tegrastats(line):
    out={}
    m=re.search(r'RAM\s+(\d+)/(\d+)MB',line)
    if m: out['ram_used_mb']=int(m.group(1)); out['ram_total_mb']=int(m.group(2))
    m=re.search(r'GR3D_FREQ\s+(\d+)%',line)
    if m: out['gr3d_percent']=int(m.group(1))
    m=re.search(r'EMC_FREQ\s+(\d+)%',line)
    if m: out['emc_percent']=int(m.group(1))
    return out


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--backends',default='lightweight,moderngl,eevee,blenderproc,mitsuba')
    p.add_argument('--scenes',type=int,default=12)
    p.add_argument('--width',type=int,default=640)
    p.add_argument('--height',type=int,default=480)
    p.add_argument('--output',type=Path,default=ROOT/'artifacts/reports/renderer-resource-benchmark')
    p.add_argument('--python',default=sys.executable)
    p.add_argument('--sample-interval',type=float,default=0.25)
    a=p.parse_args(); a.output.mkdir(parents=True,exist_ok=True)
    results=[]
    for backend in [x.strip() for x in a.backends.split(',') if x.strip()]:
        worker_json=a.output/f'{backend}.json'
        cmd=[a.python,str(ROOT/'scripts/_renderer_resource_worker.py'),
             '--backend',backend,'--scenes',str(a.scenes),'--width',str(a.width),
             '--height',str(a.height),'--output',str(worker_json)]
        env=dict(os.environ); env['PYTHONPATH']=str(ROOT/'src')
        proc=subprocess.Popen(cmd,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,env=env)
        worker_start_ticks=process_start_ticks(proc.pid)
        available_before=mem_available_kb(); peak_tree_rss=0; peak_individual_hwm=0
        tracked_external_pids=set()
        peak_system_delta=None; peak_system_used_mb=None; max_gr3d=None; max_emc=None; samples=0
        stats=None
        if Path('/usr/bin/tegrastats').exists() or subprocess.run(['bash','-lc','command -v tegrastats >/dev/null'],capture_output=True).returncode==0:
            try: stats=subprocess.Popen(['tegrastats','--interval','500'],stdout=subprocess.PIPE,stderr=subprocess.DEVNULL,text=True)
            except OSError: stats=None
        output_lines=[]
        try:
            while proc.poll() is None:
                tree=process_tree(proc.pid)
                if backend in ('eevee','blenderproc'):
                    external=detached_renderer_processes(worker_start_ticks)
                    tracked_external_pids.update(external)
                    tree.update(external)
                current_rss=0
                for pid in tree:
                    status=read_status(pid); current_rss+=status.get('VmRSS',0)
                    peak_individual_hwm=max(peak_individual_hwm,status.get('VmHWM',0))
                peak_tree_rss=max(peak_tree_rss,current_rss)
                avail=mem_available_kb()
                if available_before is not None and avail is not None:
                    used_delta=max(0,available_before-avail)
                    peak_system_delta=used_delta if peak_system_delta is None else max(peak_system_delta,used_delta)
                if stats and stats.stdout:
                    ready,_,_=select.select([stats.stdout],[],[],0)
                    if ready:
                        line=stats.stdout.readline()
                        parsed=parse_tegrastats(line)
                        if 'ram_used_mb' in parsed:
                            samples+=1
                            peak_system_used_mb=max(peak_system_used_mb or 0,parsed['ram_used_mb'])
                        if 'gr3d_percent' in parsed: max_gr3d=max(max_gr3d or 0,parsed['gr3d_percent'])
                        if 'emc_percent' in parsed: max_emc=max(max_emc or 0,parsed['emc_percent'])
                time.sleep(a.sample_interval)
            captured=proc.stdout.read() if proc.stdout else ''
            if captured: output_lines=captured.splitlines()[-30:]
        finally:
            if stats:
                stats.terminate()
                try: stats.wait(timeout=2)
                except subprocess.TimeoutExpired: stats.kill()
        row={'backend':backend,'return_code':proc.returncode,'process_tree_peak_rss_kb':peak_tree_rss,
             'peak_individual_process_hwm_kb':peak_individual_hwm,
             'peak_system_ram_delta_kb':peak_system_delta,
             'peak_system_ram_used_mb':peak_system_used_mb,'max_gr3d_percent':max_gr3d,
             'max_emc_percent':max_emc,'tegrastats_samples':samples,
             'tracked_external_renderer_processes':len(tracked_external_pids),
             'worker_result':json.loads(worker_json.read_text()) if worker_json.exists() else None,
             'tail':output_lines}
        results.append(row)
        print(json.dumps({k:v for k,v in row.items() if k!='tail'},default=str),flush=True)
    report={'device':os.uname().machine,'platform':os.uname().sysname,'scenes':a.scenes,
            'resolution':[a.width,a.height],
            'memory_note':'Orin unified memory: process-tree RSS and system RAM deltas are reported; a discrete per-process VRAM counter is not exposed by tegrastats.',
            'results':results}
    (a.output/'resource_benchmark.json').write_text(json.dumps(report,indent=2)+'\n')
    columns=['backend','return_code','process_tree_peak_rss_kb','peak_individual_process_hwm_kb',
             'peak_system_ram_delta_kb','peak_system_ram_used_mb','max_gr3d_percent','max_emc_percent',
             'tegrastats_samples','tracked_external_renderer_processes','worker_result']
    with (a.output/'resource_benchmark.csv').open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=columns); writer.writeheader()
        for row in results: writer.writerow({key:json.dumps(row.get(key),sort_keys=True) if key=='worker_result' else row.get(key) for key in columns})
    print('REPORT',a.output/'resource_benchmark.json')
    print('CSV',a.output/'resource_benchmark.csv')

if __name__=='__main__': main()
