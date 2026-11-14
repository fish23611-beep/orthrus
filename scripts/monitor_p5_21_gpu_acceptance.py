#!/usr/bin/env python3
"""只读显示验收控制器、步骤及真实退出码；不初始化CUDA。"""
import argparse
import json
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('output',type=Path);a=p.parse_args()
state=json.loads((a.output/'controller.json').read_text());print('状态：',state['status'],' 控制器/Wrapper PID：',state['pid'],state['wrapper_pid'])
print('源码提交：',state['source_commit'])
for s in state['steps']:print(s['name'],'GPU',s['physical_gpu'],s['status'],'pid=',s.get('pid'),'exit_code=',s.get('exit_code'))
for name in ('exit_code','wrapper_exit_code'):
    path=a.output/name;print(name+':',path.read_text().strip() if path.exists() else '尚未退出')
