import csv,glob,os,shutil,subprocess
from concurrent.futures import ThreadPoolExecutor
jobs=[]
for line in open('lasot_clips.txt'):
    seq,start,*rest=line.split(); tags=''
    if rest[-1]=='distractor': tags='distractor'; rest=rest[:-1]
    jobs.append((seq,start,' '.join(rest),tags))
def run(j):
    seq,start,prompt,tags=j
    if os.path.exists(f'tmp/{seq}/clips.csv'): return seq+' cached'
    for _ in range(3):
        r=subprocess.run(['python','lasot.py','--seq',seq,'--start',start,'--prompt',prompt,'--tags',tags,'--out',f'tmp/{seq}'],capture_output=True,text=True)
        if r.returncode==0: return seq+' ok'
    return seq+' FAIL '+r.stderr[-300:]
with ThreadPoolExecutor(3) as ex:
    for m in ex.map(run,jobs): print(m,flush=True)
os.makedirs('data2',exist_ok=True); rows=[]
for seq,*_ in jobs:
    d=f'tmp/{seq}'
    if not os.path.exists(f'{d}/clips.csv'): continue
    for f in glob.glob(f'{d}/{seq}.*'): shutil.move(f,'data2/')
    rows+=list(csv.DictReader(open(f'{d}/clips.csv')))
with open('data2/clips.csv','w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=['clip','prompt','category','tags','video']); w.writeheader(); w.writerows(rows)
print(len(rows),'clips')
