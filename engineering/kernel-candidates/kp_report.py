import json,glob,sys
A='/opt/deepseek-v41/archive/codex-bench/artifacts/dsv4-recovery-20261027/fast-correct-dspark-20261104/retrieval-%s/'%sys.argv[1]
segs=len(sys.argv)>2
for f in sorted(glob.glob(A+'kp-profile-pid*.json'))[:int(sys.argv[3]) if len(sys.argv)>3 else 1]:
    d=json.load(open(f)); print(f.split('/')[-1])
    for label,spans in sorted(d['labels'].items(), key=lambda x:-x[1]['step']['steps']):
        st=spans['step']['steps']
        if st<3: continue
        print('==',label,'steps',st)
        rows=[(n,v) for n,v in spans.items() if segs or not n.startswith('seg')]
        for n,v in sorted(rows,key=lambda x:(x[0] if x[0].startswith('seg') else '', -x[1]['gpu_ms'])):
            print('  %-40s calls/step %7.1f gpu %9.2f ms  host %9.2f ms'%(n,v['calls']/st,v['gpu_ms']/st,v['host_ms']/st))
