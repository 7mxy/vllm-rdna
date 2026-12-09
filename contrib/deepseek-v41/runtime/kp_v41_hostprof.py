"""In-process host sampling profiler (DSV4_KP_HOSTPROF=1): a daemon thread samples the MAIN thread's Python stack every
DSV4_KP_HOSTPROF_MS (2 ms) during [DELAY, DELAY+DUR] seconds after process start and writes aggregated stacks to
DSV4_KP_HOSTPROF_DIR/<pid>.json (leaf self-counts, top-3-frame counts, full-stack top 60). Works where ptrace (py-spy) is
not allowed (yama ptrace_scope=1). Installed from sitecustomize in every process (engine core, workers)."""
import collections, json, os, sys, threading, time


def _fmt(f):
    c = f.f_code
    return '%s:%s:%d' % (os.path.basename(c.co_filename), c.co_name, f.f_lineno)


def install():
    if os.environ.get('DSV4_KP_HOSTPROF') != '1' or getattr(sys, '_kp_hostprof', False):
        return
    sys._kp_hostprof = True
    main_id = threading.main_thread().ident
    t0 = time.time()
    delay = float(os.environ.get('DSV4_KP_HOSTPROF_DELAY', '1150'))
    dur = float(os.environ.get('DSV4_KP_HOSTPROF_DUR', '40'))
    period = float(os.environ.get('DSV4_KP_HOSTPROF_MS', '2')) / 1e3
    out = os.environ.get('DSV4_KP_HOSTPROF_DIR', '/tmp')

    def run():
        while time.time() - t0 < delay:
            time.sleep(1.0)
        leaf, top3, full = collections.Counter(), collections.Counter(), collections.Counter()
        n = 0
        end = time.time() + dur
        while time.time() < end:
            fr = sys._current_frames().get(main_id)
            if fr is not None:
                st = []
                f = fr
                while f is not None and len(st) < 40:
                    st.append(_fmt(f)); f = f.f_back
                leaf[st[0]] += 1
                top3[' < '.join(st[:3])] += 1
                full[' < '.join(st[:14])] += 1
                n += 1
            time.sleep(period)
        try:
            os.makedirs(out, exist_ok=True)
            json.dump({'pid': os.getpid(), 'argv': sys.argv[:3], 'samples': n, 'period_ms': period * 1e3,
                       'leaf': leaf.most_common(80), 'top3': top3.most_common(80), 'full': full.most_common(60)},
                      open(os.path.join(out, '%d.json' % os.getpid()), 'w'), indent=0)
        except Exception as e:
            sys.stderr.write('[kp-v41-hostprof] write failed %r\n' % (e,))
    threading.Thread(target=run, daemon=True, name='kp-hostprof').start()
