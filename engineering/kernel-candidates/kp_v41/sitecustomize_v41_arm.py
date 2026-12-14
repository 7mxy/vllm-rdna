# V4.1 arm sitecustomize fragment (copy into the ARM dir's sitecustomize, never into prod dirs).
import os, sys
if os.environ.get('DSV4_KP_AG') == 'a2a':
    sys.path.insert(0, '/opt/deepseek-v41/kernels/kp_v41')
    sys.path.insert(0, '/opt/deepseek-v41/kernels/kp_a2a')
    import importlib.util
    def _late():
        import kp_v41_gather; kp_v41_gather.install()
    try:
        _late()
    except Exception as e:   # vllm not importable yet in this process (e.g. API server) -> ignore
        sys.stderr.write('[kp-v41-ag] deferred/not installed: %r\n' % (e,))
