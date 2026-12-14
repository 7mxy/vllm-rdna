"""Window-only chain: the frozen J34/J35 prod hook chain, then the confidence diagnostic (flag-gated)."""
import runpy
runpy.run_path('/opt/deepseek-v41/kernels/prod-j34/hook/sitecustomize.py')
import kp_conf_diag
kp_conf_diag.install_import_hook()
