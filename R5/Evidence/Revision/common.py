"""Minimal dependencies for switch.py, extracted from the archived evaluation code."""
ARMS=('rk4','discrete')
SWITCH=((24,'carry'),(24,'reset'),(24,'instant'),(12,'carry'),(36,'carry'))
def check(ok,msg):
    if not ok:raise ValueError(str(msg))
def safe_stimulus(r):
    return {k:r[k] for k in ('dataset','id','group','choices','question','context','images','_hashes','_paths') if k in r}
