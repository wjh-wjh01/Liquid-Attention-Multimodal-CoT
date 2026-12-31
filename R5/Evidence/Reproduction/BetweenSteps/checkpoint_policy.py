"""Extra durable recovery points for the frozen CT-MCoT runner.

Keep the solver and its source/manifest checks intact. Capture the existing
optimizer and each committed journal row within one single-worker process.
The original runner still owns milestones, validation and pause checkpoints.
"""
import os
from pathlib import Path

from ctmcot import longrun as lr
from ctmcot.data import digest
from ctmcot.records import read, write, save_checkpoint

POLICY = lr.ROOT / 'checkpoint-policy.json'
FILES = ('model.safetensors', 'adam.safetensors')
MARKER = 'recovery-only.json'
BASE_KEYS = ('inputs', 'sources', 'train', 'dev', 'world_size', 'initial_sha256')


def sync(path):
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def policy():
    rule = read(POLICY)
    if (rule['base_plan_sha256'] != digest(lr.ROOT / 'plan.json')
            or rule['permanent_every'] != read(lr.ROOT / 'plan.json')['checkpoint_every']
            or (rule['checkpoint_every'], rule['permanent_every'], rule['keep_extra_per_run']) != (10, 50, 3)):
        raise ValueError('Unexpected checkpoint policy or base plan')
    return rule


def rotate(out, step, rule):
    # Only a directory explicitly tagged by this policy may leave the
    # resume search path. Never modify untagged or original checkpoints.
    tagged = sorted(out.glob('step-[0-9][0-9][0-9][0-9][0-9][0-9]/' + MARKER))
    for marker in tagged[:-rule['keep_extra_per_run']]:
        path = marker.parent
        n = int(path.name[5:])
        if (not 0 < n < step or n % rule['checkpoint_every'] or not n % rule['permanent_every']
                or path.is_symlink() or any(p.is_symlink() for p in path.iterdir())
                or {p.name for p in path.iterdir()} != {*FILES, MARKER, 'checkpoint.json'}):
            continue
        if read(marker) != dict(version=rule['version'], step=n, metadata_sha256=digest(path/'checkpoint.json')):
            continue
        old = read(path/'checkpoint.json')
        if old['step'] != n or old['pending_dev'] or old['selected'] == n or 'dev' in old['record']:
            continue
        history = out/'recovery-history'
        history.mkdir(exist_ok=True)
        archive = history/path.name
        if history.is_symlink() or archive.exists():
            continue
        # Keep all metadata, update records and hashes. Remove only the two
        # superseded tensor files after the move out of the resume path is durable.
        path.rename(archive)
        sync(out)
        sync(history)
        for name in FILES:
            (archive/name).unlink()
        sync(archive)
        lr.log(lr.ATT/'recovery.jsonl', dict(utc=lr.utc(), archived=n, successor=step, path=str(archive)))


def save_extra(out, model, opt, row, chosen, rule):
    step = row['step']
    dest = out/f'step-{step:06d}'
    if dest.exists():  # e.g. a regular checkpoint on a pause request
        return
    info = read(out/'manifest.json')
    state = {key: info[key] for key in BASE_KEYS}
    best = read(out/'best.json') if chosen is not None else {}
    if best.get('step') != chosen or step != int(opt.state[model.dynamics.slots]['step']):
        raise RuntimeError('Checkpoint and committed update do not agree')
    state.update(step=step, selected=chosen, best=best.get('macro_accuracy'), pending_dev=False, record=row)
    # Use a per-attempt staging directory. A crash before publication cannot
    # expose an incomplete checkpoint to the next training process.
    temp = lr.ATT/dest.name
    save_checkpoint(temp, model, opt, state)
    meta = read(temp/'checkpoint.json')
    for name, key in zip(FILES, ('weights', 'optimizer')):
        if digest(temp/name) != meta[key]:
            raise IOError('Recovery checkpoint verification failed: ' + name)
    write(temp/MARKER, dict(version=rule['version'], step=step, metadata_sha256=digest(temp/'checkpoint.json')))
    for path in temp.iterdir():
        sync(path)
    sync(temp)
    # The original loader also checks the journal against the restored step.
    sync(out/'updates.jsonl')
    temp.rename(dest)
    sync(out)
    sync(lr.ATT)
    lr.event('checkpoint', step=step, path=str(dest), pending=False, recovery_only=True)
    try:
        rotate(out, step, rule)
    except (OSError, ValueError, KeyError) as exc:
        # Retention failures must never invalidate a successful save.
        lr.log(lr.ATT/'recovery.jsonl', dict(utc=lr.utc(), step=step, rotation_error=str(exc)))


def train(c, train_path, dev_path, out, device):
    rule = policy()
    out = Path(out)
    write(lr.ATT/'checkpoint-policy.json', dict(rule, utc=lr.utc(), script_sha256=digest(__file__),
                                               policy_sha256=digest(POLICY), job=out.name))
    original_optimizer, original_log, original_event = lr.optimizer, lr.log, lr.event
    original_save = lr.sync_save
    model = opt = row = None
    activation = None
    first = None
    active_step = None
    if device.type == 'cuda':
        import ct_activation
        amendment = read(lr.ROOT/'activation-policy.json')
        first = amendment['first_update'][str(c.seed)]
        if (amendment['source_sha256'] != digest(ct_activation.__file__)
                or amendment['base_plan_sha256'] != digest(lr.ROOT/'plan.json')
                or amendment['max_lm_tokens_per_item'] != ct_activation.MAX_TOKENS
                or first != (42 if c.seed==42 else 101)):
            raise RuntimeError('Activation policy mismatch')
        write(lr.ATT/'activation-policy.json', dict(amendment, job=out.name, utc=lr.utc(),
              activated_from=first, runner_sha256=digest(__file__)))

    def annotate(item):
        if activation is None or item.get('step') != active_step:
            return
        stats = activation.stats()
        if (stats['examples'] != c.batch or stats['max_retained_tokens'] > ct_activation.MAX_TOKENS
                or item['backward_field_reevaluations'] != 0 or item['forward_calls'] != 3072):
            raise RuntimeError('Activation or forward-call budget mismatch')
        item['activation_policy'] = dict(version=amendment['version'], solver_recompute=False, **stats)

    def save(path, net, optimizer, state):
        annotate(state['record'])
        return original_save(path,net,optimizer,state)

    def capture_optimizer(net):
        nonlocal model, opt
        model = net
        opt = original_optimizer(net)
        return opt

    def journal(path, value):
        nonlocal row
        if path == out/'updates.jsonl':
            annotate(value)
        original_log(path, value)
        if path == out/'updates.jsonl':
            row = value

    def event(kind, **fields):
        nonlocal activation, active_step
        if kind == 'training' and first is not None and fields['step'] >= first:
            if activation is None:
                activation = ct_activation.attach(model)
                original_log(lr.ATT/'activation-events.jsonl',dict(utc=lr.utc(), step=fields['step'],
                        solver_recompute=False, max_tokens=activation.cap, version=amendment['version']))
            active_step = fields['step']
            activation.reset()
        if kind == 'updated':
            step = fields['step']
            if step % rule['checkpoint_every'] == 0 and step % rule['permanent_every'] != 0:
                if row is None or row['step'] != step:
                    raise RuntimeError('Missing committed update for recovery')
                save_extra(out, model, opt, row, fields['best_step'], rule)
        # Preserve the scheduled 100-step warmup exit from interim.py.
        original_event(kind, **fields)

    lr.optimizer, lr.log, lr.event, lr.sync_save = capture_optimizer, journal, event, save
    try:
        return lr.train(c, train_path, dev_path, out, device, save_every=rule['permanent_every'])
    finally:
        lr.optimizer, lr.log, lr.event, lr.sync_save = original_optimizer, original_log, original_event, original_save
        if activation is not None:
            activation.remove()
