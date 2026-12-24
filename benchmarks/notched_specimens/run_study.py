"""Run the whole study in the order of the README, as single-thread processes side by side.

usage: python run_study.py LOG_DIR [workers, default 8]

Every script writes to ``results/`` as when it is run by hand; this file only orders them. A job starts when the
jobs it needs have ended well; a failed job stops the jobs that need it and nothing else. One log per job in
LOG_DIR, the progress in LOG_DIR/status.txt (last line STUDY_DONE with the number of failed or skipped jobs). A job
that ended well leaves LOG_DIR/<job>.ok and is not run again: after a stop, the same command goes on from there
(a new LOG_DIR starts from the beginning).
Not here: ``timing.py`` and ``timing_loadcases.py`` (an idle machine, one thread) and ``make_model_images.py``.

The all-criteria study is the long part (the generalized strain energy takes minutes per point): its histories are
run in small chunks, the slowest specimen first, and the chunk files are then joined into the files of
``STUDY_FILES``, so that ``results/`` holds the same file names whatever the number of workers.
"""
import glob, json, os, subprocess, sys, threading, time

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, 'results')
NH = 256                                             # histories per specimen (search.py, study_all.py)
STUDY_STEP = {'ell20': 4, 'v40': 16}                 # histories per process of study_all.py
STUDY_FILES = {'ell20': 32, 'v40': 128}              # histories per file kept in results/
CHUNK = 64                                           # histories per process of nm_misses.py and grid_population.py
SPEC = {'ell20': 'A', 'v40': 'B'}


def py(*args):
    return [sys.executable, '-W', 'ignore', *map(str, args)]


def picks():
    """The cases: the history with the largest regional SeAn-CP deficit of each screening, for k_FS = 1 and 3."""
    out = {}
    for geo, S in SPEC.items():
        rows = json.load(open(os.path.join(RES, f'screening_specimen{S}.json')))
        for k in (1, 3):
            out[f'{S}{k}'] = (geo, max((r for r in rows if r['k'] == k), key=lambda r: r['e_reg'])['h'], k)
    return out


def clear_study_chunks():
    for f in glob.glob(os.path.join(RES, 'study_*_*_*.json')):
        os.remove(f)


def clear_population():
    """population_run.py goes on from the file it finds: without this a rerun would keep the old values."""
    for geo in SPEC:
        f = os.path.join(RES, f'population_{geo}.npz')
        if os.path.exists(f):
            os.remove(f)


def clear_grid_chunks():
    """The chunk files of grid_population.py, once scan_post.py has merged them."""
    for geo in SPEC:
        for f in glob.glob(os.path.join(RES, f'gridpop_{geo}_*_*.npz')):
            os.remove(f)


def join_study(geo):
    """The small chunk files of one specimen joined into files of STUDY_FILES histories, in the order of the
    histories."""
    step, size = STUDY_STEP[geo], STUDY_FILES[geo]
    for a in range(0, NH, size):
        parts = [os.path.join(RES, f'study_{geo}_{b}_{b + step}.json') for b in range(a, a + size, step)]
        rows = sum((json.load(open(f)) for f in parts), [])
        assert [r['h'] for r in rows] == list(range(a, a + size)), (geo, a)
        for f in parts:
            os.remove(f)
        json.dump(rows, open(os.path.join(RES, f'study_{geo}_{a}_{a + size}.json'), 'w'))


def jobs():
    """{name: (command or function, names it waits for)}; a command may be a function that returns one, called when
    the job starts (the cases are known only after the screening)."""
    J = {}
    for geo in SPEC:
        J[f'search_{geo}'] = (py('search.py', geo, '1,3', NH), [])
    screened = [f'search_{g}' for g in SPEC]
    for tag in ('A1', 'A3', 'B1', 'B3'):
        def case(tag=tag):
            geo, h, k = picks()[tag]
            return py('analyze_case.py', geo, f'results/screening_specimen{SPEC[geo]}.json', h, k, tag)
        J[f'case_{tag}'] = (case, screened)
    for tag, first in (('FA', 'A1'), ('FB', 'B1')):
        def case_g(tag=tag, first=first):
            geo, h, _ = picks()[first]
            return py('analyze_case_g.py', geo, f'results/screening_specimen{SPEC[geo]}.json', h, tag)
        J[f'case_{tag}'] = (case_g, screened)
        J[f'certify_{tag}'] = (py('certify_F.py', tag), [f'case_{tag}'])
    cases = ['case_A1', 'case_A3', 'case_B1', 'case_B3', 'certify_FA', 'certify_FB']
    J['post_cands'] = (py('post_cands.py'), cases)
    J['ksweep_cert'] = (py('ksweep_cert.py'), ['post_cands'])
    J['ksweep_findley'] = (py('ksweep_findley.py'), ['post_cands'])
    J['cases_table'] = (py('cases_table.py'), ['post_cands'])
    J['clear_population'] = (clear_population, [])
    for geo in SPEC:
        J[f'population_{geo}'] = (py('population_run.py', geo, 512), ['clear_population'])
    J['population_post'] = (py('population_post.py'), [f'population_{g}' for g in SPEC])
    nm = []
    for geo in SPEC:
        for a in range(0, NH, CHUNK):
            J[f'nm_{geo}_{a}'] = (py('nm_misses.py', geo, a, a + CHUNK), [])
            nm.append(f'nm_{geo}_{a}')
    J['nm_summary'] = (py('nm_misses.py', 'summary'), nm)
    J['nm_diagnose'] = (py('nm_diagnose.py'), ['nm_summary'])
    J['clear_study'] = (clear_study_chunks, [])
    for geo in SPEC:                                   # the slow specimen is first in SPEC
        step = STUDY_STEP[geo]
        chunks = [f'study_{geo}_{a}' for a in range(0, NH, step)]
        for a in range(0, NH, step):
            J[f'study_{geo}_{a}'] = (py('study_all.py', geo, a, a + step), ['clear_study'])
        J[f'join_{geo}'] = ((lambda g=geo: join_study(g)), chunks)
    J['agg_all'] = (py('agg_all.py'), [f'join_{g}' for g in SPEC])
    J['uq_exceed'] = (py('uq_exceed.py'), ['agg_all'])
    grid = []
    for geo in SPEC:
        for a in range(0, NH, CHUNK):
            J[f'grid_{geo}_{a}'] = (py('grid_population.py', geo, a, a + CHUNK), ['agg_all'])
            grid.append(f'grid_{geo}_{a}')
    J['accuracy'] = (py('accuracy.py'), ['post_cands', 'agg_all'])
    J['grid_regions'] = (py('grid_population.py', 'regions'), ['post_cands'])
    J['scan_post'] = (py('scan_post.py'), grid + ['grid_regions'])
    J['clear_grid'] = (clear_grid_chunks, ['scan_post'])
    return J


def main(log_dir, workers=8):
    os.makedirs(log_dir, exist_ok=True)
    env = dict(os.environ, OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')
    J, lock, t0 = jobs(), threading.Lock(), time.time()
    done = lambda name: os.path.join(log_dir, name + '.ok')
    state = {name: 0 for name in J if os.path.exists(done(name))}   # name -> 'run', 0 (ok) or a failure
    status = open(os.path.join(log_dir, 'status.txt'), 'a')

    def say(text):
        status.write(f'{time.strftime("%Y-%m-%d %H:%M:%S")} {text}\n'); status.flush()

    def run(name):
        what, t1 = J[name][0], time.time()
        try:
            if callable(what):
                what = what()
            if what is None:
                rc = 0
            else:
                with open(os.path.join(log_dir, name + '.log'), 'w') as log:
                    rc = subprocess.run(what, cwd=HERE, env=env, stdout=log, stderr=subprocess.STDOUT).returncode
        except Exception as exc:
            rc = f'{type(exc).__name__}: {exc}'
        if rc == 0:
            open(done(name), 'w').close()
        with lock:
            state[name] = rc
            say(f'{name} rc={rc} {(time.time() - t1) / 60:.1f} min')

    say(f'start, {len(J)} jobs ({len(state)} done before), {workers} at a time')
    while True:
        with lock:
            for name, (_, needs) in J.items():
                if name not in state and any(state.get(n, 0) not in (0, 'run') for n in needs):
                    state[name] = 'skipped'
                    say(f'{name} skipped')
            running = sum(v == 'run' for v in state.values())
            ready = [n for n, (_, needs) in J.items() if n not in state and all(state.get(d) == 0 for d in needs)]
            for name in ready[:max(workers - running, 0)]:
                state[name] = 'run'
                threading.Thread(target=run, args=(name,), daemon=True).start()
            if len(state) == len(J) and 'run' not in state.values():
                break
        time.sleep(2)
    bad = sorted(n for n, v in state.items() if v != 0)
    say(f'end after {(time.time() - t0) / 3600:.2f} h; not done: {", ".join(bad) or "none"}')
    say(f'STUDY_DONE {len(bad)}')
    return len(bad)


if __name__ == '__main__':
    sys.exit(min(main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 8), 1))
