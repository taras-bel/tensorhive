# Verifiable-benchmark analyzer with the extended metric set:
#   accuracy teacher/student
#   teacher regression rate   P(student wrong | teacher right)
#   teacher improvement rate  P(student right | teacher wrong)
#   divergence statistics     how early generations diverge, no-div count
#   answer stability          exact-answer match rate between teacher and
#                             student regardless of correctness (same text
#                             span), plus cross-config consistency when
#                             multiple result files are given
#
#   python tools/verifana.py run1/verif.jsonl [run2/verif.jsonl ...]

import json
import sys

def load(p):
    rows = [json.loads(l) for l in open(p)]
    tasks = {r['task']: r for r in rows if 'task' in r}
    summ = next((r for r in rows if r.get('type') == 'summary'), None)
    return tasks, summ

def ok(r, who):
    v = r.get('teacher_ok' if who == 't' else 'student_ok')
    if v is None:
        v = r.get('tok' if who == 't' else 'sok')
    return bool(v)

def analyze(path):
    tasks, summ = load(path)
    n = len(tasks)
    tr = [t for t in tasks.values() if ok(t, 't')]
    sr = [t for t in tasks.values() if ok(t, 's')]
    reg = [t for t in tr if not ok(t, 's')]
    imp = [t for t in tasks.values() if not ok(t, 't') and ok(t, 's')]
    both_bad = [t for t in tasks.values() if not ok(t, 't') and not ok(t, 's')]
    divs = [t['div'] for t in tasks.values() if t['div'] >= 0]
    nodiv = sum(1 for t in tasks.values() if t['div'] == -1)
    # answer identity: first line/token span comparison of the raw texts
    same_ans = 0
    for t in tasks.values():
        ta = t['ttext'].strip().split('\n')[0].strip()[:40]
        sa = t['stext'].strip().split('\n')[0].strip()[:40]
        if ta == sa:
            same_ans += 1
    print(f'== {path}')
    print(f'  accuracy: teacher {len(tr)}/{n} student {len(sr)}/{n}')
    print(f'  teacher regression rate:   {len(reg)}/{len(tr)}'
          + (f'  tasks {sorted(t["task"] for t in reg)}' if reg else ''))
    print(f'  teacher improvement rate:  {len(imp)}/{n - len(tr)}'
          + (f'  tasks {sorted(t["task"] for t in imp)}' if imp else ''))
    print(f'  both wrong: {len(both_bad)} tasks {sorted(t["task"] for t in both_bad)}')
    print(f'  divergences: mean first-div {sum(divs)/max(len(divs),1):.1f}, never diverged {nodiv}/{n}')
    print(f'  answer-span identity teacher-vs-student: {same_ans}/{n}')
    if summ:
        print(f'  (embedded summary: {summ})')
    return tasks

def main():
    runs = [analyze(p) for p in sys.argv[1:]]
    if len(runs) > 1:
        # cross-config answer stability: tasks where the student answer span
        # is identical across all configs
        common = set.intersection(*[set(r.keys()) for r in runs])
        stable = 0
        for t in sorted(common):
            spans = {r[t]['stext'].strip().split('\n')[0].strip()[:40] for r in runs}
            if len(spans) == 1:
                stable += 1
        print(f'cross-config student answer stability: {stable}/{len(common)}'
              f' over {len(runs)} configs')

main()
