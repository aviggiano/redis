"""Measure the cost of interleaving point and range reads with scattered writes."""
from pathlib import Path
import statistics
import synthetic

builds = ["upstream", "pr", "candidate"]
bits = synthetic.offsets(20000, 14650)
writes = sorted(bits)


def run(db, opname, interval, cached):
    if cached:
        db.setbit('k', 0, 0)
        db.memory_usage('k')
    db.config_resetstat()
    with db.pipeline(transaction=False) as pipe:
        for i, bit in enumerate(bits):
            pipe.setbit('k', bit, 1)
            if (i + 1) % interval == 0:
                if opname == 'getbit':
                    pipe.getbit('k', bit)
                else:
                    pipe.execute_command('BITPOS', 'k', 1, bit, -1, 'BIT')
            if (i + 1) % 256 == 0 or i + 1 == len(bits):
                results = iter(pipe.execute())
                for j in range((i // 256) * 256, i + 1):
                    assert next(results) == 0
                    if (j + 1) % interval == 0:
                        assert next(results) == (1 if opname == 'getbit' else bits[j])
    # Include any work deferred to the next ordered read.
    assert db.execute_command('BITPOS', 'k', 1, 0) == writes[0]
    stats = db.info('commandstats')
    us = sum(stats.get('cmdstat_' + x, {}).get('usec', 0) for x in ['setbit', 'getbit', 'bitpos'])
    synthetic.check(db, 'k', bits)
    return us / len(bits), stats['cmdstat_setbit']['usec'] / len(bits), db.memory_usage('k')


print('Columns: cache-state op every-N-writes version total-us/write SETBIT-us bytes')
for cached in [False, True]:
    for op, interval in [('none', 20001), ('getbit', 1), ('bitpos', 1), ('bitpos', 16), ('bitpos', 256)]:
        samples = {k: [] for k in builds}
        for t in range(6):
            start = t % len(builds)
            for k in builds[start:] + builds[:start]:
                with synthetic.server(Path('binaries') / k) as db:
                    samples[k].append(run(db, op, interval, cached))
        assert len({row[2] for v in ('pr', 'candidate') for row in samples[v]}) == 1
        for k in builds:
            print('MEDIAN', 'cached' if cached else 'new', op, interval, k,
                  *(statistics.median(c) for c in zip(*samples[k])), flush=True)
