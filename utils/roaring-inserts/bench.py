#!/usr/bin/env python3
"""Compare Redis builds using CRoaring text files and the #164 synthetic cases.

Install redis==7.4.1. Pass a directory containing redis-server binaries named
upstream, pr, and candidate, then a list of CRoaring realdata directories or
the word synthetic. Each data file is one Redis bitmap. No network service
is required. See the accompanying GitHub Actions workflow for pinned inputs.
"""
import argparse
import random
import socket
import statistics
import zlib
from pathlib import Path

import synthetic

BATCH = 4096


def read_files(root):
    files = sorted(root.glob("*.txt"), key=lambda f: int(f.stem.split(".csv")[-1]))
    assert len(files) == 200, (root, len(files))
    for f in files:
        values = list(map(int, f.read_bytes().strip().rstrip(b",").split(b",")))
        assert 0 <= values[0] and values[-1] < (1 << 32)
        assert all(x < y for x, y in zip(values, values[1:])), f
        yield values


def prepare(root, shuffle):
    """Prepare identical RESP commands once, outside the measurements."""
    keys, writes, reads, sizes, counts, chunks, unions = [], [], [], [], [], [], []
    previous = set()
    for i, values in enumerate(read_files(root)):
        key = b"k%03d" % i
        keys.append(key)
        sizes.append(values[-1] // 8 + 1)
        counts.append(len(values))
        chunks.append(len({v >> 16 for v in values}))
        current = set(values)
        if i:
            unions.append(len(previous | current))
        previous = current
        reads.append(b"*%d\r\n" % len(values) + b"".join(b":%d\r\n" % x for x in values))
        if shuffle:
            random.Random(164+i).shuffle(values)
        prefix = b"*4\r\n$6\r\nSETBIT\r\n$4\r\n" + key + b"\r\n"
        for start in range(0, len(values), BATCH):
            offsets = [str(x).encode() for x in values[start:start+BATCH]]
            writes.append((b"".join(prefix + b"$%d\r\n%s\r\n$1\r\n1\r\n" % (len(x), x)
                                    for x in offsets), len(offsets)))
    print("INPUT", root.name, len(keys), "keys", sum(counts), "offsets",
          sum(chunks), "containers, max/key", max(chunks), flush=True)
    return keys, writes, reads, sizes, counts, unions


def expect(stream, reply):
    actual = stream.read(len(reply))
    if actual != reply:
        raise ValueError(f"Unexpected reply {actual[:120]!r}, expected {reply[:120]!r}")


def measure(db, data):
    keys, writes, reads, sizes, counts, unions = data
    db.setbit('warm', 5, 1)
    db.config_resetstat()
    db.connection_pool.disconnect()
    before = db.info('memory')['used_memory']
    with socket.socket(socket.AF_UNIX) as sock:
        sock.settimeout(45)
        sock.connect(db.connection_pool.connection_kwargs['path'])
        with sock.makefile('rb') as stream:
            for commands, count in writes:
                sock.sendall(commands)
                expect(stream, b":0\r\n" * count)
            sock.sendall(b"QUIT\r\n")
            expect(stream, b"+OK\r\n")
    db.connection_pool.disconnect()
    live = db.info('memory')['used_memory'] - before
    used = sum(db.memory_usage(k) for k in keys)
    # Check every offset and save a reproducibility check on all serialized values.
    crc = 0
    with socket.socket(socket.AF_UNIX) as sock:
        sock.settimeout(45)
        sock.connect(db.connection_pool.connection_kwargs['path'])
        with sock.makefile('rb') as stream:
            for k, expected, n in zip(keys, reads, counts):
                assert db.bitcount(k) == n
                sock.sendall(b"BITRANGEINTARRAY %s 0 -1\r\n" % k)
                expect(stream, expected)
                crc = zlib.crc32(db.dump(k), crc)
    for i, n in enumerate(unions):
        assert db.bitop('OR', 'out', keys[i], keys[i+1]) == max(sizes[i:i+2])
        assert db.bitcount('out') == n
    stats = db.info('commandstats')
    set_us = synthetic.mean_us(stats, 'setbit', sum(counts))
    or_us = synthetic.mean_us(stats, 'bitop', len(unions))
    return (live, used, set_us, or_us), crc


def compare(name, builds, runs, function, exact_memory=False):
    results = {k: [] for k in builds}
    reference = None
    names = list(builds)
    for trial in range(runs):
        start = trial % len(names)
        for label in names[start:] + names[:start]:
            with synthetic.server(builds[label]) as db:
                metrics, content = function(db)
            if reference is None:
                reference = content
            assert content == reference, (name, label, 'serialized content differs')
            results[label].append(metrics)
            print("TRIAL", name, trial+1, label, *metrics, flush=True)
    for label, rows in results.items():
        med = [statistics.median(c) for c in zip(*rows)]
        print("MEDIAN", name, label, *(f"{v:.6f}" for v in med), flush=True)
    if exact_memory:
        assert len({row[1] for v in ('pr','candidate') for row in results[v]}) == 1, name


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binaries", type=Path)
    parser.add_argument("datasets", nargs="+")
    parser.add_argument("--runs", type=int, default=3)
    args = parser.parse_args()
    builds = {name: args.binaries / name for name in ('upstream','pr','candidate')}
    for root in args.datasets:
        if root == 'synthetic':
            print("Synthetic columns: live-B/key MEMORY-USAGE-B SETBIT-us GETBIT-us OR-us promotion-us SETBIT-with-first-BITPOS-us")
            for name, count, chunks, copies in synthetic.CASES:
                offsets = synthetic.offsets(count, chunks)
                compare(name, builds, args.runs, lambda db: synthetic.measure(db, offsets, copies), True)
        else:
            print("Real columns: live-B total-MEMORY-USAGE-B SETBIT-us OR-us")
            for order in ('shuffled', 'sorted'):
                data = prepare(Path(root), order == 'shuffled')
                compare(Path(root).name + '/' + order, builds, args.runs,
                        lambda db: measure(db, data), True)
                del data


if __name__ == '__main__':
    main()
