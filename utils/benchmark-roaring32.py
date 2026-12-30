#!/usr/bin/env python3
"""Compare two Redis builds with native Roaring support on synthetic bitmaps.

    python3 -m pip install 'redis>=5,<8'
    python3 utils/benchmark-roaring32.py /path/to/baseline/redis-server /path/to/candidate/redis-server

Run on an idle Linux runner. Each measurement starts its own disposable Redis
server, reachable only over a private Unix socket. Markdown goes to stdout.
"""

import argparse
from contextlib import contextmanager
from pathlib import Path
import random
from statistics import median
import subprocess
import sys
import tempfile
import time

import redis


# Name, cardinality, distinct 16-bit containers, independently built keys.
CASES = [
    ("Small", 64, 1, 512),
    ("Contiguous", 3902, 129, 64),
    ("Concentrated", 20000, 2, 24),
    ("Scattered", 20000, 14650, 24),
    ("Dense", 32768, 1, 16),
]
HIGH_BIT = 1 << 32


def offsets(count, containers):
    rng = random.Random(164)
    ids = range(containers)
    if containers == 14650:
        ids = rng.sample(range(1 << 16), containers)
    # Touch every chosen container, then distribute the remaining bits.
    bits = {(i << 16) | rng.getrandbits(16) for i in ids}
    while len(bits) < count:
        bits.add((rng.choice(ids) << 16) | rng.getrandbits(16))
    result = sorted(bits)
    rng.shuffle(result)
    return result


@contextmanager
def server(binary):
    with tempfile.TemporaryDirectory() as directory:
        sock = Path(directory) / "redis.sock"
        cmd = [binary.resolve(), "--port", "0", "--unixsocket", sock,
               "--save", "", "--bitmap-default-roaring", "yes",
               "--slowlog-log-slower-than", "-1", "--latency-tracking", "no",
               "--loglevel", "warning"]
        with subprocess.Popen(cmd, cwd=directory, stdout=sys.stderr) as proc:
            try:
                for _ in range(500):
                    if proc.poll() is not None:
                        raise RuntimeError(f"{binary} exited during startup")
                    if sock.exists():
                        break
                    time.sleep(0.01)
                else:
                    raise TimeoutError(f"{binary} did not start")
                with redis.Redis(unix_socket_path=str(sock), protocol=2, socket_timeout=30) as db:
                    yield db
            finally:
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()


def set_bits(db, key, bits):
    with db.pipeline(transaction=False) as pipe:
        for start in range(0, len(bits), 256):
            batch = bits[start:start + 256]
            for bit in batch:
                pipe.setbit(key, bit, 1)
            if pipe.execute() != [0] * len(batch):
                raise ValueError(f"Unexpected SETBIT reply for {key}")


def check(db, key, bits):
    if (db.type(key) != b"bitmap" or db.bitcount(key) != len(bits) or
            db.execute_command("BITRANGEINTARRAY", key, 0, -1) != sorted(bits)):
        raise ValueError(f"Incorrect bitmap contents for {key}")


def mean_us(stats, name, calls):
    entry = stats["cmdstat_" + name]
    if entry["calls"] != calls:
        raise ValueError(f"Expected {calls} calls to {name}, got {entry}")
    return entry["usec"] / calls


def measure(db, bits, copies):
    keys = [f"key:{i:04d}" for i in range(copies)]
    values = set(bits)
    # Interleave directories in the scattered case. Elsewhere change a
    # low bit to keep the union within the original container set.
    mask = (1 << 16) if len({bit >> 16 for bit in bits}) == 14650 else 1
    other = [bit ^ mask for bit in bits]
    set_bits(db, "other", other)  # Warm up the client and prepare the OR operand.
    db.config_resetstat()
    # Reconnect at both endpoints so pipelining buffers from the writes
    # don't skew the live memory delta on small datasets.
    db.connection_pool.disconnect()
    before = db.info("memory")["used_memory"]
    for key in keys:
        set_bits(db, key, bits)
    db.connection_pool.disconnect()
    live = (db.info("memory")["used_memory"] - before) / copies
    usage = db.memory_usage(keys[0])
    check(db, keys[0], values)
    compact_dump = db.dump(keys[0])

    with db.pipeline(transaction=False) as pipe:
        for block in range(128):
            reads = bits if block % 2 == 0 else other
            batch = [reads[(block // 2 * 256 + i) % len(reads)] for i in range(256)]
            for bit in batch:
                pipe.getbit(keys[0], bit)
            if pipe.execute() != [bit in values for bit in batch]:
                raise ValueError("Incorrect GETBIT result")
        for _ in range(128):
            pipe.bitop("OR", "out", keys[0], "other")
        if pipe.execute() != [max(max(bits), max(other)) // 8 + 1] * 128:
            raise ValueError("Incorrect BITOP result length")
    check(db, "out", values.union(other))
    stats = db.info("commandstats")

    # Each source key crosses the 32-bit boundary only once.
    db.config_set("proto-max-bulk-len", 1 << 30)
    db.config_resetstat()
    for key in keys:
        if db.setbit(key, HIGH_BIT, 1) != 0:
            raise ValueError("High bit was already set")
    high = mean_us(db.info("commandstats"), "setbit", copies)
    check(db, keys[0], values | {HIGH_BIT})
    metrics = (live, usage, mean_us(stats, "setbit", copies * len(bits)),
               mean_us(stats, "getbit", 128 * 256), mean_us(stats, "bitop", 128), high)
    return metrics, (compact_dump, db.dump(keys[0]))


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--runs", type=int, default=3, help="Paired repetitions per case")
    args = parser.parse_args()
    if args.runs < 1:
        parser.error("--runs must be positive")
    print("### Synthetic Roaring bitmaps (baseline → candidate)\n")
    print("Fixed seed 164. The middle three cases model the shapes in "
          "[redis-roaring#164](https://github.com/aviggiano/redis-roaring/issues/164) "
          "using generated offsets. Each key gets the same shuffled SETBIT sequence.\n")
    print("| Case | Bits / containers | Keys | Δ used_memory (B/key) | MEMORY USAGE (B) | "
          "SETBIT (µs) | GETBIT (µs) | BITOP OR (µs) | First SETBIT at 2³² (µs) |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for name, count, containers, copies in CASES:
        bits = offsets(count, containers)
        binaries = [args.baseline, args.candidate]
        samples = [[], []]
        for run in range(args.runs):
            dumps = []
            for index in (run % 2, 1 - run % 2):
                with server(binaries[index]) as db:
                    metrics, payloads = measure(db, bits, copies)
                    samples[index].append(metrics)
                    dumps.append(payloads)
            if dumps[0] != dumps[1]:
                raise ValueError(f"{name} DUMP mismatch before or after promotion")
        rows = [[median(column) for column in zip(*sample)] for sample in samples]
        cells = [f"{a:,.0f} → {b:,.0f}" if i < 2 else f"{a:,.3f} → {b:,.3f}"
                 for i, (a, b) in enumerate(zip(*rows))]
        print(f"| {name} | {count:,} / {containers:,} | {copies} | " + " | ".join(cells) + " |", flush=True)
    print(f"\nMedians of {args.runs} paired runs with fresh servers and alternating order. "
          "Δ used_memory includes keyspace overhead. MEMORY USAGE samples the first key. "
          "Times are server means from INFO commandstats for inserts, 32,768 reads, "
          "128 unions, and one high write per key after raising proto-max-bulk-len to 1 GiB. "
          "Reads alternate blocks from both operands. The second toggles offset bit 16 "
          "for scattered keys and bit 0 otherwise. DUMP bytes must match across builds "
          "before and after the high write.")


if __name__ == "__main__":
    main()
