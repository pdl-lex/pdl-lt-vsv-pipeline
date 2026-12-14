"""
Worker process for the parallel Stanza lemmatization in pipeline_pre_lemma_pos.py.

Not started by hand: lemmatize_kwic_hits() starts several of these processes, because Stanza
keeps only one CPU core busy per process (and a GPU mostly idle). Every worker loads its own
Stanza pipeline and lemmatizes one batch after the other.

Call: python lemmatize_worker.py <config.json>
Protocol, one line each:
    stdin   <input parquet> TAB <output parquet>    (end of input = stop)
    stdout  ready | progress <number of hits> | done
Everything else (warnings, errors) goes to stderr, which the parent writes to a log file.
"""

import json
import os
import sys
from pathlib import Path


def main():
    # stdout is the channel to the parent; prints of the libraries go to stderr instead
    channel, sys.stdout = sys.stdout, sys.stderr

    def send(message):
        print(message, file=channel, flush=True)

    config = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))

    # less fragmentation of the GPU memory; must be set before torch is imported
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

    import polars as pl
    import stanza
    import torch

    # the notebook is imported as a module: only its functions, no cell is run
    from pipeline_pre_lemma_pos import lemmatize_batch, make_context_mapper

    if config["threads"]:
        torch.set_num_threads(config["threads"])
    if torch.cuda.is_available() and config["gpu_memory_gb"]:
        # limits PyTorch's cache, which otherwise grows to several GB per process
        total = torch.cuda.get_device_properties(0).total_memory
        torch.cuda.set_per_process_memory_fraction(
            min(1.0, config["gpu_memory_gb"] * 1024**3 / total)
        )

    nlp = stanza.Pipeline(**config["pipeline"])
    mapper = None
    if config["context_mapper"] is not None:
        mapper = make_context_mapper(**config["context_mapper"])
    print(f"device: {'cuda' if torch.cuda.is_available() else 'cpu'}")
    send("ready")

    for line in sys.stdin:
        source, target = (Path(p) for p in line.rstrip("\n").split("\t"))
        batch = pl.read_parquet(source)
        # GPU memory full (a chunk with very long texts): retry the batch in smaller chunks;
        # progress is reported only on the first try, so it is not counted twice
        for chunk in (500, 100, 20):
            try:
                lemmatized = lemmatize_batch(
                    batch,
                    nlp,
                    config["target_lemma_map"],
                    context_mapper=mapper,
                    chunk=chunk,
                    on_progress=(lambda n: send(f"progress {n}")) if chunk == 500 else None,
                )
                break
            except torch.OutOfMemoryError:
                if chunk == 20:
                    raise
                print(f"CUDA out of memory in {source.name}, retry with chunk={chunk // 5}")
                torch.cuda.empty_cache()
        # complete parts only: written under a temporary name, then renamed
        tmp = target.with_name(f"{target.stem}.{os.getpid()}.tmp")
        lemmatized.write_parquet(tmp)
        tmp.replace(target)
        source.unlink(missing_ok=True)
        send("done")


if __name__ == "__main__":
    main()
