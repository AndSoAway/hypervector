#!/usr/bin/env python3
"""Smoke test for switchable lifecycle logging in the evaluation tools."""

import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile


def write_fvecs(path, rows):
    dimension = len(rows[0])
    with path.open("wb") as output:
        for row in rows:
            output.write(struct.pack(f"<i{dimension}f", dimension, *row))


def write_ivecs(path, rows):
    dimension = len(rows[0])
    with path.open("wb") as output:
        for row in rows:
            output.write(struct.pack(f"<i{dimension}i", dimension, *row))


def invoke(arguments, *, env=None):
    merged = os.environ.copy()
    merged.pop("HYPERVEC_LOG_LEVEL", None)
    merged.pop("HYPERVEC_LOG_FILE", None)
    if env:
        merged.update(env)
    return subprocess.run(
        [str(argument) for argument in arguments],
        check=False,
        text=True,
        capture_output=True,
        env=merged,
    )


def main():
    ground_truth_tool = Path(sys.argv[1]).resolve()
    build_tool = Path(sys.argv[2]).resolve()
    eval_tool = Path(sys.argv[3]).resolve()
    with tempfile.TemporaryDirectory() as temporary:
        directory = Path(temporary)
        base = directory / "base.fvecs"
        queries = directory / "queries.fvecs"
        ground_truth = directory / "ground-truth.ivecs"
        index = directory / "flat.index"
        write_fvecs(base, [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
        write_fvecs(queries, [[0.9, 0.1], [0.1, 0.9]])
        write_ivecs(ground_truth, [[1, 0], [2, 0]])
        # Generate the ground truth through the installed tool so this test
        # only depends on the three binaries passed by CTest.
        generated = invoke(
            [ground_truth_tool, "--base", base, "--queries", queries,
             "--output", ground_truth, "--metric", "l2", "--k", 2]
        )
        assert generated.returncode == 0, generated.stderr

        # Normal builds stay silent at the default WARN level and print INFO
        # lifecycle events only when requested, always on stderr.
        build_command = [
            build_tool,
            "--input", base,
            "--output", index,
            "--index-type", "flat",
            "--metric", "l2",
        ]
        silent_build = invoke(build_command)
        assert silent_build.returncode == 0, silent_build.stderr
        assert silent_build.stderr == ""
        assert "[info]" not in silent_build.stdout
        assert "[hypervec]" not in silent_build.stdout

        quiet_eval = [
            eval_tool,
            "--index", index,
            "--queries", queries,
            "--ground-truth", ground_truth,
            "--metric", "l2",
            "--k", 2,
            "--warmup-runs", 0,
            "--measured-runs", 1,
        ]
        silent_eval = invoke(quiet_eval)
        assert silent_eval.returncode == 0, silent_eval.stderr
        assert silent_eval.stderr == ""
        assert "recall_at_k=1" in silent_eval.stdout

        verbose_build = invoke(build_command + ["--log-level", "info"])
        assert verbose_build.returncode == 0, verbose_build.stderr
        for event in ("event=index_create status=success",
                      "event=index_build status=success",
                      "event=index_save status=success"):
            assert event in verbose_build.stderr, verbose_build.stderr
        assert "[info]" in verbose_build.stderr
        assert "[INFO]" not in verbose_build.stderr
        assert "[hypervec]" not in verbose_build.stdout

        verbose_eval = invoke(quiet_eval + ["--log-level", "info"])
        assert verbose_eval.returncode == 0, verbose_eval.stderr
        for event in ("event=index_load status=success",
                      "event=index_search status=success",
                      "event=index_release status=success"):
            assert event in verbose_eval.stderr, verbose_eval.stderr
        assert "recall_at_k=1" in verbose_eval.stdout
        assert "[hypervec]" not in verbose_eval.stdout

        # Environment variable and log-file destination work without flags.
        log_file = directory / "lifecycle.log"
        env_eval = invoke(
            quiet_eval,
            env={"HYPERVEC_LOG_LEVEL": "info",
                 "HYPERVEC_LOG_FILE": str(log_file)},
        )
        assert env_eval.returncode == 0, env_eval.stderr
        assert env_eval.stderr == ""
        contents = log_file.read_text(encoding="utf-8")
        assert "event=index_load status=success" in contents
        assert "event=index_search status=success" in contents
        assert "event=index_release status=success" in contents

        off_eval = invoke(
            quiet_eval + ["--log-level", "off"],
            env={"HYPERVEC_LOG_LEVEL": "info"},
        )
        assert off_eval.returncode == 0, off_eval.stderr
        assert off_eval.stderr == ""

        invalid_eval = invoke(quiet_eval + ["--log-level", "bogus"])
        assert invalid_eval.returncode != 0
        assert "--log-level must be off, error, warn, info, or debug" in (
            invalid_eval.stderr
        )

        # Failure paths emit a classified ERROR record with the stage/code
        # fields needed by the interface exception-and-log checks.
        missing_eval = invoke([
            eval_tool,
            "--index", directory / "missing.index",
            "--queries", queries,
            "--ground-truth", ground_truth,
            "--metric", "l2",
            "--k", 2,
            "--warmup-runs", 0,
            "--measured-runs", 1,
        ])
        assert missing_eval.returncode != 0
        assert "event=index_load status=failure" in missing_eval.stderr
        assert "code=io_error" in missing_eval.stderr
        assert "[error]" in missing_eval.stderr


if __name__ == "__main__":
    main()
