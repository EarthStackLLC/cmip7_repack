"""Tests for the cmip7repack -e option (requires h5py and the HDF5 command-line tools)."""

import re
import subprocess
from pathlib import Path

import h5py
import numpy as np
import pytest

BIN = Path(__file__).parent.parent / "cmip7_repack"
CMIP7REPACK = str(BIN / "cmip7repack")
CHECK = str(BIN / "check_cmip7_packing")


def make_file(path, length, chunk, nlat=144, nlon=192):
    """Write a CMIP7-like file with a float32 'tas' variable of shape (length, nlat, nlon)."""
    with h5py.File(path, "w") as f:
        f.attrs["variable_id"] = np.bytes_("tas")
        f.create_dataset("time", data=np.arange(length, dtype="f8"), chunks=(1,), maxshape=(None,))
        f.create_dataset("tas", shape=(length, nlat, nlon), dtype="f4", chunks=(chunk, nlat, nlon), maxshape=(None, nlat, nlon))
    return str(path)


def make_dataset(tmp_path, lengths, chunk, **kwargs):
    return [make_file(tmp_path / f"tas_{i}.nc", n, chunk, **kwargs) for i, n in enumerate(lengths)]


def run(*args):
    return subprocess.run([CMIP7REPACK, *args], capture_output=True, text=True, check=True).stdout


def planned_chunks(stdout):
    """Leading data chunk size per file from the h5repack commands (None if not rechunked)."""
    commands = [line for line in stdout.splitlines() if "repack command:" in line]
    return [int(m.group(1)) if (m := re.search(r"/tas:CHUNK=(\d+)x", c)) else None for c in commands]


@pytest.mark.parametrize(
    "lengths, chunk, nlat, nlon, expected",
    [
        # ACCESS-ESM1-6 (145 x 192): 120 months per file, original chunk 16
        ([120, 120, 120, 120], 16, 145, 192, 40),
        # The last file must divide too: 120 and 60 share the divisor 60
        ([120, 120, 60], 1, 144, 192, 60),
        # CanESM (144 x 192): 612 months per file
        ([612, 612, 612], 16, 144, 192, 51),
        # 108 months on 144 x 192
        ([108, 108], 37, 144, 192, 54),
        # ACCESS-ESM1-6 (145 x 192): 108 months per file, original chunk 37
        ([108, 108, 108, 108], 37, 145, 192, 54),
        # UKESM1-3-LL (144 x 192): 336 months per file, original chunk 37
        ([336, 336, 336, 336], 37, 144, 192, 42),
        # One file: the chunk divides its own length
        ([1200], 1, 144, 192, 40),
    ],
)
def test_even_chunk_divides_every_file(tmp_path, lengths, chunk, nlat, nlon, expected):
    files = make_dataset(tmp_path, lengths, chunk, nlat=nlat, nlon=nlon)
    out = run("-e", "-x", *files)
    assert planned_chunks(out) == [expected] * len(files)
    assert (expected + 1) * nlat * nlon * 4 >= 4194304  # passes check_cmip7_packing
    assert all(n % expected == 0 for n in lengths)


def test_default_is_unchanged(tmp_path):
    files = make_dataset(tmp_path, [336, 336], 1)
    assert planned_chunks(run("-x", *files)) == [37, 37]


def test_default_does_not_rechunk_37(tmp_path):
    files = make_dataset(tmp_path, [336, 336], 37)
    assert planned_chunks(run("-x", *files)) == [None, None]


def test_even_rechunks_larger_chunks_that_do_not_divide(tmp_path):
    files = make_dataset(tmp_path, [120, 120], 50)
    assert planned_chunks(run("-x", *files)) == [None, None]
    assert planned_chunks(run("-e", "-x", *files)) == [40, 40]


def test_even_keeps_chunks_that_already_divide(tmp_path):
    files = make_dataset(tmp_path, [120, 120], 40)
    assert planned_chunks(run("-e", "-x", *files)) == [None, None]


def test_even_respects_d(tmp_path):
    files = make_dataset(tmp_path, [1200, 1200], 1)
    # 75 steps are 8 MiB on 144 x 192 and divide 1200
    assert planned_chunks(run("-e", "-d", "8388608", "-x", *files)) == [75, 75]


def test_even_falls_back_to_default_without_a_divisor(tmp_path):
    # gcd(120, 336) = 24 < 36 steps, so no even chunk is near 4 MiB
    files = make_dataset(tmp_path, [120, 336, 60], 1)
    out = run("-e", "-x", *files)
    assert "WARNING: no leading chunk size" in out
    assert planned_chunks(out) == [37, 37, 37]


def test_even_repacked_files_pass_the_packing_check(tmp_path):
    files = make_dataset(tmp_path, [336, 336, 336], 37)
    run("-e", "-o", *files)
    for path in files:
        with h5py.File(path) as f:
            assert f["tas"].chunks == (42, 144, 192)
    subprocess.run([CHECK, *files], capture_output=True, text=True, check=True)


def test_even_dataset_120_120_108_has_no_divisor(tmp_path):
    # gcd(120, 120, 108) = 12: far below 4 MiB, so warn and use the default chunk shape
    files = make_dataset(tmp_path, [120, 120, 108], 1)
    out = run("-e", "-x", *files)
    assert "WARNING: no leading chunk size" in out
    assert planned_chunks(out) == [37, 37, 37]
