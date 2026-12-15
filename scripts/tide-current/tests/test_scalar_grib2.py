# Copyright (C) 2026 Marcel Verpaalen
# SPDX-License-Identifier: GPL-3.0-or-later
# Licensed under the GNU General Public License v3.0 or later.
"""Round-trip tests for encode_scalar_grib2 (decoded with eccodes) and the
atomic-write behaviour of the writers."""

import os

import eccodes as ec
import numpy as np
import pytest

import grib2_writer as gw

NI, NJ = 6, 4
LAT0, LON0, INC_LAT, INC_LON = 51.0, 3.0, 0.1, 0.2
HOURS = [0, 1, 3]
DATE, TIME = 20260115, 1200


def _data():
    rng = np.random.default_rng(7)
    fields = rng.uniform(-3.0, 3.0, (len(HOURS), NJ, NI))
    valids = np.ones(fields.shape, dtype=bool)
    valids[:, 0, 0] = False
    valids[1, 2, 3] = False
    return fields, valids


def _decode(path):
    msgs = []
    with open(path, "rb") as f:
        while True:
            gid = ec.codes_grib_new_from_file(f)
            if gid is None:
                break
            try:
                keys = {k: ec.codes_get(gid, k) for k in (
                    "discipline", "parameterCategory", "parameterNumber", "Ni", "Nj",
                    "latitudeOfFirstGridPointInDegrees", "longitudeOfFirstGridPointInDegrees",
                    "latitudeOfLastGridPointInDegrees", "longitudeOfLastGridPointInDegrees",
                    "iDirectionIncrementInDegrees", "jDirectionIncrementInDegrees",
                    "iScansNegatively", "jScansPositively", "bitmapPresent",
                    "stepRange", "dataDate", "dataTime", "bitsPerValue")}
                ec.codes_set(gid, "missingValue", gw.MISSING_VALUE)
                vals = ec.codes_get_values(gid).reshape(NJ, NI)
                mask = ec.codes_get_array(gid, "bitmap").reshape(NJ, NI) if keys["bitmapPresent"] else None
                msgs.append((keys, vals, mask))
            finally:
                ec.codes_release(gid)
    return msgs


@pytest.mark.parametrize("bits", [None, 12])
def test_scalar_round_trip(tmp_path, bits):
    fields, valids = _data()
    path = str(tmp_path / "wl.grb2")
    gw.encode_scalar_grib2(LAT0, LON0, INC_LAT, INC_LON, NI, NJ, fields, valids, HOURS, DATE, TIME,
                           path, category=gw.CATEGORY_SURFACE_PROPERTIES,
                           parameter=gw.PARAM_SEA_LEVEL_DEVIATION, bits_per_value=bits)
    msgs = _decode(path)
    assert len(msgs) == len(HOURS)
    for (keys, vals, mask), h, data, valid in zip(msgs, HOURS, fields, valids):
        assert (keys["discipline"], keys["parameterCategory"], keys["parameterNumber"]) == (10, 3, 1)
        assert (keys["Ni"], keys["Nj"]) == (NI, NJ)
        assert keys["latitudeOfFirstGridPointInDegrees"] == pytest.approx(LAT0)
        assert keys["longitudeOfFirstGridPointInDegrees"] == pytest.approx(LON0)
        assert keys["latitudeOfLastGridPointInDegrees"] == pytest.approx(LAT0 + (NJ - 1) * INC_LAT)
        assert keys["longitudeOfLastGridPointInDegrees"] == pytest.approx(LON0 + (NI - 1) * INC_LON)
        assert keys["iDirectionIncrementInDegrees"] == pytest.approx(INC_LON)
        assert keys["jDirectionIncrementInDegrees"] == pytest.approx(INC_LAT)
        assert (keys["iScansNegatively"], keys["jScansPositively"]) == (0, 1)
        assert keys["stepRange"] == str(h)
        assert (keys["dataDate"], keys["dataTime"]) == (DATE, TIME)
        # bitmap marks masked cells as missing
        assert keys["bitmapPresent"] == 1
        np.testing.assert_array_equal(mask.astype(bool), valid)
        assert np.all(vals[~valid] == gw.MISSING_VALUE)
        # packing precision: within one quantisation step of the data range
        # (eccodes also applies a decimal scale factor, so half a step is not guaranteed)
        nbits = keys["bitsPerValue"]
        if bits is not None:
            assert nbits == bits
        rng = data[valid].max() - data[valid].min()
        tol = rng / (2 ** nbits - 1) * 1.01 + 1e-9
        assert np.max(np.abs(vals[valid] - data[valid])) <= tol


def test_failed_encode_leaves_no_file(tmp_path):
    fields, valids = _data()
    bad = list(fields)
    bad[-1] = np.zeros((NI, NJ))  # transposed shape on the LAST hour only
    path = str(tmp_path / "bad.grb2")
    # earlier hours are written to the temp file before the last one fails
    with pytest.raises(ValueError, match="shape"):
        gw.encode_scalar_grib2(LAT0, LON0, INC_LAT, INC_LON, NI, NJ, bad, valids, HOURS, DATE,
                               TIME, path, category=3, parameter=1)
    assert os.listdir(tmp_path) == []


def test_failed_encode_keeps_previous_good_file(tmp_path):
    fields, valids = _data()
    bad = list(fields)
    bad[-1] = np.zeros((NI, NJ))
    path = tmp_path / "wl.grb2"
    path.write_bytes(b"previous")
    with pytest.raises(ValueError, match="shape"):
        gw.encode_scalar_grib2(LAT0, LON0, INC_LAT, INC_LON, NI, NJ, bad, valids,
                               HOURS, DATE, TIME, str(path), category=3, parameter=1)
    assert path.read_bytes() == b"previous"
    assert os.listdir(tmp_path) == ["wl.grb2"]


def test_failed_currents_encode_leaves_no_file(tmp_path):
    fields, valids = _data()
    bad = list(fields)
    bad[-1] = np.zeros((NI, NJ))
    path = str(tmp_path / "cur.grb2")
    with pytest.raises(ValueError, match="shape"):
        gw.encode_grib2(LAT0, LON0, INC_LAT, INC_LON, NI, NJ, fields, bad, valids, valids, HOURS,
                        DATE, TIME, path)
    assert os.listdir(tmp_path) == []


def test_transposed_array_rejected(tmp_path):
    fields, valids = _data()
    with open(tmp_path / "x", "wb") as f, pytest.raises(ValueError, match="shape"):
        gw.write_msg(f, fields[0].T, valids[0], LAT0, LON0, INC_LAT, INC_LON, NI, NJ, DATE, TIME,
                     0, 3, 1)


def test_mismatched_lengths_scalar(tmp_path):
    fields, valids = _data()
    path = str(tmp_path / "m.grb2")
    with pytest.raises(ValueError):
        gw.encode_scalar_grib2(LAT0, LON0, INC_LAT, INC_LON, NI, NJ, fields, valids, HOURS[:-1],
                               DATE, TIME, path, category=3, parameter=1)
    assert os.listdir(tmp_path) == []


def test_mismatched_lengths_currents(tmp_path):
    fields, valids = _data()
    path = str(tmp_path / "m.grb2")
    with pytest.raises(ValueError):
        gw.encode_grib2(LAT0, LON0, INC_LAT, INC_LON, NI, NJ, fields, fields[:-1], valids, valids,
                        HOURS, DATE, TIME, path)
    assert os.listdir(tmp_path) == []
