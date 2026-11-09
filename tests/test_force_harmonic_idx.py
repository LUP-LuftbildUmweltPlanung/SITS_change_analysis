import os
import subprocess

import pytest

pytest.importorskip("geopandas")
import force.force_harmonic_utils as fhu

# default UDF parameter file of FORCE (only the lines that force_harmonic replaces)
FAKE_PRM = """DIR_LOWER = NULL
DIR_HIGHER = NULL
DIR_PROVENANCE = NULL
DIR_MASK = NULL
BASE_MASK = NULL
NTHREAD_READ = 8
NTHREAD_COMPUTE = 22
NTHREAD_WRITE = 4
X_TILE_RANGE = 0 0
Y_TILE_RANGE = 0 0
STREAMING = TRUE
BLOCK_SIZE = 0
RESOLUTION = 10
CHUNK_SIZE = 0 0
SENSORS = LND08 LND09 SEN2A SEN2B SEN2C
TARGET_SENSOR = LNDLG
SPECTRAL_ADJUST = FALSE
SCREEN_QAI = NODATA CLOUD_OPAQUE CLOUD_BUFFER CLOUD_CIRRUS CLOUD_SHADOW SNOW SUBZERO SATURATION
ABOVE_NOISE = 3
BELOW_NOISE = 1
DATE_RANGE = 2010-01-01 2019-12-31
FILE_PYTHON = NULL
PYTHON_TYPE = PIXEL
OUTPUT_PYP = FALSE
"""


@pytest.fixture
def force_run(tmp_path, monkeypatch):
    """Runs force_harmonic without FORCE/docker: subprocess.run is replaced and only creates the files FORCE would create."""
    commands = []

    def fake_run(args, *a, **kw):
        cmd = args[-1] if isinstance(args, list) else args
        if args[0] in ("bash", "xterm"):
            commands.append(cmd)
        if args[0] == "bash" and "force-parameter" in cmd:
            prm = cmd.split("force-parameter ")[1].split(" UDF")[0]
            open(prm, "w").write(FAKE_PRM)
        if args[0] == "xterm" and "force-tile-extent" in cmd:
            open(cmd.split(" -a ")[1], "w").write("header\nX0001_Y0002\nX0003_Y0004\n")
        return subprocess.CompletedProcess(args, 0)

    monkeypatch.setattr(fhu.subprocess, "run", fake_run)
    monkeypatch.setattr(fhu, "check_and_reproject_shapefile", lambda path: path)

    process_folder = str(tmp_path / "process")
    params = dict(
        project_name="proj", aoi="/data/aoi.shp", TSS_Sensors="SEN2A SEN2B", TSS_DATE_RANGE="2018-06-01 2018-11-30",
        TSI_Sensors="SEN2A SEN2B SEN2C", TSI_DATE_RANGE="2016-01-01 2018-05-30", Model="notrend", prc_change=True,
        process_folder=process_folder, force_dir="/force", TSS_ABOVE_NOISE=0, TSS_BELOW_NOISE=0, TSI_ABOVE_NOISE=3,
        TSI_BELOW_NOISE=1, hold=False, TSS_NTHREAD_READ=10, TSS_NTHREAD_COMPUTE=12, TSS_NTHREAD_WRITE=6,
        TSS_BLOCK_SIZE=3000, TSI_NTHREAD_READ=9, TSI_NTHREAD_COMPUTE=11, TSI_NTHREAD_WRITE=5, TSI_BLOCK_SIZE=2000)
    return params, commands, f"{process_folder}/temp/proj"


def read_prm(path):
    return dict(line.split(" = ", 1) for line in open(path).read().splitlines())


def test_extra_indices_runs_are_created(force_run):
    params, commands, folder = force_run
    fhu.force_harmonic(**params, extra_indices=["nbr", "tcb"])

    # two additional force-higher-level calls (TSS, TSI) after the two DSWI calls
    higher = [c for c in commands if "force-higher-level" in c]
    assert [os.path.basename(c.split("force-higher-level ")[1]) for c in higher] == [
        "dswi_harmonic_tss.prm", "dsw_harmonic_tsi.prm", "indices_harmonic_tss.prm", "indices_harmonic_tsi.prm"]

    for kind in ("tss", "tsi"):
        assert os.path.isfile(f"{folder}/tiles_{kind}_idx/datacube-definition.prj")
        udf = open(f"{folder}/indices_harmonic_{kind}.py").read()
        assert "INDICES_USED = ['nbr', 'tcb']" in udf and 'INDICES_USED = ["nbr"' not in udf

    udf = open(f"{folder}/indices_harmonic_tsi.py").read()
    assert "start_date_pred = '2018-06-01'" in udf and "end_date_pred = '2018-11-30'" in udf
    assert "start_date_ref = '2016-01-01'" in udf and "end_date_ref = '2018-05-30'" in udf
    assert "step = 10" in udf and "step = 16" not in udf

    # same parameters as the DSWI runs, only output folder and UDF differ
    for kind, dswi_prm in (("tss", "dswi_harmonic_tss.prm"), ("tsi", "dsw_harmonic_tsi.prm")):
        dswi, idx = read_prm(f"{folder}/{dswi_prm}"), read_prm(f"{folder}/indices_harmonic_{kind}.prm")
        different = {k for k in dswi if dswi[k] != idx[k]}
        assert different == {"DIR_HIGHER", "FILE_PYTHON"}
        assert idx["DIR_HIGHER"] == f"{folder}/tiles_{kind}_idx"
        assert idx["FILE_PYTHON"] == f"{folder}/indices_harmonic_{kind}.py"
    tss, tsi = read_prm(f"{folder}/indices_harmonic_tss.prm"), read_prm(f"{folder}/indices_harmonic_tsi.prm")
    assert tss["DATE_RANGE"] == "2018-06-01 2018-11-30" and tsi["DATE_RANGE"] == "2016-01-01 2018-05-30"
    assert tss["NTHREAD_READ"] == "10" and tsi["NTHREAD_READ"] == "9" and tsi["BLOCK_SIZE"] == "2000"
    assert tss["SENSORS"] == "SEN2A SEN2B" and tss["X_TILE_RANGE"] == "1 3" and tss["Y_TILE_RANGE"] == "2 4"


@pytest.mark.parametrize("extra_indices", [[], None])
def test_no_extra_runs_without_extra_indices(force_run, extra_indices):
    params, commands, folder = force_run
    fhu.force_harmonic(**params, extra_indices=extra_indices)
    assert len([c for c in commands if "force-higher-level" in c]) == 2
    assert not os.path.exists(f"{folder}/tiles_tss_idx")


def test_extra_indices_validation(force_run):
    params, commands, _ = force_run
    with pytest.raises(ValueError, match="unknown extra_indices"):
        fhu.force_harmonic(**params, extra_indices=["nbr", "ndvi"])
    with pytest.raises(ValueError, match="notrend"):
        fhu.force_harmonic(**{**params, "Model": "trend"}, extra_indices=["nbr"])
    assert commands == []  # fails before any FORCE call
