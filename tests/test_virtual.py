"""Virtual frames in Icechunk: build, open, validate (plan task T14.2c)."""

import json
import shutil

import h5py
import numpy as np
import pytest
import xarray as xr

import disp_xr as dxr
from disp_xr.product import MixedProductionError
from disp_xr.virtual import (
    _container_prefix,
    build_virtual_frame,
    open_virtual,
    validate_virtual,
)

icechunk = pytest.importorskip("icechunk")
pytest.importorskip("virtualizarr")


@pytest.fixture
def granules(two_ministacks, tmp_path):
    # A private copy: some tests change a granule.
    out = tmp_path / "granules"
    shutil.copytree(two_ministacks.paths[0].parent, out)
    return out


def _raw(stack_dir):
    return dxr.open_disp(stack_dir, chunks={"time": -1, "y": -1, "x": -1})


def test_build_and_open(granules, tmp_path):
    repo = tmp_path / "repo"
    snapshots = build_virtual_frame(granules, repo, max_workers=1)
    assert len(snapshots) == 2  # one commit per ministack
    back = open_virtual(repo)
    raw = _raw(granules)
    for name in raw.data_vars:
        np.testing.assert_array_equal(back[name].values, raw[name].values)
        assert back[name].dtype == raw[name].dtype
    np.testing.assert_array_equal(back.time, raw.time)
    np.testing.assert_array_equal(back.reference_time, raw.reference_time)
    assert back.rio.crs == raw.rio.crs
    assert back.rio.transform() == raw.rio.transform()
    assert back.displacement.encoding["grid_mapping"] == "spatial_ref"
    assert back.attrs["source_snapshot_id"] == snapshots[-1]


def test_chunks_are_references(granules, tmp_path):
    repo = tmp_path / "repo"
    build_virtual_frame(granules, repo, max_workers=1)
    # The repository holds metadata and the loaded coordinates only.
    size = sum(p.stat().st_size for p in (repo / "chunks").rglob("*") if p.is_file())
    data = sum(p.stat().st_size for p in granules.glob("*.nc"))
    assert size < data / 10


def test_commit_metadata(granules, tmp_path):
    repo = tmp_path / "repo"
    first, second = build_virtual_frame(granules, repo, max_workers=1)
    r = icechunk.Repository.open(icechunk.local_filesystem_storage(str(repo)))
    meta = r.lookup_snapshot(second).metadata
    assert meta["virtual"] is True
    assert meta["product"] == "DISP-S1"
    assert len(meta["input_granules"]) == 5  # this ministack's granules
    assert meta["disp_xr_version"] == dxr.__version__
    assert r.lookup_snapshot(first).message.startswith("Reference 5 granules")
    attrs = open_virtual(repo).attrs
    assert len(json.loads(attrs["input_granules"])) == 10


def test_layers_and_snapshot(granules, tmp_path):
    repo = tmp_path / "repo"
    first, _ = build_virtual_frame(
        granules, repo, layers=["displacement", "recommended_mask"], max_workers=1
    )
    assert set(open_virtual(repo).data_vars) == {"displacement", "recommended_mask"}
    assert open_virtual(repo, snapshot_id=first).sizes["time"] == 5
    with pytest.raises(ValueError, match="Unknown"):
        build_virtual_frame(granules, tmp_path / "r2", layers=["nope"], max_workers=1)


def test_extends_existing_frame(granules, tmp_path):
    repo = tmp_path / "repo"
    df = dxr.find_products(granules)
    build_virtual_frame(df.iloc[:5], repo, max_workers=1)
    build_virtual_frame(df.iloc[5:], repo, max_workers=1)
    assert open_virtual(repo).sizes["time"] == 10
    with pytest.raises(ValueError, match="after the store's last epoch"):
        build_virtual_frame(df.iloc[5:], repo, max_workers=1)


def test_refuses_mixed_productions(disp_stacks, tmp_path):
    with pytest.raises(MixedProductionError):
        build_virtual_frame(
            disp_stacks["mixed_dtype"].paths[0].parent, tmp_path / "r", max_workers=1
        )


def test_process_pool(granules, tmp_path):
    repo = tmp_path / "repo"
    build_virtual_frame(granules, repo, max_workers=2)
    validate_virtual(repo, granules)


def test_validate(granules, tmp_path):
    repo = tmp_path / "repo"
    build_virtual_frame(granules, repo, max_workers=1)
    report = validate_virtual(repo, granules, n_samples=5)
    assert report["n_granules"] == 10 and len(report["pixels"]) == 5


def test_validate_finds_changed_granule(granules, tmp_path):
    repo = tmp_path / "repo"
    build_virtual_frame(granules, repo, max_workers=1)
    # The references point at the granule bytes, so replacing a granule after
    # the build makes the store differ from what h5py reads.
    path = sorted(granules.glob("*.nc"))[3]
    with h5py.File(path, "r+") as f:
        f["displacement"][...] = f["displacement"][()] + 1
    with pytest.raises(ValueError, match="differs"):
        validate_virtual(repo, granules, n_samples=20)


def test_validate_checks_dates(granules, tmp_path):
    repo = tmp_path / "repo"
    df = dxr.find_products(granules)
    build_virtual_frame(df.iloc[:5], repo, max_workers=1)
    with pytest.raises(ValueError, match="epochs"):
        validate_virtual(repo, granules)


def test_container_prefix():
    assert _container_prefix(["s3://b/x/a.nc", "s3://b/y/b.nc"]) == "s3://b/"
    assert _container_prefix(["file:///d/a.nc", "file:///d/b.nc"]) == "file:///d/"
    assert _container_prefix(["file:///d/a.nc"]) == "file:///d/"
    with pytest.raises(ValueError, match="buckets"):
        _container_prefix(["s3://a/x.nc", "s3://b/y.nc"])
    with pytest.raises(ValueError, match="https"):
        _container_prefix(["https://h/a.nc"])


def test_open_needs_repository(tmp_path):
    with pytest.raises(FileNotFoundError):
        open_virtual(tmp_path / "missing")


def test_existing_repository_needs_container(granules):
    repo = icechunk.Repository.create(icechunk.in_memory_storage())
    with pytest.raises(ValueError, match="virtual chunk container"):
        build_virtual_frame(granules, repo, max_workers=1)


def test_native_copy_from_virtual(granules, tmp_path):
    # The documented path for per-pixel work: virtual index, then native store.
    repo = tmp_path / "repo"
    build_virtual_frame(granules, repo, max_workers=1)
    path = tmp_path / "native.zarr"
    dxr.to_zarr(open_virtual(repo), path)
    np.testing.assert_array_equal(
        xr.open_zarr(path, mask_and_scale=False).displacement.values,
        _raw(granules).displacement.values,
    )


def test_s3_container_with_static_credentials(tmp_path):
    """Regression: icechunk 2.3 refused bare S3 static credentials."""
    from disp_xr._credentials import AWSCredentials
    from disp_xr.virtual import _open_repository

    repo = _open_repository(
        tmp_path / "repo",
        prefix="s3://bucket/granules/",
        credentials=AWSCredentials("key", "secret", "token"),
    )
    assert "s3://bucket/granules/" in repo.config.virtual_chunk_containers


def test_open_chunks_like_open_disp(granules, tmp_path):
    """The stored chunks are the granules' HDF5 chunks and, without dask, a
    chain loaded the whole frame; open_virtual chunks as open_disp does."""
    repo = tmp_path / "repo"
    build_virtual_frame(granules, repo, max_workers=1)
    virtual = open_virtual(repo).displacement
    direct = dxr.open_disp(granules).displacement
    assert virtual.chunks == direct.chunks
    assert dxr.chain(open_virtual(repo)).displacement.chunks is not None  # lazy
    assert open_virtual(repo, chunks=None).displacement.chunks is None


def test_one_group_per_production(granules, tmp_path):
    """Granules that differ in dtype cannot share a virtual array: each
    production goes in its own group of one repository."""
    repo = tmp_path / "repo"
    products = dxr.find_products(granules)
    first = products[products.reference_time == products.reference_time.min()]
    second = products[products.reference_time > products.reference_time.min()]
    build_virtual_frame(first, repo, group="production/a", max_workers=1)
    build_virtual_frame(second, repo, group="production/b", max_workers=1)
    a = open_virtual(repo, group="production/a")
    b = open_virtual(repo, group="production/b")
    assert a.sizes["time"] == len(first) and b.sizes["time"] == len(second)
    direct = dxr.open_disp(granules)
    both = xr.concat([a, b], dim="time").displacement
    np.testing.assert_array_equal(both.values, direct.displacement.values)
    dxr.validate_virtual(repo, second, n_samples=2, group="production/b")
    session = icechunk.Repository.open(
        icechunk.local_filesystem_storage(str(repo))
    ).readonly_session("main")
    root = xr.open_zarr(session.store, consolidated=False)
    assert not root.data_vars  # the root holds no frame of its own


def test_reference_urls_point_elsewhere(granules, tmp_path):
    """Parse one copy, reference another (e.g. local copies of ASF's S3
    objects): the frame reads the referenced files only."""
    published = tmp_path / "published"
    shutil.copytree(granules, published)
    repo = tmp_path / "repo"
    urls = {p.name: p.as_uri() for p in published.glob("*.nc")}
    build_virtual_frame(granules, repo, max_workers=1, reference_urls=urls)
    shutil.rmtree(granules)  # the parsed copy is gone
    back = open_virtual(repo)
    np.testing.assert_array_equal(
        back.displacement.values, dxr.open_disp(published).displacement.values
    )
    config = icechunk.Repository.fetch_config(
        icechunk.local_filesystem_storage(str(repo))
    )
    assert list(config.virtual_chunk_containers) == [published.as_uri() + "/"]


def test_reference_urls_on_s3_need_no_credentials(granules, tmp_path, monkeypatch):
    def refuse(*_):
        raise AssertionError("writing references must not fetch credentials")

    monkeypatch.setattr(dxr.virtual.AWSCredentials, "from_env", refuse)
    monkeypatch.setattr(dxr.virtual.AWSCredentials, "from_asf", refuse)
    urls = {
        p.name: f"s3://some-bucket/OPERA_L3_DISP-S1_V1/{p.stem}/{p.name}"
        for p in granules.glob("*.nc")
    }
    repo = tmp_path / "repo"
    build_virtual_frame(granules, repo, max_workers=1, reference_urls=urls)
    config = icechunk.Repository.fetch_config(
        icechunk.local_filesystem_storage(str(repo))
    )
    assert list(config.virtual_chunk_containers) == ["s3://some-bucket/"]


def test_reference_urls_must_cover_every_granule(granules, tmp_path):
    one = next(granules.glob("*.nc"))
    with pytest.raises(ValueError, match="no URL for"):
        build_virtual_frame(
            granules, tmp_path / "repo", max_workers=1,
            reference_urls={one.name: one.as_uri()},
        )  # fmt: skip


CORRECTIONS = ("ionospheric_delay", "solid_earth_tide", "perpendicular_baseline")


def _assert_corrections(back, granules):
    raw = dxr.open_disp(
        granules, corrections=True, chunks={"time": -1, "y": -1, "x": -1}
    )
    for name in CORRECTIONS:
        np.testing.assert_array_equal(back[name].values, raw[name].values)
        assert back[name].dtype == raw[name].dtype
    np.testing.assert_array_equal(back.time, raw.time)
    np.testing.assert_array_equal(back.reference_time, raw.reference_time)


def test_build_with_corrections(granules, tmp_path):
    repo = tmp_path / "repo"
    build_virtual_frame(granules, repo, max_workers=1, corrections=True)
    back = open_virtual(repo, corrections=True)
    _assert_corrections(back, granules)
    # The frame's own layers are unchanged, and opening without corrections
    # does not add them.
    assert not set(CORRECTIONS) & set(open_virtual(repo).data_vars)
    report = validate_virtual(repo, granules, n_samples=3)
    assert set(CORRECTIONS) <= set(report["layers"])


def test_validate_finds_changed_correction(granules, tmp_path):
    repo = tmp_path / "repo"
    build_virtual_frame(granules, repo, max_workers=1, corrections=True)
    path = sorted(granules.glob("*.nc"))[0]
    with h5py.File(path, "r+") as f:
        f["corrections/ionospheric_delay"][...] = 9.0
    # Rewriting moves the compressed chunks: the references no longer decode.
    with pytest.raises(ValueError, match="differs from the granules"):
        validate_virtual(repo, granules, n_samples=3)
    validate_virtual(repo, granules, n_samples=3, corrections=False)


def test_corrections_stay_in_step(granules, tmp_path):
    df = dxr.find_products(granules)
    first = df.reference_time.min()
    repo = tmp_path / "repo"
    build_virtual_frame(
        df[df.reference_time == first], repo, max_workers=1, corrections=True
    )
    later = df[df.reference_time > first]
    with pytest.raises(ValueError, match="has correction layers"):
        build_virtual_frame(later, repo, max_workers=1, corrections=False)
    build_virtual_frame(later, repo, max_workers=1)  # default: as the group
    _assert_corrections(open_virtual(repo, corrections=True), granules)


def test_add_virtual_corrections(granules, tmp_path):
    df = dxr.find_products(granules)
    first = df.reference_time.min()
    repo = tmp_path / "repo"
    build_virtual_frame(df[df.reference_time == first], repo, max_workers=1)
    with pytest.raises(ValueError, match="No correction layers"):
        open_virtual(repo, corrections=True)
    with pytest.raises(ValueError, match="has no correction layers"):
        build_virtual_frame(
            df[df.reference_time > first], repo, max_workers=1, corrections=True
        )
    with pytest.raises(ValueError, match="not the group's"):
        dxr.add_virtual_corrections(df, repo, max_workers=1)
    # Given in another order: each granule still lands on its own epoch.
    part = df[df.reference_time == first].iloc[::-1]
    snapshot = dxr.add_virtual_corrections(part, repo, max_workers=1)
    with pytest.raises(ValueError, match="exists already"):
        dxr.add_virtual_corrections(part, repo, max_workers=1)
    # New ministacks now get corrections by default.
    build_virtual_frame(df[df.reference_time > first], repo, max_workers=1)
    _assert_corrections(open_virtual(repo, corrections=True), granules)
    storage = icechunk.local_filesystem_storage(str(repo))
    info = next(icechunk.Repository.open(storage).ancestry(snapshot_id=snapshot))
    assert info.message.startswith("Reference the correction layers")


def test_add_corrections_with_reference_urls(granules, tmp_path):
    df = dxr.find_products(granules)
    elsewhere = tmp_path / "published"
    shutil.copytree(granules, elsewhere)
    urls = {p.name: p.resolve().as_uri() for p in elsewhere.glob("*.nc")}
    repo = tmp_path / "repo"
    build_virtual_frame(df, repo, max_workers=1, reference_urls=urls)
    dxr.add_virtual_corrections(df, repo, max_workers=1, reference_urls=urls)
    # The references point at the published copies, not the parsed ones.
    shutil.rmtree(granules)
    _assert_corrections(open_virtual(repo, corrections=True), elsewhere)
