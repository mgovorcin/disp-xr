"""Virtual DISP frames: Icechunk stores that point at the granules (``cloud`` extra).

A virtual store holds no pixels. Each layer chunk is a reference to a byte
range in a granule, read through VirtualiZarr's HDF parser, so a whole frame
opens as one Zarr dataset without copying data. ``time``, ``reference_time``,
``x``, ``y`` and ``spatial_ref`` are loaded into the store, because their
encoding differs between granules; the ``/identification`` and ``/metadata``
groups are not read. With ``corrections=True`` the ``/corrections`` layers are
referenced too, in a ``corrections`` group under the frame's group (they share
its ``time`` and ``reference_time``).

Displacement stays relative to each ministack reference, as in the granules:
chain and re-reference on top of :func:`open_virtual`. A virtual store is an
index for ingest and exploration; for per-pixel work write a native store
(:func:`disp_xr.to_zarr` with the ``"timeseries"`` preset).

The store registers a virtual chunk container for the granule location (the
S3 bucket, or the local directory). Credentials for it are given when the
repository is opened and are never saved with it.
"""

from __future__ import annotations

import json
import logging
import multiprocessing
import os
from collections.abc import Iterable, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import TYPE_CHECKING, Any, Optional, Union
from urllib.parse import urlparse

import numpy as np
import pandas as pd
import xarray as xr

from ._credentials import AWSCredentials
from ._remote import is_remote_url, open_h5
from .config import bounded_threads
from .export._provenance import with_provenance
from .export.icechunk import (
    _check_append,
    _commit_metadata,
    _import_icechunk,
    _read,
    open_icechunk,
)
from .product import PRODUCTS, check_granules, find_products, group_ministacks

if TYPE_CHECKING:
    import icechunk

logger = logging.getLogger(__name__)

__all__ = [
    "add_virtual_corrections",
    "build_virtual_frame",
    "open_virtual",
    "validate_virtual",
]

# Loaded into the store: small, and their encoding differs between granules.
LOADED = ("time", "reference_time", "x", "y", "spatial_ref")
# Granule group of the correction layers, and the store group that mirrors it
# under each frame group.
CORRECTIONS_GROUP = "corrections"
# Region of the ASF buckets that hold OPERA DISP granules.
S3_REGION = "us-west-2"

GranulesLike = Union[str, Path, Iterable[Union[str, Path]], pd.DataFrame]
RepoLike = Union["icechunk.Repository", "icechunk.Storage", str, Path]


def _products(granules: GranulesLike) -> pd.DataFrame:
    return granules if isinstance(granules, pd.DataFrame) else find_products(granules)


def _url(path: Union[str, Path]) -> str:
    """Return the URL of a granule, ``file://`` for local paths."""
    if is_remote_url(path):
        return str(path)
    return Path(path).resolve().as_uri()


def _container_prefix(urls: Sequence[str]) -> str:
    """Return the container prefix: the S3 bucket, or the common local directory."""
    schemes = {urlparse(u).scheme for u in urls}
    if len(schemes) != 1:
        raise ValueError(f"Granules mix URL schemes: {sorted(schemes)}")
    (scheme,) = schemes
    if scheme == "s3":
        buckets = {urlparse(u).netloc for u in urls}
        if len(buckets) != 1:
            raise ValueError(f"Granules span several buckets: {sorted(buckets)}")
        return f"s3://{buckets.pop()}/"
    if scheme != "file":
        raise ValueError(
            f"Virtual stores support s3:// and local granules, not {scheme}"
        )
    parent = Path(os.path.commonpath([urlparse(u).path for u in urls]))
    if len(urls) == 1:
        parent = parent.parent
    return parent.as_uri().rstrip("/") + "/"


def _aws(credentials: Optional[AWSCredentials]) -> AWSCredentials:
    if credentials is not None:
        return credentials
    try:
        return AWSCredentials.from_env()
    except KeyError:
        return AWSCredentials.from_asf()


def _chunk_access(prefix: str, credentials: Optional[AWSCredentials]) -> Any:
    """Return the Icechunk credentials that authorize reads under ``prefix``."""
    icechunk = _import_icechunk()
    if prefix.startswith("file://"):
        return icechunk.Credentials.LocalFileSystemAccess()
    creds = _aws(credentials)
    return icechunk.s3_credentials(
        access_key_id=creds.access_key_id,
        secret_access_key=creds.secret_access_key,
        session_token=creds.session_token,
    )


def _container(prefix: str) -> Any:
    icechunk = _import_icechunk()
    if prefix.startswith("file://"):
        store = icechunk.local_filesystem_store(urlparse(prefix).path)
    else:
        store = icechunk.s3_store(region=S3_REGION)
    return icechunk.VirtualChunkContainer(prefix, store)


def _storage(repo: Union[icechunk.Storage, str, Path]) -> icechunk.Storage:
    icechunk = _import_icechunk()
    if isinstance(repo, icechunk.Storage):
        return repo
    return icechunk.local_filesystem_storage(str(repo))


def _open_repository(
    repo: RepoLike,
    *,
    prefix: Optional[str] = None,
    credentials: Optional[AWSCredentials] = None,
    authorize: bool = True,
) -> icechunk.Repository:
    """Open (with ``prefix``: or create) a repository with virtual chunk access.

    A :class:`icechunk.Repository` is returned as given: the caller opened it
    and authorized its containers. Otherwise every container in the stored
    config is authorized, and with ``prefix`` a container for it is added (and
    saved) if missing.
    """
    icechunk = _import_icechunk()
    if isinstance(repo, icechunk.Repository):
        return repo
    storage = _storage(repo)
    exists = icechunk.Repository.exists(storage)
    config = (
        icechunk.Repository.fetch_config(storage) if exists else None
    ) or icechunk.RepositoryConfig.default()
    containers = config.virtual_chunk_containers or {}
    prefixes = set(containers)
    added = prefix is not None and prefix not in containers
    if prefix is not None and added:
        config.set_virtual_chunk_container(_container(prefix))
        prefixes.add(prefix)
    # Icechunk wants each container's credentials wrapped as Credentials;
    # bare S3 static credentials are refused (icechunk 2.3).
    # Writing references reads no chunk, so it needs no credentials.
    access = (
        icechunk.containers_credentials(
            {p: _chunk_access(p, credentials) for p in prefixes}
        )
        if authorize
        else None
    )
    if not exists:
        if prefix is None:
            raise FileNotFoundError(f"No Icechunk repository at {repo}")
        return icechunk.Repository.create(
            storage, config, authorize_virtual_chunk_access=access
        )
    repository = icechunk.Repository.open(
        storage, config, authorize_virtual_chunk_access=access
    )
    if added:
        repository.save_config()
    return repository


def _check_container(repository: icechunk.Repository, prefix: str) -> None:
    containers = repository.config.virtual_chunk_containers or {}
    if not any(prefix.startswith(p) for p in containers):
        raise ValueError(
            f"The repository has no virtual chunk container for {prefix}. Pass a "
            "path or icechunk.Storage instead, so one is registered, or add "
            f"icechunk.VirtualChunkContainer({prefix!r}, ...) to its config."
        )


def _corrections_group(group: Optional[str]) -> str:
    return f"{group}/{CORRECTIONS_GROUP}" if group else CORRECTIONS_GROUP


def _open_granule(
    url: str,
    drop: list[str],
    credentials: Optional[dict[str, Optional[str]]],
    h5_group: Optional[str] = None,
) -> xr.Dataset:
    """Open one granule (or its ``h5_group``) as a virtual dataset.

    Runs in a worker process. The ``/corrections`` group has no
    ``reference_time``: the caller takes it from the granule's root.
    """
    from obspec_utils.registry import ObjectStoreRegistry
    from virtualizarr import open_virtual_dataset
    from virtualizarr.parsers import HDFParser

    parsed = urlparse(url)
    if parsed.scheme == "s3":
        from obstore.store import S3Store

        store: Any = S3Store(parsed.netloc, region=S3_REGION, **(credentials or {}))
        root = f"s3://{parsed.netloc}"
    else:
        from obstore.store import LocalStore

        store, root = LocalStore(), "file://"
    loaded = [v for v in LOADED if not (h5_group and v == "reference_time")]
    vds = open_virtual_dataset(
        url,
        registry=ObjectStoreRegistry({root: store}),
        parser=HDFParser(group=h5_group),
        drop_variables=drop,
        loadable_variables=loaded,
    )
    vds = vds.set_coords([v for v in ("reference_time", "spatial_ref") if v in vds])
    for var in vds.data_vars.values():
        var.attrs["grid_mapping"] = "spatial_ref"
    return vds


def _open_granules(
    urls: list[str],
    drop: list[str],
    credentials: Optional[AWSCredentials],
    max_workers: Optional[int],
    h5_group: Optional[str] = None,
) -> list[xr.Dataset]:
    creds = None
    if urls and urls[0].startswith("s3://"):
        aws = _aws(credentials)
        creds = {
            "access_key_id": aws.access_key_id,
            "secret_access_key": aws.secret_access_key,
            "session_token": aws.session_token,
        }
    workers = max_workers or min(len(urls), os.cpu_count() or 1)
    if workers <= 1:
        return [_open_granule(u, drop, creds, h5_group) for u in urls]
    # The HDF parser holds the HDF5 lock, so threads would run one at a time.
    # "spawn" because forking a process that has h5py loaded is unsafe.
    with ProcessPoolExecutor(
        workers, mp_context=multiprocessing.get_context("spawn")
    ) as pool:
        return list(
            pool.map(
                _open_granule,
                urls,
                [drop] * len(urls),
                [creds] * len(urls),
                [h5_group] * len(urls),
            )
        )


CORRECTIONS_DESCRIPTION = (
    "DISP /corrections layers, relative to each epoch's reference_time like "
    "displacement: subtract ionospheric_delay and solid_earth_tide from it"
)


def _concat_time(parts: list[xr.Dataset]) -> xr.Dataset:
    return xr.concat(
        parts,
        dim="time",
        data_vars="all",
        coords="minimal",
        compat="override",
        join="exact",
    )


def _open_corrections(
    urls: list[str],
    targets: list[str],
    like: list[xr.Dataset],
    layers: Sequence[str],
    credentials: Optional[AWSCredentials],
    max_workers: Optional[int],
) -> list[xr.Dataset]:
    """Open each granule's correction layers on its root's time coordinates.

    ``like`` holds, per granule, a dataset with the root's ``time`` and
    ``reference_time``: the correction group stores ``time`` with its own
    encoding and no ``reference_time``, and both must match the frame group
    exactly for the layers to sit on the same epochs.
    """
    opened = _open_granules(
        urls, ["reference_point"], credentials, max_workers, h5_group=CORRECTIONS_GROUP
    )
    out = []
    for url, target, ds, root in zip(urls, targets, opened, like):
        missing = [v for v in layers if v not in ds]
        if missing:
            raise ValueError(
                f"{Path(urlparse(url).path).name} has no correction layers {missing}"
            )
        own = ds["time"].values.astype("datetime64[s]")
        if not np.array_equal(own, root["time"].values.astype("datetime64[s]")):
            raise ValueError(
                f"{Path(urlparse(url).path).name}: /corrections time {own} differs "
                "from the granule's"
            )
        ds = ds[list(layers)].assign_coords(
            time=root["time"].values,
            reference_time=("time", root["reference_time"].values),
        )
        out.append(ds if url == target else ds.vz.rename_paths(target))
    return out


def _targets(
    df: pd.DataFrame, reference_urls: Optional[Mapping[str, str]]
) -> tuple[list[str], list[str]]:
    """Return the URLs to parse and the URLs the references store."""
    urls = [_url(p) for p in df["path"]]
    if reference_urls is None:
        return urls, urls
    names = [Path(str(p)).name for p in df["path"]]
    missing = [n for n in names if n not in reference_urls]
    if missing:
        raise ValueError(
            f"reference_urls has no URL for {len(missing)} granules, "
            f"for example {missing[0]}"
        )
    return urls, [reference_urls[n] for n in names]


@bounded_threads
def build_virtual_frame(
    granules: GranulesLike,
    repo: RepoLike,
    *,
    branch: str = "main",
    group: Optional[str] = None,
    layers: Optional[Sequence[str]] = None,
    max_workers: Optional[int] = None,
    credentials: Optional[AWSCredentials] = None,
    reference_urls: Optional[Mapping[str, str]] = None,
    corrections: Optional[bool] = None,
) -> list[str]:
    """Write a frame of granules to an Icechunk repository as virtual references.

    One commit per ministack, in reference-date order. A branch that already
    holds a frame is extended: every new ministack must start after its last
    epoch and be on the same grid, with the same layers and dtypes.

    Parameters
    ----------
    granules : str, Path, iterable of paths, or DataFrame
        Local or ``s3://`` granules of one frame and one production, or the
        output of :func:`disp_xr.find_products`.
    repo : icechunk.Repository, icechunk.Storage, str or Path
        Repository to write to. For a storage or a local path, the repository
        is created if needed and a virtual chunk container for the granule
        location is registered. A ``Repository`` must already have one and be
        opened with access to it.
    branch : str
        Branch to commit to.
    group : str, optional
        Group to write instead of the root, for example one group per
        production (``"production/2025-04"``): a frame whose granules differ in
        dtype or encoding is kept as one group per production, since one
        virtual array cannot mix them. Other groups of the repository (a
        native ``chain`` group, other productions) are left as they are.
    layers : sequence of str, optional
        Layers to reference. Defaults to all displacement and quality layers.
    max_workers : int, optional
        Processes that parse granules; ``1`` parses in this process.
    credentials : AWSCredentials, optional
        For ``s3://`` granules. Defaults to ``AWS_*`` environment variables,
        then ASF temporary credentials.
    reference_urls : mapping of str to str, optional
        Granule file name to the URL the references store, for every granule:
        parse local copies of granules published elsewhere (for example ASF's
        ``s3://`` objects) and reference the published ones. The copies must be
        byte-identical, since the byte ranges are taken from them; check sizes
        and checksums first (CMR lists an MD5 per granule). The virtual chunk
        container is registered for the URLs' location, and no credentials
        are needed to write.
    corrections : bool, optional
        Also reference the ``/corrections`` layers (ionospheric delay,
        solid-earth tide, perpendicular baseline), in a ``corrections`` group
        under ``group`` that shares its ``time`` and ``reference_time``.
        Default: as the group already stored, else ``False``. A group keeps
        its corrections in step: extending one that has them without them
        (or the reverse) raises. Add them to an existing group with
        :func:`add_virtual_corrections`.

    Returns
    -------
    list of str
        Snapshot id of each commit, one per ministack.

    Raises
    ------
    MixedProductionError
        If the granules mix productions (dtype or encoding differ).
    ValueError
        If a ministack is on another grid or does not follow the branch's
        last epoch, or ``corrections`` disagrees with the group.

    Examples
    --------
    >>> snapshots = dxr.build_virtual_frame(
    ...     "F11116/", "F11116-virtual/", corrections=True
    ... )  # doctest: +SKIP
    >>> dxr.build_virtual_frame(new_granules, "F11116-virtual/")  # doctest: +SKIP

    """
    df = _products(granules)
    check_granules(df)
    (product,) = df["product"].unique()
    spec = PRODUCTS[product]
    available = spec.displacement_layers + spec.quality_layers
    keep = tuple(layers) if layers is not None else available
    unknown = set(keep) - set(available)
    if unknown:
        raise ValueError(f"Unknown {product} layers: {sorted(unknown)}")
    drop = [v for v in available if v not in keep]

    urls, targets = _targets(df, reference_urls)
    prefix = _container_prefix(targets)
    repository = _open_repository(
        repo,
        prefix=prefix,
        credentials=credentials,
        authorize=reference_urls is None,
    )
    _check_container(repository, prefix)
    if branch not in repository.list_branches():
        repository.create_branch(branch, repository.lookup_branch("main"))

    corr_group = _corrections_group(group)
    session = repository.readonly_session(branch=branch)
    existing = _read(session, group)
    existing_corr = _read(session, corr_group)
    if corrections is None:
        corrections = existing_corr is not None
    if existing is not None and corrections != (existing_corr is not None):
        raise ValueError(
            f"The group {'has' if existing_corr is not None else 'has no'} "
            f"correction layers; extend it with corrections={not corrections}"
            + (
                ""
                if existing_corr is not None
                else ", or add_virtual_corrections first"
            )
        )

    opened = _open_granules(urls, drop, credentials, max_workers)
    # Each granule is one file: every reference of it points at its target.
    by_url = {
        url: ds if url == target else ds.vz.rename_paths(target)
        for url, target, ds in zip(urls, targets, opened)
    }
    corr_by_url = {}
    if corrections:
        corr_by_url = dict(
            zip(
                urls,
                _open_corrections(
                    urls, targets, opened, spec.correction_layers, credentials,
                    max_workers,
                ),
            )
        )  # fmt: skip
    granted = (
        json.loads(existing.attrs["input_granules"]) if existing is not None else []
    )
    snapshots = []
    for ref, members in group_ministacks(df).items():
        names = [Path(str(p)).name for p in members["path"]]
        ds = _concat_time([by_url[_url(p)] for p in members["path"]])
        ds.attrs = {
            "product": product,
            "frame_id": int(members["frame_id"].iloc[0]),
            "product_versions": sorted(set(members["version"])),
            "input_granules": granted + names,
            "virtual": "true",
        }
        out = with_provenance(ds)
        session = repository.writable_session(branch)
        if existing is None:
            out.vz.to_icechunk(session.store, group=group)
        else:
            _check_append(out, existing)
            out.vz.to_icechunk(session.store, group=group, append_dim="time")
        if corrections:
            corr = _concat_time([corr_by_url[_url(p)] for p in members["path"]])
            corr.attrs = {**ds.attrs, "description": CORRECTIONS_DESCRIPTION}
            corr = with_provenance(corr)
            if existing_corr is None:
                corr.vz.to_icechunk(session.store, group=corr_group)
            else:
                _check_append(corr, existing_corr)
                corr.vz.to_icechunk(session.store, group=corr_group, append_dim="time")
        meta = _commit_metadata(out)
        meta["input_granules"] = names
        meta["virtual"] = True
        message = (
            f"Reference {len(names)} granules of ministack "
            f"{pd.Timestamp(ref):%Y-%m-%d}"
            + (f" in {group}" if group else "")
            + (" with corrections" if corrections else "")
        )
        snapshots.append(session.commit(message, metadata=meta))
        granted += names
        after = repository.readonly_session(branch=branch)
        existing = _read(after, group)
        existing_corr = _read(after, corr_group) if corrections else None
        logger.info(f"{message} ({snapshots[-1]})")
    return snapshots


@bounded_threads
def add_virtual_corrections(
    granules: GranulesLike,
    repo: RepoLike,
    *,
    branch: str = "main",
    group: Optional[str] = None,
    max_workers: Optional[int] = None,
    credentials: Optional[AWSCredentials] = None,
    reference_urls: Optional[Mapping[str, str]] = None,
) -> str:
    """Add the correction layers to a group built without them.

    Writes the ``corrections`` group under ``group`` for every granule the
    group already references, in one commit, on the group's own ``time`` and
    ``reference_time``. Later :func:`build_virtual_frame` calls on the group
    then add corrections for new granules by default.

    Parameters
    ----------
    granules : str, Path, iterable of paths, or DataFrame
        Exactly the granules of ``group`` (its ``input_granules``), in any
        order; local copies with ``reference_urls``, as for
        :func:`build_virtual_frame`.
    repo : icechunk.Repository, icechunk.Storage, str or Path
        Repository holding ``group``.
    branch, group, max_workers, credentials, reference_urls
        As for :func:`build_virtual_frame`.

    Returns
    -------
    str
        Snapshot id of the commit.

    Raises
    ------
    ValueError
        If the group is missing or already has corrections, or the granules
        are not the group's.

    Examples
    --------
    >>> dxr.add_virtual_corrections(
    ...     part, repo, group="production/2025-07"
    ... )  # doctest: +SKIP

    """
    df = _products(granules)
    check_granules(df)
    (product,) = df["product"].unique()
    spec = PRODUCTS[product]
    urls, targets = _targets(df, reference_urls)
    prefix = _container_prefix(targets)
    repository = _open_repository(
        repo, prefix=prefix, credentials=credentials, authorize=reference_urls is None
    )
    _check_container(repository, prefix)
    session = repository.readonly_session(branch=branch)
    existing = _read(session, group)
    if existing is None:
        raise ValueError(f"No frame in group {group or '/'} of branch {branch}")
    corr_group = _corrections_group(group)
    if _read(session, corr_group) is not None:
        raise ValueError(f"{corr_group} exists already")
    stored = json.loads(existing.attrs["input_granules"])
    names = [Path(str(p)).name for p in df["path"]]
    if sorted(names) != sorted(stored):
        extra, absent = (
            sorted(set(names) - set(stored)),
            sorted(set(stored) - set(names)),
        )
        raise ValueError(
            f"The granules are not the group's: {len(extra)} not in it "
            f"{extra[:2]}, {len(absent)} of it missing {absent[:2]}"
        )
    # The group's epochs are in input_granules order; take each granule's
    # time coordinates from there.
    position = {name: i for i, name in enumerate(stored)}
    order = sorted(range(len(names)), key=lambda i: position[names[i]])
    urls = [urls[i] for i in order]
    targets = [targets[i] for i in order]
    like = [
        existing[["time", "reference_time"]].isel(time=[i]) for i in range(len(stored))
    ]
    parts = _open_corrections(
        urls, targets, like, spec.correction_layers, credentials, max_workers
    )
    corr = _concat_time(parts)
    corr.attrs = {
        "product": product,
        "frame_id": int(df["frame_id"].iloc[0]),
        "product_versions": sorted(set(df["version"])),
        "input_granules": stored,
        "virtual": "true",
        "description": CORRECTIONS_DESCRIPTION,
    }
    corr = with_provenance(corr)
    writable = repository.writable_session(branch)
    corr.vz.to_icechunk(writable.store, group=corr_group)
    meta = _commit_metadata(corr)
    meta["input_granules"] = stored
    meta["virtual"] = True
    message = f"Reference the correction layers of {len(stored)} granules" + (
        f" in {group}" if group else ""
    )
    snapshot = writable.commit(message, metadata=meta)
    logger.info(f"{message} ({snapshot})")
    return snapshot


def open_virtual(
    repo: RepoLike,
    *,
    branch: Optional[str] = None,
    tag: Optional[str] = None,
    snapshot_id: Optional[str] = None,
    chunks: Any = "native",
    credentials: Optional[AWSCredentials] = None,
    group: Optional[str] = None,
    corrections: bool = False,
) -> xr.Dataset:
    """Open a virtual frame read-only, with access to its granules.

    As :func:`disp_xr.open_icechunk`, but the repository is opened with read
    access to every virtual chunk container in its config: local directories,
    or S3 with ``credentials`` (default: environment, then ASF).

    ``chunks="native"`` (default) chunks the frame as :func:`disp_xr.open_disp`
    does: one epoch by ``config["chunks.read_block"]`` pixels. The stored
    chunks are the granules' own HDF5 chunks, too small to compute on, and
    without dask (``chunks=None``) a chain or a fit loads the whole frame.
    Any other value is passed to :func:`xarray.open_zarr`. ``group`` opens
    one group (for example one production) instead of the root.
    ``corrections=True`` adds the group's correction layers, relative to
    each epoch's ``reference_time`` as in the granules
    (``open_disp(..., corrections=True)``); it raises ``ValueError`` if the
    group has none.

    Examples
    --------
    >>> ds = dxr.open_virtual("F11116-virtual/")  # doctest: +SKIP
    >>> before = dxr.open_virtual("F11116-virtual/", snapshot_id=sid)  # doctest: +SKIP

    """
    repository = _open_repository(repo, credentials=credentials)
    native = isinstance(chunks, str) and chunks == "native"
    ds = open_icechunk(
        repository,
        branch=branch,
        tag=tag,
        snapshot_id=snapshot_id,
        chunks=None if native else chunks,
        group=group,
    )
    if corrections:
        try:
            # The same snapshot as the group, even if the branch moved since.
            corr = open_icechunk(
                repository,
                snapshot_id=ds.attrs["source_snapshot_id"],
                chunks=None if native else chunks,
                group=_corrections_group(group),
            )
        except (FileNotFoundError, KeyError, ValueError) as error:
            raise ValueError(
                f"No correction layers in group {group or '/'}; "
                "see add_virtual_corrections"
            ) from error
        if corr.sizes["time"] != ds.sizes["time"]:
            raise ValueError(
                f"{_corrections_group(group)} has {corr.sizes['time']} epochs, "
                f"the group {ds.sizes['time']}"
            )
        corr = corr.assign_coords(
            time=ds["time"].values, reference_time=("time", ds["reference_time"].values)
        )
        ds = ds.assign({name: corr[name] for name in corr.data_vars})
    if native:
        from ._chunks import rechunk

        ds = rechunk(ds, "native")
    # The references point at the granules' own time variables, which
    # productions encode with sub-second parts; open_disp keeps whole
    # seconds (as in granule names), and a frame must read the same both ways.
    for name in ("time", "reference_time"):
        if name in ds.coords:
            ds = ds.assign_coords({name: ds[name].dt.floor("s")})
    return ds


def _same(a: np.ndarray, b: np.ndarray) -> bool:
    return bool(np.array_equal(a, b, equal_nan=a.dtype.kind == "f"))


@bounded_threads
def validate_virtual(
    repo: RepoLike,
    granules: GranulesLike,
    *,
    n_samples: int = 10,
    seed: int = 0,
    branch: str = "main",
    credentials: Optional[AWSCredentials] = None,
    group: Optional[str] = None,
    corrections: Optional[bool] = None,
) -> dict[str, Any]:
    """Check a virtual frame against the granules, read with h5py.

    Compares the time axis, ``n_samples`` random pixel series of every layer,
    and one random epoch in full. ``corrections`` (default: when the group
    has them) checks the correction layers against ``/corrections`` too.

    Returns
    -------
    dict
        ``n_granules``, ``pixels`` (``(row, col)`` pairs), ``epoch`` and
        ``layers`` checked.

    Raises
    ------
    ValueError
        If any value or the time axis differs, naming what differs.

    Examples
    --------
    >>> report = dxr.validate_virtual("F11116-virtual/", "F11116/")  # doctest: +SKIP
    >>> report["n_granules"]  # doctest: +SKIP

    """
    df = _products(granules)
    if corrections is None:
        repository = _open_repository(repo, credentials=credentials)
        session = repository.readonly_session(branch=branch)
        corrections = _read(session, _corrections_group(group)) is not None
    ds = open_virtual(
        repo,
        branch=branch,
        credentials=credentials,
        group=group,
        corrections=corrections,
    )
    (product,) = df["product"].unique()
    in_corrections = set(PRODUCTS[product].correction_layers) if corrections else set()
    times = pd.DatetimeIndex(df["secondary_time"]).tz_localize(None).values
    if ds.sizes["time"] != len(df) or not np.array_equal(
        ds["time"].values.astype("datetime64[s]"), times.astype("datetime64[s]")
    ):
        raise ValueError(
            f"The store has {ds.sizes['time']} epochs; the granules have {len(df)} "
            "or different dates"
        )
    rng = np.random.default_rng(seed)
    rows = rng.integers(0, ds.sizes["y"], n_samples)
    cols = rng.integers(0, ds.sizes["x"], n_samples)
    epoch = int(rng.integers(0, len(df)))
    layers = [str(v) for v in ds.data_vars]

    try:
        pixels = {
            name: (
                ds[name]
                .isel(
                    y=xr.DataArray(rows, dims="pixel"),
                    x=xr.DataArray(cols, dims="pixel"),
                )
                .values
            )
            for name in layers
        }
        full = {name: ds[name].isel(time=epoch).values for name in layers}
    except Exception as e:
        # A granule rewritten after the build moves its chunks, so references
        # land on other bytes and fail to decode: the store is out of date.
        raise ValueError(
            "Virtual store differs from the granules: its references cannot be "
            f"read ({type(e).__name__}: {e}). Were granules replaced after the build?"
        ) from e
    bad = []
    for i, path in enumerate(df["path"]):
        with open_h5(path) as f:
            for name in layers:
                h5 = f[
                    f"{CORRECTIONS_GROUP}/{name}" if name in in_corrections else name
                ]
                truth = np.array([h5[r, c] for r, c in zip(rows, cols)])
                if not _same(pixels[name][i], truth):
                    bad.append(f"{name} pixel series at {Path(str(path)).name}")
                if i == epoch and not _same(full[name], h5[()]):
                    bad.append(f"{name} full epoch {Path(str(path)).name}")
    if bad:
        raise ValueError("Virtual store differs from the granules: " + "; ".join(bad))
    return {
        "n_granules": len(df),
        "pixels": list(zip(rows.tolist(), cols.tolist())),
        "epoch": str(ds["time"].values[epoch]),
        "layers": layers,
    }
