# SPDX-FileCopyrightText: Contributors to atlite <https://github.com/pypsa/atlite>
#
# SPDX-License-Identifier: MIT
"""
Module for downloading and curating data from ECMWFs PECD dataset (via CDS).

For further reference see
https://confluence.ecmwf.int/pages/viewpage.action?pageId=540941752
"""

import logging
import os
import weakref
import zipfile
import tempfile
import shutil
import datetime
from pathlib import Path
from tempfile import mkstemp
from warnings import warn

import requests
import cdsapi
import numpy as np
import xarray as xr
from dask import compute, delayed
from dask.utils import SerializableLock
from numpy import atleast_1d

from atlite.gis import maybe_swap_spatial_dims

PECD_ALLOWED_REQUEST_PARAMS = {
    "temporal_period",
    "origin",
    "emission_scenario",
    "climate_model",
    "pecd_version",
    "file_version",
    "technology",
    "spatial_resolution",
    "product",
    "variable",
}

EMISSION_SCENARIOS = [
    "ssp1_2_6",
    "ssp2_4_5",
    "ssp3_7_0",
    "ssp5_8_5",
]

# Null context for running a with statements wihout any context
try:
    from contextlib import nullcontext
except ImportError:
    # for Python versions < 3.7:
    import contextlib

    @contextlib.contextmanager
    def nullcontext():
        yield

logger = logging.getLogger(__name__)

# Model and CRS Settings
crs = 4326

features = {
    "wind": [
        "wnd10m",
        "wnd100m",
        "wnd_shear_exp"
    ],
    "temperature": ["temperature"],
    "solar": [
        "spv_cf_industrial_rooftop",
        "spv_cf_residential_rooftop",
        "spv_cf_utility_fixed",
        "spv_cf_utility_hsat"
    ],
}

pecd_file_version_overrides = [
    {
        "pecd_version": ["pecd4_2"],
        "emission_scenario": ["ssp2_4_5"],
        "climate_model": ["bcc-csm2-mr"],
        "variables": ["wnd10m", "wnd100m"],
        "file_version": "fv2",
    },
]


def _rename_and_clean_coords(ds, add_lon_lat=True):
    """
    Rename 'longitude' and 'latitude' columns to 'x' and 'y' and fix roundings.

    Optionally (add_lon_lat, default:True) preserves latitude and
    longitude columns as 'lat' and 'lon'.
    """
    ds = ds.rename({"longitude": "x", "latitude": "y"})
    # round coords since cds coords are float32 which would lead to mismatches
    ds = ds.assign_coords(
        x=np.round(ds.x.astype(float), 5), y=np.round(ds.y.astype(float), 5)
    )
    ds = maybe_swap_spatial_dims(ds)
    if add_lon_lat:
        ds = ds.assign_coords(lon=ds.coords["x"], lat=ds.coords["y"])

    return ds

def _resolve_pecd_file_version(
    default="fv1",
    **kwargs,
):
    """
    Resolve the PECD file version for a given variable and experiment setup.
    """
    emission_scenario = kwargs.get("emission_scenario")
    climate_model = kwargs.get("climate_model")
    variable = kwargs.get("variable")

    for rule in pecd_file_version_overrides:
        if emission_scenario not in rule["emission_scenario"]:
            continue
        if climate_model not in rule["climate_model"]:
            continue
        if variable in rule["variables"]:
            return rule["file_version"]

    return default


def get_data_temperature(retrieval_params):
    """
    Get temperature data for given retrieval parameters.
    """
    request_details = {
        "variable": ["2m_temperature"],
        **retrieval_params,
    }
    ds = retrieve_data(**request_details)

    ds = _rename_and_clean_coords(ds)
    ds = ds.rename(
        {
            "t2m": "temperature",
        }
    )

    return ds


def get_data_wind(retrieval_params):
    """
    Get wind data for given retrieval params.
    """
    request_details = {
        "variable": [
            "100m_wind_speed",
            "10m_wind_speed",
        ],
        **retrieval_params,
    }

    ds = retrieve_data(**request_details)
    ds = _rename_and_clean_coords(ds)
    ds = ds.rename({
        "ws10": "wnd10m",
        "ws100": "wnd100m",
    })
    ds["wnd_shear_exp"] = (
        np.log(ds["wnd10m"] / ds["wnd100m"]) / np.log(10 / 100)
    ).assign_attrs(units="", long_name="wind shear exponent")

    return ds

def get_data_solar(retrieval_params):
    """
    Get solar photovoltaic capacity factor data for given retrieval params.
    """
    technologies = {
        "60": "spv_cf_industrial_rooftop",
        "61": "spv_cf_residential_rooftop",
        "62": "spv_cf_utility_fixed",
        "63": "spv_cf_utility_hsat",
    }

    datasets = []

    for tech_code, tech_name in technologies.items():
        request_details = {
            "variable": [
                "solar_photovoltaic_generation_capacity_factor",
            ],
            "technology": tech_code,
            **retrieval_params,
        }

        ds = retrieve_data(**request_details)
        ds = _rename_and_clean_coords(ds)
        ds = ds.rename({
            "spv_cf": tech_name,
        })
        datasets.append(ds)

    ds = xr.merge(datasets, compat="equals")

    return ds


def _area(coords):
    # North, West, South, East. Default: global
    x0, x1 = coords["x"].min().item(), coords["x"].max().item()
    y0, y1 = coords["y"].min().item(), coords["y"].max().item()
    return [y1, x0, y0, x1]


def _validate_temporal_period(years, temporal_period):
    """
    Validate PECD temporal period from years.

    Rules:
    - <=2014           : historical only
    - 2015–current     : both available → user must specify
    - >current–2100    : future projections only
    """
    current_year = datetime.datetime.now().year

    years = sorted(set(int(y) for y in years))
    min_year, max_year = years[0], years[-1]

    if temporal_period not in {"historical", "future_projections"}:
        raise ValueError(
            f"Invalid temporal_period '{temporal_period}'. "
            "Valid options are 'historical' and 'future_projections'."
        )

    if min_year < 2015 and max_year > current_year:
        raise ValueError(
            "Years span both historical and future periods "
            f"(min_year={min_year}, max_year={max_year}). "
            "Historical data is only available up to the present, "
            "while future projections are available from 2015 onwards. "
            "Please specify a contiguous range of years that falls within "
            "either the historical period or the future projections period."
        )
    if min_year < 2015:
        if temporal_period != "historical":
            raise ValueError(
                 f"Years up to 2014 only support temporal_period='historical', "
                 f"but got '{temporal_period}'."
            )
        return
    if max_year > current_year:
        if temporal_period != "future_projections":
            raise ValueError(
                f"Years after current year only support temporal_period='future_projections', "
                f"but got '{temporal_period}'."
            )
        return


def _get_available_months_for_year(year, temporal_period):
    """
    Query CDS constraints endpoint to get available months for a given year.
    Only relevant for historical period.
    """

    url = "https://cds.climate.copernicus.eu/api/retrieve/v1/processes/sis-energy-pecd/constraints"

    payload = {
        "inputs": {
            "temporal_period": temporal_period,
            "year": [str(year)],
        }
    }

    r = requests.post(url, json=payload, timeout=(5, 30))
    r.raise_for_status()
    data = r.json()
    months = data["month"]

    return [int(m) for m in months]


def _validate_available_months(year, months, temporal_period):
    """
    For current or last year, query CDS for available months to avoid requesting unavailable data
    """
    available_months = _get_available_months_for_year(year, temporal_period)
    if available_months:
        missing = sorted(set(months) - set(available_months))
        if missing:
            raise ValueError(
                f"Requested months {missing} for year {year} are not yet "
                "available in the PECD historical dataset. "
                f"Currently available months: {available_months}. "
                "Please specify only available months explicitly "
                f"(e.g. time='{year}-01')."
            )
        request_months = months
    else:
        request_months = None
        logger.debug(f"Available months for year {year}: {available_months}, "
                    f"requesting months: {request_months}")
    return request_months


def retrieval_times(coords, temporal_period):
    """
    Get list of retrieval cdsapi arguments for time dimension in coordinates
    for the PECD dataset.

    Month handling follows PECD constraints depending on the temporal_period:
    - historical: all months of the year (or available months for current/last year)
    - future_projections: always December (returns full year)

    Parameters
    ----------
    coords : atlite.Cutout.coords
    temporal_period : str
        One of "historical" or "future_projections".

    Returns
    -------
    list of dicts with retrieval arguments
        Each dict contains 'year' and possibly 'month' keys for CDS API requests.
    """

    time = coords["time"].to_index()
    years = sorted(time.year.unique())
    _validate_temporal_period(years, temporal_period)

    current_year = datetime.datetime.utcnow().year
    last_year = current_year - 1

    times = []
    for year in years:
        if temporal_period == "future_projections":
            # PECD future projections must have month=12 (but return full year)
            times.append({
                "year": [str(year)],
                "month": ["12"],
            })
        else:  # historical
            months = sorted(time[time.year == year].month.unique())
            request_months = None

            if year in (current_year, last_year):
                try:
                    request_months = _validate_available_months(year, months, temporal_period)
                except requests.exceptions.RequestException as e:
                    logger.warning(
                        f"Could not retrieve available months for year {year} from CDS. "
                        f"Requesting all months for that year. Original error: {e}"
                    )
            if request_months:
                for m in request_months:
                    times.append({
                        "year": [str(year)],
                        "month": [f"{m:02d}"],
                    })
            else:
                times.append({
                    "year": [str(year)],
                })

    return times


def sanitize_chunks(chunks, **dim_mapping):
    dim_mapping = {"time": "time", "x": "longitude", "y": "latitude"} | dim_mapping
    if not isinstance(chunks, dict):
        # preserve "auto" or None
        return chunks

    return {
        extname: chunks[intname]
        for intname, extname in dim_mapping.items()
        if intname in chunks
    }


def noisy_unlink(path):
    """
    Delete file at given path.
    """
    path = Path(path)
    logger.debug(f"Deleting file {path}")
    try:
        if path.is_file():
            path.unlink()
        elif path.is_dir():
            shutil.rmtree(path)
    except PermissionError:
        logger.error(f"Unable to delete file {path}, as it is still in use.")


def add_finalizer(ds, paths):
    paths = [Path(p) for p in paths]
    logger.debug(f"Adding finalizer for paths: {paths}")
    def cleanup():
        for p in paths:
            noisy_unlink(p)
    weakref.finalize(ds, cleanup)


def _open_pecd_zip(zip_path, chunks=None, tmpdir=None):
    """
    Unzips the downloaded PECD zip file and opens the contained NetCDF files.
    """
    zip_path = Path(zip_path)

    # Extract to temp folder
    extract_dir = Path(
        tempfile.mkdtemp(dir=tmpdir, prefix="pecd_")
    )

    try:
        with zipfile.ZipFile(zip_path) as z:
            z.extractall(extract_dir)

        nc_files = sorted(extract_dir.glob("*.nc"))

        ds = xr.open_mfdataset(
            nc_files,
            combine="by_coords",
            chunks={},
        )
        ds = ds.chunk(sanitize_chunks(chunks))

    except Exception:
        # Clean up extracted files in case of any error
        noisy_unlink(extract_dir)
        raise

    logger.debug(
        f"Opened extracted NetCDF files from zip file {zip_path} into xarray Dataset."
    )

    # Return dataset + paths to clean
    return ds, [zip_path, extract_dir]


def retrieve_data(
        product: str,
        chunks: dict[str, int] | None = None,
        tmpdir: str | Path | None = None,
        lock: SerializableLock | None = None,
        **updates,
) -> xr.Dataset:
    """
    Download PECD data from the Climate Data Store (CDS).

    If you want to track the state of your request go to
    https://cds-beta.climate.copernicus.eu/requests?tab=all

    Parameters
    ----------
    product : str
        Product name, e.g. 'sis-energy-pecd'.
    chunks : dict, optional
        Chunking for xarray dataset, e.g. {'time': 1, 'x': 100, 'y': 100}.
        Default is None.
    tmpdir : str, optional
        Directory where the downloaded data is temporarily stored.
        Default is None, which uses the system's temporary directory.
    lock : dask.utils.SerializableLock, optional
        Lock for thread-safe file writing. Default is None.
    updates : dict
        Additional parameters for the request.
        Must include 'year', 'month', and 'variable'.
        Can include e.g. 'data_format'.

    Returns
    -------
    xarray.Dataset
        Dataset with the retrieved variables.
    """
    file_version = _resolve_pecd_file_version(**updates)
    request = {
        "file_version": file_version
    }
    request.update(updates)

    logger.debug(f"Requesting {product} with API request: {request}")

    client = cdsapi.Client(
        info_callback=logger.debug, debug=logging.DEBUG >= logging.root.level
    )
    result = client.retrieve(product, request)

    if lock is None:
        lock = nullcontext()

    with lock:
        fd, target = mkstemp(suffix=".zip", dir=tmpdir)
        os.close(fd)

        # Inform user about data being downloaded as "* variable (year-month)"
        if "month" in request:
            timestr = f"{request['year']}-{request['month']}"
        else:
            timestr = f"{request['year']}"
        variables = atleast_1d(request["variable"])
        varstr = "\n\t".join([f"{v} ({timestr})" for v in variables])
        logger.info(f"CDS: Downloading variables\n\t{varstr}\n")
        result.download(target)

    ds, cleanup_paths = _open_pecd_zip(
        target,
        chunks=chunks,
        tmpdir=tmpdir,
    )

    # Attach a finalizer to the in-memory Dataset
    add_finalizer(ds, cleanup_paths)

    return ds


def _validate_cutout_params(cutoutparams):
    if "pecd_version" not in cutoutparams:
        logger.debug("PECD version not specified, defaulting to PECD4.2.")
        cutoutparams["pecd_version"] = "pecd4_2"
    if "spatial_resolution" not in cutoutparams:
        logger.debug("PECD spatial resolution not specified, defaulting to 0.25 degree.")
        cutoutparams["spatial_resolution"] = "0_25_degree"

    temporal_period = cutoutparams.get("temporal_period")
    emission_scenario = cutoutparams.get("emission_scenario")
    origin = cutoutparams.get("origin")
    if temporal_period == "future_projections":
        if not emission_scenario:
            raise ValueError(
                "Missing required parameter 'emission_scenario' "
                "for future_projections temporal_period. "
                f"Choose one of {EMISSION_SCENARIOS}."
            )
        if not origin:
            logger.debug(
                "PECD origin not specified, defaulting to 'ec_earth3' for future projections."
            )
            cutoutparams["origin"] = "ec_earth3"
    elif temporal_period == "historical":
        if not origin:
            logger.debug(
                "PECD origin not specified, defaulting to 'era5_reanalysis' for historical period."
            )
            cutoutparams["origin"] = "era5_reanalysis"
        if emission_scenario:
            warn(
                "Parameter 'emission_scenario' is ignored for historical temporal_period."
            )
            cutoutparams.pop("emission_scenario")
    else :
        raise ValueError(
            f"Invalid temporal_period '{temporal_period}'. "
            "Valid options are 'historical' and 'future_projections'."
        )

    if emission_scenario and emission_scenario not in EMISSION_SCENARIOS:
        raise ValueError(
            f"Invalid emission_scenario '{cutoutparams['emission_scenario']}'. "
            f"Valid options are {EMISSION_SCENARIOS}."
        )

    return cutoutparams


def get_data(
    cutout,
    feature,
    tmpdir,
    lock=None,
    concurrent_requests=False,
    **creation_parameters,
):
    """
    Retrieve data from ECMWFs PECD dataset (via CDS).

    This front-end function downloads data for a specific feature and formats
    it to match the given Cutout.

    Parameters
    ----------
    cutout : atlite.Cutout
    feature : str
        Name of the feature data to retrieve. Must be in
        `atlite.datasets.pecd.features`
    tmpdir : str/Path
        Directory where the temporary netcdf files are stored.
    concurrent_requests : bool, optional
        If True, the monthly data requests are posted concurrently.
    **creation_parameters :
        Additional PECD request parameters.

    Returns
    -------
    xarray.Dataset
        Dataset of dask arrays of the retrieved variables.

    """
    coords = cutout.coords

    sanitize = creation_parameters.get("sanitize", True)

    pecd_params = {
        k: v
        for k, v in creation_parameters.items()
        if k in PECD_ALLOWED_REQUEST_PARAMS
    }

    retrieval_params = {
        "product": "sis-energy-pecd",
        "area": _area(coords),
        "chunks": cutout.chunks,
        **pecd_params,
        "tmpdir": tmpdir,
        "lock": lock,
    }

    temporal_period = pecd_params.get("temporal_period", None)

    func = globals().get(f"get_data_{feature}")
    sanitize_func = globals().get(f"sanitize_{feature}")

    logger.info(f"Requesting data for feature {feature}...")

    time_chunks = retrieval_times(
        coords,
        temporal_period,
    )
    retrieval_params["temporal_period"] = temporal_period
    retrieval_params = _validate_cutout_params(retrieval_params)

    def retrieve_once(time):
        ds = func({**retrieval_params, **time})
        if sanitize and sanitize_func is not None:
            ds = sanitize_func(ds)
        return ds

    if concurrent_requests:
        delayed_datasets = [delayed(retrieve_once)(chunk) for chunk in time_chunks]
        datasets = compute(*delayed_datasets)
    else:
        datasets = map(retrieve_once, time_chunks)

    return xr.concat(datasets, dim="time").sel(time=coords["time"])
