"""Dataset presets for known EERIE simulations.

Maps short preset names to STAC collection IDs and item ID components.

# List all collections
python -c "
import requests, urllib3; urllib3.disable_warnings()
resp = requests.get('https://stac2.cloud.dkrz.de/fastapi/collections?limit=200', timeout=30, verify=False)
for c in sorted(f['id'] for f in resp.json()['collections']):
    print(c)
"

# List items in a specific collection
python -c "
import requests, urllib3; urllib3.disable_warnings()
col = 'eerie-eerie-ecmwf-awi-ifs-fesom2-sr-eerie-control-1950-v20240304'
resp = requests.get(f'https://stac2.cloud.dkrz.de/fastapi/collections/{col}/items?limit=50', timeout=30, verify=False)
for f in sorted(i['id'] for i in resp.json()['features']):
    print(f)
"

"""




PRESETS = {
    "eerie-ifs-fesom-hist-1950": {
        "collection": "eerie-eerie-ecmwf-awi-ifs-fesom2-sr-hist-1950-v20240304",
        "item_prefix": (
            "eerie-eerie-ecmwf-awi-ifs-fesom2-sr-hist-1950-v20240304"
            "-disk.model-output.ifs-fesom2-sr.hist-1950.v20240304"
        ),
        "suffix": "-zarr-kerchunk",
    },
    "eerie-ifs-fesom-control-1950": {
        "collection": "eerie-eerie-ecmwf-awi-ifs-fesom2-sr-eerie-control-1950-v20240304",
        "item_prefix": (
            "eerie-eerie-ecmwf-awi-ifs-fesom2-sr-eerie-control-1950-v20240304"
            "-disk.model-output.ifs-fesom2-sr.eerie-control-1950.v20240304"
        ),
        "suffix": "-zarr-kerchunk",
    },
}


def resolve_preset(dataset, item):
    """Resolve a dataset preset name + item to full STAC collection and item ID.

    Parameters
    ----------
    dataset : str
        Preset name, e.g. "eerie-ifs-fesom-hist-1950"
    item : str
        Item descriptor, e.g. "atmos.gr025.2D_6hourly_instant"

    Returns
    -------
    tuple[str, str]
        (collection_id, full_stac_item_id)

    Raises
    ------
    ValueError
        If dataset preset is not found.
    """
    if dataset not in PRESETS:
        available = ", ".join(sorted(PRESETS.keys()))
        raise ValueError(f"Unknown dataset preset '{dataset}'. Available: {available}")

    preset = PRESETS[dataset]
    collection = preset["collection"]
    full_item_id = f"{preset['item_prefix']}.{item}{preset['suffix']}"
    return collection, full_item_id


def list_presets():
    """Return list of available preset names."""
    return sorted(PRESETS.keys())
