import json
import warnings
from pathlib import Path

import h5py
import numpy as np


_TYPE_ATTR = "pybird_type"
_CONTAINER_ATTR = "pybird_container"


def _attr_text(value):
    if isinstance(value, bytes):
        return value.decode("utf-8")
    return str(value)


def _decode_strings(value):
    if isinstance(value, bytes):
        return value.decode("utf-8")
    if isinstance(value, np.ndarray) and value.dtype.kind in {"O", "S", "U"}:
        decoded = np.vectorize(
            lambda item: item.decode("utf-8") if isinstance(item, bytes) else str(item),
            otypes=[str],
        )(value)
        return decoded
    return value


def _read_dataset(dataset, none_flag):
    data = dataset[()]
    stored_type = dataset.attrs.get(_TYPE_ATTR)
    if stored_type is not None:
        stored_type = _attr_text(stored_type)
        if stored_type == "none":
            return None
        if stored_type == "json":
            return json.loads(_decode_strings(data))
        if stored_type == "str":
            data = _decode_strings(data)
        elif stored_type == "bytes":
            return bytes(data)
    else:
        # Compatibility with files written by the original codec. Scalar NaN was
        # its intended sentinel for None.
        arr = np.asarray(data)
        if arr.ndim == 0 and np.issubdtype(arr.dtype, np.floating):
            if np.isnan(arr) and np.isnan(none_flag):
                return None
        data = _decode_strings(data)

    container = dataset.attrs.get(_CONTAINER_ATTR)
    if container is not None:
        container = _attr_text(container)
        values = np.asarray(data).tolist()
        if container == "tuple":
            return tuple(values)
        if container == "list":
            return values
    return data


def get_dict_from_hdf5(group, none_flag=float("nan")):
    """Recursively decode a PyBird HDF5 group into Python containers (dicts, lists, tuples, strings, None; legacy files: scalar NaN for None)."""
    data = {}
    for key, item in group.items():
        if isinstance(item, h5py.Group):
            container = item.attrs.get(_CONTAINER_ATTR)
            if container is None:
                data[key] = get_dict_from_hdf5(item, none_flag=none_flag)
            else:
                values = get_dict_from_hdf5(item, none_flag=none_flag)
                ordered = [values[str(i)] for i in range(len(values))]
                data[key] = tuple(ordered) if _attr_text(container) == "tuple" else ordered
        elif isinstance(item, h5py.Dataset):
            data[key] = _read_dataset(item, none_flag)
    return data


def get_dict_from_hdf5_quantized(group, none_flag=float("nan")):
    """Read an HDF5 group, dequantising the legacy quantised float arrays (``pb_quantized``: ``value * pb_step + pb_offset`` in float32, NaN/inf restored from ``<key>__mask``)."""
    data = {}
    for key, item in group.items():
        if key.endswith("__mask"):
            continue
        if isinstance(item, h5py.Group):
            data[key] = get_dict_from_hdf5_quantized(item, none_flag=none_flag)
            continue
        if not isinstance(item, h5py.Dataset):
            continue
        if not bool(item.attrs.get("pb_quantized", False)):
            data[key] = _read_dataset(item, none_flag)
            continue

        values = (
            item[()].astype(np.float32) * np.float32(item.attrs["pb_step"])
            + np.float32(item.attrs["pb_offset"])
        )
        mask_name = key + "__mask"
        if mask_name in group:
            mask = group[mask_name][()]
            values = values.astype(np.float32, copy=False)
            values[mask == 1] = np.nan
            values[mask == 2] = np.float32(np.inf)
            values[mask == 3] = np.float32(-np.inf)
        data[key] = values
    return data


def _write_sequence(group, key, value, none_flag):
    container = "tuple" if isinstance(value, tuple) else "list"
    if any(isinstance(item, (dict, list, tuple)) or item is None for item in value):
        subgroup = group.create_group(key)
        subgroup.attrs[_CONTAINER_ATTR] = container
        for index, item in enumerate(value):
            _write_value(subgroup, str(index), item, none_flag)
        return

    if all(isinstance(item, str) for item in value):
        dataset = group.create_dataset(
            key, data=np.asarray(value, dtype=h5py.string_dtype("utf-8"))
        )
        dataset.attrs[_TYPE_ATTR] = "str"
    else:
        dataset = group.create_dataset(key, data=value)
    dataset.attrs[_CONTAINER_ATTR] = container


def _write_value(group, key, value, none_flag):
    key = str(key)
    if isinstance(value, dict):
        subgroup = group.create_group(key)
        save_dict_to_hdf5(subgroup, value, none_flag=none_flag)
    elif value is None:
        dataset = group.create_dataset(key, data=np.uint8(0))
        dataset.attrs[_TYPE_ATTR] = "none"
    elif isinstance(value, str):
        dataset = group.create_dataset(key, data=value, dtype=h5py.string_dtype("utf-8"))
        dataset.attrs[_TYPE_ATTR] = "str"
    elif isinstance(value, bytes):
        dataset = group.create_dataset(key, data=np.void(value))
        dataset.attrs[_TYPE_ATTR] = "bytes"
    elif isinstance(value, (list, tuple)):
        _write_sequence(group, key, value, none_flag)
    elif isinstance(value, np.ndarray) and value.dtype.kind == "O":
        dataset = group.create_dataset(key, data=json.dumps(value.tolist()))
        dataset.attrs[_TYPE_ATTR] = "json"
    else:
        group.create_dataset(key, data=value)


def save_dict_to_hdf5(group, data, none_flag=float("nan")):
    """Recursively encode a dictionary in an open HDF5 group (None, strings, bytes, lists and tuples tagged by attributes for get_dict_from_hdf5)."""
    if not isinstance(data, dict):
        raise TypeError("HDF5 root data must be a dictionary")
    for key, value in data.items():
        _write_value(group, key, value, none_flag)


def load_hdf5(filename):
    """Dict of a PyBird HDF5 file."""
    with h5py.File(filename, "r") as hfile:
        return get_dict_from_hdf5(hfile)


def save_hdf5(filename, data):
    """Write a dict to a PyBird HDF5 file (overwritten)."""
    with h5py.File(filename, "w") as hfile:
        save_dict_to_hdf5(hfile, data)


def load_data_file(filename, allow_pickle=False):
    """Load current HDF5 data or an explicitly named legacy NumPy file (pickled objects, e.g. a saved dict, only with allow_pickle=True: unpickling an untrusted file runs arbitrary code)."""
    path = Path(filename)
    suffix = path.suffix.lower()
    if suffix in {".npy", ".npz"}:
        warnings.warn(
            "Legacy NumPy data files are deprecated; convert this file to HDF5.",
            DeprecationWarning,
            stacklevel=2,
        )
        try: loaded = np.load(path, allow_pickle=allow_pickle)
        except ValueError as e: raise ValueError(f"{path} holds pickled objects: load it only if you trust it, with the likelihood config key 'allow_pickle: True' (or load_data_file(..., allow_pickle=True)), or convert it to HDF5") from e
        if isinstance(loaded, np.lib.npyio.NpzFile):
            try:
                return {key: loaded[key] for key in loaded.files}
            finally:
                loaded.close()
        if isinstance(loaded, np.ndarray) and loaded.shape == ():
            return loaded.item()
        return loaded
    return load_hdf5(path)
