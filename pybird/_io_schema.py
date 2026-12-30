from copy import deepcopy

from pybird._io_format import normalize_nsims


_DEFAULT_FALSE = (
    "with_ap",
    "with_survey_mask",
    "with_binning",
    "with_wedge",
    "with_redshift_bin",
    "with_nnlo_counterterm",
    "with_loop_prior",
    "with_emu",
    "with_bao_rec",
    "with_fnl",
    "with_bk_tree_level",
    "with_bk_ap",
    "with_bk_survey_mask",
    "with_bk_binning",
    "with_bk_nnlo",
    "with_bk_tripoSH",
)


def outputs_set(config):
    """Set of the comma-separated outputs of config['output'] (bPk, bCf, bBk)."""
    return set(map(str.strip, config["output"].split(",")))


def resolve_config(config):
    """Deep copy of a likelihood config with the I/O defaults filled: the switches of _DEFAULT_FALSE False; with_resum, with_bk_resum,
    with_bk_output_trim True; bk_resum_smoothing 'gaussian'."""
    resolved = deepcopy(config)
    for name in _DEFAULT_FALSE:
        resolved.setdefault(name, False)
    resolved.setdefault("with_resum", True)
    resolved.setdefault("with_bk_resum", True)
    resolved.setdefault("bk_resum_smoothing", "gaussian")
    resolved.setdefault("with_bk_output_trim", True)
    return resolved


def resolve_data_options(config, data, verbose=True):
    """Options whose effective value depends on the data: no Pk binning with a (binned) survey mask, no survey mask on bCf, c_sys_max = 1 per sky with the loop prior."""
    resolved = deepcopy(config)
    outputs = outputs_set(resolved)

    if "bPk" in outputs and resolved["with_binning"] and resolved["with_survey_mask"]:
        if verbose:
            print("survey mask matrix is already binned, disabling binning")
        resolved["with_binning"] = False

    if "bCf" in outputs and resolved["with_survey_mask"]:
        if verbose:
            print("survey mask is not applied to bCf; disabling it")
        resolved["with_survey_mask"] = False

    if resolved.get("with_loop_prior", False):
        for sky in resolved["sky"]:
            if "c_sys_max" not in resolved["sky"][sky]:
                if verbose:
                    print("loop prior: no upper bound for constant systematics; defaulting to 1/nbar")
                resolved["sky"][sky]["c_sys_max"] = 1.0
    return resolved


def normalize_data_schema(data):
    """Shallow canonical view of a data dict (arrays not copied): legacy bPk/bCf cov and nsims moved to the cov group, a bBk 'multipoles' dict exposed as keys."""
    normalized = dict(data)
    for sky, raw_sky in data.items():
        if not isinstance(raw_sky, dict):
            continue
        sky_data = dict(raw_sky)
        covariance = dict(raw_sky.get("cov", {}))

        if "bPk" in raw_sky:
            pk = dict(raw_sky["bPk"])
            sky_data["bPk"] = pk
            if "cov_pk" not in covariance and "cov" in pk:
                covariance["cov_pk"] = pk["cov"]
            if "nsims" not in covariance and "nsims" in pk:
                covariance["nsims"] = pk["nsims"]

        if "bCf" in raw_sky:
            cf = dict(raw_sky["bCf"])
            sky_data["bCf"] = cf
            if "cov_cf" not in covariance and "cov" in cf:
                covariance["cov_cf"] = cf["cov"]
            if "nsims" not in covariance and "nsims" in cf:
                covariance["nsims"] = cf["nsims"]

        if "bBk" in raw_sky:
            bk = dict(raw_sky["bBk"])
            multipoles = bk.get("multipoles")
            if isinstance(multipoles, dict):
                for name, values in multipoles.items():
                    bk.setdefault(str(name), values)
            sky_data["bBk"] = bk

        if covariance:
            if "nsims" in covariance:
                covariance["nsims"] = normalize_nsims(covariance["nsims"])
            sky_data["cov"] = covariance
        normalized[sky] = sky_data
    return normalized
