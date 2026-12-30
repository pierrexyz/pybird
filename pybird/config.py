"""Backend switch (NumPy or JAX, float64 or float32), read by `pybird.module` at import."""
import os
os.environ.setdefault('JAX_USE_SIMPLIFIED_JAXPR_CONSTANTS', 'true') # read when jax is imported: jit then passes large captured arrays (loop, binning, tSH matrices) as executable arguments, instead of writing them into the HLO (GBs of text, copied at compilation: ~2-4x the peak memory)

is_jax_enabled = False  # Default setting
is_jax_x64 = True  # JAX in float64; False: float32 (set-up-time closed forms stay float64, module.float64_setup)

def set_jax_enabled(value: bool, x64: bool | None = None):
    """Switch the JAX backend on or off and reload the pybird and fftlog modules.

    `x64`: JAX precision (True: float64, False: float32); None keeps the current choice. Objects created before the switch keep the old backend.
    """
    global is_jax_enabled, is_jax_x64
    is_jax_enabled = value
    if x64 is not None: is_jax_x64 = x64
    if value:
        import jax, warnings
        if not getattr(jax.config, 'jax_use_simplified_jaxpr_constants', True): # the flag is gone in jax >= 0.12, where constants above jax_embedded_constants_max_bytes (1 kB) are arguments by default
            warnings.warn("jax was imported before pybird with JAX_USE_SIMPLIFIED_JAXPR_CONSTANTS unset: " \
            "jit embeds the large pybird matrices as constants (several times the memory at compilation); " \
            "import pybird first or set the variable to 'true'")
        set_compilation_cache()

    from fftlog.config import set_jax_enabled as fftlog_set_jax_enabled
    fftlog_set_jax_enabled(is_jax_enabled, x64=is_jax_x64)

    reload_modules()
    return

def set_compilation_cache():
    """JAX persistent compilation cache in user_cache_dir/jax (env PYBIRD_JAX_CACHE: another directory, '' to switch off); kept if the user already set one"""
    import jax
    if jax.config.jax_compilation_cache_dir: return
    path = os.environ.get('PYBIRD_JAX_CACHE')
    if path is None: from platformdirs import user_cache_dir; path = os.path.join(user_cache_dir('pybird', 'pybird'), 'jax')
    if path: jax.config.update('jax_compilation_cache_dir', path); jax.config.update('jax_persistent_cache_min_compile_time_secs', 2.)

def get_jax_enabled():
    return is_jax_enabled

def get_jax_x64():
    return is_jax_x64

def reload_modules(): # https://stackoverflow.com/a/54369021
    """Reload every loaded pybird (except `pybird.config`) and fftlog module, deepest first"""
    from types import ModuleType
    import sys, importlib
    
    def deep_reload(m: ModuleType, lib='pybird'):
        name = m.__name__  # get the name that is used in sys.modules
        name_ext = name + '.'  # support finding sub modules or packages
        def compare(loaded: str): return (loaded == name) or loaded.startswith(name_ext)
        all_mods = tuple(sys.modules)  # prevent changing iterable while iterating over it
        sub_mods = filter(compare, all_mods)
        for pkg in sorted(sub_mods, key=lambda item: item.count('.'), reverse=True):
            if pkg != '%s.config' % lib: importlib.reload(sys.modules[pkg])  # reload packages, beginning with the most deeply nested
        return

    import pybird; deep_reload(pybird) # reload all modules of pybird
    import fftlog; deep_reload(fftlog, lib='fftlog')
    return