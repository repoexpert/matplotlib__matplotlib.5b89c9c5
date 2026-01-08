# imports are for backward compatibility
from matplotlib._api.deprecation import (
    MatplotlibDeprecationWarning, mplDeprecation, warn_deprecated, deprecated)

warn_deprecated("3.4",
                message="The module matplotlib.cbook.deprecation is "
                "considered internal and it will be made private in the "
                "future.")
def _deprecate_method_override(method, obj, **kwargs):
    """
    Return ``obj.method`` with a deprecation if it was overridden, else None.

    Parameters
    ----------
    method
        The method to deprecate (e.g., ``Artist.get_agg_filter``). This is
        the method defined on the base class, not the overridden one.
    obj
        An object of the class where *method* is defined.
    **kwargs
        Additional parameters passed to `warn_deprecated` to generate the
        deprecation warning; must at least include the "since" key.
    """
    name = method.__name__
    bound_method = getattr(obj, name)
    if bound_method != method.__get__(obj):
        warn_deprecated(**{"name": name, "obj_type": "method", **kwargs})
        return bound_method
    return None