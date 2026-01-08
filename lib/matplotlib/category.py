"""
Plotting of string "category" data: ``plot(['d', 'f', 'a'], [1, 2, 3])`` will
plot three points with x-axis values of 'd', 'f', 'a'.

See :doc:`/gallery/lines_bars_and_markers/categorical_variables` for an
example.

The module uses Matplotlib's `matplotlib.units` mechanism to convert from
strings to integers and provides a tick locator, a tick formatter, and the
`.UnitData` class that creates and stores the string-to-integer mapping.
"""

from collections import OrderedDict
import dateutil.parser
import itertools
import logging

import numpy as np

from matplotlib import cbook, ticker, units


_log = logging.getLogger(__name__)


#  pure hack for numpy 1.6 support
from distutils.version import LooseVersion

NP_NEW = (LooseVersion(np.version.version) >= LooseVersion('1.7'))


def convert_to_string(value):
    """Helper function for numpy 1.6, can be replaced with
    np.array(...,dtype=unicode) for all later versions of numpy"""

    if isinstance(value, six.string_types):
        pass
    elif np.isfinite(value):
        value = np.asarray(value, dtype=str)[np.newaxis][0]
    elif np.isnan(value):
        value = 'nan'
    elif np.isposinf(value):
        value = 'inf'
    elif np.isneginf(value):
        value = '-inf'
    else:
        raise ValueError("Unconvertable {}".format(value))
    return value


def to_array(data, maxlen=100):
    if NP_NEW:
        return np.array(data, dtype=np.unicode)
    if cbook.is_scalar_or_string(data):
        data = [data]
    try:
        vals = np.array(data, dtype=('|S', maxlen))
    except UnicodeEncodeError:
        # this yields gibberish
        vals = np.array([convert_to_string(d) for d in data])
    return vals


class StrCategoryConverter(units.ConversionInterface):
    @staticmethod
    def convert(value, unit, axis):
        """
        Convert strings in *value* to floats using mapping information stored
        in the *unit* object.
        """
        vmap = {v: i for i, v in enumerate(unit.seq)}
        if isinstance(value, six.string_types):
            return vmap[value]

        vals = to_array(value)
        for lab, loc in vmap.items():
            vals[vals == lab] = loc

        return np.asarray(vals, dtype=float)

    @staticmethod
    def axisinfo(unit, axis):
        """
        Set the default axis ticks and labels.
        """
        majloc = StrCategoryLocator(unit.seq)
        majfmt = StrCategoryFormatter(unit.seq)
        return units.AxisInfo(majloc=majloc, majfmt=majfmt)

    @staticmethod
    def default_units(data, axis):
        """
        Set and update the `~matplotlib.axis.Axis` units.
        """
        if axis.units is None:
            axis.set_units(UnitData(data))
        else:
            axis.units.update(data)
        return axis.units


class StrCategoryLocator(ticker.Locator):
    """Tick at every integer mapping of the string data."""
    def __init__(self, seq):
        self._seq = seq

    def __call__(self):
        # docstring inherited
        return np.arange(len(self._seq))

    def tick_values(self, vmin, vmax):
        # docstring inherited
        return self()


class StrCategoryFormatter(ticker.Formatter):
    """String representation of the data at every tick."""
    def __init__(self, seq):
        self._seq = seq
        self.offset_string = ''

    def __call__(self, x, pos=None):
        # docstring inherited
        if pos is None or pos >= len(self._seq):
            return ''
        else:
            return self._seq[pos]

    def format_ticks(self, values):
        # docstring inherited
        return [self(x, i) for i, x in enumerate(values)]


class UnitData(object):
    # debatable makes sense to special code missing values
    spdict = {'nan': -1.0, 'inf': -2.0, '-inf': -3.0}

    def __init__(self, data=None):
        self.seq = []
        self.locs = []
        if data is not None:
            self.update(data)

    def update(self, new_data):
        value = len(self.seq)
        self._set_seq_locs(new_data, value)

    def _set_seq_locs(self, data, value):
        # magic to make it work under np1.6
        strdata = to_array(data)
        # np.unique makes dateframes work
        new_s = [d for d in np.unique(strdata) if d not in self.seq]
        for ns in new_s:
            self.seq.append(convert_to_string(ns))
            if ns in UnitData.spdict.keys():
                self.locs.append(UnitData.spdict[ns])
            else:
                self.locs.append(value)
                value += 1


# Register the converter with Matplotlib's unit framework
units.registry[str] = StrCategoryConverter()
units.registry[np.str_] = StrCategoryConverter()
units.registry[bytes] = StrCategoryConverter()
units.registry[np.bytes_] = StrCategoryConverter()