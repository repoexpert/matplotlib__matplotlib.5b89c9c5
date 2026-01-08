"""
A PostScript backend, which can produce both PostScript .ps and .eps.
"""

from __future__ import (absolute_import, division, print_function,
                        unicode_literals)

import six

import glob, math, os, shutil, sys, time
def _fn_name(): return sys._getframe(1).f_code.co_name
from tempfile import mkstemp
import datetime

from matplotlib import rcParams, __version__, get_backend
from matplotlib._pylab_helpers import Gcf
from matplotlib.afm import AFM
from matplotlib.backend_bases import RendererBase, GraphicsContextBase, \
     FigureManagerBase, FigureCanvasBase

from matplotlib.cbook import is_string_like, get_realpath_and_stat, \
    is_writable_file_like, maxdict
from matplotlib.mlab import quad2cubic
from matplotlib.figure import Figure

from matplotlib.font_manager import findfont, get_font
from matplotlib.ft2font import FT2Font, LOAD_NO_HINTING, LOAD_NO_SCALE
from matplotlib._ttconv import convert_ttf_to_ps
from matplotlib.mathtext import MathTextParser
from matplotlib.path import Path
from matplotlib.transforms import Affine2D
from matplotlib.texmanager import TexManager

from matplotlib.backends.backend_mixed import MixedModeRenderer
from . import _backend_pdf_ps

import logging
_log = logging.getLogger(__name__)

backend_version = 'Level II'

debugPS = 0

papersize = {'letter': (8.5,11),
             'legal': (8.5,14),
             'ledger': (11,17),
             'a0': (33.11,46.81),
             'a1': (23.39,33.11),
             'a2': (16.54,23.39),
             'a3': (11.69,16.54),
             'a4': (8.27,11.69),
             'a5': (5.83,8.27),
             'a6': (4.13,5.83),
             'a7': (2.91,4.13),
             'a8': (2.07,2.91),
             'a9': (1.457,2.05),
             'a10': (1.02,1.457),
             'b0': (40.55,57.32),
             'b1': (28.66,40.55),
             'b2': (20.27,28.66),
             'b3': (14.33,20.27),
             'b4': (10.11,14.33),
             'b5': (7.16,10.11),
             'b6': (5.04,7.16),
             'b7': (3.58,5.04),
             'b8': (2.51,3.58),
             'b9': (1.76,2.51),
             'b10':(1.26,1.76)}

def get_papertype(w,h):
    for key, (pw,ph) in sorted(papersize.items()):
        if key.startswith('l'): continue
        if w<pw and h<ph:
            return key
    return 'a0'

def _num_to_str(val):
    if is_string_like(val):
        return val

    ival = int(val)
    if val==ival:
        return str(ival)

    s = "%1.3f" % val
    s = s.rstrip("0")
    s = s.rstrip(".")
    return s

def _nums_to_str(*args):
    return ' '.join(map(_num_to_str, args))

def quote_ps_string(s):
    "Quote dangerous characters of S for use in a PostScript string constant."
    s = s.replace(b'\\', b'\\\\')
    s = s.replace(b'(', b'\\(')
    s = s.replace(b')', b'\\)')
    s = s.replace(b"'", b"\\251")
    s = s.replace(b"`", b"\\301")
    s = re.sub(br'[^ -~\n]', lambda x: br'\%03o' % ord(x.group()), s)
    return s.decode('ascii')

class RendererPS(_backend_pdf_ps.RendererPDFPSBase):
    """
    The renderer handles all the drawing primitives using a graphics
    context instance that controls the colors/styles.
    """

    afm_font_dir = os.path.join(
        rcParams['datapath'], 'fonts', 'afm')

    def __init__(self, width, height, pswriter, imagedpi=72):
        # although postscript is dpi independent, we need to inform the
        # image code about a requested dpi to generate high resolution images
        # and them scale them before embedding them.
        super(RendererPS, self).__init__(width, height)
        self.pswriter = pswriter
        if rcParams['text.usetex']:
            self.textcnt = 0
            self.psfrag = []
        self.imagedpi = imagedpi

        # current renderer state (None=uninitialised)
        self.color = None
        self.linewidth = None
        self.linejoin = None
        self.linecap = None
        self.linedash = None
        self.fontname = None
        self.fontsize = None
        self._hatches = {}
        self.image_magnification = self.imagedpi/72.0
        self._clip_paths = {}
        self._path_collection_id = 0

        self.mathtext_parser = MathTextParser('PS')
        self.used_characters = {}

    def track_characters(self, font, s):
        """
        Keep track of which characters are required from each font.
        font is a FT2Font instance. s is a unicode string.
        """
        if not hasattr(font, 'fname'):
            return
        realpath, stat_key = get_realpath_and_stat(font.fname)
        used_characters = self.used_characters.setdefault(
            stat_key, (realpath, set()))
        used_characters[1].update(s)

    def merge_used_characters(self, other):
        for stat_key, (realpath, charset) in six.iteritems(other):
            used_characters = self.used_characters.setdefault(
                stat_key, (realpath, set()))
            used_characters[1].update(charset)

    def set_color(self, r,g,b, store=True):
        if (r,g,b) != self.color:
            if r==g and r==b:
                self.pswriter.write('%1.3f setgray\n'%r)
            else:
                self.pswriter.write('%1.3f %1.3f %1.3f setrgbcolor\n'%(r,g,b))
            if store: self.color = (r,g,b)

    def set_linewidth(self, linewidth, store=True):
        linewidth = float(linewidth)
        if linewidth != self.linewidth:
            self.pswriter.write('%1.3f setlinewidth\n'%linewidth)
            if store: self.linewidth = linewidth

    def set_linejoin(self, linejoin, store=True):
        if linejoin != self.linejoin:
            self.pswriter.write('%d setlinejoin\n'%linejoin)
            if store: self.linejoin = linejoin

    def set_linecap(self, linecap, store=True):
        if linecap != self.linecap:
            self.pswriter.write('%d setlinecap\n'%linecap)
            if store: self.linecap = linecap

    def set_linedash(self, offset, seq, store=True):
        if self.linedash is not None:
            oldo, oldseq = self.linedash
            if np.array_equal(seq, oldseq) and oldo == offset:
                return

        if seq is not None and len(seq):
            s = '[%s] %d setdash\n'%(_nums_to_str(*seq), offset)
            self.pswriter.write(s)
        else:
            self.pswriter.write('[] 0 setdash\n')
        if store: self.linedash = (offset, seq)

    def set_font(self, fontname, fontsize, store=True):
        if (fontname, fontsize) != (self.fontname, self.fontsize):
            self.pswriter.write('/%s %1.3f selectfont\n' % (fontname, fontsize))
            if store:
                self.fontname = fontname
                self.fontsize = fontsize

    def create_hatch(self, hatch):
        sidelen = 72
        if hatch in self._hatches:
            return self._hatches[hatch]
        name = 'H%d' % len(self._hatches)
        linewidth = rcParams['hatch.linewidth']
        pageheight = self.height*72
        self.pswriter.write(
            """\
  << /PatternType 1
     /PaintType 2
     /TilingType 2
     /BBox[0 0 %(sidelen)d %(sidelen)d]
     /XStep %(sidelen)d
     /YStep %(sidelen)d

     /PaintProc {
        pop
        %(linewidth)f setlinewidth
%(path)s
        gsave
        fill
        grestore
        stroke
     } bind
   >>
   matrix
   0.0 %(pageheight)f translate
   makepattern
   /%(name)s exch def
""" % locals())
        self._hatches[hatch] = name
        return name

    def get_image_magnification(self):
        """
        Get the factor by which to magnify images passed to draw_image.
        Allows a backend to have images at a different resolution to other
        artists.
        """
        return self.image_magnification

    def draw_image(self, gc, x, y, im, transform=None):
        # docstring inherited

        h, w = im.shape[:2]
        imagecmd = "false 3 colorimage"
        data = im[::-1,:,:3] # Vertically flipped rgb values
        hex_data = data.tobytes().hex()
        # data.tobytes().hex() has no spaces, so can be linewrapped by simply
        # splitting data every nchars. It's equivalent to textwrap.fill only
        # much faster.
        nchars = 128
        hex_lines = "\n".join([hex_data[n*nchars:(n+1)*nchars]
                               for n in range(math.ceil(len(hex_data)/nchars))])

        if transform is None:
            matrix = "1 0 0 1 0 0"
            xscale = w/self.image_magnification
            yscale = h/self.image_magnification
        else:
            matrix = " ".join(map(str, transform.frozen().to_values()))
            xscale = 1.0
            yscale = 1.0

        bbox = gc.get_clip_rectangle()
        clippath, clippath_trans = gc.get_clip_path()

        clip = []
        if bbox is not None:
            clip.append('%s clipbox' % _nums_to_str(*bbox.size, *bbox.p0))
        if clippath is not None:
            id = self._get_clip_path(clippath, clippath_trans)
            clip.append('%s' % id)
        clip = '\n'.join(clip)

        self.pswriter.write("""\
gsave
%(clip)s
%(x)f %(y)f translate
[%(matrix)s] concat
%(xscale)f %(yscale)f scale
/DataString %(w)d string def
%(w)d %(h)d 8 [ %(w)d 0 0 -%(h)d 0 %(h)d ]
{
currentfile DataString readhexstring pop
} bind %(imagecmd)s
%(hex_lines)s
grestore
""" % locals())

    def _convert_path(self, path, transform, clip=False, simplify=None):
        if clip:
            clip = (0.0, 0.0, self.width*72.0, self.height*72.0)
        else:
            clip = None
        return Path.convert_to_string(
            path, transform, clip, simplify, None,
            6, [b'm', b'l', b'', b'c', b'cl'], True).decode('ascii')

    def _get_clip_path(self, clippath, clippath_trans):
        key = (id(clippath), id(clippath_trans))
        pid = self._clip_paths.get(key)
        if pid is None:
            pid = 'c%x' % len(self._clip_paths)
            clippath_bytes = self._convert_path(
                clippath, clippath_trans, simplify=False)
            self.pswriter.write(
                """\
/%(pid)s {
%(clippath_bytes)s
clip
newpath
} bind def
""" % locals())
            self._clip_paths[key] = pid
        return pid

    def draw_path(self, gc, path, transform, rgbFace=None):
        # docstring inherited
        clip = rgbFace is None and gc.get_hatch_path() is None
        simplify = path.should_simplify and clip
        ps = self._convert_path(path, transform, clip=clip, simplify=simplify)
        self._draw_ps(ps, gc, rgbFace)

    def draw_markers(self, gc, marker_path, marker_trans, path, trans, rgbFace=None):
        # docstring inherited

        if debugPS: self.pswriter.write('% draw_markers \n')

        if rgbFace is not None and len(rgbFace)==4 and rgbFace[3]==0:
            return # fully transparent

        # construct the generic marker command:
        ps_cmd = ['/o {', 'gsave', 'newpath', 'translate']

        # set the marker fill color
        if rgbFace is None:
            ps_cmd.append('1 setgray')
        elif rgbFace[0]==rgbFace[1]==rgbFace[2]:
            ps_cmd.append('%1.3f setgray' % rgbFace[0])
        else:
            ps_cmd.append('%1.3f %1.3f %1.3f setrgbcolor' % rgbFace[:3])

        ps_cmd.append(self._convert_path(marker_path, marker_trans, simplify=False))

        ps_cmd.append('fill')
        ps_cmd.append('grestore')
        ps_cmd.append('} bind def')

        for vertices, code in path.iter_segments(
                trans,
                clip=(0, 0, self.width*72, self.height*72),
                simplify=False):
            if len(vertices):
                x, y = vertices[-2:]
                ps_cmd.append("%g %g o" % (x, y))

        ps = '\n'.join(ps_cmd)
        self._draw_ps(ps, gc, rgbFace, fill=False)

    def draw_path_collection(self, gc, master_transform, paths, all_transforms,
                             offsets, offsetTrans, facecolors, edgecolors,
                             linewidths, linestyles, antialiaseds, urls,
                             offset_position):
        # Is the optimization worth it? Rough calculation:
        # cost of emitting a path in-line is
        #     (len_path + 2) * uses_per_path
        # cost of definition+use is
        #     (len_path + 3) + 3 * uses_per_path
        len_path = len(paths[0].vertices) if len(paths) > 0 else 0
        uses_per_path = self._iter_collection_uses_per_path(
            paths, all_transforms, offsets, facecolors, edgecolors)
        should_do_optimization = \
            len_path + 3 * uses_per_path + 3 < (len_path + 2) * uses_per_path
        if not should_do_optimization:
            return RendererBase.draw_path_collection(
                self, gc, master_transform, paths, all_transforms,
                offsets, offsetTrans, facecolors, edgecolors,
                linewidths, linestyles, antialiaseds, urls,
                offset_position)

        path_codes = []
        for i, (path, transform) in enumerate(self._iter_collection_raw_paths(
                master_transform, paths, all_transforms)):
            name = 'p%x_%x' % (self._path_collection_id, i)
            ps_path = self._convert_path(path, transform, simplify=False)
            self.pswriter.write(
                """\
/%(name)s {
newpath
translate
%(ps_path)s
} bind def
""" % locals())
            path_codes.append(name)

        for xo, yo, path_id, gc0, rgbFace in self._iter_collection(
                gc, master_transform, all_transforms, path_codes, offsets,
                offsetTrans, facecolors, edgecolors, linewidths, linestyles,
                antialiaseds, urls, offset_position):
            ps = "%g %g %s" % (xo, yo, path_id)
            self._draw_ps(ps, gc0, rgbFace)

        self._path_collection_id += 1

    def draw_tex(self, gc, x, y, s, prop, angle, ismath='TeX!', mtext=None):
        # docstring inherited
        if not hasattr(self, "psfrag"):
            _log.warning(
                "The PS backend does not support having "
                "usetex=True only for some elements.")
            self.draw_text(gc, x, y, s, prop, angle, False, mtext)
            return

        w, h, d = self.get_text_width_height_descent(s, prop, ismath="TeX")
        fontsize = prop.get_size_in_points()
        thetext = 'psmarker%d'%self.textcnt
        color = '%1.3f,%1.3f,%1.3f'%gc.get_rgb()[:3]
        fontcmd = {'sans-serif' : r'{\sffamily %s}',
                   'monospace'  : r'{\ttfamily %s}'}.get(
                       rcParams['font.family'][0], r'{\rmfamily %s}')
        s = fontcmd % s
        tex = r'\color[rgb]{%s}%s'%(color, s)

        corr = 0#w/2*(fontsize-10)/10
        if rcParams['text.latex.preview']:
            # use baseline alignment!
            pos = _nums_to_str(x-corr, y)
            self.psfrag.append(r'\psfrag{%s}[Bl][Bl][1][%f]{\fontsize{%f}{%f}%s}'%(thetext, angle, fontsize, fontsize*1.25, tex))
        else:
            # Stick to the bottom alignment.
            pos = _nums_to_str(x-corr, y-d)
            self.psfrag.append(r'\psfrag{%s}[bl][bl][1][%f]{\fontsize{%f}{%f}%s}'%(thetext, angle, fontsize, fontsize*1.25, tex))

        self.pswriter.write('gsave\n%s moveto\n(%s) show\ngrestore\n'%(pos, thetext))
        self.textcnt += 1

    def draw_text(self, gc, x, y, s, prop, angle, ismath=False, mtext=None):
        # docstring inherited

        if debugPS: self.pswriter.write("% text\n")

        if self._is_transparent(gc.get_rgb()):
            return # Special handling for fully transparent.

        if ismath=='TeX':
            return self.draw_tex(gc, x, y, s, prop, angle)

        if ismath:
            return self.draw_mathtext(gc, x, y, s, prop, angle)

        if rcParams['ps.useafm']:
            font = self._get_font_afm(prop)
            scale = 0.001*prop.get_size_in_points()

            thisx = 0
            last_name = None # kerns returns 0 for None.
            for c in s:
                name = self.mathtext_parser.get_char_name(c, font)
                try:
                    width = font.get_width_from_char_name(name)
                except KeyError:
                    name = 'question'
                    width = font.get_width_char('?')
                kern = font.get_kern_dist_from_name(last_name, name)
                last_name = name
                thisx += kern*scale
                self.pswriter.write('%f %f m /%s glyphshow\n' % (thisx, 0, name))
                thisx += width*scale
            thetext = ""
        else:
            font = self._get_font_ttf(prop)
            font.set_text(s, 0, flags=LOAD_NO_HINTING)
            self.track_characters(font, s)

            self.set_color(*gc.get_rgb())
            ps_name = font.postscript_name.encode('ascii', 'replace').decode('ascii')
            self.set_font(ps_name, prop.get_size_in_points())

            xs, ys, chars, glyphs, rects = self.mathtext_parser.get_glyphs_with_font(
                font, s, glyph_map_font=font, val=1, mathtext_fallback=False)
            thetext = ""
            for x, y, c, g, f in glyphs:
                thetext += "%f 0 m /%s glyphshow\n" % (x, g)

        self.pswriter.write("""\
gsave
%(x)f %(y)f translate
%(angle)f rotate
%(thetext)s
grestore
""" % locals())

    def draw_mathtext(self, gc, x, y, s, prop, angle):
        """
        Draw the math text using matplotlib.mathtext
        """
        if debugPS: self.pswriter.write("% mathtext\n")

        width, height, descent, glyphs, rects = self.mathtext_parser.parse(
            s, 72, prop,
            _force_standard_ps_fonts=rcParams['ps.useafm'])
        self.set_color(*gc.get_rgb())
        self.pswriter.write(
            "gsave\n"
            "%(x)f %(y)f translate\n"
            "%(angle)f rotate\n" % locals())
        lastfont = None
        for font, fontsize, num, ox, oy in glyphs:
            self.track_characters(font, six.unichr(num))
            if (font.postscript_name, fontsize) != lastfont:
                lastfont = font.postscript_name, fontsize
                self.pswriter.write(
                    "/%(postscript_name)s %(fontsize)f selectfont\n" % locals())
            symbol_name = font.get_glyph_name(font.get_char_index(num))
            self.pswriter.write(
                "%(ox)f %(oy)f moveto\n"
                "/%(symbol_name)s glyphshow\n" % locals())
        for ox, oy, w, h in rects:
            self.pswriter.write(
                "%(ox)f %(oy)f %(w)f %(h)f rectfill\n" % locals())
        self.pswriter.write("grestore\n")

    def draw_gouraud_triangle(self, gc, points, colors, trans):
        self.draw_gouraud_triangles(gc, points.reshape((1, 3, 2)),
                                    colors.reshape((1, 3, 4)), trans)

    def draw_gouraud_triangles(self, gc, points, colors, trans):
        assert len(points) == len(colors)
        assert points.ndim == 3
        assert points.shape[1] == 3
        assert points.shape[2] == 2
        assert colors.ndim == 3
        assert colors.shape[1] == 3
        assert colors.shape[2] == 4

        shape = points.shape
        flat_points = points.reshape((shape[0] * shape[1], 2))
        flat_points = trans.transform(flat_points)
        flat_colors = colors.reshape((shape[0] * shape[1], 4))
        points_min = np.min(flat_points, axis=0) - (1 << 12)
        points_max = np.max(flat_points, axis=0) + (1 << 12)
        factor = np.ceil((2 ** 32 - 1) / (points_max - points_min))

        xmin, ymin = points_min
        xmax, ymax = points_max

        streamarr = np.empty(
            shape[0] * shape[1],
            dtype=[('flags', 'u1'), ('points', '2>u4'), ('colors', '3u1')])
        streamarr['flags'] = 0
        streamarr['points'] = (flat_points - points_min) * factor
        streamarr['colors'] = flat_colors[:, :3] * 255.0
        stream = quote_ps_string(streamarr.tobytes())

        self.pswriter.write(
            """\
gsave
<< /ShadingType 4
   /ColorSpace [/DeviceRGB]
   /BitsPerCoordinate 32
   /BitsPerComponent 8
   /BitsPerFlag 8
   /AntiAlias true
   /Decode [ %(xmin)f %(xmax)f %(ymin)f %(ymax)f 0 1 0 1 0 1 ]
   /DataSource (%(stream)s)
>>
shfill
grestore
""" % locals())

    def _draw_ps(self, ps, gc, rgbFace, fill=True, stroke=True, command=None):
        """
        Emit the PostScript snippet 'ps' with all the attributes from 'gc'
        applied.  'ps' must consist of PostScript commands to construct a path.

        The fill and/or stroke kwargs can be set to False if the
        'ps' string already includes filling and/or stroking, in
        which case _draw_ps is just supplying properties and
        clipping.
        """
        # local variable eliminates all repeated attribute lookups
        write = self.pswriter.write
        if debugPS and command:
            write("% "+command+"\n")
        mightstroke = gc.get_linewidth() > 0 and not self._is_transparent(gc.get_rgb())
        if not mightstroke: stroke = False
        if self._is_transparent(rgbFace): fill = False
        hatch = gc.get_hatch()

        if mightstroke:
            self.set_linewidth(gc.get_linewidth())
            self.set_linejoin(gc.get_joinstyle())
            self.set_linecap(gc.get_capstyle())
            self.set_linedash(*gc.get_dashes())
            self.set_color(*gc.get_rgb()[:3])
        write('gsave\n')

        cliprect = gc.get_clip_rectangle()
        if cliprect:
            write('%1.4g %1.4g %1.4g %1.4g clipbox\n' %
                  (cliprect.width, cliprect.height, cliprect.x, cliprect.y))
        clippath, clippath_trans = gc.get_clip_path()
        if clippath:
            id = self._get_clip_path(clippath, clippath_trans)
            write('%s\n' % id)

        # Jochen, is the strip necessary? - this could be a honking big string
        write(ps.strip())
        write("\n")

        if fill:
            if stroke or hatch: write("gsave\n")
            self.set_color(*rgbFace[:3], store=False)
            write("fill\n")
            if stroke or hatch: write("grestore\n")

        if hatch:
            hatch_name = self.create_hatch(hatch)
            write("gsave\n")
            write("%f %f %f " % gc.get_hatch_color()[:3])
            write("%s setpattern fill grestore\n" % hatch_name)

        if stroke:
            write("stroke\n")

        write("grestore\n")

    def _is_transparent(self, rgb_or_rgba):
        if rgb_or_rgba is None:
            return True # Consistent with rgbFace semantics
        elif len(rgb_or_rgba) == 4:
            if rgb_or_rgba[3] == 0:
                return True
            if rgb_or_rgba[3] != 1:
                _log.warning(
                    "The PostScript backend does not support transparency; "
                    "partially transparent artists will be rendered opaque.")
            return False
        else: # len() == 3
            return False

class GraphicsContextPS(GraphicsContextBase):
    def get_capstyle(self):
        return {'butt':0, 'round':1, 'projecting':2}[
            GraphicsContextBase.get_capstyle(self)]

    def get_joinstyle(self):
        return {'miter':0, 'round':1, 'bevel':2}[
            GraphicsContextBase.get_joinstyle(self)]

class FigureCanvasPS(FigureCanvasBase):
    """
    A FigureCanvas targeting PostScript.
    """
    fixed_dpi = 72
    filetypes = {'ps'  : 'Postscript',
                 'eps' : 'Encapsulated Postscript'}

    def get_default_filetype(self):
        return 'ps'

    def print_ps(self, outfile, *args, **kwargs):
        self._print_ps(outfile, 'ps', *args, **kwargs)

    def print_eps(self, outfile, *args, **kwargs):
        self._print_ps(outfile, 'eps', *args, **kwargs)

    def _print_ps(self, outfile, format, dpi=72,
                  facecolor='w', edgecolor='w',
                  orientation='portrait', papertype=None,
                  **kwargs):

        if papertype is None:
            papertype = rcParams['ps.papersize']
        papertype = papertype.lower()
        if papertype == 'auto':
            width, height = self.figure.get_size_inches()
            if orientation == 'landscape':
                width, height = height, width
            papertype = get_papertype(width, height)

        printer = self._print_figure_tex if rcParams['text.usetex'] else \
                  self._print_figure
        printer(outfile, format, dpi, facecolor, edgecolor,
                orientation, papertype, **kwargs)

    def _print_figure(self, outfile, format, dpi, facecolor, edgecolor,
                      orientation, papertype, **kwargs):
        """
        Render the figure to a PostScript file.
        """
        isEPSF = format == 'eps'
        if is_string_like(outfile):
            title = outfile
            passed_in_file_object = False
        elif is_writable_file_like(outfile):
            title = None
            passed_in_file_object = True
        else:
            raise ValueError("outfile must be a path or a file-like object")

        self.figure.dpi = 72 # ignore the dpi kwarg
        width, height = self.figure.get_size_inches()
        if orientation == 'landscape':
            width, height = height, width

        if papertype == 'auto':
            papertype = get_papertype(width, height)
        paper_width, paper_height = papersize[papertype]

        if rcParams['ps.usedistiller']:
            # distillers improperly clip eps files if pagesize is too small
            if width>paper_width or height>paper_height:
                papertype = get_papertype(width, height)
                paper_width, paper_height = papersize[papertype]

        # center the figure on the paper
        xo = 72*0.5*(paper_width - width)
        yo = 72*0.5*(paper_height - height)

        llx = xo
        lly = yo
        urx = llx + self.figure.bbox.width
        ury = lly + self.figure.bbox.height
        bbox = (llx, lly, urx, ury)

        # we'll generate the ps string to a cStringIO instance
        class NullWriter(object):
            def write(self, *kl, **kwargs): pass

        if 'dryrun' in kwargs:
            self._pswriter = NullWriter()
        else:
            self._pswriter = six.moves.cStringIO()


        # mixed mode rendering
        ps_renderer = RendererPS(width, height, self._pswriter, imagedpi=dpi)
        renderer = MixedModeRenderer(self.figure,
                                     width, height, dpi, ps_renderer,
                                     bbox_inches_restore=kwargs.get('bbox_inches_restore'))

        origfacecolor = self.figure.get_facecolor()
        origedgecolor = self.figure.get_edgecolor()
        self.figure.set_facecolor(facecolor)
        self.figure.set_edgecolor(edgecolor)

        self.figure.draw(renderer)

        self.figure.set_facecolor(origfacecolor)
        self.figure.set_edgecolor(origedgecolor)

        def print_figure_impl():

            # write the PostScript headers
            if isEPSF: print("%!PS-Adobe-3.0 EPSF-3.0", file=fh)
            else: print("%!PS-Adobe-3.0", file=fh)
            if title: print("%%Title: "+title, file=fh)
            print("%%Creator: matplotlib version " + __version__ +
                  ", http://matplotlib.org/", file=fh)
            print("%%CreationDate: "+time.ctime(), file=fh)
            if not isEPSF:
                print("%%DocumentPaperSizes: "+papertype, file=fh)
                if orientation == 'landscape':
                    print("%%Orientation: Landscape", file=fh)
                print("%%Pages: 1", file=fh)
            print("%%%%BoundingBox: %d %d %d %d" %
                  (llx, lly, np.ceil(urx), np.ceil(ury)), file=fh)
            print("%%%%HiResBoundingBox: %f %f %f %f" % bbox, file=fh)
            print("%%EndComments", file=fh)

            Ndict = len(psDefs)
            print("%%BeginProlog", file=fh)
            if not rcParams['ps.useafm']:
                Ndict += len(ps_renderer.used_characters)
            print("/mpldict %d dict def" % Ndict, file=fh)
            print("mpldict begin", file=fh)
            print('\n'.join(psDefs), file=fh)
            if not rcParams['ps.useafm']:
                for font_filename, chars in six.iteritems(ps_renderer.used_characters):
                    if not chars[1]:
                        continue
                    font = get_font(font_filename)
                    glyph_ids = [font.get_char_index(c) for c in chars[1]]
                    fonttype = rcParams['ps.fonttype']
                    # Can't use more than 255 chars from a single Type 3 font
                    if len(glyph_ids) > 255:
                        fonttype = 42
                    try:
                        convert_ttf_to_ps(
                            font_filename.encode(sys.getfilesystemencoding()),
                            raw_fh, fonttype, glyph_ids)
                    except RuntimeError:
                        _log.warning(
                            "The PostScript backend does not currently "
                            "support the selected font.")
                        raise
            print("end", file=fh)
            print("%%EndProlog", file=fh)

            if not isEPSF: print("%%Page: 1 1", file=fh)
            print("mpldict begin", file=fh)

            if orientation == 'landscape':
                print("%f %f translate" % (paper_height*72, 0), file=fh)
                print("90 rotate", file=fh)
            print("%s translate" % _nums_to_str(xo,yo), file=fh)
            print("%s clipbox" % _nums_to_str(width*72, height*72, 0, 0), file=fh)

            # write the figure
            print(self._pswriter.getvalue(), file=fh)

            # write the trailer
            print("end", file=fh)
            print("showpage", file=fh)
            if not isEPSF: print("%%EOF", file=fh)
            fh.flush()


        if rcParams['ps.usedistiller']:
            # We are going to use an external program to process the output.
            # Write to a temporary file.
            fd, tmpfile = mkstemp()
            with io.open(fd, 'wb') as raw_fh:
                print_figure_impl()
        else:
            # Write directly to outfile.
            if passed_in_file_object:
                raw_fh = outfile
                print_figure_impl()
            else:
                with io.open(outfile, 'wb') as raw_fh:
                    print_figure_impl()

        if rcParams['ps.usedistiller']:
            if rcParams['ps.usedistiller'] == 'ghostscript':
                gs_distill(tmpfile, isEPSF, ptype=papertype, bbox=bbox)
            elif rcParams['ps.usedistiller'] == 'xpdf':
                xpdf_distill(tmpfile, isEPSF, ptype=papertype, bbox=bbox)

            if passed_in_file_object:
                with io.open(tmpfile, 'rb') as fh:
                    outfile.write(fh.read())
            else:
                with io.open(outfile, 'w') as fh:
                    pass
                shutil.move(tmpfile, outfile)
            if os.path.exists(tmpfile):
                os.remove(tmpfile)

    def _print_figure_tex(self, outfile, format, dpi, facecolor, edgecolor,
                          orientation, papertype, **kwargs):
        """
        If text.usetex is True, a temporary pair of tex/eps files
        are created to allow tex to manage the text layout via the PSFrags
        package. These files are processed to yield the final ps or eps file.
        """
        isEPSF = format == 'eps'
        title = outfile

        self.figure.dpi = 72 # ignore the dpi kwarg
        width, height = self.figure.get_size_inches()
        xo = 0
        yo = 0

        llx = xo
        lly = yo
        urx = llx + self.figure.bbox.width
        ury = lly + self.figure.bbox.height
        bbox = (llx, lly, urx, ury)

        # we'll generate the ps string to a cStringIO instance
        class NullWriter(object):
            def write(self, *kl, **kwargs): pass

        if 'dryrun' in kwargs:
            self._pswriter = NullWriter()
        else:
            self._pswriter = six.moves.cStringIO()


        # mixed mode rendering
        ps_renderer = RendererPS(width, height, self._pswriter, imagedpi=dpi)
        renderer = MixedModeRenderer(self.figure,
                                     width, height, dpi, ps_renderer,
                                     bbox_inches_restore=kwargs.get('bbox_inches_restore'))

        origfacecolor = self.figure.get_facecolor()
        origedgecolor = self.figure.get_edgecolor()
        self.figure.set_facecolor(facecolor)
        self.figure.set_edgecolor(edgecolor)

        self.figure.draw(renderer)

        self.figure.set_facecolor(origfacecolor)
        self.figure.set_edgecolor(origedgecolor)

        # write to a temp file, we'll move it to outfile when done
        fd, tmpfile = mkstemp()
        if six.PY3:
            fh = io.open(fd, 'w', encoding='ascii')
        else:
            fh = io.open(fd, 'wb')
        with fh:
            # write the Encapsulated PostScript headers
            print("%!PS-Adobe-3.0 EPSF-3.0", file=fh)
            if title: print("%%Title: "+title, file=fh)
            print("%%Creator: matplotlib version " + __version__ +
                  ", http://matplotlib.org/", file=fh)
            print("%%CreationDate: "+time.ctime(), file=fh)
            print("%%%%BoundingBox: %d %d %d %d" %
                  (llx, lly, np.ceil(urx), np.ceil(ury)), file=fh)
            print("%%%%HiResBoundingBox: %f %f %f %f" % bbox, file=fh)
            print("%%EndComments", file=fh)

            # write the postscript prolog
            print("%%BeginProlog", file=fh)
            print("/mpldict %d dict def" % len(psDefs), file=fh)
            print("mpldict begin", file=fh)
            print('\n'.join(psDefs), file=fh)
            print("end", file=fh)
            print("%%EndProlog", file=fh)

            print("mpldict begin", file=fh)

            print("%s translate" % _nums_to_str(xo,yo), file=fh)
            print("%s clipbox" % _nums_to_str(width*72, height*72, 0, 0), file=fh)

            # write the figure
            print(self._pswriter.getvalue(), file=fh)

            # write the trailer
            print("end", file=fh)
            print("showpage", file=fh)

        if orientation == 'landscape': # now, ready to rotate
            width, height = height, width
            bbox = (lly, llx, ury, urx)

        # set the paper size to the figure size if isEPSF. The
        # resulting ps file has the given size with correct bounding
        # box so that there is no need to call 'pstoeps'
        if isEPSF:
            paper_width, paper_height = width, height
            if orientation == 'landscape':
                paper_width, paper_height = paper_height, paper_width
        else:
            if papertype == 'auto':
                papertype = get_papertype(width, height)
            paper_width, paper_height = papersize[papertype]

        texmanager = ps_renderer.get_texmanager()
        font_preamble = texmanager.get_font_preamble()
        custom_preamble = texmanager.get_custom_preamble()

        psfrag_rotated = convert_psfrags(tmpfile, ps_renderer.psfrag,
                                         font_preamble,
                                         custom_preamble, paper_width,
                                         paper_height,
                                         orientation)

        if rcParams['ps.usedistiller'] == 'xpdf' and not rcParams['text.usetex']:
            xpdf_distill(tmpfile, isEPSF, ptype=papertype, bbox=bbox,
                         rotated=psfrag_rotated)
        else: gs_distill(tmpfile, isEPSF, ptype=papertype, bbox=bbox,
                         rotated=psfrag_rotated)

        is_file = False
        if six.PY3:
            if isinstance(outfile, io.IOBase):
                is_file = True
        else:
            if isinstance(outfile, file):
                is_file = True

        if is_file:
            with io.open(tmpfile, 'rb') as fh:
                outfile.write(fh.read())
        else:
            with io.open(outfile, 'wb') as fh:
                pass
            shutil.move(tmpfile, outfile)
        if os.path.exists(tmpfile):
            os.remove(tmpfile)

def convert_psfrags(tmpfile, psfrags, font_preamble, custom_preamble,
                    paper_width, paper_height, orientation):
    """
    When we want to use the LaTeX backend with postscript, we write PSFrag tags
    to a temporary postscript file, each one marking a position for LaTeX to
    render some text. convert_psfrags generates a LaTeX document containing the
    commands to convert those tags to text. LaTeX/dvips produces the postscript
    file that includes the actual text.
    """
    # check if these is any psfrag tags. if not, no need to process
    # the file.
    if not psfrags:
        return False

    # sort the psfrags by y-coord, then x-coord
    # This is apparently not necessary, but it is more readable
    # and might be more efficient for latex.
    # psfrags.sort(lambda x,y: cmp(y[1],x[1]) or cmp(x[0],y[0]))

    # now we need to make a latex file that will be processed by
    # latex and dvips to produce the final postscript
    latex_preamble = [
        r'\documentclass{article}',
        r'\usepackage[papersize={%(width)sin,%(height)sin},margin=0in]{geometry}',
        r'\usepackage{psfrag,color}',
        r'\usepackage[dvips]{graphicx}',
        r'\pagestyle{empty}',
        font_preamble,
        custom_preamble,
        ]
    latex_preamble = '\n'.join(latex_preamble) % locals()

    s = '\n'.join(psfrags)
    if orientation == 'landscape':
        angle = 90
    else:
        angle = 0

    latexfile = r'''
%(latex_preamble)s
\begin{document}
\begin{figure}
\centering
\leavevmode
%(s)s
\includegraphics*[angle=%(angle)s]{%(epsfile)s}
\end{figure}
\end{document}
''' % locals()

    texmanager = TexManager()
    dvifile = texmanager.make_dvi(latexfile, 10) # tex's default fontsize
    if not os.path.exists(dvifile):
        # Some unknown problem preventing the dvi file from being created
        return

    # now, we have a dvi file. Convert it to ps.
    psfile = dvifile[:-4] + '.ps'
    command = ['dvips', '-q', '-R0', '-o', psfile, dvifile]
    try:
        report = subprocess.check_output(
            command, stderr=subprocess.STDOUT, universal_newlines=True)
    except subprocess.CalledProcessError as e:
        _log.warning('dvips failed\n%s', e.output)
        raise
    except OSError as e:
        _log.warning('dvips failed')
        raise
    else:
        _log.debug(report)

    shutil.move(psfile, tmpfile)

    # check if the dvips created a ps in landscape paper.  Somehow,
    # above latex+dvips results in a ps file in a landscape mode for a
    # certain figure sizes (e.g., 8.3in, 5.8in which is a5). And the
    # bounding box of the final output got messed up. We check see if
    # the generated ps file is in landscape and return this
    # information. The return value is used in pstoeps step to recover
    # the correct bounding box. 2010-06-05 JJL
    with io.open(tmpfile) as fh:
        psfrag_rotated = "Landscape" in fh.read(1000)
    return psfrag_rotated

def gs_distill(tmpfile, eps=False, ptype='letter', bbox=None, rotated=False):
    """
    Use ghostscript's pswrite or epswrite device to distill a file.
    This yields smaller files without illegal encapsulated postscript
    operators. The output is low-level, converting text to outlines.
    """

    if eps:
        paper_option = "-dEPSCrop"
    else:
        paper_option = "-sPAPERSIZE=%s" % ptype

    psfile = tmpfile + '.ps'
    dpi = rcParams['ps.distiller.res']

    command = [
        'gs', '-dBATCH', '-dNOPAUSE', '-r%d'%dpi, '-sDEVICE=ps2write',
        paper_option, '-sOutputFile=%s'%psfile, tmpfile]
    try:
        report = subprocess.check_output(
            command, stderr=subprocess.STDOUT, universal_newlines=True)
    except subprocess.CalledProcessError as e:
        _log.warning('ghostscript was not able to process your image.\n%s',
                     e.output)
        raise
    except OSError as e:
        _log.warning('ghostscript was not able to process your image.')
        raise
    else:
        _log.debug(report)

    os.remove(tmpfile)
    shutil.move(psfile, tmpfile)

    # While it is best if above steps preserve the original bounding
    # box, there seem to be cases when it is not. For those cases,
    # the original bbox can be restored during the pstoeps step.

    if eps:
        # For some versions of gs, above steps result in an ps file where the
        # original bbox is no more correct. Do not adjust bbox for now.
        pstoeps(tmpfile, bbox, rotated=rotated)

def xpdf_distill(tmpfile, eps=False, ptype='letter', bbox=None, rotated=False):
    """
    Use ghostscript's ps2pdf and xpdf's/poppler's pdftops to distill a file.
    This yields smaller files without illegal encapsulated postscript
    operators. This distiller is preferred, generating high-level postscript
    output that treats text as text.
    """
    pdffile = tmpfile + '.pdf'
    psfile = tmpfile + '.ps'

    # Pass options as -foo#bar instead of -foo=bar to keep Windows happy
    # (https://www.ghostscript.com/doc/9.22/Use.htm#MS_Windows).
    command = [
        'ps2pdf',
        '-dAutoFilterColorImages#false',
        '-dAutoFilterGrayImages#false',
        '-sAutoRotatePages#None',
        '-sGrayImageFilter#FlateEncode',
        '-sColorImageFilter#FlateEncode']
    if eps:
        command.append('-dEPSCrop')
    else:
        command.append('-sPAPERSIZE#%s' % ptype)
    command.extend([tmpfile, pdffile])
    try:
        report = subprocess.check_output(
            command, stderr=subprocess.STDOUT, universal_newlines=True)
    except subprocess.CalledProcessError as e:
        _log.warning('ps2pdf was not able to process your image.\n%s',
                     e.output)
        raise
    except OSError as e:
        _log.warning('ps2pdf was not able to process your image.')
        raise
    else:
        _log.debug(report)

    command = ['pdftops', '-paper', 'match', '-level2', pdffile, psfile]
    try:
        report = subprocess.check_output(
            command, stderr=subprocess.STDOUT, universal_newlines=True)
    except subprocess.CalledProcessError as e:
        _log.warning('pdftops was not able to process your image.\n%s',
                     e.output)
        raise
    except OSError as e:
        _log.warning('pdftops was not able to process your image.')
        raise
    else:
        _log.debug(report)

    os.remove(tmpfile)
    shutil.move(psfile, tmpfile)

    if eps:
        pstoeps(tmpfile)

    for fname in glob.glob(tmpfile+'.*'):
        os.remove(fname)

def get_bbox_header(lbrt, rotated=False):
    """
    Return a postscript header string for the given bbox lbrt=(l,b,r,t).
    Optionally, return rotate command.
    """

    l, b, r, t = lbrt
    if rotated:
        rotate = "%.2f %.2f translate\n90 rotate" % (l+r, 0)
    else:
        rotate = ""
    bbox_info = '%%%%BoundingBox: %d %d %d %d' % (l, b, np.ceil(r), np.ceil(t))
    hires_bbox_info = '%%%%HiResBoundingBox: %.6f %.6f %.6f %.6f' % (l, b, r, t)

    return '\n'.join([bbox_info, hires_bbox_info]), rotate

def pstoeps(tmpfile, bbox=None, rotated=False):
    """
    Convert the postscript to encapsulated postscript.  The bbox of
    the eps file will be replaced with the given bbox argument. If
    None, original bbox will be used.
    """

    # if rotated==True, the output eps file need to be rotated
    if bbox:
        bbox_info, rotate = get_bbox_header(bbox, rotated=rotated)
    else:
        bbox_info, rotate = None, None

    epsfile = tmpfile + '.eps'
    with io.open(epsfile, 'wb') as epsf, io.open(tmpfile, 'rb') as psf:
        # Modify the header:
        for line in psf:
            if line.startswith(b'%!PS'):
                epsf.write(b"%!PS-Adobe-3.0 EPSF-3.0\n")
                if bbox:
                    epsf.write(bbox_info.encode('ascii') + b'\n')
            elif line.startswith(b'%%EndComments'):
                epsf.write(line)
                epsf.write(b'%%BeginProlog\n'
                           b'save\n'
                           b'countdictstack\n'
                           b'mark\n'
                           b'newpath\n'
                           b'/showpage {} def\n'
                           b'/setpagedevice {pop} def\n'
                           b'%%EndProlog\n'
                           b'%%Page 1 1\n')
                if rotate:
                    epsf.write(rotate.encode('ascii') + b'\n')
                break
            elif (bbox and
                  (line.startswith(b'%%Bound') or
                   line.startswith(b'%%HiResBound') or
                   line.startswith(b'%%DocumentMedia') or
                   line.startswith(b'%%Pages'))):
                pass
            else:
                epsf.write(line)
        # Now rewrite the rest of the file, and modify the trailer.
        # This is done in a second loop such that the header of the embedded
        # eps file is not modified.
        for line in psf:
            if line.startswith(b'%%EOF'):
                epsf.write(b'cleartomark\n'
                           b'countdictstack\n'
                           b'exch sub { end } repeat\n'
                           b'restore\n'
                           b'showpage\n'
                           b'%%EOF\n')
            elif line.startswith(b'%%PageBoundingBox'):
                pass
            else:
                epsf.write(line)

    os.remove(tmpfile)
    shutil.move(epsfile, tmpfile)

FigureManagerPS = FigureManagerBase

# The following Python dictionary psDefs contains the entries for the
# PostScript dictionary mpldict.  This dictionary implements most of
# the matplotlib primitives and some abbreviations.
#
# References:
# http://www.adobe.com/products/postscript/pdfs/PLRM.pdf
# http://www.mactech.com/articles/mactech/Vol.09/09.04/PostscriptTutorial/
# http://www.math.ubc.ca/people/faculty/cass/graphics/text/www/
#

# The usage comments use the notation of the operator summary
# in the PostScript Language reference manual.
psDefs = [
    # name proc  *d*  -
    "/d { bind def } bind def",
    # x y  *m*  -
    "/m { moveto } d",
    # x y  *l*  -
    "/l { lineto } d",
    # x y  *r*  -
    "/r { rlineto } d",
    # x1 y1 x2 y2 x y *c*  -
    "/c { curveto } d",
    # *cl*  -
    "/cl { closepath } d",
    # *ce*  -
    "/ce { closepath eofill } d",
    # w h x y  *box*  -
    """/box {
      m
      1 index 0 r
      0 exch r
      neg 0 r
      cl
    } d""",
    # w h x y  *clipbox*  -
    """/clipbox {
      box
      clip
      newpath
    } d""",
    # wx wy llx lly urx ury  *setcachedevice*  -
    "/sc { setcachedevice } d",
    ]

# A bit of a hack.  This dictionary is used to get the PostScript
# name of a font.  This is needed because we need to know the name
# of the font to be used in the selectfont command.  The get_font
# function of the font manager returns a FT2Font object, which has
# a postscript_name attribute.  However, we can't guarantee that
# the font is a ttf font.  Also, we need to choose between the four
# basic PostScript fonts (Helvetica, Times, Courier and Symbol)
# and their variants.  The following dictionary is used to select
# the font name.  This is a bit of a hack, since we are not using
# the font manager to do this.  But it works for the basic fonts.
# This is used only if ps.useafm is True.
ps_fontd = {
    'sans-serif': {
        'normal': {
            'normal': 'Helvetica',
            'bold': 'Helvetica-Bold'},
        'italic': {
            'normal': 'Helvetica-Oblique',
            'bold': 'Helvetica-BoldOblique'}}},
    'serif': {
        'normal': {
            'normal': 'Times-Roman',
            'bold': 'Times-Bold'},
        'italic': {
            'normal': 'Times-Italic',
            'bold': 'Times-BoldItalic'}}},
    'monospace': {
        'normal': {
            'normal': 'Courier',
            'bold': 'Courier-Bold'},
        'italic': {
            'normal': 'Courier-Oblique',
            'bold': 'Courier-BoldOblique'}}},
    'cursive': {
        'normal': {
            'normal': 'ZapfChancery-MediumItalic'}},
    'fantasy': {
        'normal': {
            'normal': 'Comic-Sans-MS'}},
    'Symbol': {
        'normal': {
            'normal': 'Symbol'}},
    'ZapfDingbats': {
        'normal': {
            'normal': 'ZapfDingbats'}},
    }

def new_figure_manager(num, *args, **kwargs):
    """
    Create a new figure manager instance
    """
    FigureClass = kwargs.pop('FigureClass', Figure)
    thisFig = FigureClass(*args, **kwargs)
    return new_figure_manager_given_figure(num, thisFig)


def new_figure_manager_given_figure(num, figure):
    """
    Create a new figure manager instance for the given figure.
    """
    canvas = FigureCanvasPS(figure)
    manager = FigureManagerPS(canvas, num)
    return manager

FigureCanvas = FigureCanvasPS
FigureManager = FigureManagerPS