"""
Adjust subplot layouts so that there are no overlapping axes or axes
decorations.  All axes decorations are dealt with (labels, ticks, titles,
ticklabels) and some dependent artists are also dealt with (colorbar,
suptitle).

Layout is done via `~matplotlib.gridspec`, with one constraint per gridspec,
so it is possible to have overlapping axes if the gridspecs overlap (i.e.
using `~matplotlib.gridspec.GridSpecFromSubplotSpec`).  Axes placed using
``figure.subplots()`` or ``figure.add_subplots()`` will participate in the
layout.  Axes manually placed via ``figure.add_axes()`` will not.

See Tutorial: :doc:`/tutorials/intermediate/constrainedlayout_guide`
"""

import logging

import numpy as np

from matplotlib import _api
import matplotlib.transforms as mtransforms
from . import layoutbox

_log = logging.getLogger(__name__)


def get_axall_tightbbox(ax, renderer):
    """
    Get the tight_bbox of the axis ax, and any dependent decorations, like
    a `Legend` instance.
    """

    # main bbox of the axis....
    bbox = ax.get_tightbbox(renderer=renderer)
    # now add the possibility of the legend...
    from matplotlib.legend import Legend
    for child in ax.get_children():
        if isinstance(child, Legend):
            bboxn = child._legend_box.get_window_extent(renderer)
            bbox = mtransforms.Bbox.union([bbox, bboxn])
        # add other children here....
    return bbox


def in_same_column(colnum0min, colnum0max, colnumCmin, colnumCmax):
    return (colnumCmin <= colnum0min <= colnumCmax
            or colnumCmin <= colnum0max <= colnumCmax)


def in_same_row(rownum0min, rownum0max, rownumCmin, rownumCmax):
    return (rownumCmin <= rownum0min <= rownumCmax
            or rownumCmin <= rownum0max <= rownumCmax)


"""
General idea:
-------------

First, a figure has a gridspec that divides the figure into nrows and ncols,
with heights and widths set by ``height_ratios`` and ``width_ratios``,
often just set to 1 for an equal grid.

Subplotspecs that are derived from this gridspec can contain either a
``SubPanel``, a ``GridSpecFromSubplotSpec``, or an axes.  The ``SubPanel`` and
``GridSpecFromSubplotSpec`` are dealt with recursively and each contain an
analogous layout.

Each ``GridSpec`` has a ``_layoutgrid`` attached to it.  The ``_layoutgrid``
has the same logical layout as the ``GridSpec``.   Each row of the grid spec
has a top and bottom "margin" and each column has a left and right "margin".
The "inner" height of each row is constrained to be the same (or as modified
by ``height_ratio``), and the "inner" width of each column is
constrained to be the same (as modified by ``width_ratio``), where "inner"
is the width or height of each column/row minus the size of the margins.

Then the size of the margins for each row and column are determined as the
max width of the decorators on each axes that has decorators in that margin.
For instance, a normal axes would have a left margin that includes the
left ticklabels, and the ylabel if it exists.  The right margin may include a
colorbar, the bottom margin the xaxis decorations, and the top margin the
title.

With these constraints, the solver then finds appropriate bounds for the
columns and rows.  It's possible that the margins take up the whole figure,
in which case the algorithm is not applied and a warning is raised.

See the tutorial doc:`/tutorials/intermediate/constrainedlayout_guide`
for more discussion of the algorithm with examples.
"""


######################################################
def do_constrained_layout(fig, renderer, h_pad, w_pad,
                          hspace=None, wspace=None):
    """
    Do the constrained_layout.  Called at draw time in
     ``figure.constrained_layout()``

    Parameters
    ----------
    fig : Figure
        ``Figure`` instance to do the layout in.

    renderer : Renderer
        Renderer to use.

     h_pad, w_pad : float
       Padding around the axes elements in figure-normalized units.

     hspace, wspace : float
        Fraction of the figure to dedicate to space between the
        axes.  These are evenly spread between the gaps between the axes.
        A value of 0.2 for a three-column layout would have a space
        of 0.1 of the figure width between each column.
        If h/wspace < h/w_pad, then the pads are used instead.
    """
    invTransFig = fig.transFigure.inverted().transform_bbox

    # list of unique gridspecs that contain child axes:
    gss = set()
    for ax in fig.axes:
        if (hasattr(ax, 'get_subplotspec') and
                ax._layoutbox is not None):
            gss.add(ax.get_subplotspec().get_gridspec())
    gss = list(gss)
    if len(gss) == 0:
        _api.warn_external('There are no axes in this figure with layoutbox '
                      'information. '
                      'Possibly did not call parent GridSpec with the figure= '
                      'keyword')

    # check for unoccupied gridspec slots and make ghost axes for these
    # slots...  Do for each gs separately.  This is a pretty big kludge
    # but shoudn't have too much ill effect.  The worst is that
    # someone querrying the figure will wonder why there are more
    # axes than they thought.
    if fig._layoutbox.constrained_layout_called < 1:
        for gs in gss:
            nrows, ncols = gs.get_geometry()
            hassubplotspec = np.zeros(nrows * ncols, dtype=bool)
            axs = []
            for ax in fig.axes:
                if (hasattr(ax, 'get_subplotspec')
                        and ax._layoutbox is not None
                        and ax.get_subplotspec().get_gridspec() == gs):
                    axs += [ax]
            for ax in axs:
                ss0 = ax.get_subplotspec()
                if ss0.num2 is None:
                    ss0.num2 = ss0.num1
                hassubplotspec[ss0.num1:(ss0.num2 + 1)] = True
            for nn, hss in enumerate(hassubplotspec):
                if not hss:
                    # this gridspec slot doesn't have an axis so we
                    # make a "ghost".
                    ax = fig.add_subplot(gs[nn])
                    ax.set_frame_on(False)
                    ax.set_xticks([])
                    ax.set_yticks([])
                    ax.set_facecolor((1, 0, 0, 0))

    # for each axes, make a margin between the *pos* layoutbox and the
    # *axes* layoutbox be a minimum size that can accomodate the
    # decorations on the axis.
    for ax in fig.axes:
        _log.debug(ax._layoutbox)
        if ax._layoutbox is not None:
            pos = ax.get_position(original=True)
            tightbbox = get_axall_tightbbox(ax, renderer)
            bbox = invTransFig(tightbbox)
            # use stored h_pad if it exists
            h_padt = ax._poslayoutbox.h_pad
            if h_padt is None:
                h_padt = h_pad
            w_padt = ax._poslayoutbox.w_pad
            if w_padt is None:
                w_padt = w_pad
            ax._poslayoutbox.edit_left_margin_min(-bbox.x0 +
                    pos.x0 + w_padt)
            ax._poslayoutbox.edit_right_margin_min(bbox.x1 -
                    pos.x1 + w_padt)
            ax._poslayoutbox.edit_bottom_margin_min(
                    -bbox.y0 + pos.y0 + h_padt)
            ax._poslayoutbox.edit_top_margin_min(bbox.y1-pos.y1+h_padt)
            _log.debug('left %f', (-bbox.x0 + pos.x0 + w_pad))
            _log.debug('right %f', (bbox.x1 - pos.x1 + w_pad))
            _log.debug('bottom %f', (-bbox.y0 + pos.y0 + h_padt))
            # Sometimes its possible for the solver to collapse
            # rather than expand axes, so they all have zero height
            # or width.  This stops that...  It *should* have been
            # taken into account w/ pref_width...
            if fig._layoutbox.constrained_layout_called < 1:
                ax._poslayoutbox.constrain_height_min(20, strength='weak')
                ax._poslayoutbox.constrain_width_min(20, strength='weak')
                ax._layoutbox.constrain_height_min(20, strength='weak')
                ax._layoutbox.constrain_width_min(20, strength='weak')
                ax._poslayoutbox.constrain_top_margin(0, strength='weak')
                ax._poslayoutbox.constrain_bottom_margin(0,
                        strength='weak')
                ax._poslayoutbox.constrain_right_margin(0, strength='weak')
                ax._poslayoutbox.constrain_left_margin(0, strength='weak')

    # do layout for suptitle.
    if fig._suptitle is not None and fig._suptitle._layoutbox is not None:
        sup = fig._suptitle
        bbox = invTransFig(sup.get_window_extent(renderer=renderer))
        height = bbox.y1 - bbox.y0
        sup._layoutbox.edit_height(height+h_pad)

    # OK, the above lines up ax._poslayoutbox with ax._layoutbox
    # now we need to
    #   1) arrange the subplotspecs.  We do it at this level because
    #      the subplotspecs are meant to contain other dependent axes
    #      like colorbars or legends.
    #   2) line up the right and left side of the ax._poslayoutbox
    #      that have the same subplotspec maxes.
    if fig._layoutbox.constrained_layout_called < 1:

        # arrange the subplotspecs...  This is all done relative to each
        # other.  Some subplotspecs conatain axes, and others contain gridspecs
        # the ones that contain gridspecs are a set proportion of their
        # parent gridspec.  The ones that contain axes are not so constrained.
        figlb = fig._layoutbox
        for child in figlb.children:
            if child._is_gridspec_layoutbox():
                # farm the gridspec layout out.
                #
                # This routine makes all the subplot spec containers
                # have the correct arrangement.  It just stacks the
                # subplot layoutboxes in the correct order...
                arange_subplotspecs(child, hspace=hspace, wspace=wspace)

        # - Align right/left and bottom/top spines of appropriate subplots.
        # - Compare size of subplotspec including height and width ratios
        #   and make sure that the axes spines are at least as large
        #   as they should be.
        for gs in gss:
            # for each gridspec...
            nrows, ncols = gs.get_geometry()
            width_ratios = gs.get_width_ratios()
            height_ratios = gs.get_height_ratios()
            if width_ratios is None:
                width_ratios = np.ones(ncols)
            if height_ratios is None:
                height_ratios = np.ones(nrows)

            # get axes in this gridspec....
            axs = []
            for ax in fig.axes:
                if (hasattr(ax, 'get_subplotspec')
                        and ax._layoutbox is not None):
                    if ax.get_subplotspec().get_gridspec() == gs:
                        axs += [ax]
            rownummin = np.zeros(len(axs), dtype=np.int8)
            rownummax = np.zeros(len(axs), dtype=np.int8)
            colnummin = np.zeros(len(axs), dtype=np.int8)
            colnummax = np.zeros(len(axs), dtype=np.int8)
            width = np.zeros(len(axs))
            height = np.zeros(len(axs))

            for n, ax in enumerate(axs):
                ss0 = ax.get_subplotspec()
                if ss0.num2 is None:
                    ss0.num2 = ss0.num1
                rownummin[n], colnummin[n] = divmod(ss0.num1, ncols)
                rownummax[n], colnummax[n] = divmod(ss0.num2, ncols)
                width[n] = np.sum(
                        width_ratios[colnummin[n]:(colnummax[n] + 1)])
                height[n] = np.sum(
                        height_ratios[rownummin[n]:(rownummax[n] + 1)])

            for nn, ax in enumerate(axs[:-1]):
                ss0 = ax.get_subplotspec()

                # now compare ax to all the axs:
                #
                # If the subplotspecs have the same colnumXmax, then line
                # up their right sides.  If they have the same min, then
                # line up their left sides (and vertical equivalents).
                rownum0min, colnum0min = rownummin[nn], colnummin[nn]
                rownum0max, colnum0max = rownummax[nn], colnummax[nn]
                width0, height0 = width[nn], height[nn]
                alignleft = False
                alignright = False
                alignbot = False
                aligntop = False
                alignheight = False
                alignwidth = False
                for mm in range(nn+1, len(axs)):
                    axc = axs[mm]
                    rownumCmin, colnumCmin = rownummin[mm], colnummin[mm]
                    rownumCmax, colnumCmax = rownummax[mm], colnummax[mm]
                    widthC, heightC = width[mm], height[mm]
                    # Horizontally align axes spines if they have the
                    # same min or max:
                    if not alignleft and colnum0min == colnumCmin:
                        # we want the _poslayoutboxes to line up on left
                        # side of the axes spines...
                        layoutbox.align([ax._poslayoutbox,
                                         axc._poslayoutbox],
                                        'left')
                        alignleft = True

                    if not alignright and colnum0max == colnumCmax:
                        # line up right sides of _poslayoutbox
                        layoutbox.align([ax._poslayoutbox,
                                         axc._poslayoutbox],
                                        'right')
                        alignright = True
                    # Vertically align axes spines if they have the
                    # same min or max:
                    if not aligntop and rownum0min == rownumCmin:
                        # line up top of _poslayoutbox
                        _log.debug('rownum0min == rownumCmin')
                        layoutbox.align([ax._poslayoutbox, axc._poslayoutbox],
                                        'top')
                        aligntop = True

                    if not alignbot and rownum0max == rownumCmax:
                        # line up bottom of _poslayoutbox
                        _log.debug('rownum0max == rownumCmax')
                        layoutbox.align([ax._poslayoutbox, axc._poslayoutbox],
                                        'bottom')
                        alignbot = True
                    ###########
                    # Now we make the widths and heights of position boxes
                    # similar. (i.e the spine locations)
                    # This allows vertically stacked subplots to have
                    # different sizes if they occupy different amounts
                    # of the gridspec:  i.e.
                    # gs = gridspec.GridSpec(3,1)
                    # ax1 = gs[0,:]
                    # ax2 = gs[1:,:]
                    # then drows0 = 1, and drowsC = 2, and ax2
                    # should be at least twice as large as ax1.
                    # But it can be more than twice as large because
                    # it needs less room for the labeling.
                    #
                    # For height, this only needs to be done if the
                    # subplots share a column.  For width if they
                    # share a row.

                    drowsC = (rownumCmax - rownumCmin + 1)
                    drows0 = (rownum0max - rownum0min + 1)
                    dcolsC = (colnumCmax - colnumCmin + 1)
                    dcols0 = (colnum0max - colnum0min + 1)

                    if not alignheight and drows0 == drowsC:
                        ax._poslayoutbox.constrain_height(
                                axc._poslayoutbox.height * height0 / heightC)
                        alignheight = True
                    elif in_same_column(colnum0min, colnum0max,
                            colnumCmin, colnumCmax):
                        if height0 > heightC:
                            ax._poslayoutbox.constrain_height_min(
                                axc._poslayoutbox.height * height0 / heightC)
                            # these constraints stop the smaller axes from
                            # being allowed to go to zero height...
                            axc._poslayoutbox.constrain_height_min(
                                ax._poslayoutbox.height * heightC /
                                (height0*1.8))
                        elif height0 < heightC:
                            axc._poslayoutbox.constrain_height_min(
                                ax._poslayoutbox.height * heightC / height0)
                            ax._poslayoutbox.constrain_height_min(
                                ax._poslayoutbox.height * height0 /
                                (heightC*1.8))
                    # widths...
                    if not alignwidth and dcols0 == dcolsC:
                        ax._poslayoutbox.constrain_width(
                                axc._poslayoutbox.width * width0 / widthC)
                        alignwidth = True
                    elif in_same_row(rownum0min, rownum0max,
                            rownumCmin, rownumCmax):
                        if width0 > widthC:
                            ax._poslayoutbox.constrain_width_min(
                                    axc._poslayoutbox.width * width0 / widthC)
                            axc._poslayoutbox.constrain_width_min(
                                    ax._poslayoutbox.width * widthC /
                                    (width0*1.8))
                        elif width0 < widthC:
                            axc._poslayoutbox.constrain_width_min(
                                    ax._poslayoutbox.width * widthC / width0)
                            ax._poslayoutbox.constrain_width_min(
                                    axc._poslayoutbox.width * width0 /
                                    (widthC*1.8))

    fig._layoutbox.constrained_layout_called += 1
    fig._layoutbox.update_variables()
    # Now set the position of the axes...
    for ax in fig.axes:
        if ax._layoutbox is not None:
            newpos = ax._poslayoutbox.get_rect()
            _log.debug('newpos %r', newpos)
            # Now set the new position.
            # ax.set_position will zero out the layout for
            # this axis, allowing users to hard-code the position,
            # so this does the same w/o zeroing layout.
            ax._set_position(newpos, which='original')


def arange_subplotspecs(gs, hspace=0, wspace=0):
    """
    arange the subplotspec children of this gridspec, and then recursively
    do the same of any gridspec children of those gridspecs...
    """
    sschildren = []
    for child in gs.children:
        if child.name.startswith('ss'):
            # recursively do this...
            for child2 in child.children:
                # check for gridspec children...
                name = (child2.name).split('.')[-1][:-3]
                if name == 'gridspec':
                    arange_subplotspecs(child2, hspace=hspace, wspace=wspace)
            sschildren += [child]
    # now arrange the subplots...
    for child0 in sschildren:
        for child1 in sschildren:
            if child0 != child1:
                # check if they are in the same column or row...
                if child0.num2 < child1.num1:
                    # child0 is above child1
                    child0.align_bottom(child1)
                    child0.constrain_bottom(child1.top - hspace)
                if (child0.num1 % gs.ncols) > (child1.num2 % gs.ncols):
                    # child0 is to the right of child1
                    child0.align_left(child1)
                    child0.constrain_left(child1.right + wspace)