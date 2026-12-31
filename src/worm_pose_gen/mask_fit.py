"""Fit the intrinsic tube model directly to a binary worm mask.

Instead of thinning a mask into a skeleton and requiring that skeleton to have
simple topology, this module renders the low-dimensional body model (16 cubic
tangent-angle coefficients, global rotation, length, centroid, and a width
scale over a fixed width template) as a soft tube and moves it by gradient
descent until the rendered mask agrees with the observed one.  Several
initializations are optimized as one batch and the best final overlap wins.

The width template is symmetric; a smooth log-space correction (a few cubic
B-spline coefficients over body position, pulled toward zero by a Gaussian
prior) lets the two ends taper differently.  That asymmetry is what tells the
tail from the head: ``orient_tail_last`` reverses a fit whose thinner end came
first.  A reversed start is an exact mirror image of the forward one under a
zero-centered prior, so orientation is decided after the fit rather than by
doubling the starts.

Rendering happens on a padded crop around the observed mask, coarse to fine.
Pixels outside the camera are never instantiated, so anatomy that leaves the
field of view is censored rather than penalized as missing foreground.  The
observed mask is the only evidence; nothing here uses manual annotations.

Coordinates are ``(x, y)`` pixel centers of the full source image.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
import math
from typing import Collection, Sequence

import numpy as np
from numpy.typing import NDArray
from scipy import ndimage
import torch
from torch import Tensor, nn
import torch.nn.functional as F

from .anchors import estimate_width_along_normals
from .classical import (
    _prune_skeleton_endpoints,
    _skeleton_longest_path,
    _thin,
    resample_centerline,
)
from .latent import cubic_bspline_basis, decode_centerline, decode_centerline_torch, encode_centerline
from .observation import soft_dice_energy


FloatArray = NDArray[np.float64]
BoolArray = NDArray[np.bool_]


@dataclass(frozen=True)
class MaskFitConfig:
    coefficients: int = 16
    n_points: int = 100
    edge_softness: float = 0.8
    crop_padding: int = 64
    # Coarse-to-fine schedule: block-averaged target at each downsample factor.
    stage_downsample: tuple[int, ...] = (4, 2, 1, 1)
    stage_steps: tuple[int, ...] = (150, 100, 150, 150)
    # Adam moves roughly one learning rate per step regardless of gradient
    # size, so near an optimum it random-walks at the step scale.  The rates
    # are scaled down per stage and decayed within a stage, and the best
    # full-resolution iterate is kept rather than the last one.
    stage_lr_scale: tuple[float, ...] = (1.0, 0.5, 0.25, 0.05)
    within_stage_decay: float = 0.1
    translation_lr: float = 1.0
    rotation_lr: float = 0.01
    log_length_lr: float = 0.005
    shape_lr: float = 0.02
    log_width_lr: float = 0.01
    # Asymmetric width: the template is multiplied by exp of a mean-centered
    # cubic B-spline over body position (0 disables the correction).  The
    # Gaussian prior toward zero decides the profile where the mask does not.
    width_coefficients: int = 6
    width_shape_lr: float = 0.01
    width_shape_prior: float = 1e-3
    # Center of the width correction (tail last); ``None`` means zero, the
    # symmetric template.  A recording prior (``recording_prior.py``) sets it.
    width_shape_prior_mean: tuple[float, ...] | None = None
    # Hard bounds, ``None`` to remove them.  Recording priors replace them.
    length_bounds_px: tuple[float, float] | None = (250.0, 800.0)
    width_bounds_px: tuple[float, float] | None = (15.0, 90.0)
    # Gaussian priors on log body length and log width scale, centered on a
    # recording's values; ``None`` disables them.  ``prior_weight`` converts a
    # squared deviation in sigmas into dice units: 0.0025 makes a two-sigma
    # deviation cost 0.01, about the energy gap between a good and a poor fit.
    length_prior_px: float | None = None
    length_prior_log_sigma: float = 0.05
    # Hold the length of every start fixed instead (``batch_fit.fit_masks``
    # first lays every start to ``length_prior_px``,
    # ``lay_start_to_length``).  The fit stage sets it with a prior and the
    # body-field network: a body does not change its length between frames.
    length_fixed: bool = False
    width_prior_px: float | None = None
    width_prior_log_sigma: float = 0.05
    prior_weight: float = 0.0025
    # Zero by default: under Adam even a tiny consistent regularizer gradient
    # becomes a full-size step once the data gradient vanishes.
    shape_smoothness: float = 0.0
    bound_weight: float = 1e-4
    crop_escape_weight: float = 1e-3
    # Temporal prior (plan step 6a): a Gaussian on the mean distance between
    # the in-view centerline points and a reference pose given per frame to
    # ``batch_fit.fit_masks`` (the propagation chain's prediction of this
    # frame).  Zero weight disables it; the sigma is in pixels, about half a
    # body width when set by the chain.  The weight is on the scale of
    # ``prior_weight``: a deviation of two sigmas costs 0.01.
    temporal_prior_weight: float = 0.0
    temporal_prior_sigma_px: float = 20.0
    # Bend limit (plan step 6b): the body cannot bend tighter than a radius
    # of this many body widths; segments whose curvature exceeds the limit
    # pay ``bend_weight`` times their squared excess (in units of the limit),
    # summed over the body.  Zero weight disables it.
    min_bend_radius_widths: float = 0.5
    bend_weight: float = 0.002
    # Non-interpenetration (``separation_penalty``): two parts of the body more
    # than ``separation_arc_widths`` body widths apart along it may not come
    # closer than ``separation_fraction`` of the sum of their radii.  A rendered
    # union covers a pixel twice at no cost, so without it an end touching the
    # body can slide onto it.  Pairs the fit's reference pose (a traced
    # midline, the previous frame) itself puts on top of each other are a real
    # crossing and exempt.  Zero weight disables it; only ``batch_fit`` uses it.
    separation_weight: float = 0.0
    separation_fraction: float = 0.9
    separation_arc_widths: float = 2.0
    # Body-field evidence (``batch_fit.fit_masks(fields=...)``): every midline
    # point of the front half should sit where the body-field network's A-P
    # field equals the point's own position along the body (in units of
    # ``field_ap_sigma``), and the first point at the network's head (in
    # units of ``field_end_sigma_px``).  At a contact the A-P field changes
    # across the contact line, so a pose routed onto the wrong limb pays for
    # it even where the overlap with the mask is the same.  Zero weights
    # disable it.
    field_ap_weight: float = 0.0
    field_ap_sigma: float = 0.05
    field_end_weight: float = 0.0
    field_end_sigma_px: float = 10.0
    default_length_px: float = 600.0
    default_width_px: float = 45.0
    # Constant-curvature arcs (rad/px) used by the moment-based starts.
    moment_arc_curvatures: tuple[float, ...] = (0.0, 0.003, -0.003)
    hard_threshold: float = 0.5


@dataclass(frozen=True)
class Initialization:
    """One starting state: a 20-value latent plus a full-body width in px."""

    name: str
    latent: FloatArray
    width_px: float
    # Log-space width correction coefficients; ``None`` starts symmetric.
    width_shape: FloatArray | None = None


@dataclass(frozen=True)
class CropWindow:
    x0: int
    x1: int
    y0: int
    y1: int
    image_height: int
    image_width: int

    @property
    def height(self) -> int:
        return self.y1 - self.y0

    @property
    def width(self) -> int:
        return self.x1 - self.x0


@dataclass
class MaskFitResult:
    best_index: int
    initializations: list[Initialization]
    records: list[dict[str, float | str | int]]
    latent: FloatArray
    width_px: float
    width_profile: FloatArray
    centerline_xy: FloatArray
    crop: CropWindow
    rendered_hard_mask: BoolArray
    energy_history: FloatArray
    points_in_fov: int
    body_length_px: float
    extra_iou: dict[str, float] = field(default_factory=dict)
    width_shape: FloatArray = field(default_factory=lambda: np.zeros(0))


def default_width_template(n_points: int = 100, cap_fraction: float = 0.12) -> FloatArray:
    """Unit-peak full-width template: flat midbody with elliptical end caps."""

    if n_points < 2 or not 0 < cap_fraction < 0.5:
        raise ValueError("n_points >= 2 and 0 < cap_fraction < 0.5 are required")
    position = np.linspace(0.0, 1.0, n_points)
    distance_to_end = np.minimum(position, 1.0 - position)
    inside_cap = distance_to_end < cap_fraction
    template = np.ones(n_points, dtype=np.float64)
    ratio = (cap_fraction - distance_to_end[inside_cap]) / cap_fraction
    template[inside_cap] = np.sqrt(np.clip(1.0 - ratio**2, 0.0, 1.0))
    return np.maximum(template, 0.02)


def measure_width_template(
    masks: Sequence[NDArray[np.generic]],
    centerlines: Sequence[NDArray[np.generic]],
    *,
    n_points: int = 100,
    smoothing_passes: int = 3,
) -> tuple[FloatArray, FloatArray]:
    """Estimate a unit-peak width template from masks with known centerlines.

    Each measured profile is normalized by its own midbody median so recordings
    with different magnification contribute shape only.  Returns the template
    and the midbody widths used for normalization.
    """

    if len(masks) != len(centerlines) or not masks:
        raise ValueError("masks and centerlines must be non-empty and equal length")
    profiles = []
    scales = []
    central = slice(n_points // 5, n_points - n_points // 5)
    for mask, curve in zip(masks, centerlines, strict=True):
        points = resample_centerline(np.asarray(curve, dtype=np.float64), n_points)
        profile = estimate_width_along_normals(np.asarray(mask, dtype=bool), points)
        scale = float(np.median(profile[central]))
        if not np.isfinite(scale) or scale <= 1.0:
            continue
        profiles.append(profile / scale)
        scales.append(scale)
    if not profiles:
        raise ValueError("no measurable width profiles")
    stacked = np.asarray(profiles)
    # Orientation is arbitrary, so symmetrize before taking the median.
    stacked = np.concatenate((stacked, stacked[:, ::-1]), axis=0)
    template = np.median(stacked, axis=0)
    for _ in range(smoothing_passes):
        template[1:-1] = (template[:-2] + 2.0 * template[1:-1] + template[2:]) / 4.0
    template = template / max(float(np.median(template[central])), 1e-6)
    return np.maximum(template, 0.02), np.asarray(scales, dtype=np.float64)


def _measured_width_px(mask: BoolArray, centerline_xy: FloatArray, default: float) -> float:
    n = len(centerline_xy)
    central = slice(n // 5, n - n // 5)
    try:
        profile = estimate_width_along_normals(mask, centerline_xy)
    except ValueError:
        return default
    value = float(np.median(profile[central]))
    return value if np.isfinite(value) and value > 3.0 else default


def init_from_centerline(
    centerline_xy: NDArray[np.generic],
    mask: NDArray[np.generic],
    *,
    name: str = "centerline",
    width_px: float | None = None,
    config: MaskFitConfig = MaskFitConfig(),
) -> Initialization:
    """Encode an existing centerline (any point count) as a starting state.

    The width is measured across the mask along the centerline's normals
    unless ``width_px`` (a known width, such as the recording prior's) is given.
    """

    points = resample_centerline(np.asarray(centerline_xy, dtype=np.float64), config.n_points)
    latent = encode_centerline(points, config.coefficients)
    if width_px is None:
        width_px = _measured_width_px(np.asarray(mask, dtype=bool), points, config.default_width_px)
    return Initialization(name, latent, float(width_px))


def init_from_skeleton(
    mask: NDArray[np.generic],
    *,
    minimum_path_px: float = 60.0,
    config: MaskFitConfig = MaskFitConfig(),
) -> Initialization | None:
    """Start from the longest skeleton path even when the skeleton branches."""

    binary = np.asarray(mask, dtype=bool)
    yy, xx = np.nonzero(binary)
    if not len(yy):
        return None
    pad = 3
    y0 = max(0, int(yy.min()) - pad)
    y1 = min(binary.shape[0], int(yy.max()) + pad + 1)
    x0 = max(0, int(xx.min()) - pad)
    x1 = min(binary.shape[1], int(xx.max()) + pad + 1)
    skeleton = _prune_skeleton_endpoints(_thin(binary[y0:y1, x0:x1]))
    path, _, _ = _skeleton_longest_path(skeleton)
    if path is None or len(path) < 2:
        return None
    path = path + np.array([x0, y0], dtype=np.float64)
    length = float(np.linalg.norm(np.diff(path, axis=0), axis=1).sum())
    if length < minimum_path_px:
        return None
    return init_from_centerline(path, binary, name="skeleton_longest_path", config=config)


def init_from_moments(
    mask: NDArray[np.generic],
    *,
    curvature: float = 0.0,
    length_px: float | None = None,
    config: MaskFitConfig = MaskFitConfig(),
) -> Initialization | None:
    """Start from the mask centroid and principal axis as a constant-curvature arc."""

    binary = np.asarray(mask, dtype=bool)
    yy, xx = np.nonzero(binary)
    if len(yy) < 3:
        return None
    centroid = np.array([xx.mean(), yy.mean()], dtype=np.float64)
    covariance = np.cov(np.stack((xx - centroid[0], yy - centroid[1])))
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    axis = eigenvectors[:, int(np.argmax(eigenvalues))]
    rotation = float(math.atan2(axis[1], axis[0]))
    length = float(config.default_length_px if length_px is None else length_px)
    position = np.linspace(0.0, 1.0, config.n_points - 1)
    angle = curvature * length * (position - 0.5)
    basis = cubic_bspline_basis(config.n_points - 1, config.coefficients)
    shape = np.linalg.lstsq(basis, angle, rcond=None)[0]
    latent = np.concatenate((shape, [rotation, length], centroid))
    width = float(config.default_width_px)
    # The mask area gives a crude width for a body of the prior length.
    area_width = float(binary.sum()) / max(length, 1.0)
    wlow, whigh = config.width_bounds_px or (3.0, float("inf"))
    if np.isfinite(area_width) and wlow < area_width < whigh:
        width = area_width
    return Initialization(moments_name(curvature), latent, width)


def moments_name(curvature: float) -> str:
    """The name of the moment-arc start of this curvature (:func:`init_from_moments`)."""

    return "moments_straight" if curvature == 0 else f"moments_arc_{curvature:+.4f}"


def standard_initializations(
    mask: NDArray[np.generic],
    *,
    reference_centerline_xy: NDArray[np.generic] | None = None,
    names: Collection[str] | None = None,
    config: MaskFitConfig = MaskFitConfig(),
) -> list[Initialization]:
    """Reference curve (if any), longest skeleton path, and moment-based arcs; only those in ``names`` when given (none computed otherwise)."""

    starts: list[Initialization] = []
    if reference_centerline_xy is not None:
        starts.append(
            init_from_centerline(reference_centerline_xy, mask, name="reference", config=config)
        )
    if names is None or "skeleton_longest_path" in names:
        skeleton = init_from_skeleton(mask, config=config)
        if skeleton is not None:
            starts.append(skeleton)
    for curvature in config.moment_arc_curvatures:
        if names is not None and moments_name(curvature) not in names:
            continue
        start = init_from_moments(mask, curvature=curvature, config=config)
        if start is not None:
            starts.append(start)
    return starts


def reverse_initialization(
    start: Initialization, *, config: MaskFitConfig = MaskFitConfig()
) -> Initialization:
    """The same starting body traversed from the other end.

    The clamped uniform B-spline bases are mirror-symmetric, so the width
    correction reverses coefficient-wise; the centerline is re-encoded.
    """

    curve = decode_centerline(start.latent, config.coefficients)[::-1]
    latent = encode_centerline(curve, config.coefficients)
    shape = None if start.width_shape is None else np.asarray(start.width_shape, dtype=np.float64)[::-1].copy()
    return Initialization(f"{start.name}_reversed", latent, start.width_px, shape)


def _border_pixels(mask: BoolArray) -> NDArray[np.float64]:
    """(x, y) of the mask pixels on the image border (two pixels deep): where the body leaves the camera."""

    edge = np.zeros_like(mask)
    edge[:2] = edge[-2:] = True
    edge[:, :2] = edge[:, -2:] = True
    yy, xx = np.nonzero(mask & edge)
    return np.column_stack((xx, yy)).astype(np.float64)


def _off_camera(
    end: NDArray[np.float64], inner: NDArray[np.float64], border_xy: NDArray[np.float64], extra: float, border_margin: float,
) -> list[NDArray[np.float64]]:
    """Points continuing a body ``extra`` px past ``end`` toward where it leaves the camera.

    Head for the border pixels nearest this end, then keep going straight; a
    skeleton's last segment inside a wide exit blob is not a reliable
    direction.
    """

    distance = np.linalg.norm(border_xy - end, axis=1)
    exit_xy = border_xy[distance <= distance.min() + 0.5 * border_margin].mean(0)
    to_exit = exit_xy - end
    reach = float(np.linalg.norm(to_exit))
    if reach < 2.0:
        direction = end - inner
        direction /= max(float(np.linalg.norm(direction)), 1e-6)
        return [(end + direction * extra)[None, :]]
    direction = to_exit / reach
    if reach >= extra:
        return [(end + direction * extra)[None, :]]
    return [exit_xy[None, :], (exit_xy + direction * (extra - reach))[None, :]]


def extend_start_to_length(
    start: Initialization,
    mask: NDArray[np.generic],
    target_length_px: float,
    *,
    border_margin: float = 80.0,
    config: MaskFitConfig = MaskFitConfig(),
) -> Initialization:
    """Lengthen a start to the prior length, straight out past the camera edge.

    A start built from the mask is as long as the visible body.  Mask pixels
    on the image border mark where the body leaves the camera; an end of the
    start within ``border_margin`` pixels of such pixels is cut off, so the
    missing length is added there along the end tangent (split between both
    ends if both are cut).  Skeleton ends stop well inside a body that exits
    through a wide cross-section, hence the generous margin.  A start whose
    ends are both inside the image is returned unchanged: its length is the
    mask's, and the fit decides.
    """

    binary = np.asarray(mask, dtype=bool)
    curve = decode_centerline(start.latent, config.coefficients)
    length = float(np.linalg.norm(np.diff(curve, axis=0), axis=1).sum())
    missing = float(target_length_px) - length
    if missing <= 1.0:
        return start
    border_xy = _border_pixels(binary)
    if not len(border_xy):
        return start

    def at_border(point: NDArray[np.float64]) -> bool:
        return bool(np.linalg.norm(border_xy - point, axis=1).min() <= border_margin)

    ends = [at_border(curve[0]), at_border(curve[-1])]
    if all(ends):
        # Both ends near border pixels: give the length to the nearer one
        # unless the border pixels split into two far-apart groups.
        d0 = np.linalg.norm(border_xy - curve[0], axis=1)
        d1 = np.linalg.norm(border_xy - curve[-1], axis=1)
        near0, near1 = d0 <= border_margin, d1 <= border_margin
        if not (near0 & ~near1).any() or not (near1 & ~near0).any():
            ends = [bool(d0.min() <= d1.min()), bool(d1.min() < d0.min())]
    if not any(ends):
        return start
    share = missing / sum(ends)
    pieces = [curve]
    if ends[0]:
        pieces = _off_camera(curve[0], curve[1], border_xy, share, border_margin)[::-1] + pieces
    if ends[1]:
        pieces = pieces + _off_camera(curve[-1], curve[-2], border_xy, share, border_margin)
    extended = resample_centerline(np.vstack(pieces), config.n_points)
    return replace(start, latent=encode_centerline(extended, config.coefficients))


def _along_mask(points: FloatArray, mask: BoolArray, extra: float, width_px: float) -> FloatArray:
    """Points continuing the polyline ``points`` by ``extra`` px, along the mask's midline while it lasts.

    Each step of a quarter width turns at most 60 degrees, toward the
    deepest mask out to one width ahead (by distance to the mask edge, with
    a small cost per radian of turn), and never comes within half a width of
    the body laid so far (but its last one and a half widths): the walk
    follows the body's ridge to its end instead of running back along it.
    Where no step is on the mask, it goes straight; after one and a half
    widths off the mask (a contracted body's tip, a crossing it cannot pass)
    or once off camera it goes straight for the rest.
    """

    height, width = mask.shape
    # The walk stays within ``extra`` of the end and looks one width ahead.
    reach = int(np.ceil(extra + 2.0 * width_px))
    x, y = int(round(points[-1, 0])), int(round(points[-1, 1]))
    window = (slice(max(y - reach, 0), max(min(y + reach + 1, height), 0)), slice(max(x - reach, 0), max(min(x + reach + 1, width), 0)))
    depth = np.zeros(mask.shape, dtype=np.float64)
    if mask[window].size:
        depth[window] = ndimage.distance_transform_edt(mask[window])
    step = max(width_px / 4.0, 2.0)
    turns = np.deg2rad(np.arange(-60.0, 61.0, 10.0))
    arc = np.concatenate(([0.0], np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))))
    # The heading of the last two widths: a trace's last band points can step back and forth.
    back = np.array([np.interp(arc[-1] - 2.0 * width_px, arc, points[:, axis]) for axis in (0, 1)])
    heading = points[-1] - back
    heading /= max(float(np.linalg.norm(heading)), 1e-6)
    # The body so far at about one point per step, so the clearance test sees all of it.
    laid = list(resample_centerline(points, max(int(arc[-1] / step) + 1, 5))[:-1]) + [points[-1]]
    given = len(laid)
    walked = off_mask = 0.0
    while extra - walked > 1e-6:
        size = min(step, extra - walked)
        here = laid[-1]
        if off_mask >= 1.5 * width_px or not (0 <= here[0] < width and 0 <= here[1] < height):
            laid.append(here + heading * (extra - walked))
            break
        directions = np.stack((
            heading[0] * np.cos(turns) - heading[1] * np.sin(turns), heading[0] * np.sin(turns) + heading[1] * np.cos(turns),
        ), 1)
        candidates = here + size * directions
        # Depth along each direction out to one width ahead: one step alone cannot see a bend coming.
        ahead = here + step * np.arange(1, 5)[:, None, None] * directions[None]
        col, row = np.round(ahead[..., 0]).astype(int), np.round(ahead[..., 1]).astype(int)
        inside = (col >= 0) & (col < width) & (row >= 0) & (row < height)
        sampled = np.zeros(ahead.shape[:2])
        sampled[inside] = depth[row[inside], col[inside]]
        on = np.where(sampled[0] > 0, sampled.mean(0), 0.0)
        history = np.asarray(laid)
        along = np.concatenate(([0.0], np.cumsum(np.linalg.norm(np.diff(history, axis=0), axis=1))))
        earlier = history[along < along[-1] - 1.5 * width_px]
        if len(earlier):
            clear = np.linalg.norm(candidates[:, None, :] - earlier[None, :, :], axis=-1).min(1) >= 0.5 * width_px
        else:
            clear = np.ones(len(candidates), dtype=bool)
        valid = (on > 0) & clear
        if valid.any():
            score = np.where(valid, on - 0.15 * width_px * np.abs(turns), -np.inf)
            heading = directions[int(np.argmax(score))]
            off_mask = 0.0
        else:
            off_mask += size
        laid.append(here + heading * size)
        walked += size
    return np.asarray(laid[given:])


def lay_centerline(
    points: NDArray[np.generic], mask: NDArray[np.generic], length_px: float, width_px: float, *, border_margin: float = 80.0,
) -> FloatArray:
    """The polyline ``points`` from its first point, exactly ``length_px`` long along it.

    A longer one is cut where its arc length reaches ``length_px`` (the rest
    of it is not body); a shorter one continues past its last point: off
    camera as in :func:`extend_start_to_length` where that end lies within
    ``border_margin`` pixels of mask pixels on the image border, else along
    the mask's midline (:func:`_along_mask`).  The first point never moves,
    and the shape is never scaled.
    """

    curve = np.asarray(points, dtype=np.float64)
    target = float(length_px)
    arc = np.concatenate(([0.0], np.cumsum(np.linalg.norm(np.diff(curve, axis=0), axis=1))))
    if arc[-1] >= target:
        stop = int(np.searchsorted(arc, target))
        fraction = (target - arc[stop - 1]) / max(arc[stop] - arc[stop - 1], 1e-9)
        return np.vstack((curve[:stop], curve[stop - 1] + fraction * (curve[stop] - curve[stop - 1])))
    extra = target - float(arc[-1])
    binary = np.asarray(mask, dtype=bool)
    border_xy = _border_pixels(binary)
    if len(border_xy) and float(np.linalg.norm(border_xy - curve[-1], axis=1).min()) <= border_margin:
        inner = curve[int(np.clip(np.searchsorted(arc, arc[-1] - 10.0), 0, len(curve) - 1))]
        return np.vstack([curve, *_off_camera(curve[-1], inner, border_xy, extra, border_margin)])
    return np.vstack((curve, _along_mask(curve, binary, extra, width_px)))


def lay_start_to_length(
    start: Initialization,
    mask: NDArray[np.generic],
    length_px: float,
    *,
    config: MaskFitConfig = MaskFitConfig(),
) -> Initialization:
    """The start laid from its first point to exactly ``length_px`` (:func:`lay_centerline`)."""

    k = config.coefficients
    target = float(length_px)
    if abs(float(start.latent[k + 1]) - target) <= 1.0:
        return start
    curve = decode_centerline(start.latent, k)
    body = lay_centerline(curve, mask, target, start.width_px)
    laid = replace(start, latent=encode_centerline(resample_centerline(body, config.n_points), k))
    return at_length(laid, target, curve[0], config=config)


def at_length(start: Initialization, length_px: float, first_xy: NDArray[np.generic], *, config: MaskFitConfig = MaskFitConfig()) -> Initialization:
    """The start's shape at exactly ``length_px`` with its first point at ``first_xy``.

    For the few pixels a laid centerline loses to the latent's smoothing
    when it is encoded, not for changing a body's length.
    """

    k = config.coefficients
    latent = np.array(start.latent, dtype=np.float64)
    latent[k + 1] = float(length_px)
    latent[k + 2 :] += np.asarray(first_xy, dtype=np.float64) - decode_centerline(latent, k)[0]
    return replace(start, latent=latent)


# A trace crossing itself with less than this fraction of the body in between
# ties a loop smaller than a worm can close.
FOLD_SPAN = 0.25


def small_loop(centerline_xy: NDArray[np.generic], span: float = FOLD_SPAN) -> tuple[int, int] | None:
    """The points where a centerline first crosses itself with less than ``span`` of the body in between; ``None`` without such a loop."""

    curve = np.asarray(centerline_xy, dtype=np.float64)
    if not np.isfinite(curve).all():
        return None
    a, b = curve[:-1], curve[1:]
    i, j = np.triu_indices(len(a), 2)
    near = j - i <= int(span * len(a))
    i, j = i[near], j[near]

    def side(p: NDArray[np.float64], q: NDArray[np.float64], r: NDArray[np.float64]) -> NDArray[np.float64]:
        u, v = q - p, r - p
        return u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]

    hit = (side(a[i], b[i], a[j]) * side(a[i], b[i], b[j]) < 0) & (side(a[j], b[j], a[i]) * side(a[j], b[j], b[i]) < 0)
    if not hit.any():
        return None
    k = int(np.argmax(hit))
    return int(i[k]), int(j[k])


def unfold_through_exit(
    start: Initialization, mask: NDArray[np.generic], *, border_margin: float = 80.0, config: MaskFitConfig = MaskFitConfig(),
) -> Initialization | None:
    """A start whose folded end leaves the image instead: cut before its small loop, then straight out where the mask meets the border.

    The fitter keeps the whole body length, so when the worm runs out of the
    image it can wind the missing length up inside the visible body.
    Returns ``None`` without a small loop or without mask pixels on the border.
    """

    border_xy = _border_pixels(np.asarray(mask, dtype=bool))
    curve = decode_centerline(start.latent, config.coefficients)
    loop = small_loop(curve)
    if loop is None or not len(border_xy):
        return None
    flip = loop[0] + loop[1] < len(curve) - 1
    if flip:
        curve = curve[::-1]
        loop = small_loop(curve)
        if loop is None:
            return None
    # The body is already bending where the loop starts; leave from a little before it.
    kept = curve[: loop[0] + 1 - round(0.05 * len(curve))]
    if len(kept) < 3:
        return None
    total = float(np.linalg.norm(np.diff(curve, axis=0), axis=1).sum())
    extra = total - float(np.linalg.norm(np.diff(kept, axis=0), axis=1).sum())
    line = np.vstack([kept, *_off_camera(kept[-1], kept[-2], border_xy, extra, border_margin)])
    if flip:
        line = line[::-1]
    latent = encode_centerline(resample_centerline(line, config.n_points), config.coefficients)
    return replace(start, name=f"{start.name}_unfolded", latent=latent)


def redirect_start_through_exit(
    start: Initialization,
    mask: NDArray[np.generic],
    *,
    config: MaskFitConfig = MaskFitConfig(),
) -> Initialization | None:
    """Send the end of a start off camera through the point where the mask meets the border.

    For a start whose every point lies inside the image while the mask
    reaches the border, the body continues off camera but the start does
    not; the fitter then folds the tube back from the edge instead of
    leaving.  The start is cut at its point nearest the border contact and
    that end is replaced by a straight run through the contact and beyond,
    keeping the total length.  Returns ``None`` when the mask does not reach
    the border or the start already leaves the image.
    """

    binary = np.asarray(mask, dtype=bool)
    height, width = binary.shape[:2]
    edge = np.zeros_like(binary)
    edge[:2] = edge[-2:] = True
    edge[:, :2] = edge[:, -2:] = True
    yy, xx = np.nonzero(binary & edge)
    if not len(yy):
        return None
    curve = decode_centerline(start.latent, config.coefficients)
    inside = (curve[:, 0] >= 0) & (curve[:, 0] < width) & (curve[:, 1] >= 0) & (curve[:, 1] < height)
    if not inside.all():
        return None
    border_xy = np.column_stack((xx, yy)).astype(np.float64)
    exit_xy = border_xy.mean(0)
    distance = np.linalg.norm(curve - exit_xy, axis=1)
    cut = int(np.argmin(distance))
    n = len(curve)
    if cut < n // 2:
        curve = curve[::-1]
        cut = n - 1 - cut
    kept = curve[: cut + 1]
    total = float(np.linalg.norm(np.diff(curve, axis=0), axis=1).sum())
    kept_length = float(np.linalg.norm(np.diff(kept, axis=0), axis=1).sum())
    direction = exit_xy - kept[-1]
    reach = float(np.linalg.norm(direction))
    if reach < 1.0:
        direction = kept[-1] - kept[-2]
        reach = 0.0
    direction /= max(float(np.linalg.norm(direction)), 1e-6)
    remaining = max(total - kept_length, 1.0)
    pieces = [kept]
    if reach >= remaining:
        # Not enough length left to reach the border: head straight for it.
        pieces.append((kept[-1] + direction * remaining)[None, :])
    else:
        pieces.append(exit_xy[None, :])
        pieces.append((exit_xy + direction * (remaining - reach))[None, :])
    extended = resample_centerline(np.vstack(pieces), config.n_points)
    return replace(start, name=f"{start.name}_exit", latent=encode_centerline(extended, config.coefficients))


def orientation_pair(start: Initialization, *, config: MaskFitConfig = MaskFitConfig()) -> list[Initialization]:
    """The start and its reversal with the *same* width correction.

    Under an asymmetric width prior the model's tail is always at the end of
    the body, so both orientations begin at the prior's profile and the
    energy decides which physical end is the tail.
    """

    reversed_start = reverse_initialization(start, config=config)
    return [start, replace(reversed_start, width_shape=start.width_shape)]


def head_first(
    start: Initialization, head_xy: NDArray[np.generic], tail_xy: NDArray[np.generic], *, config: MaskFitConfig = MaskFitConfig()
) -> Initialization:
    """The orientation of ``start`` (of :func:`orientation_pair`) whose first and last points lie nearer ``head_xy`` and ``tail_xy``."""

    curve = decode_centerline(start.latent, config.coefficients)
    head, tail = np.asarray(head_xy, dtype=np.float64), np.asarray(tail_xy, dtype=np.float64)
    forward = np.linalg.norm(curve[0] - head) + np.linalg.norm(curve[-1] - tail)
    backward = np.linalg.norm(curve[0] - tail) + np.linalg.norm(curve[-1] - head)
    return start if forward <= backward else orientation_pair(start, config=config)[1]


def taper_asymmetry(width_profile: NDArray[np.generic], fraction: float = 0.3) -> float:
    """Mean log width over the last ``fraction`` of the body minus the first.

    Negative means the last end is the thinner one.  The tail of *C. elegans*
    tapers over a longer stretch than the head, so the sign labels the ends.
    """

    profile = np.asarray(width_profile, dtype=np.float64)
    if profile.ndim != 1 or len(profile) < 2 or not 0 < fraction <= 0.5:
        raise ValueError("width_profile must be 1-D and 0 < fraction <= 0.5")
    n = max(1, int(round(fraction * len(profile))))
    log_profile = np.log(np.clip(profile, 1e-6, None))
    return float(log_profile[-n:].mean() - log_profile[:n].mean())


def reverse_result(result: MaskFitResult, *, config: MaskFitConfig = MaskFitConfig()) -> MaskFitResult:
    """The same fit with the body traversed from the other end."""

    curve = result.centerline_xy[::-1].copy()
    return replace(
        result,
        latent=encode_centerline(curve, config.coefficients),
        centerline_xy=curve,
        width_profile=result.width_profile[::-1].copy(),
        width_shape=result.width_shape[::-1].copy(),
    )


def orient_tail_last(
    result: MaskFitResult,
    *,
    config: MaskFitConfig = MaskFitConfig(),
    fraction: float = 0.3,
    minimum_asymmetry: float = 1e-6,
) -> tuple[MaskFitResult, bool]:
    """Reverse the fit when its first end is the thinner one; returns whether it was reversed.

    A symmetric profile (correction disabled) is left as fitted: its asymmetry
    is float noise, below ``minimum_asymmetry``.
    """

    if taper_asymmetry(result.width_profile, fraction) > minimum_asymmetry:
        return reverse_result(result, config=config), True
    return result, False


def fill_narrow_holes(
    mask: NDArray[np.generic],
    radius: int,
    *,
    device: torch.device | str | None = None,
) -> tuple[BoolArray, int]:
    """Fill each enclosed hole that cannot contain a ``(2r+1)`` square, entirely.

    A hole is a component of background that the mask outlines on all sides:
    it is not 8-connected to the background outside the mask's box, so a gap
    of one pixel, diagonal ones included, leaves it open.  Segmentation
    texture holes inside the body are narrow and filled whole; the interior
    of a coiled worm holds a square somewhere and is left open whole, its
    narrow corners included.  Nothing is filled in part.  Returns the filled
    mask and the number of pixels added. Cleanup runs on the CPU; ``device``
    is retained for compatibility with fit callers.
    """

    binary = np.asarray(mask, dtype=bool)
    if binary.ndim != 2:
        raise ValueError("mask must be two-dimensional")
    if radius < 0:
        raise ValueError("radius must be non-negative")
    if radius == 0 or not binary.any():
        return binary.copy(), 0
    # Inputs and outputs are NumPy arrays even when the fit runs on CUDA.
    yy, xx = np.nonzero(binary)
    height, width = binary.shape
    y0, y1 = max(0, int(yy.min()) - 1), min(height, int(yy.max()) + 2)
    x0, x1 = max(0, int(xx.min()) - 1), min(width, int(xx.max()) + 2)
    labels, count = ndimage.label(~binary[y0:y1, x0:x1], structure=np.ones((3, 3), dtype=bool))
    # Background on the box's edge reaches the outside; what it connects to is not a hole.
    outside = np.unique(np.concatenate([labels[0], labels[-1], labels[:, 0], labels[:, -1]]))
    enclosed = (labels > 0) & ~np.isin(labels, outside)
    if not enclosed.any():
        return binary.copy(), 0
    # A square of enclosed pixels is 8-connected, so it lies in one hole; that hole stays open.
    fits = ndimage.minimum_filter(enclosed, size=2 * radius + 1, mode="constant", cval=0)
    addition = enclosed & ~np.isin(labels, np.unique(labels[fits]))
    filled = binary.copy()
    filled[y0:y1, x0:x1] |= addition
    return filled, int(addition.sum())


def crop_window(mask: NDArray[np.generic], padding: int, multiple: int) -> CropWindow:
    """Padded bounding box whose size is a multiple of the coarsest factor."""

    binary = np.asarray(mask, dtype=bool)
    height, width = binary.shape
    # The occupied rows and columns: a twentieth of the cost of listing every pixel.
    rows, cols = np.flatnonzero(binary.any(1)), np.flatnonzero(binary.any(0))
    if not len(rows):
        raise ValueError("mask is empty")
    x0 = max(0, int(cols[0]) - padding)
    y0 = max(0, int(rows[0]) - padding)
    x1 = min(width, int(cols[-1]) + padding + 1)
    y1 = min(height, int(rows[-1]) + padding + 1)
    # Grow toward the origin if the far side is clipped, then trim to a multiple.
    span_x = x1 - x0
    span_y = y1 - y0
    span_x -= span_x % multiple
    span_y -= span_y % multiple
    if span_x < multiple or span_y < multiple:
        raise ValueError("mask crop is smaller than the coarsest downsample factor")
    return CropWindow(x0, x0 + span_x, y0, y0 + span_y, height, width)


def signed_edge_distance(mask: Tensor, *, chunk_pixels: int = 4096) -> Tensor:
    """Signed distance to the edge halfway between inside and outside pixels.

    Positive inside.  A pixel adjacent to the edge reads ``0.5``, so a soft
    target ``sigmoid(distance / softness)`` crosses one half exactly where the
    renderer's tube boundary does. Exact Euclidean transforms measure distance
    to the opposite class in linear time. ``chunk_pixels`` is retained for API
    compatibility; no pairwise distance chunks are allocated.
    """

    values = mask.to(dtype=torch.bool)
    if values.ndim != 2:
        raise ValueError("mask must have shape [H,W]")
    binary = values.cpu().numpy()
    if not binary.any() or binary.all():
        raise ValueError("mask must contain foreground and background")
    # The closest opposite-class pixel is necessarily on its boundary, so
    # Euclidean distance transforms give the same distances as the pairwise
    # boundary search in linear time and without pixel-by-edge matrices.
    # Targets are static: one host transfer also avoids large CUDA workspaces.
    inside = ndimage.distance_transform_edt(binary)
    outside = ndimage.distance_transform_edt(~binary)
    distance = np.where(binary, inside - 0.5, 0.5 - outside).astype(np.float32)
    return torch.from_numpy(distance).to(device=values.device)


def _downsample(values: Tensor, factor: int) -> Tensor:
    if factor == 1:
        return values
    height, width = values.shape[-2:]
    return values.reshape(height // factor, factor, width // factor, factor).mean((1, 3))


class _MaskFitState(nn.Module):
    def __init__(self, starts: Sequence[Initialization], config: MaskFitConfig, device: torch.device):
        super().__init__()
        latents = torch.as_tensor(np.stack([s.latent for s in starts]), dtype=torch.float32, device=device)
        widths = torch.as_tensor([s.width_px for s in starts], dtype=torch.float32, device=device)
        k = config.coefficients
        self.shape = nn.Parameter(latents[:, :k].clone())
        self.rotation = nn.Parameter(latents[:, k].clone())
        self.log_length = nn.Parameter(latents[:, k + 1].clamp_min(1.0).log(), requires_grad=not config.length_fixed)
        self.centroid = nn.Parameter(latents[:, k + 2 :].clone())
        self.log_width = nn.Parameter(widths.clamp_min(1.0).log())
        kw = config.width_coefficients
        if kw < 0 or 0 < kw < 4:
            raise ValueError("width_coefficients must be 0 or at least 4")
        shapes = np.zeros((len(starts), kw), dtype=np.float64)
        for index, start in enumerate(starts):
            if start.width_shape is not None:
                values = np.asarray(start.width_shape, dtype=np.float64)
                if values.shape != (kw,):
                    raise ValueError(f"width_shape of start {index} must have shape [{kw}]")
                shapes[index] = values
        self.width_shape = nn.Parameter(torch.as_tensor(shapes, dtype=torch.float32, device=device))
        self.register_buffer(
            "basis",
            torch.as_tensor(cubic_bspline_basis(config.n_points - 1, k), dtype=torch.float32, device=device),
        )
        width_basis = cubic_bspline_basis(config.n_points, kw) if kw else np.zeros((config.n_points, 0))
        self.register_buffer("width_basis", torch.as_tensor(width_basis, dtype=torch.float32, device=device))
        mean = np.zeros(kw, dtype=np.float64)
        if config.width_shape_prior_mean is not None:
            mean = np.asarray(config.width_shape_prior_mean, dtype=np.float64)
            if mean.shape != (kw,):
                raise ValueError(f"width_shape_prior_mean must have shape [{kw}]")
        self.register_buffer("width_shape_mean", torch.as_tensor(mean, dtype=torch.float32, device=device))
        self.config = config

    def parameter_snapshot(self) -> list[Tensor]:
        return [parameter.detach().clone() for parameter in self.parameters()]

    def restore_rows(self, snapshot: Sequence[Tensor], rows: Tensor) -> None:
        with torch.no_grad():
            for parameter, saved in zip(self.parameters(), snapshot, strict=True):
                parameter[rows] = saved[rows]

    def latent(self) -> Tensor:
        return torch.cat(
            (self.shape, self.rotation[:, None], self.log_length.exp()[:, None], self.centroid), dim=1
        )

    def centerline(self) -> Tensor:
        return decode_centerline_torch(self.latent(), self.basis, self.config.coefficients)

    def log_width_correction(self) -> Tensor:
        """Mean-centered log correction per body position, ``[B, n_points]``."""

        if self.width_shape.shape[1] == 0:
            return torch.zeros(
                (len(self.width_shape), self.config.n_points), dtype=torch.float32, device=self.width_shape.device
            )
        correction = self.width_shape @ self.width_basis.T
        return correction - correction.mean(1, keepdim=True)

    def diameter(self, template: Tensor) -> Tensor:
        """Full width along the body: scale times template times the correction."""

        return (self.log_width[:, None] + self.log_width_correction()).exp() * template[None, :]

    def optimizer(self, capturable: bool = False) -> torch.optim.Optimizer:
        """Adam over the parameter groups; ``capturable`` (CUDA) is the fused form a CUDA graph can record."""

        c = self.config
        groups = [
            {"params": [self.centroid], "lr": c.translation_lr},
            {"params": [self.rotation], "lr": c.rotation_lr},
            {"params": [self.shape], "lr": c.shape_lr},
            {"params": [self.log_width], "lr": c.log_width_lr},
        ]
        if not c.length_fixed:
            groups.append({"params": [self.log_length], "lr": c.log_length_lr})
        if self.width_shape.shape[1]:
            groups.append({"params": [self.width_shape], "lr": c.width_shape_lr})
        return torch.optim.Adam(groups, fused=capturable or None, capturable=capturable)

    def width_prior(self) -> Tensor:
        """Gaussian pull of the width correction toward its prior mean."""

        if self.width_shape.shape[1] == 0:
            return torch.zeros(len(self.width_shape), dtype=torch.float32, device=self.width_shape.device)
        return self.config.width_shape_prior * (self.width_shape - self.width_shape_mean[None, :]).square().sum(1)

    def size_regularization(self) -> Tensor:
        """Hard bounds (when set) and Gaussian priors (when set) on length and width scale."""

        c = self.config
        length = self.log_length.exp()
        width = self.log_width.exp()
        total = torch.zeros_like(length)
        if c.length_bounds_px is not None:
            low, high = c.length_bounds_px
            total = total + c.bound_weight * ((low - length).clamp_min(0).square() + (length - high).clamp_min(0).square())
        if c.width_bounds_px is not None:
            wlow, whigh = c.width_bounds_px
            total = total + c.bound_weight * ((wlow - width).clamp_min(0).square() + (width - whigh).clamp_min(0).square())
        if c.length_prior_px is not None:
            deviation = (self.log_length - math.log(c.length_prior_px)) / c.length_prior_log_sigma
            total = total + c.prior_weight * deviation.square()
        if c.width_prior_px is not None:
            deviation = (self.log_width - math.log(c.width_prior_px)) / c.width_prior_log_sigma
            total = total + c.prior_weight * deviation.square()
        return total

    def regularization(self, centerline: Tensor, crop: CropWindow) -> Tensor:
        c = self.config
        smooth = c.shape_smoothness * (self.shape[:, 1:] - self.shape[:, :-1]).square().mean(1)
        length = self.log_length.exp()
        x, y = centerline.unbind(-1)
        escape = torch.zeros_like(x)
        # Only crop edges strictly inside the image constrain the body; a crop
        # edge that coincides with the camera edge is a censoring boundary,
        # and a point past the camera edge is censored altogether.
        if crop.x0 > 0:
            escape = escape + (crop.x0 - x).clamp_min(0).square()
        if crop.x1 < crop.image_width:
            escape = escape + (x - (crop.x1 - 1)).clamp_min(0).square()
        if crop.y0 > 0:
            escape = escape + (crop.y0 - y).clamp_min(0).square()
        if crop.y1 < crop.image_height:
            escape = escape + (y - (crop.y1 - 1)).clamp_min(0).square()
        inside_camera = ((x >= 0) & (x < crop.image_width) & (y >= 0) & (y < crop.image_height)).to(x.dtype)
        escape = (escape * inside_camera).mean(1)
        bend = bend_penalty(centerline, self.log_length.exp(), self.log_width.exp(), c)
        return smooth + self.size_regularization() + c.crop_escape_weight * escape + self.width_prior() + bend


def render_tube_segments(
    centerline_xy: Tensor,
    diameter: Tensor,
    image_height: int,
    image_width: int,
    *,
    edge_softness: float = 0.8,
    pixel_origin_xy: tuple[int, int] = (0, 0),
) -> Tensor:
    """Soft tube occupancy from distance to the centerline *polyline*.

    Disks at the centerline samples (an earlier renderer) make occupancy
    between samples depend on sample spacing, so lengthening the body shrinks
    the rendered tube everywhere and the length gradient carries a consistent
    shortening bias.  Distance to the polyline segments removes that bias. Diameter is interpolated along each
    segment, and occupancy is their union. A narrow nose or tail can therefore
    touch or overlap the wider body without cutting into its silhouette.
    Shapes: ``[B,N,2]`` points, ``[B,N]`` diameters. ``pixel_origin_xy``
    renders a subwindow in the original coordinate system without rounding
    the centerline again when translating it to a smaller raster.
    """

    if centerline_xy.ndim != 3 or centerline_xy.shape[-1] != 2 or centerline_xy.shape[1] < 2:
        raise ValueError("centerline_xy must have shape [B,N>=2,2]")
    if diameter.shape != centerline_xy.shape[:2]:
        raise ValueError("diameter must have shape [B,N]")
    if image_height <= 0 or image_width <= 0 or edge_softness <= 0:
        raise ValueError("positive image dimensions and edge_softness are required")
    dtype, device = centerline_xy.dtype, centerline_xy.device
    yy, xx = torch.meshgrid(
        torch.arange(image_height, dtype=dtype, device=device) + pixel_origin_xy[1],
        torch.arange(image_width, dtype=dtype, device=device) + pixel_origin_xy[0],
        indexing="ij",
    )
    if centerline_xy.is_cuda:
        # Keep the established vector form on CUDA. With the scalar form,
        # compiled amax backward can produce non-finite gradients on ordinary
        # worm geometry even when occupancy and eager gradients are finite.
        pixels = torch.stack((xx, yy), -1).reshape(1, -1, 1, 2)
        start = centerline_xy[:, None, :-1, :]
        segment = (centerline_xy[:, 1:, :] - centerline_xy[:, :-1, :])[:, None, :, :]
        segment_length_sq = segment.square().sum(-1).clamp_min(1e-6)
        to_pixel = pixels - start
        t = ((to_pixel * segment).sum(-1) / segment_length_sq).clamp(0.0, 1.0)
        closest = start + t[..., None] * segment
        distance_sq = (pixels - closest).square().sum(-1)
    else:
        # Separate CPU coordinates avoid the huge trailing size-two dimension
        # in eager autograd's allocations and reductions.
        pixel_x, pixel_y = xx.reshape(1, -1, 1), yy.reshape(1, -1, 1)
        start_x = centerline_xy[:, None, :-1, 0]
        start_y = centerline_xy[:, None, :-1, 1]
        segment_x = centerline_xy[:, None, 1:, 0] - start_x
        segment_y = centerline_xy[:, None, 1:, 1] - start_y
        segment_length_sq = (segment_x.square() + segment_y.square()).clamp_min(1e-6)
        t = (((pixel_x - start_x) * segment_x + (pixel_y - start_y) * segment_y) / segment_length_sq).clamp(0.0, 1.0)
        distance_sq = (pixel_x - (start_x + t * segment_x)).square() + (pixel_y - (start_y + t * segment_y)).square()
    local_diameter = (1.0 - t) * diameter[:, None, :-1] + t * diameter[:, None, 1:]
    distance = torch.sqrt(distance_sq + torch.finfo(dtype).eps)
    # Union the tube surfaces, not the centerline distances: the nearest
    # centerline may be a thin tip beside a wider segment covering this pixel.
    signed_coverage = (0.5 * local_diameter - distance).amax(-1)
    mask = torch.sigmoid(signed_coverage / edge_softness)
    return mask.reshape(centerline_xy.shape[0], image_height, image_width)


def _render_in_crop(
    centerline: Tensor, width_profile: Tensor, crop: CropWindow, factor: int, softness: float
) -> Tensor:
    offset = torch.tensor([crop.x0, crop.y0], dtype=centerline.dtype, device=centerline.device)
    local = (centerline - offset + 0.5) / factor - 0.5
    return render_tube_segments(
        local,
        width_profile / factor,
        crop.height // factor,
        crop.width // factor,
        edge_softness=softness,
    )


def bend_penalty(centerline: Tensor, length: Tensor, width: Tensor, config: MaskFitConfig) -> Tensor:
    """Penalty for bending tighter than ``config.min_bend_radius_widths`` body widths, per row.

    ``centerline`` is ``[B, N, 2]``, ``length`` and ``width`` are ``[B]``.  The
    curvature of segment i is the turning angle between segments i and i+1
    over the segment length; the excess over the limit 1 / (radius) is
    squared and summed.
    """

    if config.bend_weight <= 0 or config.min_bend_radius_widths <= 0:
        return torch.zeros(centerline.shape[0], dtype=centerline.dtype, device=centerline.device)
    step = centerline[:, 1:] - centerline[:, :-1]
    angle = torch.atan2(step[..., 1], step[..., 0])
    turn = angle[:, 1:] - angle[:, :-1]
    turn = torch.atan2(torch.sin(turn), torch.cos(turn))  # wrap to (-pi, pi]
    segment = length / (centerline.shape[1] - 1)
    curvature = turn.abs() / segment[:, None].clamp_min(1e-6)
    limit = 1.0 / (config.min_bend_radius_widths * width.clamp_min(1e-6))
    excess = (curvature / limit[:, None] - 1.0).clamp_min(0.0)
    return config.bend_weight * excess.square().sum(1)


def separation_penalty(
    centerline: Tensor, diameter: Tensor, config: MaskFitConfig, reference: Tensor | None = None, reach: int | None = None,
) -> Tensor:
    """Penalty for parts of the body far apart along it sitting inside each other, per row.

    ``centerline`` is ``[B, N, 2]`` and ``diameter`` ``[B, N]``.  Point pairs
    more than ``config.separation_arc_widths`` median diameters apart in arc
    length pay the squared shortfall of their distance below
    ``config.separation_fraction`` times the sum of their radii, in units of
    the median diameter, summed over pairs and divided by the point count.
    With ``reference`` (``[B, N, 2]``), pairs that the reference places
    within half that distance of each other are a deliberate crossing, and
    they and every pair within one median diameter of them along both runs
    pay nothing.  That neighbourhood spans ``reach`` points each way;
    without it the reach comes from the pose itself (a median diameter in
    median point spacings), which reads it back to the host.
    """

    if config.separation_weight <= 0:
        return torch.zeros(centerline.shape[0], dtype=centerline.dtype, device=centerline.device)
    step = (centerline[:, 1:] - centerline[:, :-1]).norm(dim=-1)
    arc = torch.cat((torch.zeros_like(step[:, :1]), step.cumsum(1)), dim=1)
    scale = diameter.median(dim=1).values.clamp_min(1e-6)
    far = (arc[:, :, None] - arc[:, None, :]).abs() > config.separation_arc_widths * scale[:, None, None]
    needed = config.separation_fraction * 0.5 * (diameter[:, :, None] + diameter[:, None, :])
    distance = (centerline[:, :, None, :] - centerline[:, None, :, :]).square().sum(-1).add(1e-9).sqrt()
    if reference is not None:
        crossed = (reference[:, :, None, :] - reference[:, None, :, :]).norm(dim=-1) < 0.5 * needed
        # A crossing exempts its neighbourhood too: pairs within one body width
        # along both runs, which approach each other just before and after it.
        if reach is None:
            reach = crossing_reach(centerline, diameter)
        if reach > 0:
            crossed = F.max_pool2d(crossed[:, None].to(centerline.dtype), 2 * reach + 1, stride=1, padding=reach)[:, 0] > 0
        far = far & ~crossed
    shortfall = ((needed - distance) / scale[:, None, None]).clamp_min(0.0) * far
    return config.separation_weight * shortfall.square().sum((1, 2)) / centerline.shape[1]


def crossing_reach(centerline: Tensor, diameter: Tensor) -> int:
    """Points along the body in one median diameter, the most of any row (:func:`separation_penalty`)."""

    step = (centerline[:, 1:] - centerline[:, :-1]).norm(dim=-1)
    scale = diameter.median(dim=1).values.clamp_min(1e-6)
    return int(torch.ceil((scale / step.median(dim=1).values.clamp_min(1e-6)).max()).item())


def max_bend_widths(centerline_xy: NDArray[np.generic], width_px: float) -> float:
    """Tightest bend of a stored centerline as width over radius of curvature (1 = radius of one width)."""

    points = np.asarray(centerline_xy, dtype=np.float64)
    if len(points) < 3:
        return 0.0
    step = np.diff(points, axis=0)
    angle = np.arctan2(step[:, 1], step[:, 0])
    turn = np.angle(np.exp(1j * np.diff(angle)))
    segment = np.linalg.norm(step, axis=1)
    curvature = np.abs(turn) / np.maximum(0.5 * (segment[1:] + segment[:-1]), 1e-6)
    return float(curvature.max() * width_px)


def hard_coverage(prediction: NDArray[np.generic], target: NDArray[np.generic]) -> float:
    """Fraction of the rendered tube that lies on the mask; unlike IoU it ignores mask the tube does not claim."""

    predicted = np.asarray(prediction, dtype=bool)
    area = int(predicted.sum())
    if area == 0:
        return 0.0
    return float(np.logical_and(predicted, np.asarray(target, dtype=bool)).sum()) / area


def hard_iou(prediction: NDArray[np.generic], target: NDArray[np.generic]) -> float:
    a = np.asarray(prediction, dtype=bool)
    b = np.asarray(target, dtype=bool)
    union = int(np.logical_or(a, b).sum())
    return float(np.logical_and(a, b).sum()) / union if union else 0.0


def fit_mask(
    mask: NDArray[np.generic],
    initializations: Sequence[Initialization],
    *,
    width_template: NDArray[np.generic] | None = None,
    config: MaskFitConfig = MaskFitConfig(),
    device: torch.device | str | None = None,
    extra_masks: dict[str, NDArray[np.generic]] | None = None,
) -> MaskFitResult:
    """Optimize every initialization jointly and return the best final fit."""

    binary = np.asarray(mask, dtype=bool)
    if binary.ndim != 2 or not binary.any():
        raise ValueError("mask must be a non-empty 2-D boolean image")
    if not initializations:
        raise ValueError("at least one initialization is required")
    if not (
        len(config.stage_downsample) == len(config.stage_steps) == len(config.stage_lr_scale)
    ):
        raise ValueError("stage_downsample, stage_steps, and stage_lr_scale must align")
    if not 0 < config.within_stage_decay <= 1:
        raise ValueError("within_stage_decay must lie in (0, 1]")
    resolved_device = torch.device(
        device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    template = (
        default_width_template(config.n_points)
        if width_template is None
        else np.asarray(width_template, dtype=np.float64)
    )
    if template.shape != (config.n_points,) or np.any(template <= 0):
        raise ValueError("width_template must be positive with shape [n_points]")
    template_t = torch.as_tensor(template, dtype=torch.float32, device=resolved_device)

    crop = crop_window(binary, config.crop_padding, max(config.stage_downsample))
    local_mask = binary[crop.y0 : crop.y1, crop.x0 : crop.x1]
    # The renderer produces a sigmoid of distance at ``edge_softness`` pixels of
    # the stage raster. Blurring the observed mask with the same sigmoid of
    # its signed distance keeps the optimum consistent across stages; a hard
    # target would bias a coarse stage toward a shorter, wider tube. Compute
    # from the original CPU mask and transfer only the completed distance map.
    if local_mask.all():
        signed_distance = torch.full(
            local_mask.shape, float("inf"), dtype=torch.float32, device=resolved_device
        )
    else:
        signed_distance = signed_edge_distance(torch.from_numpy(local_mask)).to(device=resolved_device)

    def stage_target(factor: int) -> Tensor:
        soft = torch.sigmoid(signed_distance / (config.edge_softness * factor))
        return _downsample(soft, factor)
    state = _MaskFitState(initializations, config, resolved_device)
    optimizer = state.optimizer()
    base_rates = [group["lr"] for group in optimizer.param_groups]
    history: list[list[float]] = []

    def energy(factor: int) -> tuple[Tensor, Tensor]:
        centerline = state.centerline()
        width = state.diameter(template_t)
        rendered = _render_in_crop(centerline, width, crop, factor, config.edge_softness)
        dice = soft_dice_energy(rendered, stage_target(factor))
        return dice, dice + state.regularization(centerline, crop)

    with torch.no_grad():
        initial_dice, _ = energy(1)
    best_loss = torch.full((len(initializations),), float("inf"), device=resolved_device)
    best_snapshot = state.parameter_snapshot()
    for factor, steps, scale in zip(
        config.stage_downsample, config.stage_steps, config.stage_lr_scale, strict=True
    ):
        for step in range(steps):
            progress = step / max(steps - 1, 1)
            decay = 1.0 + (config.within_stage_decay - 1.0) * progress
            for group, base in zip(optimizer.param_groups, base_rates, strict=True):
                group["lr"] = base * scale * decay
            optimizer.zero_grad(set_to_none=True)
            dice, loss = energy(factor)
            total = loss.sum()
            if not bool(torch.isfinite(total)):
                raise RuntimeError("non-finite mask-fit energy")
            if factor == 1:
                improved = loss.detach() < best_loss
                if bool(improved.any()):
                    rows = torch.nonzero(improved, as_tuple=False).squeeze(1)
                    current = state.parameter_snapshot()
                    for kept, now in zip(best_snapshot, current, strict=True):
                        kept[rows] = now[rows]
                    best_loss = torch.where(improved, loss.detach(), best_loss)
            total.backward()
            optimizer.step()
            history.append([float(v) for v in dice.detach().cpu()])
    if bool(torch.isfinite(best_loss).any()):
        rows = torch.nonzero(torch.isfinite(best_loss), as_tuple=False).squeeze(1)
        state.restore_rows(best_snapshot, rows)

    with torch.no_grad():
        final_dice, final_loss = energy(1)
        centerline = state.centerline()
        width_scale = state.log_width.exp()
        width = state.diameter(template_t)
        rendered = _render_in_crop(centerline, width, crop, 1, config.edge_softness)
        hard = (rendered >= config.hard_threshold).cpu().numpy()
        target_np = binary[crop.y0 : crop.y1, crop.x0 : crop.x1]
        # Initial hard IoU for the record: render the starting states once more.
        start_state = _MaskFitState(initializations, config, resolved_device)
        start_width = start_state.diameter(template_t)
        start_hard = (
            _render_in_crop(start_state.centerline(), start_width, crop, 1, config.edge_softness)
            >= config.hard_threshold
        ).cpu().numpy()

    records = []
    for index, start in enumerate(initializations):
        records.append(
            {
                "name": start.name,
                "initial_soft_dice_energy": float(initial_dice[index]),
                "final_soft_dice_energy": float(final_dice[index]),
                "final_energy": float(final_loss[index]),
                "initial_iou": hard_iou(start_hard[index], target_np),
                "final_iou": hard_iou(hard[index], target_np),
                "final_coverage": hard_coverage(hard[index], target_np),
            }
        )
    # Winner by total energy: overlap plus priors.
    best = int(torch.argmin(final_loss))
    best_centerline = centerline[best].cpu().numpy().astype(np.float64)
    in_fov = int(
        np.sum(
            (best_centerline[:, 0] >= 0)
            & (best_centerline[:, 0] < crop.image_width)
            & (best_centerline[:, 1] >= 0)
            & (best_centerline[:, 1] < crop.image_height)
        )
    )
    extra: dict[str, float] = {}
    for name, other in (extra_masks or {}).items():
        other_crop = np.asarray(other, dtype=bool)[crop.y0 : crop.y1, crop.x0 : crop.x1]
        extra[name] = hard_iou(hard[best], other_crop)
    return MaskFitResult(
        best_index=best,
        initializations=list(initializations),
        records=records,
        latent=state.latent()[best].detach().cpu().numpy().astype(np.float64),
        width_px=float(width_scale[best]),
        width_profile=(width[best]).cpu().numpy().astype(np.float64),
        centerline_xy=best_centerline,
        crop=crop,
        rendered_hard_mask=hard[best],
        energy_history=np.asarray(history, dtype=np.float64),
        points_in_fov=in_fov,
        body_length_px=float(np.linalg.norm(np.diff(best_centerline, axis=0), axis=1).sum()),
        extra_iou=extra,
        width_shape=state.width_shape[best].detach().cpu().numpy().astype(np.float64),
    )
