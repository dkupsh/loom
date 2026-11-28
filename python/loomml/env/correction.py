"""Gymnasium surface over one native correction environment instance.

Observation members are zero-copy, read-only views over the native
instance's buffers. They stay valid until the next ``step`` or ``reset``;
a consumer that retains an observation copies every member first.

The native instance owns all episode state, including the episode-keyed root
draw stream. ``reset`` accepts a framework seed for compatibility; it neither
draws nor creates state, since roots are drawn by episode identifier.
"""

import gymnasium as gym
import numpy as np

from loomml._core import correction as core

#: Reset option naming an admitted root of the instance's split.
START_ROOT = "root_sha256"

#: Reset ``info``: the file SHA-256 identifying the root's manifest row.
ROOT_SHA256 = "root_sha256"

#: Per-step ``info`` members.
PROBE_OUTCOME = "probe_outcome"
RESOLUTION = "resolution"
ENERGY_DIFFERENCE_SIGN = "energy_difference_sign"
ENDING = "ending"
HANDOFF = "handoff"

#: Terminal ``info`` members.
OBJECTIVE = "objective"
VIOLATIONS = "violations"
QUALITY_TARGET = "quality_target"
QUALITY_TARGET_PRESENT = "quality_target_present"

ACTION_SPACE = gym.spaces.Box(0, np.iinfo(np.int32).max, (2,), np.int32)


def _member_space(dtype, length):
    dtype = np.dtype(dtype)
    if length is not None:
        return gym.spaces.Box(-np.inf, np.inf, (length,), dtype)
    bounds = np.iinfo(dtype)
    element = gym.spaces.Box(
        np.array(bounds.min, dtype), np.array(bounds.max, dtype), (), dtype
    )
    return gym.spaces.Sequence(element, stack=True)


OBSERVATION_SPACE = gym.spaces.Dict(
    {
        name: _member_space(dtype, length)
        for name, dtype, length in core.OBSERVATION_MEMBERS
    }
)


def _precondition(message):
    error = core.PreconditionError(message)
    error.reason = core.Failure.PRECONDITION
    error.owner = None
    return error


#: NumPy's own integer scalar types; durations, booleans and subclasses,
#: which may present another value than they hold, are not ordinals.
_NUMPY_INTEGERS = tuple(np.dtype(code).type for code in np.typecodes["AllInteger"])


def _is_type(value, types):
    """Exact type identity; a metaclass cannot intercept an identity test."""
    actual = type(value)
    return any(actual is candidate for candidate in types)


def _ordinal(value):
    """The exact value of an integer ordinal, or None for anything else."""
    if type(value) is int:
        return value
    if _is_type(value, _NUMPY_INTEGERS):
        return value.item()
    return None


def _action_ordinals(action):
    """An action is a plain ndarray of a NumPy integer type with shape (2,),
    or a plain list or tuple of two integers; their exact values reach the
    native step, which refuses ordinals outside the current support."""
    if type(action) is np.ndarray:
        dtype = action.dtype.type
        if action.shape == ACTION_SPACE.shape and any(
            dtype is candidate for candidate in _NUMPY_INTEGERS
        ):
            return tuple(action.tolist())
    elif _is_type(action, (list, tuple)) and len(action) == 2:
        # Exact built-in sequences: their length and items are the stored
        # pair, never an overridden view of it.
        ordinals = (_ordinal(action[0]), _ordinal(action[1]))
        if None not in ordinals:
            return ordinals
    raise _precondition("a correction action is two integer ordinals")


def _step_info(native):
    info = {
        PROBE_OUTCOME: native.outcome,
        RESOLUTION: native.resolution,
        ENERGY_DIFFERENCE_SIGN: native.energy_difference_sign,
        ENDING: native.ending,
        HANDOFF: native.handoff,
    }
    terminal = native.terminal
    if terminal is not None:
        quality = terminal.quality_target
        info[OBJECTIVE] = tuple(terminal.objective)
        info[VIOLATIONS] = tuple(terminal.violations)
        info[QUALITY_TARGET] = 0.0 if quality is None else quality
        info[QUALITY_TARGET_PRESENT] = quality is not None
    return info


class CorrectionEnv(gym.Env):
    """One native correction environment, owned by the creating thread."""

    observation_space = OBSERVATION_SPACE
    action_space = ACTION_SPACE

    def __init__(self, environment):
        if not isinstance(environment, core.Environment):
            raise _precondition("CorrectionEnv wraps a native correction environment")
        self._environment = environment

    @property
    def np_random(self):
        raise _precondition("a correction environment has no Python generator")

    @np_random.setter
    def np_random(self, value):
        raise _precondition("a correction environment has no Python generator")

    @property
    def np_random_seed(self):
        raise _precondition("a correction environment has no Python generator")

    def reset(self, *, seed=None, options=None):
        if seed is not None and _ordinal(seed) is None:
            raise _precondition("a reset seed is an integer")
        # A plain dict of str keys: reading it runs no caller code, so the
        # options are validated in full before the native reset.
        if options is None:
            options = {}
        elif type(options) is not dict or any(type(key) is not str for key in options):
            raise _precondition("correction reset options are a dict of str keys")
        options = dict(options)
        root = None
        if START_ROOT in options:
            root = options.pop(START_ROOT)
            if type(root) is not bytes:
                raise _precondition("a start override is a root file SHA-256")
        if options:
            raise _precondition(f"unknown correction reset options: {sorted(options)}")
        observation, root_sha256 = self._environment.reset(root)
        return observation, {ROOT_SHA256: root_sha256}

    def candidate_set(self, anchor):
        """The native candidate rows, features, context states and support
        mask of one anchor in the current observation, as owned arrays."""
        ordinal = _ordinal(anchor)
        if ordinal is None:
            raise _precondition("a candidate set names an integer anchor")
        return self._environment.candidate_set(ordinal)

    def step(self, action):
        anchor, value = _action_ordinals(action)
        observation, reward, terminated, truncated, native = self._environment.step(
            anchor, value
        )
        return observation, reward, terminated, truncated, _step_info(native)
