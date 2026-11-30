"""Report terminal correction outcomes to the driver-owned cursor service."""

from weakref import proxy

from ray.rllib.callbacks.callbacks import RLlibCallback
from ray.rllib.utils.checkpoints import Checkpointable

from loomml._core import correction as native
from loomml.env.correction import ENDING, HANDOFF, ROOT_SHA256

from .curriculum import CurriculumStage
from .curriculum_gate import CurriculumGate
from .sampling import parse_sampling_identity, require_matching_sampling_identity


COMPONENT_CURRICULUM = "correction_curriculum"
EPISODE_CURRICULUM_STAGE = "correction_curriculum_stage"


class CorrectionCurriculumState(Checkpointable):
    """The seal-bound checkpoint view of the ordered gate."""

    def __init__(self, sampling_identity, num_slots, *, cursors=None):
        parse_sampling_identity(sampling_identity)
        self._identity = sampling_identity
        self._num_slots = num_slots
        self._gate = cursors if cursors is not None else CurriculumGate(num_slots)

    @property
    def stage(self):
        return CurriculumStage(self._gate.get_curriculum_state()["stage"])

    @property
    def window(self):
        return tuple(self._gate.get_curriculum_state()["window"])

    def get_state(self, **kwargs):
        return {"sampling_identity": self._identity, **self._gate.get_curriculum_state()}

    def set_state(self, state):
        require_matching_sampling_identity(self._identity, state["sampling_identity"])
        self._gate.set_curriculum_state(state)

    def get_ctor_args_and_kwargs(self):
        return (self._identity, self._num_slots), {}


def eligible_outcome(curriculum, episode):
    stage = episode.custom_data[EPISODE_CURRICULUM_STAGE]
    if not episode.is_terminated or episode.is_truncated or episode.t_started != 0:
        return None
    terminal = episode.get_infos(-1)
    if not isinstance(terminal.get(ENDING), native.Ending):
        return None
    root = curriculum.root(episode.get_infos(0)[ROOT_SHA256])
    if root.start_feasible or root.cell.geometry_band > stage or root.cell.burden_band > stage:
        return None
    return terminal.get(HANDOFF) == native.Handoff.FEASIBLE


class CorrectionCurriculumCallbacks(RLlibCallback):
    def on_environment_created(self, *, env_runner, env, **kwargs):
        curriculum = env_runner.curriculum
        environment = env.envs[0].unwrapped
        slot = proxy(environment)
        environment.install_distribution(
            curriculum.support, lambda stream: curriculum.draw(slot.curriculum_stage, stream)
        )

    def on_episode_start(self, *, episode, env, env_index, **kwargs):
        episode.custom_data[EPISODE_CURRICULUM_STAGE] = (
            env.envs[env_index].unwrapped.curriculum_stage
        )

    def on_episode_end(self, *, env_runner, episode, env, env_index, **kwargs):
        environment = env.envs[env_index].unwrapped
        environment.complete_episode(eligible_outcome(env_runner.curriculum, episode))
