"""Bridge complete correction episodes and the driver-owned stage gate."""

from collections import deque
from weakref import proxy

from ray.rllib.callbacks.callbacks import RLlibCallback
from ray.rllib.utils.checkpoints import Checkpointable

from loomml._core import correction as native
from loomml.env.correction import ENDING, HANDOFF, ROOT_SHA256

from .curriculum import CurriculumStage
from .sampling import parse_sampling_identity, require_matching_sampling_identity


COMPONENT_CURRICULUM = "correction_curriculum"
EPISODE_CURRICULUM_STAGE = "correction_curriculum_stage"
_WINDOW_SIZE = 400
_SUCCESSES_REQUIRED = _WINDOW_SIZE * 85 // 100


class CorrectionCurriculumState(Checkpointable):
    """Checkpoint the stage and the most recent eligible handoff outcomes."""

    def __init__(self, sampling_identity):
        parse_sampling_identity(sampling_identity)
        self._identity = sampling_identity
        self._stage = CurriculumStage.FOUNDATION
        self._window = deque(maxlen=_WINDOW_SIZE)
        self._publish_stage = None

    @property
    def stage(self):
        return self._stage

    @property
    def window(self):
        return tuple(self._window)

    def connect_stage_publisher(self, publish):
        publish(self._stage)
        self._publish_stage = publish

    def observe(self, curriculum, episodes):
        for episode in episodes:
            outcome = self.eligible_outcome(curriculum, episode)
            if outcome is not None:
                self._window.append(outcome)

    def eligible_outcome(self, curriculum, episode):
        if (
            not episode.is_terminated
            or episode.is_truncated
            or episode.t_started != 0
            or episode.custom_data.get(EPISODE_CURRICULUM_STAGE) is not self.stage
        ):
            return None
        terminal = episode.get_infos(-1)
        if not isinstance(terminal.get(ENDING), native.Ending):
            return None
        root = curriculum.root(episode.get_infos(0)[ROOT_SHA256])
        if (
            root.start_feasible
            or root.cell.geometry_band > self.stage
            or root.cell.burden_band > self.stage
        ):
            return None
        return terminal.get(HANDOFF) == native.Handoff.FEASIBLE

    def advance_if_ready(self):
        if (
            self.stage is not CurriculumStage.HARD
            and len(self._window) == _WINDOW_SIZE
            and sum(self._window) >= _SUCCESSES_REQUIRED
        ):
            self._install(CurriculumStage(self.stage + 1), [])

    def _install(self, stage, window):
        if stage is not self.stage and self._publish_stage is not None:
            self._publish_stage(stage)
        self._stage = stage
        self._window.clear()
        self._window.extend(window)

    def get_state(self, **kwargs):
        return {
            "sampling_identity": self._identity,
            "stage": int(self.stage),
            "window": list(self._window),
        }

    def set_state(self, state):
        require_matching_sampling_identity(self._identity, state["sampling_identity"])
        stage, window = state["stage"], state["window"]
        if (
            type(stage) is not int
            or type(window) is not list
            or len(window) > _WINDOW_SIZE
            or any(type(outcome) is not bool for outcome in window)
        ):
            raise ValueError("invalid correction curriculum checkpoint state")
        self._install(CurriculumStage(stage), window)

    def get_ctor_args_and_kwargs(self):
        return (self._identity,), {}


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

    def on_train_result(self, *, algorithm, **kwargs):
        algorithm.curriculum_state.advance_if_ready()
