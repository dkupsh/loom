"""Non-Artifact provenance for one correction training run."""

from dataclasses import dataclass, replace
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

from ray import tune
from ray.tune.result import TRAINING_ITERATION

from loomml._core.correction import ArtifactRootReference
from loomml.train import _corpus_codec as codec
from loomml.train.corpus import CorrectionCorpus, Split

from .recipe import training_recipe_values
from .sampling import parse_sampling_identity, require_sampling_source


@dataclass(frozen=True, slots=True)
class TrainingRunRecord:
    run_name: str
    tracker_project: str
    environment_fingerprint: str
    corpus_manifest_digests: dict[str, str]
    recipe: dict
    run_seed: int
    loom_source_revision: str
    pinned_dependency_revisions: dict[str, str]
    resources: dict
    checkpoint_lineage: tuple[dict, ...] = ()
    exported_bundle_roots: tuple[ArtifactRootReference, ...] = ()

    @classmethod
    def from_config(cls, config, *, run_name, tracker_project, loom_source_revision,
                    pinned_dependency_revisions, checkpoint_lineage=()):
        directory = require_sampling_source(config)
        binding = parse_sampling_identity(config.sampling_seal)
        corpus = CorrectionCorpus.open(directory)
        if corpus.digest != binding.corpus_digest:
            raise ValueError("run record corpus differs from the sampling seal")
        placement = config.algo_class.default_resource_request(config.to_dict())
        return cls(
            run_name, tracker_project, binding.environment_fingerprint.hex(),
            {manifest.split.value: manifest.digest for manifest in corpus.manifests},
            training_recipe_values(config), config.seed or 0, loom_source_revision,
            dict(pinned_dependency_revisions),
            {"bundles": placement.bundles, "strategy": placement.strategy},
            tuple(checkpoint_lineage),
        )

    def canonical_bytes(self):
        for value in (self.run_name, self.tracker_project, self.loom_source_revision):
            if not isinstance(value, str) or not value.strip():
                raise ValueError("run record requires a name, tracker project and Loom revision")
        if type(self.run_seed) is not int:
            raise ValueError("run record requires an integer seed")
        codec.hex_digest(self.environment_fingerprint)
        if self.corpus_manifest_digests.keys() != {split.value for split in Split}:
            raise ValueError("run record requires a manifest digest for every corpus split")
        for digest in self.corpus_manifest_digests.values():
            codec.hex_digest(digest)
        if not self.pinned_dependency_revisions or any(
            not isinstance(part, str) or not part.strip()
            for item in self.pinned_dependency_revisions.items() for part in item
        ):
            raise ValueError("run record requires named pinned dependency revisions")
        if not self.recipe or not self.resources:
            raise ValueError("run record requires the recipe and resources")
        if any(not isinstance(item, dict) or not item for item in self.checkpoint_lineage):
            raise ValueError("run record checkpoint lineage requires named fields")
        if any(type(root) is not ArtifactRootReference for root in self.exported_bundle_roots):
            raise ValueError("run record requires typed exported bundle roots")
        payload = {
            "run_name": self.run_name,
            "tracker_project": self.tracker_project,
            "environment_fingerprint": self.environment_fingerprint,
            "corpus_manifest_digests": self.corpus_manifest_digests,
            "recipe": self.recipe,
            "run_seed": self.run_seed,
            "loom_source_revision": self.loom_source_revision,
            "pinned_dependency_revisions": self.pinned_dependency_revisions,
            "resources": self.resources,
            "checkpoint_lineage": self.checkpoint_lineage,
            "exported_bundle_roots": [codec.reference(root) for root in self.exported_bundle_roots],
        }
        return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
                          allow_nan=False).encode("utf-8")

    @classmethod
    def read(cls, path):
        data = Path(path).read_bytes()
        payload = codec.decode_json(data)
        payload["checkpoint_lineage"] = tuple(payload["checkpoint_lineage"])
        payload["exported_bundle_roots"] = tuple(
            codec.decode_reference(root) for root in payload["exported_bundle_roots"]
        )
        record = cls(**payload)
        if record.canonical_bytes() != data:
            raise ValueError("run record does not match the training run schema")
        return record

    def write(self, path, *, overwrite=True):
        """Publish or replace the canonical JSON file atomically."""
        path = Path(path)
        data = self.canonical_bytes()
        with NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", delete=False) as stream:
            pending = Path(stream.name)
            try:
                stream.write(data)
                stream.close()
                if overwrite:
                    pending.replace(path)
                else:
                    path.hardlink_to(pending)
            finally:
                pending.unlink(missing_ok=True)


class _TrainingRunRecordCallback(tune.Callback):
    def __init__(self, path):
        self.path = path

    def on_checkpoint(self, *, trial, checkpoint, **kwargs):
        record = TrainingRunRecord.read(self.path)
        entry = {"training_iteration": trial.last_result[TRAINING_ITERATION],
                 "checkpoint": checkpoint.path}
        if entry not in record.checkpoint_lineage:
            replace(record, checkpoint_lineage=(*record.checkpoint_lineage, entry)).write(self.path)
