import importlib
import importlib.abc
import pkgutil
import sys
from pathlib import Path


class RejectRay(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == "ray" or fullname.startswith("ray."):
            raise AssertionError(f"Lower loomml layer imported {fullname}")


def main():
    site = Path(sys.argv[1]).resolve(strict=True)
    sys.path.insert(0, str(site))
    sys.meta_path.insert(0, RejectRay())
    package = importlib.import_module("loomml")
    core = importlib.import_module("loomml._core")
    env = importlib.import_module("loomml.env")
    for module in (package, core, env):
        assert Path(module.__file__).resolve().is_relative_to(site), module
    for child in pkgutil.walk_packages(env.__path__, env.__name__ + "."):
        importlib.import_module(child.name)
    corpus = importlib.import_module("loomml.train.corpus")
    assert Path(corpus.__file__).resolve().is_relative_to(site), corpus


if __name__ == "__main__":
    main()
