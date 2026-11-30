import importlib
import importlib.abc
import pkgutil
import re
import subprocess
import sys
from pathlib import Path


class RejectRay(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == "ray" or fullname.startswith("ray."):
            raise AssertionError(f"Lower loomml layer imported {fullname}")


def dynamic_exports(path):
    result = subprocess.check_output(
        ["llvm-nm", "-D", "--defined-only", "--format=posix", path],
        text=True,
    )
    return {line.split()[0] for line in result.splitlines()}


def check_exports(module):
    exports = dynamic_exports(module.__file__)
    initializer = "PyInit__core"
    mlir_libraries = {
        path for line in Path("/proc/self/maps").read_text().splitlines()
        if (path := line.split(maxsplit=5)[-1]).startswith("/")
        and Path(path).name.startswith("libMLIR.so")
    }
    type_id = re.compile(r"_Z(?:GVZ|Z)N4mlir6detail14TypeIDResolver\w+E2id")
    shared_type_ids = {
        name for library in mlir_libraries for name in dynamic_exports(library)
        if type_id.fullmatch(name)
    }
    assert initializer in exports
    assert exports - {initializer} <= shared_type_ids, exports - shared_type_ids


def main():
    site = Path(sys.argv[1]).resolve(strict=True)
    sys.path.insert(0, str(site))
    sys.meta_path.insert(0, RejectRay())
    package = importlib.import_module("loomml")
    core = importlib.import_module("loomml._core")
    env = importlib.import_module("loomml.env")
    for module in (package, core, env):
        assert Path(module.__file__).resolve().is_relative_to(site), module
    if sys.platform == "linux":
        check_exports(core)
    for child in pkgutil.walk_packages(env.__path__, env.__name__ + "."):
        importlib.import_module(child.name)
    corpus = importlib.import_module("loomml.train.corpus")
    assert Path(corpus.__file__).resolve().is_relative_to(site), corpus


if __name__ == "__main__":
    main()
