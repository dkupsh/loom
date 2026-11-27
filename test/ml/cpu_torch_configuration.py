"""Exercise the CPU libtorch package boundary with competing CMake inputs."""

import argparse
import subprocess
from pathlib import Path


def configure(source, build, torch_dir, *options):
    result = subprocess.run(
        [
            "cmake",
            "-S",
            str(source),
            "-B",
            str(build),
            f"-DTorch_DIR={torch_dir}",
            *options,
        ],
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    (source / (build.name + ".log")).write_text(result.stdout)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("torch_dir", type=Path)
    parser.add_argument("--conflicting-prefix", type=Path)
    args = parser.parse_args()
    source = args.run_dir.resolve()
    source.mkdir(parents=True, exist_ok=True)
    root = Path(__file__).resolve().parents[2]
    foreign = args.conflicting_prefix or source / "foreign"
    caffe2 = foreign / "share/cmake/Caffe2"
    if args.conflicting_prefix is None:
        caffe2.mkdir(parents=True, exist_ok=True)
        (caffe2 / "Caffe2Config.cmake").write_text(
            'message(FATAL_ERROR "The foreign Caffe2 config was loaded")\n'
        )
    (source / "CMakeLists.txt").write_text(
        f"""cmake_minimum_required(VERSION 3.20)
project(CPUTorchConfiguration LANGUAGES CXX)
set(LOOM_SOURCE_DIR "{root}")
set(LOOM_ENABLE_LEARNED_CORRECTION ON)
if(PRELOAD_FOREIGN_TORCH)
  add_library(torch_cpu SHARED IMPORTED GLOBAL)
  set_target_properties(torch_cpu PROPERTIES
    IMPORTED_LOCATION "{foreign}/lib/libtorch_cpu.so")
endif()
add_subdirectory("${{LOOM_SOURCE_DIR}}/lib/LearnedPolicy" learned)
"""
    )
    opts = (f"-DCMAKE_PREFIX_PATH={foreign}",)
    cases = {
        "foreign-prefix": (opts, None),
        "foreign-cache": (
            (*opts, f"-DCaffe2_DIR={caffe2}"),
            "Caffe2_DIR must point to the locked CPU libtorch distribution",
        ),
        "foreign-target": (
            (*opts, "-DPRELOAD_FOREIGN_TORCH=ON"),
            "Preexisting CPU libtorch target torch_cpu",
        ),
    }
    for name, (options, expected_error) in cases.items():
        result = configure(source, source / name, args.torch_dir.resolve(), *options)
        if expected_error is None:
            assert result.returncode == 0, result.stdout
        else:
            assert result.returncode != 0, result.stdout
            assert expected_error in result.stdout, result.stdout
        print(name, expected_error or "locked configuration")


if __name__ == "__main__":
    main()
