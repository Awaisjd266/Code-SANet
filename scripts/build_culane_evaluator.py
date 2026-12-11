"""Build the pinned authors' evaluator with a GUI-only headless adaptation.

Supply a local SCNN clone and OpenCV core/imgproc CMake build or installation.
No scoring, matching, rasterization, or spline source is changed.
"""

import argparse
import hashlib
import json
import shutil
import subprocess
from pathlib import Path

COMMIT = "b9bf3b7bb27cf024ad0ce044833ea89459a1f2c9"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--scnn", required=True)
    p.add_argument("--opencv", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--compiler")
    p.add_argument("--generator", default="Ninja")
    args = p.parse_args()
    source, output = Path(args.scnn).resolve(), Path(args.output).resolve()
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=source, text=True).strip()
    if head != COMMIT:
        raise ValueError(f"Expected SCNN commit {COMMIT}, received {head}")
    output.mkdir(parents=True, exist_ok=True)
    # Read pinned git blobs, never potentially modified working-tree code.
    prefix = "tools/lane_evaluation/"
    paths = subprocess.check_output(
        ["git", "ls-tree", "-r", "--name-only", COMMIT, prefix], cwd=source, text=True
    ).splitlines()
    hashes = {}
    for name in paths:
        if not name.endswith((".cpp", ".hpp")):
            continue
        original = subprocess.check_output(["git", "show", f"{COMMIT}:{name}"], cwd=source)
        relative = name.removeprefix(prefix)
        hashes[relative] = hashlib.sha256(original).hexdigest()
        target = output / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(original)
    evaluate = output / "src/evaluate.cpp"
    text = evaluate.read_text(encoding="utf-8")
    signature = "void visualize(string &full_im_name,"
    position = text.rfind(signature)
    if position == text.find(signature) or "waitKey(0);" not in text:
        raise ValueError("Unexpected evaluator source: inspect before adapting GUI")
    declaration = text[position : text.index("\n{", position)]
    text = (
        text[:position]
        + declaration
        + '\n{ throw std::runtime_error("Headless build: -s unsupported"); }\n'
    )
    text = text.replace(
        "#include <opencv2/highgui/highgui.hpp>",
        "#include <opencv2/imgproc.hpp>\n#include <getopt.h>\n#include <stdexcept>",
    )
    text = text.replace(
        "waitKey(0);", 'throw std::runtime_error("Headless build: -s unsupported");'
    )
    evaluate.write_text(text, encoding="utf-8", newline="\n")
    (output / "CMakeLists.txt").write_text(
        """cmake_minimum_required(VERSION 3.16)
project(culane_official LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 11)
find_package(OpenCV REQUIRED COMPONENTS core imgproc)
find_package(OpenMP REQUIRED)
add_executable(evaluate src/evaluate.cpp src/counter.cpp src/lane_compare.cpp src/spline.cpp)
target_include_directories(evaluate PRIVATE include ${OpenCV_INCLUDE_DIRS})
target_link_libraries(evaluate PRIVATE ${OpenCV_LIBS} OpenMP::OpenMP_CXX)
""",
        encoding="utf-8",
        newline="\n",
    )
    command = [
        "cmake",
        "-S",
        str(output),
        "-B",
        str(output / "build"),
        "-G",
        args.generator,
        f"-DOpenCV_DIR={Path(args.opencv).resolve()}",
        "-DCMAKE_BUILD_TYPE=Release",
    ]
    if args.compiler:
        command.append(f"-DCMAKE_CXX_COMPILER={Path(args.compiler).resolve()}")
    subprocess.run(command, check=True)
    subprocess.run(["cmake", "--build", str(output / "build"), "--parallel", "4"], check=True)
    exe = output / "build" / ("evaluate.exe" if __import__("os").name == "nt" else "evaluate")
    runtime_hashes = {}
    if exe.suffix == ".exe" and args.compiler:
        for name in [
            "libstdc++-6.dll",
            "libgcc_s_seh-1.dll",
            "libgomp-1.dll",
            "libdl.dll",
            "libwinpthread-1.dll",
        ]:
            runtime = Path(args.compiler).resolve().parent / name
            if runtime.exists():
                shutil.copy2(runtime, exe.parent / name)
                runtime_hashes[name] = hashlib.sha256(runtime.read_bytes()).hexdigest()
    provenance = dict(
        source="https://github.com/XingangPan/SCNN",
        commit=COMMIT,
        original_sha256=hashes,
        adaptation="GUI disabled; scoring sources unchanged",
        adapted_evaluate_sha256=hashlib.sha256(evaluate.read_bytes()).hexdigest(),
        executable_sha256=hashlib.sha256(exe.read_bytes()).hexdigest(),
        runtime_sha256=runtime_hashes,
    )
    (output / "provenance.json").write_text(json.dumps(provenance, indent=2), encoding="utf-8")
    print(str(exe), flush=True)


if __name__ == "__main__":
    main()
