"""Windows x64 本地构建。先验证完整的发行包，再切换本地框架。"""

from contextlib import ExitStack
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from urllib.request import urlopen
from zipfile import ZipFile

from ci.bundle_python_dependencies import framework_version

ROOT = Path(__file__).resolve().parents[1]
CI = ROOT / "tools/ci"
RELEASES = "https://github.com/MaaXYZ/MaaFramework/releases"


def latest_release():
    # 与 CI 的 getLatestRelease 一样只选择正式版，不占用 GitHub API 配额。
    with urlopen(f"{RELEASES}/latest", timeout=30) as response:
        tag = response.url.rsplit("/", 1)[-1]
    framework_version(tag)
    return tag


def prepare_deps(work, tag):
    deps = ROOT / "deps"
    dll = deps / "bin/MaaFramework.dll"
    if dll.is_file() and (deps / "bin/plugins").is_dir() and (deps / "share/MaaAgentBinary").is_dir():
        # 子进程退出后释放 DLL，以便从测试版切回正式版。
        probe = subprocess.run(
            [sys.executable, "-I", "-c",
             "import ctypes,sys; lib=ctypes.WinDLL(sys.argv[1]); "
             "lib.MaaVersion.restype=ctypes.c_char_p; print(lib.MaaVersion().decode())", str(dll)],
            capture_output=True, text=True,
        )
        if probe.returncode == 0 and probe.stdout.strip().removeprefix("v") == framework_version(tag):
            print(f"Reusing MaaFramework {tag}")
            return deps

    print(f"Downloading MaaFramework {tag}...")
    archive = work / f"MAA-win-x86_64-{tag}.zip"
    with urlopen(f"{RELEASES}/download/{tag}/{archive.name}", timeout=90) as response, archive.open("wb") as out:
        shutil.copyfileobj(response, out)
    deps = work / "deps"
    with ZipFile(archive) as package:
        for entry in package.namelist():
            if entry.startswith(("bin/", "share/MaaAgentBinary/")):
                package.extract(entry, deps)
    return deps


def prepare_python(work, tag):
    stage = work / "install"
    python = stage / "python/python.exe"
    if (ROOT / "install/python/python.exe").is_file():
        shutil.copytree(ROOT / "install/python", stage / "python")
    if not (stage / "python/Lib/site-packages/pip/__init__.py").is_file():
        # 正式包已精简 pip，在临时目录内复用 CI 的安装步骤。
        (work / "tools/ci").mkdir(parents=True)
        shutil.copy2(CI / "setup_pip.py", work / "tools/ci")
        subprocess.run(["powershell.exe", "-NoProfile", "-File", CI / "setup_embed_python.ps1", "x86_64"],
                       cwd=work, check=True)
    subprocess.run([python, "-I", "-B", CI / "bundle_python_dependencies.py",
                    "--local", "--framework-version", tag, "--install-dir", stage], check=True)
    subprocess.run([python, "-I", "-B", CI / "check_packaged_agent.py",
                    "--platform", "win-x64", "--install-dir", stage], check=True)


def publish(work, deps):
    # 只切换构建管理的目录，保留配置、日志、UI 文件和 deps/tools 中的项目 schema。
    paths = ["install/python", "install/runtimes/win-x64/native", "install/plugins/win-x64",
             "install/libs/MaaAgentBinary", "install/python-dependencies.json"]
    if deps == work / "deps":
        paths.extend(["deps/bin", "deps/share/MaaAgentBinary"])

    with ExitStack() as rollback:
        for name in paths:
            old, new = ROOT / name, work / name
            old.parent.mkdir(parents=True, exist_ok=True)
            if old.exists():
                backup = work / "backup" / name
                backup.parent.mkdir(parents=True, exist_ok=True)
                old.rename(backup)
                rollback.callback(backup.rename, old)
            new.rename(old)
            rollback.callback(old.rename, new)
        # 与原有 install.py 相同，合并更新资源和脚本，不清空用户目录。
        for item in (work / "install").iterdir():
            if item.name in {"agent", "resource"}:
                shutil.copytree(item, ROOT / "install" / item.name, dirs_exist_ok=True)
            elif item.is_file():
                shutil.copy2(item, ROOT / "install")
        rollback.pop_all()


def main():
    tag = latest_release()
    print(f"Latest stable MaaFramework: {tag}", flush=True)
    with tempfile.TemporaryDirectory(dir=ROOT, prefix=".maa-build-") as folder:
        work = Path(folder)
        deps = prepare_deps(work, tag)
        subprocess.run([sys.executable, "-B", ROOT / "tools/install.py", "v0.0.1", "win", "x86_64",
                        work / "install", deps], check=True)
        prepare_python(work, tag)
        publish(work, deps)
    print(f"Build complete: MaaFramework {tag} -> {ROOT / 'install'}")


if __name__ == "__main__":
    main()
