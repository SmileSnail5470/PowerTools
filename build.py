import argparse
import os
import shlex
import subprocess
import sys
import platform
from version import VERSION as version


APP_NAME = "PowerTools"
VERSION = version
COPYRIGHT = "SmileSnail5470"
MAIN_ENTRY = "main.py"
ICON_PATH_MAC = "app/ui/resources/images/logo.icns"
ICON_PATH_WIN = "app/ui/resources/images/logo.ico"


def find_project_root():
    return os.path.dirname(os.path.abspath(__file__))

def get_base_options(outdir):
    return [
        sys.executable, '-m', 'nuitka',
        '--enable-plugin=pyside6',
        '--include-qt-plugins=multimedia',
        '--assume-yes-for-downloads',
        '--output-dir={}'.format(outdir),
        '--output-filename={}'.format(APP_NAME),
        '--remove-output',
        '--nofollow-import-to=*.tests',
        '--noinclude-pytest-mode=nofollow',
        '--noinclude-unittest-mode=nofollow',
        '--no-deployment-flag=excluded-module-usage',
        '--include-package=cryptography',
        # ONNX Runtime and GPU libraries are not compiled into the app: the CPU core is shipped
        # as plain files in runtime/core (see stage_runtime_core) and acceleration components are
        # downloaded at runtime (app/hal).
        '--nofollow-import-to=onnxruntime,cupy,cupyx,cupy_backends,fastrlock,cuda',
        # stdlib / third-party modules imported by onnxruntime that Nuitka cannot see anymore
        '--include-module=packaging.version',
        '--include-module=flatbuffers',
        '--include-module=google.protobuf',
        '--include-module=ctypes.util',
        '--include-module=importlib.metadata',
        '--include-package=app.hal',
        '--include-data-files=app/hal/catalog_builtin.json=app/hal/catalog_builtin.json',
        '--include-package=app.algorithms',
        '--include-data-dir=app/algorithms=app/algorithms',
        '--include-data-dir=app/library=app/license'
    ]


def copy_runtime_to_dist(project_root, outdir, target_platform=None):
    import shutil

    target_platform = target_platform or sys.platform
    if target_platform == 'darwin':
        destination = os.path.join(outdir, 'main.app', 'Contents', 'MacOS', 'runtime')
    elif target_platform == 'win32':
        destination = os.path.join(outdir, 'main.dist', 'runtime')
    else:
        raise SystemExit('Unsupported platform: {}'.format(target_platform))

    source = os.path.join(project_root, 'runtime')
    if not os.path.isdir(source):
        raise SystemExit(f'Runtime directory not found: {source}')
    shutil.copytree(source, destination, dirs_exist_ok=True)
    print(f'Copied runtime -> {destination}')


def stage_runtime_core(project_root):
    import importlib.util
    import shutil

    spec = importlib.util.find_spec("onnxruntime")
    if spec is None or not spec.origin:
        raise SystemExit("onnxruntime is not installed in the build environment")
    package_dir = os.path.dirname(spec.origin)
    info = open(os.path.join(package_dir, "capi", "build_and_package_info.py"), encoding="utf-8").read()
    if "package_name = 'onnxruntime'" not in info:
        raise SystemExit("The build environment must use the CPU 'onnxruntime' package, not a GPU/DirectML build")
    target = os.path.join(project_root, "runtime", "core", "onnxruntime")
    shutil.rmtree(os.path.dirname(target), ignore_errors=True)
    skip = shutil.ignore_patterns("__pycache__", "transformers", "tools", "quantization", "datasets", "backend", "*.pyc")
    shutil.copytree(package_dir, target, ignore=skip)
    pub = os.path.join(project_root, "app", "hal", "catalog_pub.pem")
    if os.path.exists(pub):
        print(f"Catalog public key: {pub}")
    else:
        print("Warning: app/hal/catalog_pub.pem missing, remote catalogs will be rejected")
    print(f"Staged CPU onnxruntime core -> {target}")


def build_macos_command(args, project_root, outdir):
    cmd = get_base_options(outdir)
    cmd.append('--mode=app-dist')
    
    cmd.extend([
        '--macos-app-mode=gui',
        f'--macos-app-name={APP_NAME}',
        f'--macos-app-version={VERSION}',
        f'--macos-signed-app-name=com.{COPYRIGHT}.{APP_NAME}',
    ])
    icon_path = os.path.join(project_root, ICON_PATH_MAC)
    if os.path.exists(icon_path):
        cmd.append(f'--macos-app-icon={icon_path}')
    else:
        print(f"Warning: Icon not found at {icon_path}")

    return cmd

def build_windows_command(args, project_root, outdir):
    cmd = get_base_options(outdir)
    cmd.append('--mode=standalone')
    
    cmd.extend([
        '--windows-console-mode=disable',
        f'--company-name={COPYRIGHT}',
        f'--product-name={APP_NAME}',
        f'--file-version={VERSION}',
        f'--product-version={VERSION}',
    ])
    icon_path = os.path.join(project_root, ICON_PATH_WIN)
    if os.path.exists(icon_path):
        cmd.append(f'--windows-icon-from-ico={icon_path}')
    else:
        print(f"Warning: Icon not found at {icon_path}")

    return cmd

def main():
    parser = argparse.ArgumentParser(description='Build PowerTools with Nuitka')
    parser.add_argument('--output-dir', default='dist', help='Output directory')
    args = parser.parse_args()

    project_root = find_project_root()
    entrypoint = os.path.join(project_root, MAIN_ENTRY)
    outdir = os.path.abspath(args.output_dir)

    if not os.path.exists(entrypoint):
        raise SystemExit(f'Could not find entrypoint {MAIN_ENTRY} in {project_root}')

    if sys.platform == 'darwin':
        cmd = build_macos_command(args, project_root, outdir)
    elif sys.platform == 'win32':
        cmd = build_windows_command(args, project_root, outdir)
    else:
        raise SystemExit('Unsupported platform: {}'.format(sys.platform))

    stage_runtime_core(project_root)
    if os.path.exists(os.path.join(project_root, "app", "hal", "catalog_pub.pem")):
        cmd.append('--include-data-files=app/hal/catalog_pub.pem=app/hal/catalog_pub.pem')
    cmd.append(entrypoint)

    print('-' * 60)
    print('Starting Nuitka Build...')
    print(f'Platform: {platform.system()} {platform.release()}')
    print('Command:')
    print(' '.join(shlex.quote(c) for c in cmd))
    print('-' * 60)

    try:
        os.makedirs(outdir, exist_ok=True)
        subprocess.check_call(cmd, cwd=project_root)
        copy_runtime_to_dist(project_root, outdir)
        print(f'\n[SUCCESS] Build finished. Output located in: {outdir}')
    except subprocess.CalledProcessError as e:
        print(f'\n[ERROR] Nuitka build failed with exit code {e.returncode}')
        sys.exit(e.returncode)

if __name__ == '__main__':
    main()