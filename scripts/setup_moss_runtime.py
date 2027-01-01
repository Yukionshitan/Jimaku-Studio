"""Install optional MOSS-only packages without replacing the Qwen CUDA environment."""
from pathlib import Path
import subprocess


def main():
    runtime = Path(__file__).resolve().parents[1] / "runtime-gpu"
    python = runtime / "python.exe"
    if not python.is_file():
        raise SystemExit("请先安装 runtime-gpu")
    subprocess.run([
        str(python), "-B", "-m", "pip", "install", "--disable-pip-version-check",
        "--no-compile", "--no-deps", "--only-binary=:all:", "--upgrade",
        "--target", str(runtime / "moss-packages"),
        "transformers==5.14.1", "huggingface-hub==1.26.0",
    ], check=True)


if __name__ == "__main__":
    main()
