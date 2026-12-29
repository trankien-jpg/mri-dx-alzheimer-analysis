"""Chạy toàn bộ quy trình phân tích và tái lập bảng, biểu đồ trong outputs/."""

from pathlib import Path
import importlib.metadata
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
SCRIPTS = [
    "src/day01_overview.py",
    "src/create_splits.py",
    "src/day02_eda_01.py",
    "src/day03_missing_and_noise.py",
    "src/day04_train_and_select.py",
    "src/day05_test_eval_and_errors.py",
    "src/day06_exp_missingness_04_vs_05.py",
]


def write_environment_versions(out_path: Path) -> None:
    pkgs = [
        "pandas",
        "numpy",
        "matplotlib",
        "seaborn",
        "scikit-learn",
        "scipy",
        "nbconvert",
        "ipykernel",
    ]
    lines = [f"python: {sys.version.split()[0]}"]
    for pkg in pkgs:
        try:
            ver = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            ver = "not-installed"
        lines.append(f"{pkg}: {ver}")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    for rel_path in SCRIPTS:
        script_path = ROOT / rel_path
        print(f"\n--- Đang chạy {rel_path} ---")
        subprocess.run([sys.executable, str(script_path)], cwd=str(ROOT), check=True)
    env_file = ROOT / "outputs" / "environment_versions.txt"
    write_environment_versions(env_file)
    print("\nHoàn tất. Toàn bộ kết quả và biểu đồ đã được lưu trong thư mục outputs/.")


if __name__ == "__main__":
    main()
