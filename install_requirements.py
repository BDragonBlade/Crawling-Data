import os
import subprocess
import sys


def install_requirements():
    script_dir = os.path.dirname(os.path.abspath(__file__))
    requirements_path = os.path.join(script_dir, "requirements.txt")

    if not os.path.exists(requirements_path):
        print(f"requirements.txt not found at: {requirements_path}")
        sys.exit(1)

    print(f"Installing packages from {requirements_path}...")
    command = [sys.executable, "-m", "pip", "install", "-r", requirements_path]

    result = subprocess.run(command)
    if result.returncode != 0:
        print("Failed to install requirements. Please check the error output above.")
        sys.exit(result.returncode)

    print("Requirements installed successfully.")


if __name__ == "__main__":
    install_requirements()
