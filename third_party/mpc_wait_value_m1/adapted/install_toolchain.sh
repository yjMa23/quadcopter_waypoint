#!/usr/bin/env bash
# Fetch and rebuild the frozen toolchain under an explicitly selected private prefix.
set -euo pipefail
root=$(cd "$(dirname "$0")" && pwd)
dest=$(realpath -m "${1:?usage: install_toolchain.sh isolated-directory}")
mkdir -p "$dest/deps" "$dest/wheels"
cd "$dest"
a="$dest/deps/acados"
# These public checkouts use HTTPS even on hosts that remap github.com to a personal SSH account.
git_https=(git -c url.https://github.com/acados/.insteadOf=https://github.com/acados/ -c url.https://github.com/giaf/.insteadOf=https://github.com/giaf/)
if [[ ! -d "$a/.git" ]]; then "${git_https[@]}" clone --depth 1 -b v0.4.0 https://github.com/acados/acados.git "$a"; fi
test "$(git -C "$a" rev-parse HEAD)" = 43354449192aa51557abda37d1bc17d907077354
"${git_https[@]}" -C "$a" submodule update --init --depth 1 external/blasfeo external/hpipm
test "$(git -C "$a/external/blasfeo" rev-parse HEAD)" = 6d1d20cc50728ae7208cfb33af0810cabf6686ca
test "$(git -C "$a/external/hpipm" rev-parse HEAD)" = 002438be7babe62e99a6ead55474ce435b3e59a2
test "$(git -C "$a" ls-tree HEAD interfaces/acados_template/tera_renderer | awk '{print $3}')" = c41c5a03a03a42d3ac5084ddcd415502f7721b05
for repo in "$a" "$a/external/blasfeo" "$a/external/hpipm"; do git -C "$repo" diff --quiet HEAD; done
mkdir -p "$a/bin"
if [[ ! -f "$a/bin/t_renderer" ]]; then
  curl --proto '=https' --fail --location --retry 2 https://github.com/acados/tera_renderer/releases/download/v0.0.34/t_renderer-v0.0.34-linux -o "$a/bin/t_renderer"
fi
echo "390063f34a8e13620564b4a136012270168e1421dd7920a747048749e1d99718  $a/bin/t_renderer" | sha256sum -c -
chmod +x "$a/bin/t_renderer"
cmake -S "$a" -B build-acados -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="$a" -DBLASFEO_TARGET=GENERIC -DHPIPM_TARGET=GENERIC
cmake --build build-acados -j4
cmake --install build-acados
unset PYTHONHOME PYTHONPATH
/usr/bin/python3.10 -m venv venv
venv/bin/python -m pip download --only-binary=:all: --dest wheels -r "$root/scripts/terminal_nmpc_requirements.lock"
sha256sum -c "$root/scripts/terminal_nmpc_wheels.sha256"
venv/bin/python -m pip install --no-index --find-links wheels -r "$root/scripts/terminal_nmpc_requirements.lock"
venv/bin/python -m pip install --no-index --no-build-isolation --no-deps -e "$a/interfaces/acados_template"
venv/bin/python -m pip check
