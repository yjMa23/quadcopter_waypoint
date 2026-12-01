# Sourced by both offline build entries; a and py are validated caller-selected paths.
test "$(git -C "$a" rev-parse HEAD)" = 43354449192aa51557abda37d1bc17d907077354
test "$(git -C "$a/external/blasfeo" rev-parse HEAD)" = 6d1d20cc50728ae7208cfb33af0810cabf6686ca
test "$(git -C "$a/external/hpipm" rev-parse HEAD)" = 002438be7babe62e99a6ead55474ce435b3e59a2
for repo in "$a" "$a/external/blasfeo" "$a/external/hpipm"; do git -C "$repo" diff --quiet HEAD; done
echo "390063f34a8e13620564b4a136012270168e1421dd7920a747048749e1d99718  $a/bin/t_renderer" | sha256sum -c -
"$py" -c 'import casadi, numpy, os, sys, acados_template; from pathlib import Path; assert sys.prefix != sys.base_prefix and casadi.__version__=="3.6.7" and numpy.__version__=="1.26.4"; assert Path(acados_template.__file__).resolve().is_relative_to(Path(os.environ["ACADOS_SOURCE_DIR"]).resolve())'
