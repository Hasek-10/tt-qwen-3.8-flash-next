#!/usr/bin/env fish
# The whole validation in one go (about 40 minutes, sudo asked for the cold runs).
# Usage: fish run_all.fish [REPO] [BUNDLE]   (REPO default /data/flash-next; without BUNDLE the branch comes from origin)
# Stop qwen38-server.service first; the server needs the four chips to itself.
set -l repo (test (count $argv) -ge 1; and echo $argv[1]; or echo /data/flash-next)
set -l bundle
test (count $argv) -ge 2; and set bundle (realpath $argv[2])
cd $repo; or exit 1
test -z "$(git status --porcelain --untracked-files=no)"; or begin; echo "commit or stash your changes in $repo first" >&2; exit 1; end
set -l back (git branch --show-current)

if test -n "$bundle"
    git fetch $bundle perf/parallel-weight-load:perf/parallel-weight-load; or exit 1
else
    git fetch origin perf/parallel-weight-load; and git branch -f perf/parallel-weight-load origin/perf/parallel-weight-load; or exit 1
end
set -l t ~/load_timing
mkdir -p $t
for f in box_facts.fish time_warm_start.fish compare_starts.fish summarize.py
    git show perf/parallel-weight-load:models/demos/blackhole/qwen38_flash_next/tools/load_timing/$f > $t/$f; or exit 1
end
chmod +x $t/*.fish
sudo -n true 2>/dev/null; or sudo -v; or exit 1   # the cold runs need sudo: no prompt under NOPASSWD, else one up front

$t/box_facts.fish
git switch -q perf/lanes-upstream-oct15; or exit 1
$t/time_warm_start.fish base-warm; and $t/time_warm_start.fish base-cold --cold; or exit 1
git switch -q perf/parallel-weight-load; or exit 1
$t/time_warm_start.fish new-rebuild; or exit 1
$t/time_warm_start.fish new-warm; and $t/time_warm_start.fish new-cold --cold; or exit 1
set -x TT_PARALLEL_LOAD 0; $t/time_warm_start.fish new-off-cold --cold; set -e TT_PARALLEL_LOAD
python_env/bin/python -m pytest -q --noconftest tests/ttnn/unit_tests/test_parallel_load_no_device.py
python_env/bin/python -m pytest -q tests/ttnn/unit_tests/tensor/test_parallel_load_tensor.py
$t/compare_starts.fish
test -n "$back"; and git switch -q $back
