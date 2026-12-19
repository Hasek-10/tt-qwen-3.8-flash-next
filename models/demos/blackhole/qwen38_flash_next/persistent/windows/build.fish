#!/usr/bin/env fish
# Separate tt-metal build for the persistent-decode spike.
# Options copied from /data/flash-next/build_Release/CMakeCache.txt; nothing in /data/flash-next is written.
# Runs configure and build inside bin/nodev: no Tenstorrent devices, no network (a download attempt fails loudly).
set -l W ~/flash-next-persistent
set -l R $W/flash-next
set -l B $R/build_persistent
set -l LOG $W/logs/build.log
mkdir -p $W/logs
function prod_pid
    systemctl show qwen38-server-256k -p MainPID --value
end
set -l pid0 (prod_pid)
echo (date -u +%FT%TZ) "build start; prod MainPID $pid0 "(systemctl is-active qwen38-server-256k) > $LOG
if not test -d $R/runtime/sfpi
    mkdir -p $R/runtime
    nice -n 19 ionice -c3 cp -a /data/flash-next/runtime/sfpi $R/runtime/sfpi
end
if not test -d $R/.cpmcache
    nice -n 19 ionice -c3 cp -a /data/flash-next/.cpmcache $R/.cpmcache
end
test -L $R/build; or ln -sfn build_persistent $R/build
cd $R
# CPM keys its cache on the package arguments; packages with PATCHES hash the patch file's absolute path, so this
# tree asks for a different key than production did.  The copied dirs are already patched: on each failed configure,
# link the key it asked for to the one existing dir of that package (no download, no second patch).
function configure_once --inherit-variable W --inherit-variable R --inherit-variable B --inherit-variable LOG
    nice -n 19 ionice -c3 $W/bin/nodev cmake -B $B -G Ninja \
        -DCMAKE_TOOLCHAIN_FILE=$R/cmake/x86_64-linux-clang-20-libstdcpp-toolchain.cmake \
        -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX=$B -DTT_X86_MARCH=x86-64-v3 \
        -DCPM_SOURCE_CACHE=$R/.cpmcache -DFETCHCONTENT_SOURCE_DIR_SFPI=$R/runtime/sfpi \
        -DENABLE_CCACHE=OFF -DENABLE_TRACY=ON -DENABLE_DISTRIBUTED=ON \
        -DWITH_PYTHON_BINDINGS=ON -DPython3_EXECUTABLE=/home/ttuser/.tenstorrent-venv/bin/python3 \
        -DPython3_INCLUDE_DIR=/usr/include/python3.12 -DPython3_LIBRARY=/usr/lib/x86_64-linux-gnu/libpython3.12.so \
        -DTT_UNITY_BUILDS=ON -DTT_ENABLE_LIGHT_METAL_TRACE=ON -DTT_INSTALL=ON \
        -DTT_METAL_BUILD_TESTS=OFF -DTTNN_BUILD_TESTS=OFF -DBUILD_PROGRAMMING_EXAMPLES=OFF \
        -DBUILD_TT_TRAIN=OFF -DENABLE_FAKE_KERNELS_TARGET=OFF -DCMAKE_EXPORT_COMPILE_COMMANDS=OFF > $W/logs/configure.log 2>&1
end
set -l ok 0
for attempt in (seq 20)
    if configure_once
        set ok 1
        break
    end
    cat $W/logs/configure.log >> $LOG
    # the last package CPM was adding when it failed: "-- CPM: Adding package NAME@VER (VER to <cache>/<pkg>/<key>)"
    set -l want (grep -o 'CPM: Adding package [^ ]* ([^ ]* to [^)]*)' $W/logs/configure.log | tail -1 | string replace -r '.* to (.*)\)$' '$1')
    if test -z "$want"; or test -L "$want"
        echo "configure failed and no CPM key to link (want=$want)" >> $LOG
        break
    end
    set -l pkgdir (dirname $want)
    rm -rf $want  # a partial clone from the failed (offline) download
    set -l have (find $pkgdir -mindepth 1 -maxdepth 1 -type d | head -1)
    if test -z "$have"
        echo "no cached dir for $want" >> $LOG
        break
    end
    ln -s (basename $have) $want
    echo "linked $want -> "(basename $have) >> $LOG
    rm -rf $B
end
if test $ok -ne 1
    echo (date -u +%FT%TZ) "CONFIGURE FAILED" >> $LOG
    exit 1
end
cat $W/logs/configure.log >> $LOG
echo (date -u +%FT%TZ) "configure ok" >> $LOG
# The Tracy wasm profiler is an ExternalProject with its own CPM cache (profiler/build_wasm/.cpm-cache): seed it
# from production's copy, then link any key it asks for the same way.
set -l WASMCACHE $B/profiler/build_wasm/.cpm-cache
if not test -d $WASMCACHE/cpm
    mkdir -p (dirname $WASMCACHE)
    rm -rf $WASMCACHE
    nice -n 19 ionice -c3 cp -a /data/flash-next/build_Release/profiler/build_wasm/.cpm-cache $WASMCACHE
end
set -l rc 1
for attempt in (seq 10)
    nice -n 19 ionice -c3 $W/bin/nodev cmake --build $B --target install -- -j 12 > $W/logs/build-step.log 2>&1
    set rc $status
    cat $W/logs/build-step.log >> $LOG
    test $rc -eq 0; and break
    set -l want (grep -o 'CPM: Adding package [^ ]* ([^ ]* to [^)]*)' $W/logs/build-step.log | tail -1 | string replace -r '.* to (.*)\)$' '$1')
    if test -z "$want"; or test -L "$want"
        echo "build failed and no CPM key to link (want=$want)" >> $LOG
        break
    end
    set -l pkgdir (dirname $want)
    rm -rf $want
    set -l have (find $pkgdir -mindepth 1 -maxdepth 1 -type d | head -1)
    if test -z "$have"
        echo "no cached dir for $want" >> $LOG
        break
    end
    ln -s (basename $have) $want
    echo "linked $want -> "(basename $have) >> $LOG
end
set -l pid1 (prod_pid)
echo (date -u +%FT%TZ) "build rc=$rc; prod MainPID before $pid0 after $pid1 "(systemctl is-active qwen38-server-256k) >> $LOG
exit $rc
