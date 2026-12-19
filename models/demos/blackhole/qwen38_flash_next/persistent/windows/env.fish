# Source me: the spike's environment (the clone, its build, its own JIT cache, the production interpreter read-only).
set -gx PD ~/flash-next-persistent
set -gx R $PD/flash-next
set -gx TT_METAL_HOME $R
set -gx PYTHONPATH $R:$R/ttnn:$R/tools
set -gx TT_METAL_CACHE $PD/jit-cache
set -gx TT_MESH_GRAPH_DESC_PATH $R/models/demos/blackhole/qwen38_flash_next/tools/qb2_p300_1x4_line_mesh_graph_descriptor.textproto
set -gx TT_VISIBLE_DEVICES 0,1,2,3
set -gx PD_SCRATCH $PD/tmp
set -gx PY /data/flash-next/python_env/bin/python
set -gx NODEV_PATH $PATH
mkdir -p $PD/tmp $PD/jit-cache $PD/logs
set -gx TTNN_CONFIG_OVERRIDES (printf %s "{\"cache_path\": \"$PD/ttnn-cache\", \"tmp_dir\": \"$PD/tmp/ttnn\", \"model_cache_path\": \"$PD/ttnn-cache/models\"}")
