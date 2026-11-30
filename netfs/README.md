# wload-netfs

A FUSE passthrough that makes a local directory behave like network storage, for vllm-network-storage-weight-loading-optimizer's emulated profiles.

Every read request: waits for one of `-inflight` slots, pays `-latency`, then draws its bytes from a token bucket shared by all requests (`-bw-mbps`). Requests are at most `-max-read` bytes (default 1 MiB, like NFS `rsize`). Cached pages survive `open()` (NFS close-to-open on unchanged files), and asynchronous direct I/O is negotiated so `O_DIRECT` reads are split into parallel requests, as NFS does (see `PATCHES.md`). Counters for requests, bytes and the emulator's own CPU time are written to `-stats` as JSON every 200 ms.

```bash
go build -mod=vendor -o ../src/vllm_network_storage_weight_loading_optimizer/bin/wload-netfs .
./wload-netfs -latency 1ms -bw-mbps 300 -inflight 32 -stats /tmp/stats.json /data /mnt/emulated
```

vllm-network-storage-weight-loading-optimizer mounts and unmounts it automatically for `net:*`, `nfs-dc` and `cloud-file` profiles and sets the mount's readahead to the Linux NFS default (15 MiB). Requires Linux with FUSE 3 and root (or `user_allow_other`) for dropping caches and setting readahead.

Limits: FUSE adds kernel copy overhead that real network file systems do not have, so on small hosts some loaders become CPU-bound; vllm-network-storage-weight-loading-optimizer records the emulator's and the loader's CPU and flags such runs.
