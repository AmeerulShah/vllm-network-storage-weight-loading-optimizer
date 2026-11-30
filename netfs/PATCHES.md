# Vendored go-fuse patch

`vendor/github.com/hanwen/go-fuse/v2/fuse/opcode.go`: `CAP_ASYNC_DIO` is added to the
capabilities go-fuse accepts during FUSE INIT. Without it the kernel serializes the
pieces of an `O_DIRECT` read, which real network file systems (NFS splits direct reads
into parallel `rsize` RPCs) do not do. Loaders that use `O_DIRECT` (Run:ai Model
Streamer's `io_uring_direct` strategy) would otherwise look artificially slow.
