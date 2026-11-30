// wload-netfs: a FUSE passthrough that emulates network storage.
// Each read request waits for a slot (max in-flight requests, like NFS
// nconnect/RPC slots), pays a fixed round-trip latency, then draws its
// bytes from a shared token bucket (bandwidth cap). Stats are written as
// JSON to -stats on every interval and on unmount.
package main

import (
	"context"
	"encoding/json"
	"flag"
	"log"
	"os"
	"os/signal"
	"path/filepath"
	"sync"
	"sync/atomic"
	"syscall"
	"time"

	"github.com/hanwen/go-fuse/v2/fs"
	"github.com/hanwen/go-fuse/v2/fuse"
	"golang.org/x/sys/unix"
)

var (
	latency   time.Duration
	bwBytes   float64 // bytes per second; 0 = unlimited
	slots     chan struct{}
	nReads    atomic.Int64
	nBytes    atomic.Int64
	bucketMu  sync.Mutex
	bucketT   time.Time // virtual time at which the link is next free
)

// reserve returns how long the caller must wait for n bytes on the shared link.
func reserve(n int) time.Duration {
	if bwBytes <= 0 {
		return 0
	}
	cost := time.Duration(float64(n) / bwBytes * float64(time.Second))
	bucketMu.Lock()
	now := time.Now()
	if bucketT.Before(now) {
		bucketT = now
	}
	bucketT = bucketT.Add(cost)
	wait := bucketT.Sub(now)
	bucketMu.Unlock()
	return wait
}

type slowFile struct {
	fs.FileHandle
	fd int // backing file, so its pages can be dropped after each read
}

func (f *slowFile) Read(ctx context.Context, dest []byte, off int64) (fuse.ReadResult, syscall.Errno) {
	if slots != nil {
		slots <- struct{}{}
		defer func() { <-slots }()
	}
	r, errno := f.FileHandle.(fs.FileReader).Read(ctx, dest, off)
	if errno != 0 {
		return r, errno
	}
	buf, st := r.Bytes(dest)
	if st != fuse.OK {
		return r, syscall.EIO
	}
	// Drop the backing file's pages: on a real network file system the data
	// lives on the server, so only the client's (FUSE) page cache should hold it.
	// Drop pages well behind this read, keeping the backing disk's readahead
	// window ahead of it intact (so no extra latency is added).
	const keep = 64 << 20
	if f.fd >= 0 && off > keep {
		unix.Fadvise(f.fd, 0, off-keep, unix.FADV_DONTNEED)
	}
	time.Sleep(latency + reserve(len(buf)))
	nReads.Add(1)
	nBytes.Add(int64(len(buf)))
	return fuse.ReadResultData(buf), 0
}

func (f *slowFile) Release(ctx context.Context) syscall.Errno {
	if f.fd >= 0 {
		unix.Fadvise(f.fd, 0, 0, unix.FADV_DONTNEED) // whole file, on close
	}
	return f.FileHandle.(fs.FileReleaser).Release(ctx)
}
func (f *slowFile) Getattr(ctx context.Context, a *fuse.AttrOut) syscall.Errno {
	return f.FileHandle.(fs.FileGetattrer).Getattr(ctx, a)
}

type node struct{ fs.LoopbackNode }

func (n *node) Open(ctx context.Context, flags uint32) (fs.FileHandle, uint32, syscall.Errno) {
	p := filepath.Join(n.RootData.Path, n.Path(n.Root()))
	fd, err := syscall.Open(p, int(flags)&^(syscall.O_APPEND|syscall.O_CREAT|syscall.O_DIRECT), 0)
	if err != nil {
		return nil, 0, fs.ToErrno(err)
	}
	// Keep cached pages across open(), like NFS close-to-open consistency
	// when the file has not changed (checkpoints are immutable).
	return &slowFile{FileHandle: fs.NewLoopbackFile(fd), fd: fd}, fuse.FOPEN_KEEP_CACHE, 0
}

func main() {
	lat := flag.Duration("latency", 0, "added per read request, e.g. 500us")
	bw := flag.Float64("bw-mbps", 0, "bandwidth cap in MB/s (1e6 bytes), 0 = none")
	inflight := flag.Int("inflight", 0, "max concurrent read requests, 0 = unlimited")
	maxRead := flag.Int("max-read", 1<<20, "max bytes per read request (like NFS rsize)")
	stats := flag.String("stats", "", "write JSON stats to this file")
	flag.Parse()
	if flag.NArg() != 2 {
		log.Fatal("usage: wload-netfs [flags] BACKING_DIR MOUNTPOINT")
	}
	latency, bwBytes = *lat, *bw*1e6
	if *inflight > 0 {
		slots = make(chan struct{}, *inflight)
	}
	root := &fs.LoopbackRoot{Path: flag.Arg(0)}
	root.NewNode = func(rootData *fs.LoopbackRoot, parent *fs.Inode, name string, st *syscall.Stat_t) fs.InodeEmbedder {
		return &node{fs.LoopbackNode{RootData: rootData}}
	}
	rn := &node{fs.LoopbackNode{RootData: root}}
	root.RootNode = rn
	zero := time.Duration(0)
	srv, err := fs.Mount(flag.Arg(1), rn, &fs.Options{
		AttrTimeout: &zero, EntryTimeout: &zero,
		MountOptions: fuse.MountOptions{MaxReadAhead: *maxRead, MaxWrite: *maxRead, MaxBackground: 64, FsName: "wload-netfs", Name: "wload"},
	})
	if err != nil {
		log.Fatal(err)
	}
	write := func() {
		if *stats == "" {
			return
		}
		var ru syscall.Rusage
		syscall.Getrusage(syscall.RUSAGE_SELF, &ru)
		cpu := float64(ru.Utime.Sec+ru.Stime.Sec) + float64(ru.Utime.Usec+ru.Stime.Usec)/1e6
		b, _ := json.Marshal(map[string]any{"cpu_s": cpu, "reads": nReads.Load(), "bytes": nBytes.Load(), "latency_us": latency.Microseconds(), "bw_mbps": *bw, "inflight": *inflight, "max_read": *maxRead})
		os.WriteFile(*stats+".tmp", b, 0644)
		os.Rename(*stats+".tmp", *stats)
	}
	go func() {
		for range time.Tick(200 * time.Millisecond) {
			write()
		}
	}()
	c := make(chan os.Signal, 1)
	signal.Notify(c, syscall.SIGINT, syscall.SIGTERM)
	go func() { <-c; write(); srv.Unmount() }()
	srv.Wait()
	write()
}
