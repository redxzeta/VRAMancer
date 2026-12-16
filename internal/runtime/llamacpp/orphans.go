package llamacpp

import (
	"bytes"
	"crypto/sha256"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"sync"
	"syscall"
	"time"

	"golang.org/x/sys/unix"
)

// LockState holds a nonblocking lock on the directory inode for the daemon lifetime.
func LockState(path string) (*os.File, error) {
	if err := os.MkdirAll(path, 0700); err != nil {
		return nil, err
	}
	dir, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	st, err := dir.Stat()
	if err != nil || !st.IsDir() || st.Mode().Perm()&0022 != 0 || int(st.Sys().(*syscall.Stat_t).Uid) != os.Geteuid() {
		dir.Close()
		return nil, errors.New("state must be an owned directory without group or other write permission")
	}
	if err := unix.Flock(int(dir.Fd()), unix.LOCK_EX|unix.LOCK_NB); err != nil {
		dir.Close()
		return nil, fmt.Errorf("cannot lock state: %w", err)
	}
	return dir, nil
}

type Registry struct {
	path string
	mu   sync.Mutex
	live map[int]RegistryEntry
}

type RegistryEntry struct {
	PID                   int
	Model                 string
	Port                  int
	Binary                string
	Boot, Start, ArgsHash string
	ExeDev, ExeInode      uint64
}

func OpenRegistry(path string) (*Registry, error) {
	r := &Registry{path: path, live: map[int]RegistryEntry{}}
	raw, err := os.ReadFile(path)
	if errors.Is(err, os.ErrNotExist) {
		return r, nil
	}
	if err != nil {
		return nil, err
	}
	var list []RegistryEntry
	if err = json.Unmarshal(raw, &list); err != nil || list == nil {
		return nil, errors.New("invalid child registry")
	}
	for _, e := range list {
		if e.PID <= 1 || r.live[e.PID].PID != 0 {
			return nil, errors.New("invalid child PID in registry")
		}
		r.live[e.PID] = e
	}
	return r, nil
}

// start ticks distinguish reused PIDs within one boot. Require the same
// effective owner and a process group led by this child.
func identity(pid int) (boot, start string, err error) {
	root := "/proc/" + strconv.Itoa(pid)
	b, err := os.ReadFile("/proc/sys/kernel/random/boot_id")
	if err != nil {
		return "", "", err
	}
	st, err := os.Stat(root)
	if err != nil {
		return "", "", err
	}
	raw, err := os.ReadFile(root + "/stat")
	if err != nil {
		return "", "", err
	}
	fields := strings.Fields(string(raw[bytes.LastIndexByte(raw, ')')+1:]))
	if len(fields) < 20 || fields[2] != strconv.Itoa(pid) || int(st.Sys().(*syscall.Stat_t).Uid) != os.Geteuid() {
		return "", "", errors.New("unverified process owner")
	}
	return strings.TrimSpace(string(b)), fields[19], nil
}

func argsHash(args []string) string {
	return fmt.Sprintf("%x", sha256.Sum256([]byte(strings.Join(args, "\x00"))))
}

// A process can exec another program without changing its start ticks.
func executable(pid int) (dev, inode uint64, err error) {
	st, err := os.Stat(fmt.Sprintf("/proc/%d/exe", pid))
	if err != nil {
		return 0, 0, err
	}
	id := st.Sys().(*syscall.Stat_t)
	return uint64(id.Dev), id.Ino, nil
}

func (e RegistryEntry) matches() bool {
	dev, inode, err := executable(e.PID)
	if err != nil || dev != e.ExeDev || inode != e.ExeInode {
		return false
	}
	boot, start, err := identity(e.PID)
	if err != nil || boot == "" || boot != e.Boot || start != e.Start {
		return false
	}
	raw, err := os.ReadFile(fmt.Sprintf("/proc/%d/cmdline", e.PID))
	if err != nil || len(raw) == 0 {
		return false
	}
	argv := strings.Split(strings.TrimSuffix(string(raw), "\x00"), "\x00")
	// The native binary, or an interpreter followed by the exact script path.
	for i, a := range argv {
		if i > 1 {
			break
		}
		if a == e.Binary && argsHash(argv[i+1:]) == e.ArgsHash {
			for j := i + 1; j+1 < len(argv); j++ {
				if argv[j] == "--port" && argv[j+1] == strconv.Itoa(e.Port) {
					return true
				}
			}
		}
	}
	return false
}

// A pidfd pins the signal target across verification and escalation. Never
// signal a process group or forget a record on ambiguous identity.
func reap(e RegistryEntry) error {
	fd, err := unix.PidfdOpen(e.PID, 0)
	if errors.Is(err, unix.ESRCH) {
		return nil
	}
	if err != nil {
		return err
	}
	defer unix.Close(fd)
	poll := []unix.PollFd{{Fd: int32(fd), Events: unix.POLLIN}}
	for _, sig := range []unix.Signal{unix.SIGTERM, unix.SIGKILL} {
		if !e.matches() {
			// A zombie has no executable to inspect. Only a readable pidfd
			// proves it exited without needing to signal an unknown process.
			if n, err := unix.Poll(poll, 0); err == nil && n > 0 && poll[0].Revents&unix.POLLIN != 0 {
				return nil
			}
			return fmt.Errorf("cannot verify recorded child %d, manual reconciliation required", e.PID)
		}
		if err := unix.PidfdSendSignal(fd, sig, nil, 0); err != nil && !errors.Is(err, unix.ESRCH) {
			return err
		}
		deadline := time.Now().Add(5 * time.Second)
		for time.Now().Before(deadline) {
			n, err := unix.Poll(poll, 100)
			if errors.Is(err, unix.EINTR) {
				continue
			}
			if err != nil {
				return err
			}
			if n > 0 && poll[0].Revents&unix.POLLIN != 0 {
				return nil
			}
		}
	}
	return errors.New("child exit unverified")
}

func (r *Registry) Reconcile() error {
	for pid, e := range r.live {
		if err := reap(e); err != nil {
			return err
		}
		if err := r.Remove(pid); err != nil {
			return err
		}
	}
	return nil
}

func (r *Registry) Add(e RegistryEntry, args []string) error {
	r.mu.Lock()
	defer r.mu.Unlock()
	var err error
	e.Boot, e.Start, err = identity(e.PID)
	if err != nil {
		return err
	}
	e.ExeDev, e.ExeInode, err = executable(e.PID)
	if err != nil {
		return err
	}
	e.ArgsHash = argsHash(args)
	r.live[e.PID] = e
	return r.saveLocked()
}

func (r *Registry) Remove(pid int) error {
	r.mu.Lock()
	defer r.mu.Unlock()
	delete(r.live, pid)
	return r.saveLocked()
}

func (r *Registry) saveLocked() error {
	list := make([]RegistryEntry, 0, len(r.live))
	for _, e := range r.live {
		list = append(list, e)
	}
	f, err := os.CreateTemp(filepath.Dir(r.path), ".instances-*")
	if err != nil {
		return err
	}
	defer os.Remove(f.Name())
	if err = errors.Join(json.NewEncoder(f).Encode(list), f.Sync(), f.Close()); err != nil {
		return err
	}
	return os.Rename(f.Name(), r.path)
}

// Verify Linux's listening socket inode belongs to the process we started.
func ownsListener(pid, port int) bool {
	root := "/proc/" + strconv.Itoa(pid)
	raw, err := os.ReadFile(root + "/net/tcp")
	if err != nil {
		return false
	}
	addr := fmt.Sprintf("0100007F:%04X", port)
	for _, line := range strings.Split(string(raw), "\n") {
		f := strings.Fields(line)
		if len(f) < 10 || f[1] != addr || f[3] != "0A" {
			continue
		}
		entries, err := os.ReadDir(root + "/fd")
		if err != nil {
			return false
		}
		for _, ent := range entries {
			link, _ := os.Readlink(root + "/fd/" + ent.Name())
			if link == "socket:["+f[9]+"]" {
				return true
			}
		}
	}
	return false
}
