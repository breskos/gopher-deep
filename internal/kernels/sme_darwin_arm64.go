//go:build !purego

package kernels

import (
	"syscall"
	"unsafe"
)

// smeVectors returns the length of the vectors of the matrix extension in bytes, or 0.
func smeVectors() int {
	if v, err := syscall.SysctlUint32("hw.optional.arm.FEAT_SME"); err != nil || v != 1 {
		return 0
	}
	v, err := syscall.SysctlUint32("hw.optional.arm.sme_max_svl_b")
	if err != nil {
		return 0
	}
	return int(v)
}

// The signals that stay open while the matrix extension computes: those of faults, which
// cannot wait.
const faults = 1<<(syscall.SIGILL-1) | 1<<(syscall.SIGTRAP-1) | 1<<(syscall.SIGABRT-1) |
	1<<(syscall.SIGFPE-1) | 1<<(syscall.SIGBUS-1) | 1<<(syscall.SIGSEGV-1)

// smeQuiet is quiet, or a failure in tests.
var smeQuiet = quiet

// quiet holds back the other signals of the calling thread, such as those with which the
// runtime interrupts goroutines: the operating system does not keep the state of the matrix
// extension for a signal handler. It returns the previous mask, and false if that failed.
func quiet() (uint32, bool) {
	set, old := uint32(^uint32(faults)), uint32(0)
	_, _, err := syscall.RawSyscall(syscall.SYS___PTHREAD_SIGMASK, 1, uintptr(unsafe.Pointer(&set)), uintptr(unsafe.Pointer(&old)))
	return old, err == 0
}

// smeLoud restores the mask of smeQuiet. The signals that came meanwhile arrive now.
// It cannot fail where smeQuiet succeeded.
func smeLoud(old uint32) {
	_, _, _ = syscall.RawSyscall(syscall.SYS___PTHREAD_SIGMASK, 3, uintptr(unsafe.Pointer(&old)), 0)
}
