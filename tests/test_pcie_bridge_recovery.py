"""Offline failure injection for the Linux bridge and runtime-stop boundary."""

from pathlib import Path
import re
import subprocess
import tempfile
import unittest

SOURCE = Path(__file__).resolve().parents[1] / "kernel-open/nvidia/gpu_owner.c"


def function(name):
    source = SOURCE.read_text()
    match = re.search(r"^(?:static )?\w[\w *]*\b" + re.escape(name) + r"\(", source, re.MULTILINE)
    assert match is not None, name
    start = match.start()
    brace = source.index("{", start)
    depth = 1
    end = brace + 1
    while depth:
        depth += (source[end] == "{") - (source[end] == "}")
        end += 1
    return source[start:end]


class LinuxRecoveryTests(unittest.TestCase):
    def compile_run(self, source):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            (path / "test.c").write_text(source)
            subprocess.run(["cc", "-std=c11", "-Wall", "-Wextra", "-Werror",
                            str(path / "test.c"), "-o", str(path / "test")], check=True)
            subprocess.run([str(path / "test")], check=True)

    def test_bridge_gen6_and_failed_confirmation(self):
        self.compile_run(r'''
#include <assert.h>
#include <stdbool.h>
#include <stdint.h>
#include <stddef.h>
#include <errno.h>
typedef uint32_t u32;
typedef uint16_t u16;
struct device { int unused; };
struct pci_dev { int unused; };
struct nv_rs_pci { int unused; };
static struct device device;
static struct pci_dev bridge;
static u32 capability = 6;
static u16 tls = 6;
static int cap_error, tls_error, readback_error, write_error, writes;
#define PCI_EXP_LNKCAP 1
#define PCI_EXP_LNKCTL2 2
#define PCI_EXP_LNKCAP_SLS 15
#define PCI_EXP_LNKCTL2_TLS 15
static struct device *nv_rs_pci_device(struct nv_rs_pci *p) { (void)p; return &device; }
static struct pci_dev *to_pci_dev(struct device *p) { (void)p; return &bridge; }
static struct pci_dev *pci_upstream_bridge(struct pci_dev *p) { return p; }
static bool pci_is_pcie(struct pci_dev *p) { (void)p; return true; }
static int pcie_capability_read_dword(struct pci_dev *p, int reg, u32 *v)
{ (void)p; (void)reg; *v = capability; return cap_error; }
static int pcie_capability_read_word(struct pci_dev *p, int reg, u16 *v)
{ (void)p; (void)reg; *v = tls; return tls_error || (writes && readback_error); }
static int pcie_capability_write_word(struct pci_dev *p, int reg, u16 v)
{ (void)p; (void)reg; if (write_error) return write_error; tls = v; writes++; return 0; }
''' + "\n".join(function(name) for name in (
            "nv_rs_pci_upstream_max_gen", "nv_rs_pci_upstream_get_target_gen",
            "nv_rs_pci_upstream_set_target_gen")) + r'''
int main(void) {
    struct nv_rs_pci pci;
    assert(nv_rs_pci_upstream_max_gen(&pci) == 6);
    assert(nv_rs_pci_upstream_get_target_gen(&pci) == 6);
    assert(nv_rs_pci_upstream_set_target_gen(&pci, 3) == 0 && tls == 3);
    assert(nv_rs_pci_upstream_set_target_gen(&pci, 6) == 0 && tls == 6);
    assert(nv_rs_pci_upstream_set_target_gen(&pci, 7) == -EINVAL);
    capability = 7;
    assert(nv_rs_pci_upstream_max_gen(&pci) == ~0U);
    assert(nv_rs_pci_upstream_set_target_gen(&pci, 3) == -EINVAL);
    capability = 6;
    cap_error = -EIO;
    assert(nv_rs_pci_upstream_max_gen(&pci) == ~0U);
    assert(nv_rs_pci_upstream_set_target_gen(&pci, 3) == -EIO);
    cap_error = 0;
    writes = 0;
    readback_error = -EIO;
    assert(nv_rs_pci_upstream_set_target_gen(&pci, 3) == -EIO && tls == 3);
    return 0;
}
''')

    def test_parked_worker_failure_is_reported_after_stop(self):
        self.compile_run(r'''
#include <assert.h>
#include <stdbool.h>
#include <stddef.h>
#include <errno.h>
struct nv_rs_gpu_owner {
    int key, runtime_error, runtime_ready, runtime_stopped, runtime_exit_error;
    int runtime_lock, runtime_wq, runtime_stop;
    void *pci, *runtime_task;
    bool runtime_parked, runtime_started, runtime_stopping, runtime_stop_req;
};
#define NV_RS_MAX_RUNTIME_OWNERS 1
struct task_struct { int unused; };
static struct nv_rs_gpu_owner *nv_rs_runtime_owners[1];
static struct task_struct *nv_rs_runtime_tasks[1];
static unsigned long jiffies;
static int runtime_owner_lock, first_open_error, warning_count;
static bool stop_completes = true;
#define READ_ONCE(x) (x)
#define WRITE_ONCE(x, v) ((x) = (v))
#define smp_store_release(p, v) (*(p) = (v))
#define smp_load_acquire(p) (*(p))
#define dev_warn(...) (++warning_count)
static int nv_rs_gpu_first_open(int *key) { (void)key; return first_open_error; }
static void mutex_lock(int *lock) { (void)lock; }
static void mutex_unlock(int *lock) { (void)lock; }
static bool mutex_trylock(int *lock) { (void)lock; return true; }
static bool time_after_eq(unsigned long a, unsigned long b) { return a >= b; }
static bool time_before(unsigned long a, unsigned long b) { return a < b; }
static void msleep(int ms) { jiffies += ms; }
static int kthread_stop(struct task_struct *task) { (void)task; return 0; }
static void put_task_struct(struct task_struct *task) { (void)task; }
static bool try_wait_for_completion(int *completion) { return *completion; }
static void complete(int *completion) { *completion = 1; }
static void wake_up(int *wq) { (void)wq; }
static int msecs_to_jiffies(int ms) { return ms; }
static int wait_for_completion_timeout(int *completion, int timeout)
{ (void)timeout; return stop_completes && *completion; }
''' + "\n".join(function(name) for name in ("runtime_kthread_fn",
            "nv_rs_gpu_owner_runtime_stop_impl", "nv_rs_gpu_owner_runtime_stop",
            "nv_rs_gpu_owner_runtime_stop_bounded", "nv_rs_gpu_owner_runtime_reclaim_locked")) + r'''
int main(void) {
    struct nv_rs_gpu_owner owner = { .runtime_parked = true, .runtime_started = true };
    first_open_error = -ETIMEDOUT;
    nv_rs_runtime_owners[0] = &owner;
    assert(runtime_kthread_fn(&owner) == 0);
    assert(owner.runtime_exit_error == -ETIMEDOUT && owner.runtime_stopped);
    assert(!owner.runtime_ready);
    nv_rs_gpu_owner_runtime_stop(&owner);
    assert(warning_count == 1 && !owner.runtime_stopping && !owner.runtime_started);
    owner.runtime_started = owner.runtime_parked = true;
    first_open_error = 0;
    assert(runtime_kthread_fn(&owner) == 0);
    nv_rs_gpu_owner_runtime_stop(&owner);
    assert(warning_count == 1 && owner.runtime_exit_error == 0);
    owner.runtime_started = true;
    stop_completes = false;
    assert(!nv_rs_gpu_owner_runtime_stop_bounded(&owner, 10));
    assert(warning_count == 2 && owner.runtime_stopping);
    owner.runtime_exit_error = -EIO;
    owner.runtime_stopped = 0;
    assert(!nv_rs_gpu_owner_runtime_reclaim_locked(&owner));
    assert(warning_count == 2);
    owner.runtime_stopped = 1;
    assert(nv_rs_gpu_owner_runtime_reclaim_locked(&owner));
    assert(warning_count == 3 && !owner.runtime_stopping);
    assert(nv_rs_gpu_owner_runtime_reclaim_locked(&owner));
    assert(warning_count == 3);
    return 0;
}
''')

    def test_owner_remove_retries_xp_recovery_only_on_orderly_unbind(self):
        self.compile_run(r'''
#include <assert.h>
#include <stdbool.h>
#include <stdint.h>
#include <stddef.h>
typedef uint64_t u64;
struct nv_rs_gpu_key { u64 generation; };
struct nv_rs_pci { bool removed; };
struct miscdevice { int unused; };
struct nv_rs_gpu_owner {
    struct nv_rs_pci *pci;
    void *gpu;
    struct nv_rs_gpu_key key;
    struct miscdevice open_device;
    bool open_registered;
    bool registered;
};
static int seq, retry_seq, retire_seq, mark_pci_seq, retry_calls, retire_calls, err_logs;
static int retry_rc;
#define pr_err(...) (++err_logs)
static void nv_rs_gpu_mark_removed(void *g) { (void)g; }
static void misc_deregister(struct miscdevice *m) { (void)m; }
static int nv_rs_gpu_registry_retire(void *g, const struct nv_rs_gpu_key *k) { (void)g; (void)k; return 0; }
static void wait_operation(struct nv_rs_gpu_owner *o) { (void)o; }
static void unlock_operation(struct nv_rs_gpu_owner *o) { (void)o; }
static bool nv_rs_pci_is_removed(struct nv_rs_pci *p) { return p->removed; }
static int nv_rs_retry_xp_link_recovery(u64 gen, struct nv_rs_pci *p)
{ (void)gen; (void)p; retry_calls++; retry_seq = ++seq; return retry_rc; }
static void nv_rs_retire_link_recovery(u64 gen)
{ (void)gen; retire_calls++; retire_seq = ++seq; }
static int nv_rs_gpu_retry_gp100_hbm_restore(void *g) { (void)g; return 0; }
static void nv_rs_pci_mark_removed(struct nv_rs_pci *p)
{ p->removed = true; mark_pci_seq = ++seq; }
static void nv_rs_gpu_release_driver(void *g) { (void)g; }
''' + function("nv_rs_gpu_owner_remove") + r'''
int main(void) {
    struct nv_rs_pci pci = { .removed = false };
    struct nv_rs_gpu_owner owner = { .pci = &pci, .key = { .generation = 42 }, .registered = true };
    nv_rs_gpu_owner_remove(&owner);
    assert(retry_calls == 1 && retire_calls == 1 && err_logs == 0);
    assert(retry_seq < retire_seq && retire_seq < mark_pci_seq);

    /* Surprise removal: skip retry while still retiring generation. */
    struct nv_rs_pci gone = { .removed = true };
    struct nv_rs_gpu_owner owner2 = { .pci = &gone, .key = { .generation = 43 }, .registered = true };
    nv_rs_gpu_owner_remove(&owner2);
    assert(retry_calls == 1 && retire_calls == 2 && err_logs == 0);

    /* Orderly unbind where retry fails still logs and retires generation. */
    struct nv_rs_pci pci3 = { .removed = false };
    struct nv_rs_gpu_owner owner3 = { .pci = &pci3, .key = { .generation = 44 }, .registered = true };
    retry_rc = -5;
    nv_rs_gpu_owner_remove(&owner3);
    assert(retry_calls == 2 && retire_calls == 3 && err_logs == 1);
    return 0;
}
''')


if __name__ == "__main__":
    unittest.main()
