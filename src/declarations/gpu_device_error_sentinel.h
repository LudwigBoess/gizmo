/* gpu_device_error_sentinel.h -- device->host bridge for a device-side endrun.
 *
 * A device endrun cannot touch host MPI or the controlled-stop flag. Instead it
 * records the numeric code + source line into a per-TU managed sentinel; when
 * the host fence returns control, the post-kernel error check (gpu_error_check.h)
 * consumes the sentinel and routes to gizmo_request_controlled_stop, which
 * drains gracefully at the next all-rank poll. On CUDA, endrun traps after
 * recording so the kernel stops immediately. On AMD ROCm/HIP, a hardware trap
 * (s_trap 2) aborts the process asynchronously inside ROCr before fence()
 * returns or device printf flushes, so HIP flushes the sentinel to system scope
 * and ends the faulting wavefront with __builtin_amdgcn_endpgm() (s_endpgm),
 * preventing fall-through while still flushing printf and letting the host
 * post-fence check consume the sentinel cleanly. Other wavefronts skip
 * dependent work via gizmo_gpu_device_has_error(). Device code stays MPI-free;
 * the sentinel is the only device write.
 *
 * Storage is per-TU `static __managed__`, the same idiom and rationale as
 * gpu_all_mirror.h: this Makefile builds without -rdc, so a cross-TU shared
 * device symbol is not available. Per-TU is correct here because a kernel and
 * its own post-fence error check always live in the SAME translation unit, so
 * the check consumes the same TU's sentinel that the kernel wrote. This is NOT
 * a global cross-TU device error bus.
 *
 * No Kokkos dependency: __managed__ and device atomics are GPU-compiler
 * builtins, so this header is safe to include from the universally-included
 * macros.h.
 *
 * SYCL: device code may not touch any host variable and there is no managed
 * global, so the per-TU sentinel is a device_global (device memory, zero at
 * start). Copying it to the host costs a few microseconds, too much after every
 * kernel, so a device endrun also sets one process-wide flag in pinned host
 * memory, which the host check reads first and only then copies the sentinel.
 * The device stores to that flag plainly: Intel GPUs fault on device atomics
 * to host memory. Each TU learns the flag's address through its binding, run
 * once Kokkos is up (gizmo_sycl_register_tu_binding). There is no device trap
 * on SYCL (see GIZMO_GPU_DEVICE_TRAP in macros.h), so the work-item that
 * recorded the error carries on until its kernel ends.
 */
#ifndef GPU_DEVICE_ERROR_SENTINEL_H
#define GPU_DEVICE_ERROR_SENTINEL_H

#if defined(GIZMO_GPU_COMPILER) && defined(SYCL_LANGUAGE_VERSION)

#include <sycl/sycl.hpp>

struct gizmo_gpu_err_sentinel_t { int set; int code; int line; };
static sycl::ext::oneapi::experimental::device_global<struct gizmo_gpu_err_sentinel_t> gizmo_gpu_err_sentinel;
static sycl::ext::oneapi::experimental::device_global<volatile int *> gizmo_gpu_err_host_flag;

/* Defined in cooling/cooling.cc, which owns the Kokkos lifecycle. */
sycl::queue gizmo_sycl_queue(void);                          /* the default execution space's queue */
volatile int *gizmo_sycl_device_error_host_flag(void);       /* the process-wide flag; NULL before Kokkos is up */
void gizmo_sycl_register_tu_binding(void (*bind)(void));     /* runs bind once Kokkos is up (at once if it is) */

/* Points this TU's device code at the process-wide flag. The runtime would refuse only if no device image
   of this TU holds the pointer, and then no kernel of the TU can set the flag: nothing to bind. */
static void gizmo_gpu_err_sentinel_bind_this_tu(void)
{
    volatile int *flag = gizmo_sycl_device_error_host_flag();
    try {gizmo_sycl_queue().memcpy(gizmo_gpu_err_host_flag, &flag, sizeof(flag)).wait();}
    catch(const sycl::exception &) {}
}
namespace {
    __attribute__((constructor, used))
    static void _gizmo_gpu_err_sentinel_autoreg(void) {
        gizmo_sycl_register_tu_binding(gizmo_gpu_err_sentinel_bind_this_tu);
    }
}

static inline void gizmo_gpu_device_record_error(int code, int line) {
#if defined(__SYCL_DEVICE_ONLY__)
    sycl::atomic_ref<int, sycl::memory_order::relaxed, sycl::memory_scope::device,
                     sycl::access::address_space::global_space> set(gizmo_gpu_err_sentinel.get().set);
    int unset = 0;
    if(set.compare_exchange_strong(unset, 1)) {
        gizmo_gpu_err_sentinel.get().code = code;
        gizmo_gpu_err_sentinel.get().line = line;
    }
    volatile int *flag = gizmo_gpu_err_host_flag.get();
    if(flag) {*flag = 1;}
    sycl::atomic_fence(sycl::memory_order::seq_cst, sycl::memory_scope::system);
#else
    (void)code; (void)line;
#endif
}

static inline int gizmo_gpu_device_has_error(void) {
#if defined(__SYCL_DEVICE_ONLY__)
    return sycl::atomic_ref<int, sycl::memory_order::relaxed, sycl::memory_scope::device,
                            sycl::access::address_space::global_space>(gizmo_gpu_err_sentinel.get().set).load() != 0;
#else
    return 0;
#endif
}

/* Host pass: consume (read + clear) this TU's sentinel, as below. The process-wide flag is never
   cleared: once any device endrun has happened the run is stopping, and every later check then
   reads its own TU's sentinel. */
static inline int gizmo_gpu_consume_device_error(int *code, int *line) {
    volatile int *flag = gizmo_sycl_device_error_host_flag();
    if(!flag || !*flag) {return 0;}
    struct gizmo_gpu_err_sentinel_t s = {0, 0, 0};
    try {
        sycl::queue q = gizmo_sycl_queue();
        q.memcpy(&s, gizmo_gpu_err_sentinel, sizeof(s)).wait();
        if(!s.set) {return 0;}
        const struct gizmo_gpu_err_sentinel_t cleared = {0, 0, 0};
        q.memcpy(gizmo_gpu_err_sentinel, &cleared, sizeof(cleared)).wait();
    } catch(const sycl::exception &) {return 0;}   /* no device copy in this TU: none of its kernels can have written one */
    if(code) { *code = s.code; }
    if(line) { *line = s.line; }
    return 1;
}

#elif defined(GIZMO_GPU_COMPILER)

struct gizmo_gpu_err_sentinel_t { int set; int code; int line; };
static __managed__ struct gizmo_gpu_err_sentinel_t gizmo_gpu_err_sentinel = {0, 0, 0};

/* HD (not __device__-only): host-side management functions that call endrun still
 * get compiled in the device pass, and clang rejects a __device__-only callee from
 * a __host__ caller (nvcc prunes it silently). The sentinel write is device-only;
 * on host this is a no-op (the host endrun path is the soft-stop request, which
 * does not route through here). first-set-wins; we trap immediately after, and the
 * host-side request is itself first-set-wins, so a benign race is fine. */
static __host__ __device__ inline void gizmo_gpu_device_record_error(int code, int line) {
#if defined(__CUDA_ARCH__) || __HIP_DEVICE_COMPILE__
    if(atomicCAS(&gizmo_gpu_err_sentinel.set, 0, 1) == 0) {
        gizmo_gpu_err_sentinel.code = code;
        gizmo_gpu_err_sentinel.line = line;
        __threadfence_system();
    }
#else
    (void)code; (void)line;
#endif
}

static __host__ __device__ inline int gizmo_gpu_device_has_error(void) {
#if defined(__HIP_DEVICE_COMPILE__) && __HIP_DEVICE_COMPILE__
    return __atomic_load_n(&gizmo_gpu_err_sentinel.set, __ATOMIC_RELAXED) != 0;
#elif defined(__CUDA_ARCH__)
    return (*(const volatile int *)&gizmo_gpu_err_sentinel.set) != 0;
#else
    return 0;
#endif
}

/* Host pass: consume (read + clear) this TU's sentinel. Returns 1 if a device
 * endrun was recorded since the last consume, else 0. Clearing avoids a later
 * check on the same TU re-reporting a stale device error. */
static inline int gizmo_gpu_consume_device_error(int *code, int *line) {
    if(gizmo_gpu_err_sentinel.set) {
        if(code) { *code = gizmo_gpu_err_sentinel.code; }
        if(line) { *line = gizmo_gpu_err_sentinel.line; }
        gizmo_gpu_err_sentinel.set = 0;
        return 1;
    }
    return 0;
}

#else  /* host-only build (e.g. Mac OpenMP): no device sentinel */

static inline int gizmo_gpu_consume_device_error(int *code, int *line) {
    (void)code; (void)line; return 0;
}

static inline int gizmo_gpu_device_has_error(void) {
    return 0;
}

#endif /* GIZMO_GPU_COMPILER */

#endif /* GPU_DEVICE_ERROR_SENTINEL_H */
