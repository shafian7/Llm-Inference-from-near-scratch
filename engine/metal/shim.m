// A minimal C interface to Metal, for Python's ctypes. Built by engine/gpu.py with the
// system clang:  clang -fobjc-arc -dynamiclib -framework Metal -framework Foundation
//
// Concepts:
//   device     the GPU
//   buffer     a block of memory. With MTLResourceStorageModeShared it lives in the
//              unified memory both CPU and GPU address, so NumPy can wrap its contents
//              pointer and read/write it directly: no copies in either direction.
//   pipeline   one compiled kernel function, ready to dispatch
//   plan       our own thing: a recorded list of dispatches (kernel, buffers, small
//              constant arguments, grid size). One decode step = one plan, replayed every
//              token into a fresh command buffer.

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <string.h>

static id<MTLDevice> g_device;

static id<MTLDevice> device(void) {
    if (!g_device) g_device = MTLCreateSystemDefaultDevice();
    return g_device;
}

@interface Ctx : NSObject
@property(strong) id<MTLCommandQueue> queue;
@property(strong) NSMutableArray<id<MTLComputePipelineState>>* pipes;
@end
@implementation Ctx
@end

@interface Dispatch : NSObject
@property(assign) int pipe;
@property(strong) NSArray* buffers;  // id<MTLBuffer>
@property(strong) NSData* args;      // bound with setBytes after the buffers
@property(assign) MTLSize grid;      // threadgroups per grid
@property(assign) MTLSize group;     // threads per threadgroup
@end
@implementation Dispatch
@end

// --- context: compile the kernel source once -------------------------------------------

void* mtl_ctx_new(const char* source, const char** names, int n, char* err, int errlen) {
    @autoreleasepool {
        if (!device()) { snprintf(err, errlen, "no Metal device"); return NULL; }
        NSError* e = nil;
        MTLCompileOptions* opts = [MTLCompileOptions new];
        opts.mathMode = MTLMathModeSafe;  // no fast-math: keep IEEE behaviour for the comparisons
        id<MTLLibrary> lib = [device() newLibraryWithSource:@(source) options:opts error:&e];
        if (!lib) { snprintf(err, errlen, "%s", e.localizedDescription.UTF8String); return NULL; }
        Ctx* c = [Ctx new];
        c.queue = [device() newCommandQueue];
        c.pipes = [NSMutableArray new];
        for (int i = 0; i < n; i++) {
            id<MTLFunction> f = [lib newFunctionWithName:@(names[i])];
            if (!f) { snprintf(err, errlen, "kernel %s not found", names[i]); return NULL; }
            id<MTLComputePipelineState> p = [device() newComputePipelineStateWithFunction:f error:&e];
            if (!p) { snprintf(err, errlen, "%s: %s", names[i], e.localizedDescription.UTF8String); return NULL; }
            [c.pipes addObject:p];
        }
        return (void*)CFBridgingRetain(c);
    }
}

void mtl_release(void* obj) {
    if (obj) CFRelease(obj);
}

// --- buffers ------------------------------------------------------------------------------

void* mtl_buf_new(size_t nbytes) {
    id<MTLBuffer> b = [device() newBufferWithLength:(nbytes ? nbytes : 4) options:MTLResourceStorageModeShared];
    return b ? (void*)CFBridgingRetain(b) : NULL;
}

void* mtl_buf_ptr(void* buf) {
    return [(__bridge id<MTLBuffer>)buf contents];
}

// --- plans --------------------------------------------------------------------------------

void* mtl_plan_new(void) {
    return (void*)CFBridgingRetain([NSMutableArray new]);
}

void mtl_plan_add(void* plan, int pipe, int nbuf, void** bufs, const void* args, int argslen,
                  unsigned gx, unsigned gy, unsigned gz, unsigned tx, unsigned ty, unsigned tz) {
    Dispatch* d = [Dispatch new];
    d.pipe = pipe;
    NSMutableArray* bs = [NSMutableArray arrayWithCapacity:nbuf];
    for (int i = 0; i < nbuf; i++) [bs addObject:(__bridge id<MTLBuffer>)bufs[i]];
    d.buffers = bs;
    d.args = argslen > 0 ? [NSData dataWithBytes:args length:argslen] : nil;
    d.grid = MTLSizeMake(gx, gy, gz);
    d.group = MTLSizeMake(tx, ty, tz);
    [(__bridge NSMutableArray*)plan addObject:d];
}

int mtl_plan_len(void* plan) {
    return (int)[(__bridge NSMutableArray*)plan count];
}

// Encode every dispatch of the given plans, in order, into ONE command buffer, run it, and
// wait. The encoder is serial (the default), so each dispatch sees the previous one's
// writes. Returns GPU execution time in milliseconds, or -1 on error.
double mtl_run(void* ctx, void** plans, int nplans, char* err, int errlen) {
    @autoreleasepool {
        Ctx* c = (__bridge Ctx*)ctx;
        id<MTLCommandBuffer> cb = [c.queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        for (int p = 0; p < nplans; p++) {
            for (Dispatch* d in (__bridge NSMutableArray*)plans[p]) {
                [enc setComputePipelineState:c.pipes[d.pipe]];
                NSUInteger i = 0;
                for (id<MTLBuffer> b in d.buffers) [enc setBuffer:b offset:0 atIndex:i++];
                if (d.args) [enc setBytes:d.args.bytes length:d.args.length atIndex:i];
                [enc dispatchThreadgroups:d.grid threadsPerThreadgroup:d.group];
            }
        }
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.error) {
            snprintf(err, errlen, "%s", cb.error.localizedDescription.UTF8String);
            return -1.0;
        }
        return (cb.GPUEndTime - cb.GPUStartTime) * 1e3;
    }
}

void mtl_device_name(char* out, int outlen) {
    snprintf(out, outlen, "%s", device() ? device().name.UTF8String : "none");
}
