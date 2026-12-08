// reuse: native RE-USE voice cleaner for macOS (no Python). Uses reuse_engine.c.
//   reuse devices
//   reuse live [--input NAME] [--output "BlackHole 2ch"] [--rate 16000] [--layers 4] [--seconds N]
//   reuse file IN OUT [--rate 16000] [--layers 4]
//   reuse bench [--rate 16000] [--layers 4]
// Weights: $REUSE_WEIGHTS, else reuse_rt.bin next to the binary.
#include <pthread.h>
#include <signal.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifdef __APPLE__
#include <AudioToolbox/AudioToolbox.h>
#include <CoreAudio/CoreAudio.h>
#include <dispatch/dispatch.h>
#include <mach-o/dyld.h>
#include <mach/mach_time.h>
#include <libgen.h>
#include <sys/resource.h>
#include <unistd.h>
#include <os/workgroup.h>
#else  // Windows: file decode/encode with miniaudio; live/devices not ported yet
#include <windows.h>
#include <strings.h>
#define MA_NO_ENGINE
#define MA_NO_GENERATION
#define MA_NO_RESOURCE_MANAGER
#define MA_NO_NODE_GRAPH
#define MINIAUDIO_IMPLEMENTATION
#include "miniaudio.h"
void *_NSConcreteStackBlock[32], *_NSConcreteGlobalBlock[32];  // clang blocks in reuse_engine.c capture by value only: no runtime needed
#endif

void *re_live_create(const char *weights, int sr, int layers);
int re_live_hop(void *lp);
void re_live_process(void *lp, const float *x, float *out);
void re_live_set_enhanced(void *lp, int on);
void re_live_set_threads(void *lp, int n);
int re_rt_self(double period_ms, double comp_ms);
void re_set_realtime(double period_ms, double comp_ms);
#ifdef __APPLE__
void re_set_workgroup(void *wg);
#endif

// ---------- args ----------
static const char *arg_s(int argc, char **argv, const char *k, const char *def) {
    for (int i = 0; i < argc - 1; i++) if (!strcmp(argv[i], k)) return argv[i + 1];
    return def;
}
static int arg_i(int argc, char **argv, const char *k, int def) { const char *s = arg_s(argc, argv, k, NULL); return s ? atoi(s) : def; }
static const char *weights_path(void) {
    const char *env = getenv("REUSE_WEIGHTS"); if (env) return env;
#ifndef __APPLE__
    static char wbuf[MAX_PATH + 32]; DWORD n = GetModuleFileNameA(NULL, wbuf, MAX_PATH); char *sl = strrchr(wbuf, '\\');
    if (n && sl) { strcpy(sl + 1, "reuse_rt.bin"); return wbuf; }
    return "reuse_rt.bin";
#else
    static char buf[PATH_MAX], out[PATH_MAX + 32]; uint32_t n = sizeof buf;
    if (_NSGetExecutablePath(buf, &n) == 0) { char *real = realpath(buf, NULL); snprintf(out, sizeof out, "%s/reuse_rt.bin", dirname(real ? real : buf)); free(real); return out; }
    return "reuse_rt.bin";
#endif
}
// default worker count by model rate (M3 Air, 4 layers): the hop must stay well under the 15 ms real-time budget,
// or macOS demotes the thread. 16 kHz: 1 (9 ms), 24/32 kHz: 2 (7/9 ms), 48 kHz: 4 (8.7 ms; 2 threads hit 13 ms and glitch).
#ifdef _WIN32
static int auto_threads(int rate) { return rate > 16000 ? 2 : 1; }  // 2 physical cores; hyperthreads share one FMA unit
#else
static int auto_threads(int rate) { return rate > 32000 ? 4 : rate > 16000 ? 2 : 1; }
#endif
static int cmp_d(const void *a, const void *b) { double x = *(double *)a, y = *(double *)b; return (x > y) - (x < y); }
// ---------- SPSC ring ----------
typedef struct { float *buf; int cap; _Atomic long long w, r; } Ring;
static void ring_init(Ring *q, int cap) { q->buf = calloc(cap, 4); q->cap = cap; atomic_init(&q->w, 0); atomic_init(&q->r, 0); }
static long long ring_avail(Ring *q) { return atomic_load(&q->w) - atomic_load(&q->r); }
static int ring_write(Ring *q, const float *x, int n) {  // drops on overflow (returns written)
    long long w = atomic_load(&q->w), r = atomic_load(&q->r); int space = q->cap - (int)(w - r); if (n > space) n = space;
    for (int i = 0; i < n; i++) q->buf[(w + i) % q->cap] = x[i];
    atomic_store(&q->w, w + n); return n;
}
static int ring_read(Ring *q, float *x, int n) {
    long long w = atomic_load(&q->w), r = atomic_load(&q->r); int have = (int)(w - r); if (n > have) n = have;
    for (int i = 0; i < n; i++) x[i] = q->buf[(r + i) % q->cap];
    atomic_store(&q->r, r + n); return n;
}

#ifdef __APPLE__
static double now_ms(void) { static mach_timebase_info_data_t tb; if (!tb.denom) mach_timebase_info(&tb); return mach_absolute_time() * (double)tb.numer / tb.denom / 1e6; }
#define CK(x) do { OSStatus _s = (x); if (_s) { fprintf(stderr, "CoreAudio error %d at %s:%d (%s)\n", (int)_s, __FILE__, __LINE__, #x); exit(1); } } while (0)

// ---------- devices ----------
static int list_devices(AudioDeviceID **out) {
    AudioObjectPropertyAddress a = {kAudioHardwarePropertyDevices, kAudioObjectPropertyScopeGlobal, kAudioObjectPropertyElementMain};
    UInt32 sz = 0; AudioObjectGetPropertyDataSize(kAudioObjectSystemObject, &a, 0, NULL, &sz);
    *out = malloc(sz); AudioObjectGetPropertyData(kAudioObjectSystemObject, &a, 0, NULL, &sz, *out);
    return (int)(sz / sizeof(AudioDeviceID));
}
static void dev_name(AudioDeviceID d, char *buf, int n) {
    AudioObjectPropertyAddress a = {kAudioObjectPropertyName, kAudioObjectPropertyScopeGlobal, kAudioObjectPropertyElementMain};
    CFStringRef s = NULL; UInt32 sz = sizeof s; buf[0] = 0;
    if (!AudioObjectGetPropertyData(d, &a, 0, NULL, &sz, &s) && s) { CFStringGetCString(s, buf, n, kCFStringEncodingUTF8); CFRelease(s); }
}
static int dev_channels(AudioDeviceID d, int input) {
    AudioObjectPropertyAddress a = {kAudioDevicePropertyStreamConfiguration, input ? kAudioObjectPropertyScopeInput : kAudioObjectPropertyScopeOutput, kAudioObjectPropertyElementMain};
    UInt32 sz = 0; if (AudioObjectGetPropertyDataSize(d, &a, 0, NULL, &sz) || !sz) return 0;
    AudioBufferList *bl = malloc(sz); int ch = 0;
    if (!AudioObjectGetPropertyData(d, &a, 0, NULL, &sz, bl)) for (UInt32 i = 0; i < bl->mNumberBuffers; i++) ch += bl->mBuffers[i].mNumberChannels;
    free(bl); return ch;
}
static double dev_rate(AudioDeviceID d) {
    AudioObjectPropertyAddress a = {kAudioDevicePropertyNominalSampleRate, kAudioObjectPropertyScopeGlobal, kAudioObjectPropertyElementMain};
    Float64 r = 0; UInt32 sz = sizeof r; AudioObjectGetPropertyData(d, &a, 0, NULL, &sz, &r); return r;
}
static AudioDeviceID default_dev(int input) {
    AudioObjectPropertyAddress a = {input ? kAudioHardwarePropertyDefaultInputDevice : kAudioHardwarePropertyDefaultOutputDevice, kAudioObjectPropertyScopeGlobal, kAudioObjectPropertyElementMain};
    AudioDeviceID d = 0; UInt32 sz = sizeof d; AudioObjectGetPropertyData(kAudioObjectSystemObject, &a, 0, NULL, &sz, &d); return d;
}
static AudioDeviceID find_dev(const char *needle, int input) {
    if (!needle) return default_dev(input);
    AudioDeviceID *ds; int n = list_devices(&ds); AudioDeviceID found = 0; char name[256];
    for (int i = 0; i < n && !found; i++) {
        dev_name(ds[i], name, sizeof name);
        if (strcasestr(name, needle) && dev_channels(ds[i], input) > 0) found = ds[i];
    }
    free(ds); return found;
}
static int cmd_devices(void) {
    AudioDeviceID *ds; int n = list_devices(&ds); char name[256];
    AudioDeviceID di = default_dev(1), dout = default_dev(0);
    for (int i = 0; i < n; i++) {
        dev_name(ds[i], name, sizeof name);
        printf("%-40s in %2d  out %2d  %6.0f Hz%s%s\n", name, dev_channels(ds[i], 1), dev_channels(ds[i], 0), dev_rate(ds[i]),
               ds[i] == di ? "  [default input]" : "", ds[i] == dout ? "  [default output]" : "");
    }
    free(ds); return 0;
}

// ---------- live ----------
typedef struct {
    AudioUnit in_unit, out_unit; Ring in_ring, out_ring; dispatch_semaphore_t sem;
    void *live; int hop, rate, out_ch; double dev_in_rate; AudioConverterRef conv;
    float *render_buf, *conv_src; int conv_src_n, conv_src_pos;
    _Atomic int stop, underruns, overruns; long hops, late, late_at[16]; double *proc_ms; long proc_cap;
    float *tap; long tap_n, tap_cap; const char *feed_path; _Atomic int feed_done; int realtime; os_workgroup_t _Atomic wg;
} App;
static App g;

static OSStatus in_cb(void *ref, AudioUnitRenderActionFlags *flags, const AudioTimeStamp *ts, UInt32 bus, UInt32 frames, AudioBufferList *unused) {
    AudioBufferList bl = {1, {{1, frames * 4, g.render_buf}}};
    OSStatus s = AudioUnitRender(g.in_unit, flags, ts, bus, frames, &bl);
    if (!s) { if (ring_write(&g.in_ring, g.render_buf, (int)frames) < (int)frames) atomic_fetch_add(&g.overruns, 1); dispatch_semaphore_signal(g.sem); }
    return s;
}
static OSStatus out_cb(void *ref, AudioUnitRenderActionFlags *flags, const AudioTimeStamp *ts, UInt32 bus, UInt32 frames, AudioBufferList *io) {
    float tmp[4096]; int n = frames > 4096 ? 4096 : (int)frames;
    int got = ring_read(&g.out_ring, tmp, n);
    if (got < n) { memset(tmp + got, 0, (n - got) * 4); atomic_fetch_add(&g.underruns, 1); }
    float *o = io->mBuffers[0].mData;  // interleaved out_ch channels
    for (int i = 0; i < n; i++) for (int c = 0; c < g.out_ch; c++) o[i * g.out_ch + c] = tmp[i];
    return noErr;
}
static OSStatus conv_proc(AudioConverterRef c, UInt32 *npk, AudioBufferList *io, AudioStreamPacketDescription **d, void *ref) {
    int left = g.conv_src_n - g.conv_src_pos;
    if (left <= 0) { *npk = 0; return 'nomo'; }  // no more input right now; converter keeps its state
    if ((int)*npk > left) *npk = left;
    io->mBuffers[0].mData = g.conv_src + g.conv_src_pos; io->mBuffers[0].mDataByteSize = *npk * 4; io->mBuffers[0].mNumberChannels = 1;
    g.conv_src_pos += *npk; return noErr;
}
static void *worker(void *arg) {
    double hop_ms = 1000.0 * g.hop / g.rate;
    if (g.realtime) { if (re_rt_self(hop_ms, hop_ms * 0.75)) fprintf(stderr, "warning: real-time scheduling refused\n"); }
    else pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);  // stay on performance cores
    int H = g.hop; float *pend = calloc(H * 64, 4), *y = calloc(H, 4), *conv_out = calloc(H * 64, 4); int npend = 0;
    g.conv_src = calloc(48000, 4);
    int joined = 0; os_workgroup_join_token_s tok;
    while (!atomic_load(&g.stop)) {
        dispatch_semaphore_wait(g.sem, dispatch_time(DISPATCH_TIME_NOW, 200 * NSEC_PER_MSEC));
        os_workgroup_t wg = atomic_load(&g.wg);
        if (!joined && wg) { joined = 1; if (os_workgroup_join(wg, &tok)) { joined = 2; fprintf(stderr, "warning: worker could not join audio workgroup\n"); } }
        g.conv_src_n = ring_read(&g.in_ring, g.conv_src, 48000); g.conv_src_pos = 0;
        if (!g.conv_src_n) continue;
        if (g.conv) {  // device rate -> model rate
            for (;;) {
                UInt32 want = (UInt32)(H * 64 - npend); if (!want) break;
                AudioBufferList bl = {1, {{1, want * 4, conv_out}}};
                OSStatus s = AudioConverterFillComplexBuffer(g.conv, conv_proc, NULL, &want, &bl, NULL);
                memcpy(pend + npend, conv_out, want * 4); npend += want;
                if (s == 'nomo' || want == 0) break;
            }
        } else { int n = g.conv_src_n; if (npend + n > H * 64) n = H * 64 - npend; memcpy(pend + npend, g.conv_src, n * 4); npend += n; }
        int off = 0;
        while (npend - off >= H) {
            double t0 = now_ms(); re_live_process(g.live, pend + off, y); double dt = now_ms() - t0;
            if (g.hops < g.proc_cap) g.proc_ms[g.hops] = dt;
            if (dt > 1000.0 * H / g.rate) { if (g.late < 16) g.late_at[g.late] = g.hops; g.late++; }
            g.hops++;
            ring_write(&g.out_ring, y, H); off += H;
            if (g.tap && g.tap_n + H <= g.tap_cap) { memcpy(g.tap + g.tap_n, y, H * 4); g.tap_n += H; }
        }
        memmove(pend, pend + off, (npend - off) * 4); npend -= off;
    }
    if (joined == 1) os_workgroup_leave(atomic_load(&g.wg), &tok);
    return NULL;
}
static AudioStreamBasicDescription fmt(double rate, int ch);
// test hook: play a file into the input ring at real-time pace (stands in for a 48 kHz mic)
static void *feeder(void *arg) {
    CFURLRef u = CFURLCreateFromFileSystemRepresentation(NULL, (const UInt8 *)g.feed_path, strlen(g.feed_path), false);
    ExtAudioFileRef f; CK(ExtAudioFileOpenURL(u, &f));
    AudioStreamBasicDescription cl = fmt(g.dev_in_rate, 1);
    CK(ExtAudioFileSetProperty(f, kExtAudioFileProperty_ClientDataFormat, sizeof cl, &cl));
    int chunk = (int)g.dev_in_rate / 100; float *b = calloc(chunk, 4); double t = now_ms();
    while (!atomic_load(&g.stop)) {
        UInt32 n = chunk; AudioBufferList bl = {1, {{1, n * 4, b}}}; CK(ExtAudioFileRead(f, &n, &bl));
        if (!n) break;
        ring_write(&g.in_ring, b, n); dispatch_semaphore_signal(g.sem);
        t += 10.0; double w = t - now_ms(); if (w > 0) usleep((useconds_t)(w * 1000));
    }
    ExtAudioFileDispose(f); atomic_store(&g.feed_done, 1); return NULL;
}
static AudioUnit make_unit(AudioDeviceID dev, int input) {
    AudioComponentDescription cd = {kAudioUnitType_Output, kAudioUnitSubType_HALOutput, kAudioUnitManufacturer_Apple, 0, 0};
    AudioUnit u; CK(AudioComponentInstanceNew(AudioComponentFindNext(NULL, &cd), &u));
    UInt32 on = 1, off = 0;
    CK(AudioUnitSetProperty(u, kAudioOutputUnitProperty_EnableIO, kAudioUnitScope_Input, 1, input ? &on : &off, 4));
    CK(AudioUnitSetProperty(u, kAudioOutputUnitProperty_EnableIO, kAudioUnitScope_Output, 0, input ? &off : &on, 4));
    CK(AudioUnitSetProperty(u, kAudioOutputUnitProperty_CurrentDevice, kAudioUnitScope_Global, 0, &dev, sizeof dev));
    return u;
}
static AudioStreamBasicDescription fmt(double rate, int ch) {
    AudioStreamBasicDescription f = {0};
    f.mSampleRate = rate; f.mFormatID = kAudioFormatLinearPCM; f.mFormatFlags = kAudioFormatFlagIsFloat | kAudioFormatFlagIsPacked;
    f.mChannelsPerFrame = ch; f.mBitsPerChannel = 32; f.mFramesPerPacket = 1; f.mBytesPerFrame = f.mBytesPerPacket = 4 * ch;
    return f;
}
static void on_sigint(int s) { atomic_store(&g.stop, 1); }

static int cmd_live(int argc, char **argv) {
    const char *in_name = arg_s(argc, argv, "--input", NULL), *out_name = arg_s(argc, argv, "--output", "BlackHole 2ch");
    g.rate = arg_i(argc, argv, "--rate", 16000); int layers = arg_i(argc, argv, "--layers", 4), secs = arg_i(argc, argv, "--seconds", 0);
    g.feed_path = arg_s(argc, argv, "--input-file", NULL);
    AudioDeviceID din = g.feed_path ? 0 : find_dev(in_name, 1), dout = find_dev(out_name, 0);
    if ((!din && !g.feed_path) || !dout) { fprintf(stderr, "device not found (input %s, output %s). Run: reuse devices\n", in_name ? in_name : "default", out_name); return 1; }
    char ni[256], no[256]; if (din) dev_name(din, ni, sizeof ni); else snprintf(ni, sizeof ni, "file %s", g.feed_path); dev_name(dout, no, sizeof no);
    g.live = re_live_create(weights_path(), g.rate, layers);
    if (g.live) re_live_set_threads(g.live, arg_i(argc, argv, "--threads", auto_threads(arg_i(argc, argv, "--rate", 16000))));
    g.realtime = arg_i(argc, argv, "--realtime", 1);
    if (g.realtime) re_set_realtime(1000.0 * re_live_hop(g.live) / g.rate, 0.75 * 1000.0 * re_live_hop(g.live) / g.rate);
    if (!g.live) { fprintf(stderr, "cannot load model (weights %s, rate %d, layers %d)\n", weights_path(), g.rate, layers); return 1; }
    g.hop = re_live_hop(g.live); g.dev_in_rate = din ? dev_rate(din) : arg_i(argc, argv, "--feed-rate", 48000);
    const char *tap = arg_s(argc, argv, "--tap", NULL); if (tap) { g.tap_cap = (long)g.rate * 600; g.tap = malloc(g.tap_cap * 4); } g.out_ch = 2;
    g.proc_cap = 1 << 20; g.proc_ms = malloc(g.proc_cap * sizeof(double));
    ring_init(&g.in_ring, (int)g.dev_in_rate * 2); ring_init(&g.out_ring, g.rate * 2); g.sem = dispatch_semaphore_create(0);
    g.render_buf = calloc(16384, 4);
    if ((int)g.dev_in_rate != g.rate) {
        AudioStreamBasicDescription a = fmt(g.dev_in_rate, 1), b = fmt(g.rate, 1);
        CK(AudioConverterNew(&a, &b, &g.conv));
        UInt32 q = kAudioConverterQuality_High; AudioConverterSetProperty(g.conv, kAudioConverterSampleRateConverterQuality, 4, &q);
    }
    // input unit: client format = mono float at the device rate (AUHAL does not resample input)
    if (din) {
        g.in_unit = make_unit(din, 1);
        AudioStreamBasicDescription fi = fmt(g.dev_in_rate, 1);
        CK(AudioUnitSetProperty(g.in_unit, kAudioUnitProperty_StreamFormat, kAudioUnitScope_Output, 1, &fi, sizeof fi));
        AURenderCallbackStruct icb = {in_cb, NULL};
        CK(AudioUnitSetProperty(g.in_unit, kAudioOutputUnitProperty_SetInputCallback, kAudioUnitScope_Global, 0, &icb, sizeof icb));
    }
    // output unit: client format = 2ch interleaved float at the model rate (AUHAL resamples output)
    g.out_unit = make_unit(dout, 0);
    AudioStreamBasicDescription fo = fmt(g.rate, g.out_ch);
    CK(AudioUnitSetProperty(g.out_unit, kAudioUnitProperty_StreamFormat, kAudioUnitScope_Input, 0, &fo, sizeof fo));
    AURenderCallbackStruct ocb = {out_cb, NULL};
    CK(AudioUnitSetProperty(g.out_unit, kAudioUnitProperty_SetRenderCallback, kAudioUnitScope_Input, 0, &ocb, sizeof ocb));
    if (din) CK(AudioUnitInitialize(g.in_unit)); CK(AudioUnitInitialize(g.out_unit));
    int cushion = arg_i(argc, argv, "--cushion", 3);  // hops of jitter buffer before output starts
    float pre[4096] = {0}; ring_write(&g.out_ring, pre, g.hop * cushion);
    pthread_t th; pthread_create(&th, NULL, worker, NULL);
    signal(SIGINT, on_sigint);
    if (din) CK(AudioOutputUnitStart(g.in_unit)); CK(AudioOutputUnitStart(g.out_unit));
    pthread_t fth; if (g.feed_path) pthread_create(&fth, NULL, feeder, NULL);
    if (g.realtime && arg_i(argc, argv, "--workgroup", 1)) {  // join the output device's IO workgroup (Apple's pattern for helper RT threads)
        os_workgroup_t wg = NULL; UInt32 wsz = sizeof wg;
        if (!AudioUnitGetProperty(g.out_unit, kAudioOutputUnitProperty_OSWorkgroup, kAudioUnitScope_Global, 0, &wg, &wsz) && wg) { re_set_workgroup(wg); atomic_store(&g.wg, wg); }
        else fprintf(stderr, "note: output device has no IO workgroup\n");
    }
    printf("reuse live: %s (%.0f Hz) -> RE-USE %d Hz, %d layers -> %s | latency ~%.0f ms | Enter = toggle Enhanced/Raw, Ctrl+C = stop\n",
           ni, g.dev_in_rate, g.rate, layers, no, 1000.0 * g.hop * (2 + cushion) / g.rate);
    int enhanced = 1; double t_end = secs ? now_ms() + secs * 1000.0 : 0;
    if (!secs) {
        fd_set fs; struct timeval tv;
        while (!atomic_load(&g.stop)) {
            FD_ZERO(&fs); FD_SET(0, &fs); tv.tv_sec = 0; tv.tv_usec = 200000;
            if (select(1, &fs, NULL, NULL, &tv) > 0) { char line[64]; if (!fgets(line, sizeof line, stdin)) break;
                enhanced = !enhanced; re_live_set_enhanced(g.live, enhanced); printf(enhanced ? "ENHANCED\n" : "RAW\n"); fflush(stdout); }
        }
    } else while (!atomic_load(&g.stop) && now_ms() < t_end && !(g.feed_path && atomic_load(&g.feed_done))) usleep(50000);
    if (g.feed_path) usleep(300000);  // let the tail drain
    atomic_store(&g.stop, 1);
    if (din) AudioOutputUnitStop(g.in_unit); AudioOutputUnitStop(g.out_unit); pthread_join(th, NULL);
    if (g.feed_path) pthread_join(fth, NULL);
    if (tap) {
        CFURLRef tu = CFURLCreateFromFileSystemRepresentation(NULL, (const UInt8 *)tap, strlen(tap), false);
        AudioStreamBasicDescription tf = fmt(g.rate, 1); ExtAudioFileRef tfh;
        CK(ExtAudioFileCreateWithURL(tu, kAudioFileWAVEType, &tf, NULL, kAudioFileFlags_EraseFile, &tfh));
        AudioBufferList bl = {1, {{1, (UInt32)(g.tap_n * 4), g.tap}}}; CK(ExtAudioFileWrite(tfh, (UInt32)g.tap_n, &bl)); ExtAudioFileDispose(tfh);
        printf("tap: %.1f s written to %s\n", g.tap_n / (double)g.rate, tap);
    }
    long n = g.hops < g.proc_cap ? g.hops : g.proc_cap; double med = 0, p95 = 0;
    if (n) { qsort(g.proc_ms, n, sizeof(double), cmp_d); med = g.proc_ms[n / 2]; p95 = g.proc_ms[(long)(n * 0.95)]; }
    if (g.late) { printf("late hops at index:"); for (long i = 0; i < g.late && i < 16; i++) printf(" %ld", g.late_at[i]); printf("\n"); }
    printf("hops %ld, compute median %.2f ms, p95 %.2f ms (budget %.0f ms), late %ld, output underruns %d, input overruns %d\n",
           g.hops, med, p95, 1000.0 * g.hop / g.rate, g.late, atomic_load(&g.underruns), atomic_load(&g.overruns));
    return 0;
}

#else
static double now_ms(void) { static LARGE_INTEGER f; LARGE_INTEGER t; if (!f.QuadPart) QueryPerformanceFrequency(&f); QueryPerformanceCounter(&t); return t.QuadPart * 1e3 / f.QuadPart; }

// ---------- devices (miniaudio / WASAPI) ----------
static ma_context ctx; static ma_device_info *pdev, *cdev; static ma_uint32 npdev, ncdev;
static int ctx_open(void) {
    if (ma_context_init(NULL, 0, NULL, &ctx) != MA_SUCCESS || ma_context_get_devices(&ctx, &pdev, &npdev, &cdev, &ncdev) != MA_SUCCESS) { fprintf(stderr, "cannot open audio backend\n"); return 0; }
    return 1;
}
static char *strcasestr(const char *h, const char *n) {
    size_t m = strlen(n); for (; *h; h++) if (!_strnicmp(h, n, m)) return (char *)h; return NULL;
}
static const ma_device_info *find_dev(const char *needle, int input) {  // NULL needle = default; else case-insensitive substring
    ma_device_info *d = input ? cdev : pdev; ma_uint32 n = input ? ncdev : npdev;
    for (ma_uint32 i = 0; i < n; i++) {
        if (!needle ? d[i].isDefault : strcasestr(d[i].name, needle) != NULL) return &d[i];
    }
    return NULL;
}
static int cmd_devices(void) {
    if (!ctx_open()) return 1;
    for (int in = 1; in >= 0; in--) { ma_device_info *d = in ? cdev : pdev; ma_uint32 n = in ? ncdev : npdev;
        for (ma_uint32 i = 0; i < n; i++) printf("%-6s %s%s\n", in ? "input" : "output", d[i].name, d[i].isDefault ? "  [default]" : ""); }
    return 0;
}

// ---------- live ----------
typedef struct {
    Ring in_ring, out_ring; HANDLE ev; void *live; int hop, rate;
    volatile int stop, feed_done; _Atomic int underruns, overruns; long hops, late, late_at[16]; double *proc_ms; long proc_cap;
    float *tap; long tap_n, tap_cap; const char *feed_path; double feed_rate; int realtime, loop_feed;
} App;
static App g;

// miniaudio converts device rate/format to ours: capture = mono f32 at the model rate, playback = 2ch f32 at the model rate
static void in_cb(ma_device *d, void *out, const void *in, ma_uint32 n) {
    if (ring_write(&g.in_ring, in, (int)n) < (int)n) atomic_fetch_add(&g.overruns, 1);
    SetEvent(g.ev);
}
static void out_cb(ma_device *d, void *out, const void *in, ma_uint32 n) {
    float tmp[4096], *o = out; if (n > 4096) n = 4096;
    int got = ring_read(&g.out_ring, tmp, n);
    if (got < (int)n) { memset(tmp + got, 0, (n - got) * 4); atomic_fetch_add(&g.underruns, 1); }
    for (ma_uint32 i = 0; i < n; i++) o[2 * i] = o[2 * i + 1] = tmp[i];
}
static void *worker(void *arg) {
    double hop_ms = 1000.0 * g.hop / g.rate; int H = g.hop;
    if (g.realtime) re_rt_self(hop_ms, hop_ms * 0.75);  // MMCSS "Pro Audio"
    float *x = calloc(H, 4), *y = calloc(H, 4);
    while (!g.stop) {
        if (ring_avail(&g.in_ring) < H) { WaitForSingleObject(g.ev, 50); continue; }
        ring_read(&g.in_ring, x, H);
        double t0 = now_ms(); re_live_process(g.live, x, y); double dt = now_ms() - t0;
        if (g.hops < g.proc_cap) g.proc_ms[g.hops] = dt;
        if (dt > hop_ms) { if (g.late < 16) g.late_at[g.late] = g.hops; g.late++; }
        g.hops++;
        ring_write(&g.out_ring, y, H);
        if (g.tap && g.tap_n + H <= g.tap_cap) { memcpy(g.tap + g.tap_n, y, H * 4); g.tap_n += H; }
    }
    return NULL;
}
// test hook: play a file into the input ring at real-time pace (stands in for a mic)
static void *feeder(void *arg) {
    ma_decoder dec; ma_decoder_config dc = ma_decoder_config_init(ma_format_f32, 1, g.rate);
    if (ma_decoder_init_file(g.feed_path, &dc, &dec) != MA_SUCCESS) { fprintf(stderr, "cannot read %s\n", g.feed_path); g.feed_done = 1; return NULL; }
    int chunk = g.rate / 100; float *b = calloc(chunk, 4); double t = now_ms();
    while (!g.stop) {
        ma_uint64 n = 0; ma_decoder_read_pcm_frames(&dec, b, chunk, &n);
        if (!n) { if (!g.loop_feed) break; ma_decoder_seek_to_pcm_frame(&dec, 0); continue; }
        ring_write(&g.in_ring, b, (int)n); SetEvent(g.ev);
        t += 10.0; double w = t - now_ms(); if (w > 0) Sleep((DWORD)w);
    }
    ma_decoder_uninit(&dec); g.feed_done = 1; return NULL;
}
static BOOL WINAPI on_ctrlc(DWORD t) { g.stop = 1; return TRUE; }

static int cmd_live(int argc, char **argv) {
    const char *in_name = arg_s(argc, argv, "--input", NULL), *out_name = arg_s(argc, argv, "--output", "CABLE Input");
    g.rate = arg_i(argc, argv, "--rate", 16000); int layers = arg_i(argc, argv, "--layers", 4), secs = arg_i(argc, argv, "--seconds", 0);
    g.feed_path = arg_s(argc, argv, "--input-file", NULL); g.feed_rate = arg_i(argc, argv, "--feed-rate", 48000); g.loop_feed = secs > 0;  // feed rate is informational: the decoder resamples
    if (!ctx_open()) return 1;
    const ma_device_info *din = g.feed_path ? NULL : find_dev(in_name, 1), *dout = find_dev(out_name, 0);
    if ((!din && !g.feed_path) || !dout) { fprintf(stderr, "device not found (input %s, output %s). Run: reuse devices\n", in_name ? in_name : "default", out_name); return 1; }
    g.live = re_live_create(weights_path(), g.rate, layers);
    if (!g.live) { fprintf(stderr, "cannot load model (weights %s, rate %d, layers %d)\n", weights_path(), g.rate, layers); return 1; }
    re_live_set_threads(g.live, arg_i(argc, argv, "--threads", auto_threads(g.rate)));
    g.realtime = arg_i(argc, argv, "--realtime", 1); g.hop = re_live_hop(g.live);
    if (g.realtime) re_set_realtime(1000.0 * g.hop / g.rate, 0.75 * 1000.0 * g.hop / g.rate);
    const char *tap = arg_s(argc, argv, "--tap", NULL); if (tap) { g.tap_cap = (long)g.rate * 600; g.tap = malloc(g.tap_cap * 4); }
    g.proc_cap = 1 << 20; g.proc_ms = malloc(g.proc_cap * sizeof(double));
    ring_init(&g.in_ring, g.rate * 2); ring_init(&g.out_ring, g.rate * 2); g.ev = CreateEventA(NULL, FALSE, FALSE, NULL);
    ma_device ci, po; int have_in = 0;
    if (din) {
        ma_device_config c = ma_device_config_init(ma_device_type_capture);
        c.capture.pDeviceID = &din->id; c.capture.format = ma_format_f32; c.capture.channels = 1; c.sampleRate = g.rate; c.dataCallback = in_cb;
        if (ma_device_init(&ctx, &c, &ci) != MA_SUCCESS) { fprintf(stderr, "cannot open input %s\n", din->name); return 1; }
        have_in = 1;
    }
    ma_device_config pc = ma_device_config_init(ma_device_type_playback);
    pc.playback.pDeviceID = &dout->id; pc.playback.format = ma_format_f32; pc.playback.channels = 2; pc.sampleRate = g.rate; pc.dataCallback = out_cb;
    if (ma_device_init(&ctx, &pc, &po) != MA_SUCCESS) { fprintf(stderr, "cannot open output %s\n", dout->name); return 1; }
    int cushion = arg_i(argc, argv, "--cushion", 3);  // hops of jitter buffer before output starts
    float pre[4096] = {0}; ring_write(&g.out_ring, pre, g.hop * cushion);
    pthread_t th, fth; pthread_create(&th, NULL, worker, NULL);
    SetConsoleCtrlHandler(on_ctrlc, TRUE);
    if (have_in) ma_device_start(&ci);
    ma_device_start(&po);
    if (g.feed_path) pthread_create(&fth, NULL, feeder, NULL);
    printf("reuse live: %s -> RE-USE %d Hz, %d layers -> %s | latency ~%.0f ms | Enter = toggle Enhanced/Raw, Ctrl+C = stop\n",
           din ? din->name : g.feed_path, g.rate, layers, dout->name, 1000.0 * g.hop * (2 + cushion) / g.rate);
    int enhanced = 1; double t_end = secs ? now_ms() + secs * 1000.0 : 0;
    if (!secs) {  // Enter toggles; stdin is read on a blocking call, so poll only when it is a console
        HANDLE hin = GetStdHandle(STD_INPUT_HANDLE);
        while (!g.stop) {
            if (WaitForSingleObject(hin, 200) == WAIT_OBJECT_0) { char line[64]; if (!fgets(line, sizeof line, stdin)) break;
                enhanced = !enhanced; re_live_set_enhanced(g.live, enhanced); printf(enhanced ? "ENHANCED\n" : "RAW\n"); fflush(stdout); }
        }
    } else while (!g.stop && now_ms() < t_end && !(g.feed_path && g.feed_done)) Sleep(50);
    if (g.feed_path) Sleep(300);  // let the tail drain
    g.stop = 1;
    if (have_in) ma_device_uninit(&ci);
    ma_device_uninit(&po); pthread_join(th, NULL);
    if (g.feed_path) pthread_join(fth, NULL);
    if (tap) {
        ma_encoder enc; ma_encoder_config ec = ma_encoder_config_init(ma_encoding_format_wav, ma_format_f32, 1, g.rate); ma_uint64 w;
        if (ma_encoder_init_file(tap, &ec, &enc) == MA_SUCCESS) { ma_encoder_write_pcm_frames(&enc, g.tap, g.tap_n, &w); ma_encoder_uninit(&enc);
            printf("tap: %.1f s written to %s\n", g.tap_n / (double)g.rate, tap); }
    }
    long n = g.hops < g.proc_cap ? g.hops : g.proc_cap; double med = 0, p95 = 0;
    if (n) { qsort(g.proc_ms, n, sizeof(double), cmp_d); med = g.proc_ms[n / 2]; p95 = g.proc_ms[(long)(n * 0.95)]; }
    if (g.late) { printf("late hops at index:"); for (long i = 0; i < g.late && i < 16; i++) printf(" %ld", g.late_at[i]); printf("\n"); }
    printf("hops %ld, compute median %.2f ms, p95 %.2f ms (budget %.0f ms), late %ld, output underruns %d, input overruns %d\n",
           g.hops, med, p95, 1000.0 * g.hop / g.rate, g.late, atomic_load(&g.underruns), atomic_load(&g.overruns));
    return 0;
}
#endif

// ---------- file ----------
static int cmd_file(int argc, char **argv) {
    if (argc < 4) { fprintf(stderr, "usage: reuse file IN OUT [--rate 16000] [--layers 4]\n"); return 1; }
    int rate = arg_i(argc, argv, "--rate", 16000), layers = arg_i(argc, argv, "--layers", 4);
    void *L = re_live_create(weights_path(), rate, layers); if (!L) { fprintf(stderr, "cannot load model\n"); return 1; }
    re_live_set_threads(L, arg_i(argc, argv, "--threads", auto_threads(arg_i(argc, argv, "--rate", 16000))));
    int H = re_live_hop(L);
#ifdef __APPLE__
    CFURLRef iu = CFURLCreateFromFileSystemRepresentation(NULL, (const UInt8 *)argv[2], strlen(argv[2]), false);
    CFURLRef ou = CFURLCreateFromFileSystemRepresentation(NULL, (const UInt8 *)argv[3], strlen(argv[3]), false);
    ExtAudioFileRef in, out; CK(ExtAudioFileOpenURL(iu, &in));
    AudioStreamBasicDescription src; UInt32 sz = sizeof src;
    CK(ExtAudioFileGetProperty(in, kExtAudioFileProperty_FileDataFormat, &sz, &src));
    AudioStreamBasicDescription cl = fmt(rate, 1);
    CK(ExtAudioFileSetProperty(in, kExtAudioFileProperty_ClientDataFormat, sizeof cl, &cl));  // decode + downmix + resample
    AudioStreamBasicDescription of = fmt(src.mSampleRate, 1);
    CK(ExtAudioFileCreateWithURL(ou, kAudioFileWAVEType, &of, NULL, kAudioFileFlags_EraseFile, &out));
    CK(ExtAudioFileSetProperty(out, kExtAudioFileProperty_ClientDataFormat, sizeof cl, &cl));  // write back at source rate
    float *x = calloc(H, 4), *y = calloc(H, 4); long hops = 0; int first = 1, eof = 0, pad_hops = 1;
    double t0 = now_ms();
    while (pad_hops > 0) {
        UInt32 got = 0;
        if (!eof) { while (got < (UInt32)H) { UInt32 n = H - got; AudioBufferList bl = {1, {{1, n * 4, x + got}}}; CK(ExtAudioFileRead(in, &n, &bl)); if (!n) { eof = 1; break; } got += n; } }
        if (got < (UInt32)H) memset(x + got, 0, (H - got) * 4);
        if (eof && got == 0) pad_hops--;  // one extra hop flushes the one-hop delay
        re_live_process(L, x, y); hops++;
        if (first) { first = 0; continue; }  // drop the first hop: output lags input by one hop
        AudioBufferList bl = {1, {{1, (UInt32)H * 4, y}}}; CK(ExtAudioFileWrite(out, H, &bl));
    }
    double dt = now_ms() - t0;
    ExtAudioFileDispose(in); ExtAudioFileDispose(out);
#else
    ma_decoder in; ma_encoder out; ma_decoder_config dc = ma_decoder_config_init(ma_format_f32, 1, rate);  // decode + downmix + resample
    if (ma_decoder_init_file(argv[2], &dc, &in) != MA_SUCCESS) { fprintf(stderr, "cannot read %s\n", argv[2]); return 1; }
    ma_encoder_config ec = ma_encoder_config_init(ma_encoding_format_wav, ma_format_f32, 1, rate);  // written at the model rate
    if (ma_encoder_init_file(argv[3], &ec, &out) != MA_SUCCESS) { fprintf(stderr, "cannot write %s\n", argv[3]); return 1; }
    float *x = calloc(H, 4), *y = calloc(H, 4); long hops = 0; int first = 1, eof = 0, pad_hops = 1;
    double t0 = now_ms();
    while (pad_hops > 0) {
        ma_uint64 got = 0;
        if (!eof) { while (got < (ma_uint64)H) { ma_uint64 n = 0; ma_decoder_read_pcm_frames(&in, x + got, H - got, &n); if (!n) { eof = 1; break; } got += n; } }
        if (got < (ma_uint64)H) memset(x + got, 0, (H - got) * 4);
        if (eof && got == 0) pad_hops--;  // one extra hop flushes the one-hop delay
        re_live_process(L, x, y); hops++;
        if (first) { first = 0; continue; }  // drop the first hop: output lags input by one hop
        ma_uint64 w; ma_encoder_write_pcm_frames(&out, y, H, &w);
    }
    double dt = now_ms() - t0;
    ma_decoder_uninit(&in); ma_encoder_uninit(&out);
#endif
    printf("%s -> %s: %.1f s audio in %.2f s (%.0fx realtime), %d Hz model, %d layers\n", argv[2], argv[3], hops * (double)H / rate, dt / 1000, hops * (double)H / rate / (dt / 1000), rate, layers);
    return 0;
}

static int cmd_bench(int argc, char **argv) {
    int rate = arg_i(argc, argv, "--rate", 16000), layers = arg_i(argc, argv, "--layers", 4);
    if (arg_i(argc, argv, "--realtime", 1)) { re_set_realtime(20.0, 15.0); re_rt_self(20.0, 15.0); }  // same class as live (20 ms hop)
    void *L = re_live_create(weights_path(), rate, layers); if (!L) { fprintf(stderr, "cannot load model\n"); return 1; }
    re_live_set_threads(L, arg_i(argc, argv, "--threads", auto_threads(arg_i(argc, argv, "--rate", 16000))));
    int H = re_live_hop(L); float *x = calloc(H, 4), *y = calloc(H, 4); double t[500];
    // hops are paced every hop_ms like live audio: a real-time thread that runs back to back blows its budget and gets demoted
    double hop_ms = 1000.0 * H / rate, next = now_ms(), w0 = 0, cpu0 = 0;
#ifdef __APPLE__
    mach_timebase_info_data_t tb; mach_timebase_info(&tb); uint64_t hop_ticks = (uint64_t)(1e6 * 1000.0 * H / rate * tb.denom / tb.numer), next_t = mach_absolute_time();
    struct rusage ru0, ru1;
#else
    timeBeginPeriod(1);
#endif
    for (int i = 0; i < 520; i++) {
        if (i == 20) {
#ifdef __APPLE__
            getrusage(RUSAGE_SELF, &ru0);
#else
            FILETIME c, e, k, u; GetProcessTimes(GetCurrentProcess(), &c, &e, &k, &u); cpu0 = (((ULARGE_INTEGER){.LowPart = k.dwLowDateTime, .HighPart = k.dwHighDateTime}).QuadPart + ((ULARGE_INTEGER){.LowPart = u.dwLowDateTime, .HighPart = u.dwHighDateTime}).QuadPart) / 1e4;
#endif
            w0 = now_ms();
        }
        for (int n = 0; n < H; n++) x[n] = 0.05f * sinf(0.01f * (i * H + n)) + 0.01f * ((rand() & 1023) / 512.f - 1);
        next += hop_ms; double t0 = now_ms(); re_live_process(L, x, y); if (i >= 20) t[i - 20] = now_ms() - t0;
#ifdef __APPLE__
        next_t += hop_ticks;
        if (mach_absolute_time() < next_t) mach_wait_until(next_t); else next_t = mach_absolute_time();
#else
        if (now_ms() < next) { while (next - now_ms() > 2) Sleep(1); while (now_ms() < next) {} } else next = now_ms();
#endif
    }
    qsort(t, 500, sizeof(double), cmp_d);
#ifdef __APPLE__
    getrusage(RUSAGE_SELF, &ru1);
    double cpu = (ru1.ru_utime.tv_sec - ru0.ru_utime.tv_sec + ru1.ru_stime.tv_sec - ru0.ru_stime.tv_sec) * 1e3 + (ru1.ru_utime.tv_usec - ru0.ru_utime.tv_usec + ru1.ru_stime.tv_usec - ru0.ru_stime.tv_usec) / 1e3;
#else
    FILETIME c, e, k, u; GetProcessTimes(GetCurrentProcess(), &c, &e, &k, &u);
    double cpu = (((ULARGE_INTEGER){.LowPart = k.dwLowDateTime, .HighPart = k.dwHighDateTime}).QuadPart + ((ULARGE_INTEGER){.LowPart = u.dwLowDateTime, .HighPart = u.dwHighDateTime}).QuadPart) / 1e4 - cpu0;
#endif
    printf("%d Hz, %d layers: hop %.0f ms, compute median %.2f ms, p95 %.2f ms, max %.2f ms, busy %.0f%% of each hop, CPU %.2f cores\n", rate, layers, 1000.0 * H / rate, t[250], t[475], t[499], 100.0 * t[250] / (1000.0 * H / rate), cpu / (now_ms() - w0));
    return 0;
}

static int known(const char *a) {
    const char *ok[] = {"--input", "--output", "--rate", "--layers", "--seconds", "--input-file", "--tap", "--feed-rate", "--threads", "--cushion", "--realtime", "--workgroup", NULL};
    for (int i = 0; ok[i]; i++) if (!strcmp(a, ok[i])) return 1;
    return 0;
}
int main(int argc, char **argv) {
    const char *cmd = argc > 1 ? argv[1] : "";
    for (int i = 1; i < argc; i++) if (!strcmp(argv[i], "--help") || !strcmp(argv[i], "-h")) cmd = "";
    if (!strcmp(cmd, "live"))  // refuse unknown flags: a typo must never silently open the default mic
        for (int i = 2; i < argc; i += 2) if (!known(argv[i])) { fprintf(stderr, "unknown option %s\n", argv[i]); return 2; }
    if (!strcmp(cmd, "devices")) return cmd_devices();
    if (!strcmp(cmd, "live")) return cmd_live(argc, argv);
    if (!strcmp(cmd, "file")) return cmd_file(argc, argv);
    if (!strcmp(cmd, "bench")) return cmd_bench(argc, argv);
    fprintf(stderr, "usage:\n  reuse devices\n  reuse live [--input NAME] [--output \"BlackHole 2ch\"] [--rate 16000] [--layers 4] [--threads 1..4 (default by rate)] [--cushion 3] [--realtime 1|0] [--seconds N]\n"
                    "  reuse file IN OUT [--rate 16000] [--layers 4]\n  reuse bench [--rate 16000] [--layers 4]\n");
    return 2;
}
