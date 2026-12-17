// busload.cu - GPUでメモリバス負荷を狙った帯域(GB/s)で与えるツール
//
// ビルド : nvcc -O2 -o busload busload.cu
// 使い方 :
//   1) 最大帯域が出るブロック数を探す   ./busload --sweep
//   2) 狙った帯域で負荷をかける         ./busload --target 200 --blocks 1024 --duration 60
//      (起動時に1回だけ校正して空回り回数を決め、以降は固定)
//   3) フィードバック制御を有効にする   ./busload --target 200 --blocks 1024 --feedback
//      (1周ごとに実績時間を測り、空回り回数を補正し続ける)
//   4) 空回り回数を直接指定する         ./busload --busy 12.5 --blocks 1024
//
// 帯域の単位は GB/s = 10^9 byte/s。Read と Write を合算した値。
//
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#define CHECK(call)                                                        \
    do {                                                                   \
        cudaError_t e_ = (call);                                           \
        if (e_ != cudaSuccess) {                                           \
            fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__,  \
                    cudaGetErrorString(e_));                               \
            exit(1);                                                       \
        }                                                                  \
    } while (0)

// ---------------------------------------------------------------------------
// カーネル: 「chunk 要素コピー → busy 回の空回り」を各スレッドが繰り返す
//   n          : 要素数 (uint4 = 16 byte/要素)
//   chunk      : 空回りを挟まずに連続コピーする要素数
//   busy_base  : 空回り回数の整数部
//   busy_frac  : 空回り回数の小数部 (0..255)。256 スレッド中 busy_frac 本だけ
//                +1 回することで、小数の空回り回数を実現する
// ---------------------------------------------------------------------------
__global__ void paced_copy(const uint4* __restrict__ src,
                           uint4* __restrict__ dst,
                           size_t n, int chunk, int busy_base, int busy_frac)
{
    const size_t tid    = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const size_t stride = (size_t)gridDim.x * blockDim.x;
    const size_t step   = stride * (size_t)chunk;
    const int    busy   = busy_base + ((int)(tid & 255) < busy_frac ? 1 : 0);

    unsigned x = (unsigned)tid;
    for (size_t base = tid * (size_t)chunk; base < n; base += step) {
        const size_t end = (base + chunk < n) ? base + chunk : n;
        for (size_t i = base; i < end; ++i)      // メモリアクセス (バス負荷)
            dst[i] = src[i];
        for (int k = 0; k < busy; ++k)           // レジスタ上だけの空回り
            x = x * 1664525u + 1013904223u;
    }
    // 空回りループが最適化で消されないようにするための参照。
    // dst の中身に意味はないので、まれに書き込まれても問題ない。
    if (x == 0x9e3779b9u) dst[0].x = x;
}

// ---------------------------------------------------------------------------
// ホスト側
// ---------------------------------------------------------------------------
using Clock = std::chrono::steady_clock;
static double now_sec()
{
    return std::chrono::duration<double>(Clock::now().time_since_epoch()).count();
}

static volatile sig_atomic_t g_stop = 0;
static void on_sigint(int) { g_stop = 1; }

struct Config {
    double target_gbps = 100.0;  // 狙い帯域 [GB/s]
    size_t size_mib    = 1024;   // バッファ1枚のサイズ [MiB]
    int    blocks      = 1024;   // ブロック数
    int    threads     = 256;    // ブロックあたりスレッド数
    int    chunk       = 16;     // 連続コピー要素数 (16 -> 256 byte)
    double duration    = 30.0;   // 実行時間 [s] (0 で Ctrl-C まで)
    double busy        = -1.0;   // 空回り回数を直接指定 (負なら校正で自動決定)
    bool   feedback    = false;  // true: 1周ごとに空回り回数を補正する
    double gain        = 0.3;    // フィードバックゲイン (--feedback 時のみ使用)
    bool   sweep       = false;  // ブロック数スイープモード
};

struct Ctx {
    uint4* src = nullptr;
    uint4* dst = nullptr;
    size_t n   = 0;        // 要素数
    double bytes = 0;      // 1回の起動で流れるバイト数 (Read + Write)
    Config cfg;
};

// 空回り回数 b (小数可) で1回起動する。同期まで待つ。
static void launch(const Ctx& c, int blocks, double b)
{
    if (b < 0) b = 0;
    int base = (int)floor(b);
    int frac = (int)lround((b - base) * 256.0);
    if (frac >= 256) { base += 1; frac = 0; }
    paced_copy<<<blocks, c.cfg.threads>>>(c.src, c.dst, c.n, c.cfg.chunk, base, frac);
    CHECK(cudaGetLastError());
    CHECK(cudaDeviceSynchronize());
}

// 空回り回数 b での1回の実行時間 [s] (reps 回の中央値)
static double measure(const Ctx& c, int blocks, double b, int reps = 7)
{
    std::vector<double> t;
    for (int i = 0; i < reps; ++i) {
        double t0 = now_sec();
        launch(c, blocks, b);
        t.push_back(now_sec() - t0);
    }
    std::sort(t.begin(), t.end());
    return t[t.size() / 2];
}

static void usage()
{
    printf("usage: busload [--sweep] [--target GB/s] [--size-mib N] [--blocks N]\n"
           "               [--threads N] [--chunk N] [--duration SEC] [--busy B]\n"
           "               [--feedback] [--gain G]\n");
}

int main(int argc, char** argv)
{
    Ctx c;
    Config& cfg = c.cfg;
    for (int i = 1; i < argc; ++i) {
        auto next = [&]() -> const char* {
            if (i + 1 >= argc) { usage(); exit(1); }
            return argv[++i];
        };
        if      (!strcmp(argv[i], "--sweep"))    cfg.sweep = true;
        else if (!strcmp(argv[i], "--target"))   cfg.target_gbps = atof(next());
        else if (!strcmp(argv[i], "--size-mib")) cfg.size_mib = strtoull(next(), 0, 10);
        else if (!strcmp(argv[i], "--blocks"))   cfg.blocks = atoi(next());
        else if (!strcmp(argv[i], "--threads"))  cfg.threads = atoi(next());
        else if (!strcmp(argv[i], "--chunk"))    cfg.chunk = atoi(next());
        else if (!strcmp(argv[i], "--duration")) cfg.duration = atof(next());
        else if (!strcmp(argv[i], "--busy"))     cfg.busy = atof(next());
        else if (!strcmp(argv[i], "--feedback")) cfg.feedback = true;
        else if (!strcmp(argv[i], "--gain"))     cfg.gain = atof(next());
        else { usage(); return 1; }
    }
    signal(SIGINT, on_sigint);

    // 同期待ちでCPUをスピンさせない (CPU側の計測を乱さないため)。
    // 最初のCUDA呼び出しより前に設定する必要がある。
    CHECK(cudaSetDeviceFlags(cudaDeviceScheduleBlockingSync));

    const size_t buf_bytes = cfg.size_mib << 20;
    c.n     = buf_bytes / sizeof(uint4);
    c.bytes = 2.0 * (double)c.n * sizeof(uint4);
    CHECK(cudaMalloc(&c.src, buf_bytes));
    CHECK(cudaMalloc(&c.dst, buf_bytes));
    // 全ページに一度触る (初回アクセスのページ確保を計測に入れない)
    CHECK(cudaMemset(c.src, 1, buf_bytes));
    CHECK(cudaMemset(c.dst, 0, buf_bytes));
    CHECK(cudaDeviceSynchronize());

    // ---- スイープモード: busy=0 で最大帯域が出るブロック数を探す ----
    if (cfg.sweep) {
        printf("blocks  threads  rate[GB/s]  time[ms]\n");
        for (int blocks = 16; blocks <= 8192 && !g_stop; blocks *= 2) {
            measure(c, blocks, 0, 3);  // ウォームアップ
            double t = measure(c, blocks, 0);
            printf("%6d  %7d  %10.1f  %8.3f\n", blocks, cfg.threads,
                   c.bytes / t / 1e9, t * 1e3);
        }
        return 0;
    }

    // 各スレッドが十分な回数「コピー→空回り」を繰り返せるか確認
    const double chunks_per_thread =
        (double)c.n / ((double)cfg.blocks * cfg.threads * cfg.chunk);
    if (chunks_per_thread < 16)
        fprintf(stderr, "warning: 1スレッドあたり %.1f 区画しかありません。"
                        "--blocks か --chunk を小さく、または --size-mib を大きくしてください\n",
                chunks_per_thread);

    printf("buffer      : %zu MiB x 2, 1回の転送量 %.2f GB\n", cfg.size_mib, c.bytes / 1e9);
    printf("grid        : %d blocks x %d threads, chunk %d\n", cfg.blocks, cfg.threads, cfg.chunk);

    // ---- 空回り回数 b の初期値の決定 ----
    //   --busy 指定あり & フィードバックなし : 校正を省略し、指定値で固定
    //   それ以外                             : 起動時に1回校正する
    measure(c, cfg.blocks, 0, 3);  // ウォームアップ
    const double target   = cfg.target_gbps * 1e9;
    const double t_target = c.bytes / target;  // 1周の目標時間 [s]
    double b     = cfg.busy;
    double slope = 0;                          // 空回り1回あたりの時間増 [s]
    if (cfg.busy < 0 || cfg.feedback) {
        const double T0 = measure(c, cfg.blocks, 0);
        const double max_rate = c.bytes / T0;
        // 空回りが効いている領域 (実行時間が T0 の 1.5 倍以上) の2点から傾きを求める。
        // busy が小さい領域はバスが律速で、空回りを足しても時間が伸びないため使わない。
        double B1 = 8, T1 = 0;
        for (;; B1 *= 2) {
            T1 = measure(c, cfg.blocks, B1);
            if (T1 >= 1.5 * T0 || B1 >= 1 << 20) break;
        }
        const double B2 = B1 * 2;
        const double T2 = measure(c, cfg.blocks, B2);
        slope = (T2 - T1) / (B2 - B1);
        if (slope <= 0) {
            fprintf(stderr, "校正に失敗しました (slope <= 0)\n");
            return 1;
        }
        const double Tfree = T1 - slope * B1;  // バス律速がない場合の切片
        if (cfg.busy < 0) b = std::max(0.0, (t_target - Tfree) / slope);

        printf("最大帯域    : %.1f GB/s (busy=0, %.3f ms)\n", max_rate / 1e9, T0 * 1e3);
        printf("校正        : slope %.3f us/iter, 切片 %.3f ms\n", slope * 1e6, Tfree * 1e3);
        if (target > 0.95 * max_rate)
            fprintf(stderr, "warning: 狙い値が最大帯域の95%%を超えています\n");
    }
    if (cfg.feedback)
        printf("busy        : 初期値 %.2f, フィードバックあり (target %.1f GB/s, gain %.2f)\n",
               b, cfg.target_gbps, cfg.gain);
    else
        printf("busy        : %.2f (固定)\n", b);

    // ---- 本番ループ ----
    printf("\n time[s]  avg[GB/s]  min[GB/s]  max[GB/s]   busy\n");
    const double t_start = now_sec();
    double t_prev = t_start, t_report = t_start;
    double total_bytes = 0;
    double win_bytes = 0, win_min = 1e30, win_max = 0;

    while (!g_stop) {
        launch(c, cfg.blocks, b);
        const double t_now  = now_sec();
        const double t_meas = t_now - t_prev;  // 隙間時間を含む1周の時間
        t_prev = t_now;

        if (cfg.feedback) {
            // 速すぎれば空回りを増やし、遅ければ減らす
            b += cfg.gain * (t_target - t_meas) / slope;
            if (b < 0) b = 0;
        }

        const double rate = c.bytes / t_meas;
        total_bytes += c.bytes;
        win_bytes   += c.bytes;
        win_min = std::min(win_min, rate);
        win_max = std::max(win_max, rate);

        if (t_now - t_report >= 1.0) {
            printf("%8.1f  %9.1f  %9.1f  %9.1f  %6.2f\n", t_now - t_start,
                   win_bytes / (t_now - t_report) / 1e9, win_min / 1e9, win_max / 1e9, b);
            fflush(stdout);
            t_report = t_now;
            win_bytes = 0; win_min = 1e30; win_max = 0;
        }
        if (cfg.duration > 0 && t_now - t_start >= cfg.duration) break;
    }

    const double elapsed = now_sec() - t_start;
    printf("\n全体平均: %.1f GB/s (%.1f GB / %.1f s)\n",
           total_bytes / elapsed / 1e9, total_bytes / 1e9, elapsed);

    cudaFree(c.src);
    cudaFree(c.dst);
    return 0;
}
