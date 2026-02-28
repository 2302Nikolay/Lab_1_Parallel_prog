#include <algorithm>
#include <atomic>
#include <chrono>
#include <iostream>
#include <random>
#include <thread>
#include <vector>

using Clock = std::chrono::steady_clock;

static unsigned hw_threads_or_1() {
    unsigned n = std::thread::hardware_concurrency();
    return n ? n : 1;
}

struct StartGate {
    std::atomic<int> ready{0};
    std::atomic<bool> go{false};
    int total;

    explicit StartGate(int total_) : total(total_) {}

    void arrive_and_wait() {
        ready.fetch_add(1, std::memory_order_acq_rel);
        while (!go.load(std::memory_order_acquire)) {
            std::this_thread::yield();
        }
    }

    void wait_all_ready() {
        while (ready.load(std::memory_order_acquire) < total) {
            std::this_thread::yield();
        }
    }

    void open() { go.store(true, std::memory_order_release); }
};

// Локальный генератор
static std::vector<int> make_random_vec(size_t n, int lo, int hi, uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_int_distribution<int> dist(lo, hi);
    std::vector<int> v(n);
    for (auto &x : v) x = dist(rng);
    return v;
}

// =====================
// 1) НЕОТСОРТИРОВАННЫЙ: делим A по потокам, для каждого ключа ищем индекс (первое найденное вхождение)
// =====================
static double search_unsorted_parallel(const std::vector<int>& a,
                                      const std::vector<int>& b,
                                      std::vector<int>& out_idx, // size=b.size(), -1 если не найден
                                      int p_threads) {
    out_idx.assign(b.size(), -1);

    // Чтобы не было гонок за out_idx, у каждого потока свой локальный массив,
    // затем (левейшее найденное).
    std::vector<std::vector<int>> local(p_threads, std::vector<int>(b.size(), -1));

    StartGate gate(p_threads);
    std::vector<std::thread> threads;
    threads.reserve(p_threads);

    const size_t n = a.size();
    auto worker = [&](int tid) {
        const size_t chunk = (n + (size_t)p_threads - 1) / (size_t)p_threads;
        const size_t L = (size_t)tid * chunk;
        const size_t R = std::min(n, L + chunk);

        gate.arrive_and_wait(); // синхронный старт

        // для каждого ключа линейно просматриваем свой кусок A.
        for (size_t j = 0; j < b.size(); ++j) {
            int key = b[j];
            for (size_t i = L; i < R; ++i) {
                if (a[i] == key) {
                    local[tid][j] = (int)i;
                    break; // берём первое найденное в своём сегменте
                }
            }
        }
    };

    for (int t = 0; t < p_threads; ++t) threads.emplace_back(worker, t);

    gate.wait_all_ready();
    auto t0 = Clock::now();
    gate.open();

    for (auto &th : threads) th.join();
    auto t1 = Clock::now();

    // для каждого b[j] берём минимальный индекс среди потоков (левейшее вхождение)
    for (size_t j = 0; j < b.size(); ++j) {
        int best = -1;
        for (int t = 0; t < p_threads; ++t) {
            int cand = local[t][j];
            if (cand != -1 && (best == -1 || cand < best)) best = cand;
        }
        out_idx[j] = best;
    }

    std::chrono::duration<double> dt = t1 - t0;
    return dt.count();
}

// =====================
// 2) ОТСОРТИРОВАННЫЙ: делим B по потокам, для каждого ключа делаем бинарный поиск (левое вхождение)
// =====================
static inline int lower_bound_index(const std::vector<int>& a_sorted, int key) {
    auto it = std::lower_bound(a_sorted.begin(), a_sorted.end(), key);
    if (it == a_sorted.end() || *it != key) return -1;
    return (int)std::distance(a_sorted.begin(), it);
}

static double search_sorted_parallel(const std::vector<int>& a_sorted,
                                    const std::vector<int>& b,
                                    std::vector<int>& out_idx,
                                    int p_threads) {
    out_idx.assign(b.size(), -1);

    StartGate gate(p_threads);
    std::vector<std::thread> threads;
    threads.reserve(p_threads);

    const size_t m = b.size();

    auto worker = [&](int tid) {
        const size_t chunk = (m + (size_t)p_threads - 1) / (size_t)p_threads;
        const size_t L = (size_t)tid * chunk;
        const size_t R = std::min(m, L + chunk);

        gate.arrive_and_wait();

        for (size_t j = L; j < R; ++j) {
            out_idx[j] = lower_bound_index(a_sorted, b[j]);
        }
    };

    for (int t = 0; t < p_threads; ++t) threads.emplace_back(worker, t);

    gate.wait_all_ready();
    auto t0 = Clock::now();
    gate.open();

    for (auto &th : threads) th.join();
    auto t1 = Clock::now();

    std::chrono::duration<double> dt = t1 - t0;
    return dt.count();
}

static void print_metrics(const std::vector<int>& P,
                          const std::vector<double>& T) {
    if (P.empty()) return;
    const double T1 = T[0];
    std::cout << "p\tT(p), s\tS(p)=T1/Tp\tE(p)=S/p\n";
    for (size_t i = 0; i < P.size(); ++i) {
        double S = T1 / T[i];
        double E = S / (double)P[i];
        std::cout << P[i] << "\t" << T[i] << "\t" << S << "\t\t" << E << "\n";
    }
}

int main(int argc, char** argv) {
    size_t nA = 5'000'000;   // размер массива A
    size_t nB = 20'000;      // размер массива B (запросы)
    int value_lo = 0, value_hi = 2'000'000;

    if (argc >= 3) {
        nA = std::stoull(argv[1]);
        nB = std::stoull(argv[2]);
    }

    const unsigned max_threads = hw_threads_or_1();
    std::cout << "hardware_concurrency = " << max_threads << "\n";
    std::cout << "A size=" << nA << ", B size=" << nB << "\n\n";

    // Данные
    auto a = make_random_vec(nA, value_lo, value_hi, 12345);
    auto b = make_random_vec(nB, value_lo, value_hi, 54321);

    // Набор p: 1,2,4,... до max_threads (и max_threads, если не степень двойки)
    std::vector<int> P;
    for (unsigned p = 1; p <= max_threads; p *= 2) P.push_back((int)p);
    if (P.back() != (int)max_threads) P.push_back((int)max_threads);

    // ---- НЕОТСОРТИРОВАННЫЙ ----
    std::cout << "=== Unsorted A (split A across threads; linear scan per key) ===\n";
    std::vector<double> T_uns;
    T_uns.reserve(P.size());

    for (int p : P) {
        std::vector<int> idx;
        double t = search_unsorted_parallel(a, b, idx, p);
        T_uns.push_back(t);
        std::cout << "p=" << p << "  T=" << t << " s\n";
    }
    std::cout << "\nMetrics (unsorted):\n";
    print_metrics(P, T_uns);

    // ---- ОТСОРТИРОВАННЫЙ ----
    std::cout << "\n=== Sorted A (split B across threads; binary search in A) ===\n";
    auto a_sorted = a;
    std::sort(a_sorted.begin(), a_sorted.end());

    std::vector<double> T_s;
    T_s.reserve(P.size());

    for (int p : P) {
        std::vector<int> idx;
        double t = search_sorted_parallel(a_sorted, b, idx, p);
        T_s.push_back(t);
        std::cout << "p=" << p << "  T=" << t << " s\n";
    }
    std::cout << "\nMetrics (sorted):\n";
    print_metrics(P, T_s);

    return 0;
}
