// Petit groupe de threads : répartit des morceaux de travail entre l'appelant et les ouvriers
#pragma once

#include <atomic>
#include <condition_variable>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

namespace robot_devices {

class ThreadPool {
 public:
  // count : nombre total de threads, appelant compris (0 : tous les threads du processeur)
  explicit ThreadPool(int count) {
    if (count <= 0) count = static_cast<int>(std::max(1u, std::thread::hardware_concurrency()));
    for (int i = 1; i < count; i++) workers_.emplace_back([this] { Work(); });
  }

  ~ThreadPool() {
    {
      std::lock_guard lock(mutex_);
      stop_ = true;
    }
    wake_.notify_all();
    for (std::thread& worker : workers_) worker.join();
  }

  ThreadPool(const ThreadPool&) = delete;
  ThreadPool& operator=(const ThreadPool&) = delete;

  // Appelle task(début, fin) sur [0, count) par morceaux de `grain` et attend la fin
  void For(int count, int grain, const std::function<void(int, int)>& task) {
    {
      std::lock_guard lock(mutex_);
      task_ = &task;
      count_ = count;
      grain_ = grain;
      next_ = 0;
      running_ = static_cast<int>(workers_.size());
      generation_++;
    }
    wake_.notify_all();
    Run(task);
    std::unique_lock lock(mutex_);
    done_.wait(lock, [this] { return running_ == 0; });
  }

 private:
  void Run(const std::function<void(int, int)>& task) {
    for (int begin; (begin = next_.fetch_add(grain_)) < count_;) task(begin, std::min(begin + grain_, count_));
  }

  void Work() {
    unsigned seen = 0;
    std::unique_lock lock(mutex_);
    while (true) {
      wake_.wait(lock, [&] { return stop_ || generation_ != seen; });
      if (stop_) return;
      seen = generation_;
      const auto* task = task_;
      lock.unlock();
      Run(*task);
      lock.lock();
      if (--running_ == 0) done_.notify_one();
    }
  }

  std::vector<std::thread> workers_;
  std::mutex mutex_;
  std::condition_variable wake_, done_;
  const std::function<void(int, int)>* task_ = nullptr;
  std::atomic<int> next_{0};
  int count_ = 0, grain_ = 1, running_ = 0;
  unsigned generation_ = 0;
  bool stop_ = false;
};

}  // namespace robot_devices
