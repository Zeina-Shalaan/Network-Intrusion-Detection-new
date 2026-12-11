"""Measure wall time, process CPU time, and sampled peak RSS during model fitting."""
import threading
import time
import psutil


def fit_with_resource_metrics(model, X, y, sample_interval=0.01):
    """Fit model and return (wall_seconds, cpu_seconds, peak_process_rss_mb).

    RSS is sampled while fitting; very brief memory spikes may be missed.
    CPU time is process CPU time and can include other process activity.
    """
    process = psutil.Process()
    peak_rss = [process.memory_info().rss]
    stop_event = threading.Event()

    def sample_memory():
        while not stop_event.is_set():
            try:
                peak_rss[0] = max(peak_rss[0], process.memory_info().rss)
            except psutil.Error:
                pass
            stop_event.wait(sample_interval)

    sampler = threading.Thread(target=sample_memory, daemon=True)
    wall_start = time.perf_counter()
    cpu_start = time.process_time()
    sampler.start()
    try:
        model.fit(X, y)
    finally:
        stop_event.set()
        sampler.join()
    wall_seconds = time.perf_counter() - wall_start
    cpu_seconds = time.process_time() - cpu_start
    try:
        peak_rss[0] = max(peak_rss[0], process.memory_info().rss)
    except psutil.Error:
        pass
    return wall_seconds, cpu_seconds, peak_rss[0] / (1024 ** 2)
