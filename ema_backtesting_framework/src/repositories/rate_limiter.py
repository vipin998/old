import threading
import time


class TokenBucketRateLimiter:
    """Token bucket rate limiter with burstiness support and queue size monitoring.

    Tokens refill continuously at `refill_rate` per second, up to `burst_size`.
    Threads consume 1 token before proceeding. If no token is available, threads
    wait (with optional timeout) rather than failing — preventing cascade retries.

    This replaces a fixed-interval rate limiter. Token bucket allows bursts
    (e.g. 4 tokens at once) while maintaining a long-term average rate.
    """

    def __init__(self, burst_size: int = 4, refill_rate: float = 4.0,
                 consume_timeout_sec: float = 30.0):
        self.burst_size = max(1, int(burst_size))
        self.refill_rate = max(0.1, float(refill_rate))
        self.consume_timeout_sec = max(1.0, float(consume_timeout_sec))

        self._tokens: float = float(self.burst_size)
        self._last_refill: float = time.time()
        self._lock = threading.Lock()
        self._not_empty = threading.Condition(self._lock)

        # Monitoring
        self.total_consumed: int = 0
        self.total_waited_sec: float = 0.0
        self._current_queue_depth: int = 0

    def _refill(self):
        now = time.time()
        elapsed = now - self._last_refill
        self._tokens = min(float(self.burst_size),
                           self._tokens + elapsed * self.refill_rate)
        self._last_refill = now

    @property
    def available_tokens(self) -> float:
        with self._lock:
            self._refill()
            return self._tokens

    @property
    def current_queue_depth(self) -> int:
        return self._current_queue_depth

    def consume(self) -> bool:
        """Consume 1 token, waiting if necessary up to consume_timeout_sec.

        Returns True if token was consumed, False on timeout.
        """
        deadline = time.time() + self.consume_timeout_sec
        with self._not_empty:
            self._current_queue_depth += 1
            try:
                while True:
                    self._refill()
                    if self._tokens >= 1.0:
                        self._tokens -= 1.0
                        self.total_consumed += 1
                        return True

                    remaining = deadline - time.time()
                    if remaining <= 0:
                        self.total_consumed += 1
                        return False

                    wait_start = time.time()
                    self._not_empty.wait(timeout=min(remaining, 1.0))
                    self.total_waited_sec += time.time() - wait_start
            finally:
                self._current_queue_depth -= 1
                if self._tokens >= 1.0:
                    self._not_empty.notify()

    def reset(self):
        """Reset the bucket to full (for testing)."""
        with self._lock:
            self._tokens = float(self.burst_size)
            self._last_refill = time.time()
