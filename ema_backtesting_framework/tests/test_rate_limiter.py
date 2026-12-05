"""
Unit tests for token bucket rate limiter.

Scenarios:
  - tokens consumed, refill behavior, queue waiting
  - concurrent thread safety
"""
import os
import pytest
import threading
import time

from src.repositories.rate_limiter import TokenBucketRateLimiter


class TestTokenBucketRateLimiter:

    def test_initial_bucket_full(self):
        rl = TokenBucketRateLimiter(burst_size=4, refill_rate=4.0)
        assert rl.available_tokens == pytest.approx(4.0)

    def test_consume_token_decreases_count(self):
        rl = TokenBucketRateLimiter(burst_size=4, refill_rate=4.0)
        assert rl.consume() is True
        assert rl.available_tokens == pytest.approx(3.0, rel=0.01)

    def test_consume_all_tokens(self):
        rl = TokenBucketRateLimiter(burst_size=4, refill_rate=4.0)
        for _ in range(4):
            assert rl.consume() is True
        assert rl.available_tokens == pytest.approx(0.0, abs=0.01)

    def test_wait_for_refill(self):
        """After consuming all tokens, waiting allows refill."""
        rl = TokenBucketRateLimiter(burst_size=2, refill_rate=10.0)
        for _ in range(2):
            assert rl.consume() is True
        assert rl.available_tokens == pytest.approx(0.0, abs=0.01)
        time.sleep(0.15)
        assert rl.consume() is True

    def test_concurrent_token_consumption(self):
        """Multiple threads consuming tokens safely."""
        rl = TokenBucketRateLimiter(burst_size=10, refill_rate=100.0)
        consumed = [0]
        lock = threading.Lock()
        errors = []

        def worker():
            try:
                if rl.consume():
                    with lock:
                        consumed[0] += 1
            except Exception as e:
                errors.append(e)

        threads = [threading.Thread(target=worker) for _ in range(10)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert consumed[0] == 10
        assert len(errors) == 0

    def test_reset_refills_bucket(self):
        rl = TokenBucketRateLimiter(burst_size=4, refill_rate=4.0)
        for _ in range(4):
            rl.consume()
        assert rl.available_tokens == pytest.approx(0.0, abs=0.01)
        rl.reset()
        assert rl.available_tokens == pytest.approx(4.0, rel=0.01)
