"""Retry local verifier inference independently of incoming traffic."""
import logging
import threading

logger = logging.getLogger(__name__)


class VerifierRecovery:
    """One monitor per application lifespan; failures back off from 5 to 60 seconds.

    warmup() uses the verifier's existing inference deadline. Healthy workers are
    only inspected, not rescored. Readiness endpoints never perform this work.
    """
    def __init__(self, verifier, initial_delay=5.0, max_delay=60.0):
        if initial_delay <= 0 or max_delay < initial_delay:
            raise ValueError("Invalid verifier recovery delays")
        self.verifier = verifier
        self.initial_delay, self.max_delay = initial_delay, max_delay
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="verifier-recovery", daemon=True)

    def start(self):
        self._thread.start()

    def stop(self):
        self._stop.set()
        # A running warmup must finish its bounded deadline before close().
        self._thread.join(timeout=getattr(self.verifier, "timeout_seconds", 30) + 2)
        if self._thread.is_alive():
            raise RuntimeError("Verifier recovery did not stop within its deadline")

    def _run(self):
        delay = self.initial_delay
        while not self._stop.wait(delay):
            if self.verifier.ready:
                delay = self.initial_delay
                continue
            try:
                self.verifier.warmup()
                if not self.verifier.ready:
                    raise RuntimeError("Warmup completed without a ready worker")
            except Exception as exc:
                logger.warning("Verifier recovery failed (%s); retrying with backoff", type(exc).__name__)
                delay = min(delay * 2, self.max_delay)
            else:
                logger.info("Verifier readiness recovered")
                delay = self.initial_delay
