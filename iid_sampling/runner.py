"""Crash-safe runner over a :class:`PoissonPlan`.

Checkpoints store only *which steps were committed*, never drawn samples: the
plan is a pure function of its manifest, so a resumed process recomputes every
set bit-for-bit.  A SHA-256 running digest over the canonical token stream is
checkpointed as well, giving an external proof that the resumed stream is the
same one, with no reused or skipped token.
"""
import hashlib
import json
import os
import tempfile

from .engine import PoissonPlan

CHECKPOINT_VERSION = "iid1-cp-1"

# Genesis state of the resumable token-stream hash chain.  Each link folds one
# token into the previous *digest*, so the chain can be continued in a brand new
# process from the checkpointed hex string (a raw hashlib object's internal
# state is not recoverable from its final digest, hence this chain form).
STREAM_GENESIS = hashlib.sha256(b"iid1-token-stream-v1").hexdigest()


def fold_token(digest_hex: str, token: bytes) -> str:
    """One link of the token-stream chain; length-prefixed to avoid aliasing."""
    h = hashlib.sha256(bytes.fromhex(digest_hex))
    h.update(str(len(token)).encode("ascii"))
    h.update(b":")
    h.update(token)
    return h.hexdigest()


def _token_stream_digest(plan, steps, start=0, prior_digest=None):
    """Fold every token of steps [start, steps) into the chain.

    Streaming keeps peak memory at one step's membership.
    """
    digest = STREAM_GENESIS if prior_digest is None else prior_digest
    counts = 0
    for step in range(start, steps):
        for p in plan.step(step).samples:
            digest = fold_token(digest, p.token)
            counts += 1
    return digest, counts


class CheckpointRunner:
    def __init__(self, plan: PoissonPlan, steps: int, path: str):
        self.plan = plan
        self.steps = int(steps)
        self.path = os.fspath(path)
        self.fingerprint = plan.fingerprint(steps)
        self._committed = 0
        self._digest = STREAM_GENESIS
        self._total = 0

    # -- checkpoint persistence ----------------------------------------
    def _snapshot(self):
        return {
            "version": CHECKPOINT_VERSION,
            "fingerprint": self.fingerprint,
            "steps": self.steps,
            "committed": self._committed,
            "token_digest": self._digest,
            "token_count": self._total,
            "manifest": self.plan.manifest(self.steps),
        }

    def save(self):
        """Atomic, durable write (temp file + fsync + rename)."""
        directory = os.path.dirname(os.path.abspath(self.path)) or "."
        fd, tmp = tempfile.mkstemp(prefix=".iid-cp-", dir=directory)
        try:
            with os.fdopen(fd, "w") as fh:
                json.dump(self._snapshot(), fh, sort_keys=True)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp, self.path)
            os.fsync(os.open(directory, os.O_RDONLY))
        finally:
            if os.path.exists(tmp):
                os.unlink(tmp)

    def load(self):
        """Resume from a checkpoint; reject any plan-definition drift."""
        with open(self.path) as fh:
            snap = json.load(fh)
        if snap.get("version") != CHECKPOINT_VERSION:
            raise ValueError("unsupported checkpoint version %r" % snap.get("version"))
        if snap["fingerprint"] != self.fingerprint:
            raise ValueError("checkpoint fingerprint does not match this plan")
        if int(snap["steps"]) != self.steps:
            raise ValueError("checkpoint step count does not match")
        self._committed = int(snap["committed"])
        self._digest = str(snap["token_digest"])
        self._total = int(snap["token_count"])
        return self._committed

    # -- execution -----------------------------------------------------
    @property
    def committed(self):
        return self._committed

    @property
    def token_digest(self):
        return self._digest

    @property
    def token_count(self):
        return self._total

    def run_until(self, stop_step: int = None, save_every: int = 1):
        """Advance from the current breakpoint; each step committed once.

        Restarting after a crash simply re-enters this method: steps below
        ``committed`` are never regenerated for accounting, and the next step is
        recomputed from its address rather than read from cached output, so no
        record is reused or skipped.
        """
        stop = self.steps if stop_step is None else min(int(stop_step), self.steps)
        produced = []
        for step in range(self._committed, stop):
            ps = self.plan.step(step)
            digest = self._digest
            for p in ps.samples:
                digest = fold_token(digest, p.token)
            self._digest = digest
            self._total += len(ps.samples)
            self._committed = step + 1
            produced.append(ps)
            if save_every and (step % save_every == 0 or self._committed == stop):
                self.save()
        return produced

    def run_all(self, save_every: int = 1):
        return self.run_until(self.steps, save_every=save_every)
