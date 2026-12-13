"""Concurrency and WAL pragma tests for SQLite DatabaseManager."""

from __future__ import annotations

import concurrent.futures

from sentineltrack.main import AppRuntime


def test_sqlite_wal_and_busy_timeout_pragmas(runtime: AppRuntime) -> None:
    pragmas = runtime.db.pragma_status()
    assert str(pragmas["journal_mode"]).lower() == "wal"
    assert pragmas["busy_timeout_ms"] == 5000
    assert pragmas["foreign_keys"] == 1


def test_multithreaded_concurrent_writes_and_reads(runtime: AppRuntime) -> None:
    """Simulate concurrent camera threads, FastAPI reads, and audit writes."""

    def writer_task(worker_idx: int) -> int:
        for step in range(25):
            runtime.audit_repo.log(
                action="STRESS_TEST",
                actor=f"worker-{worker_idx}",
                target_type="system",
                target_id=f"{worker_idx}-{step}",
                created_at=runtime.clock.iso_now(),
                metadata={"step": step},
            )
        return 25

    def reader_task() -> int:
        total = 0
        for _ in range(30):
            rows = runtime.audit_repo.list_logs(limit=20)
            total += len(rows)
        return total

    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        futures = [pool.submit(writer_task, i) for i in range(4)]
        futures.extend(pool.submit(reader_task) for _ in range(4))
        results = [f.result() for f in futures]

    assert sum(results[:4]) == 100
    all_rows = runtime.audit_repo.list_logs(limit=200, action="STRESS_TEST")
    assert len(all_rows) == 100
