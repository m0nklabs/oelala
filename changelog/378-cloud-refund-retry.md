### Fixed

- Cloud (RunPod) job credit refunds now retry and reconcile after transient failures without double-refunding: failed cloud jobs stay tracked and persisted until refunded, the background poller retries with backoff and a per-cycle batch bound, and refunds check existing `refund` transactions by `reference_id` before crediting again (issue #377, PR #378).
