"""Download worker (Phase 4): hub downloads and runtime installs.

The worker will claim `downloads` rows and `runtime_install` jobs, resume `.part`
files with HTTP Range and verify sha256 before a model becomes `ready`. Hub tokens
reach it in memory only (D18). Nothing starts this worker in Phase 0; the supervisor
spawns it once the downloads service exists.
"""
