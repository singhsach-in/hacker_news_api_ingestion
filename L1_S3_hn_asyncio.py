# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "6"
# ///
# MAGIC %md
# MAGIC # Lab 1 - Stage 3: asyncio sweep (Hacker News)
# MAGIC
# MAGIC **Goal:** run the SAME 2,000 IDs as Stages 1 and 2 using asyncio, and compare with the thread pool.
# MAGIC
# MAGIC **The question this stage answers:** in Stage 2 the thread pool scaled almost perfectly to 20 workers, then fell
# MAGIC to 58% efficiency at 50. Was that limit the *server/network*, or the *thread overhead on our side*?
# MAGIC asyncio runs everything on one thread with no thread switching. If it also plateaus near 550 items/s at 50,
# MAGIC the limit is not the threads. If it goes well past that, thread overhead was part of the story.
# MAGIC
# MAGIC **Write your prediction first.**
# MAGIC
# MAGIC Same politeness rules as Stage 2: the sweep stops if errors exceed 1% or p95 more than doubles.

# COMMAND ----------

# MAGIC %pip install httpx

# COMMAND ----------

dbutils.library.restartPython()

# COMMAND ----------

dbutils.widgets.text("catalog", spark.sql("SELECT current_catalog()").first()[0])
dbutils.widgets.text("start_id", "50552646")       # the FROZEN value from Stage 1
dbutils.widgets.text("n_items", "2000")
dbutils.widgets.text("concurrency_list", "5,10,20,50,100")
dbutils.widgets.text("reps", "3")

CATALOG = dbutils.widgets.get("catalog")
SCHEMA = "ingest_lab"
START = int(dbutils.widgets.get("start_id"))
N = int(dbutils.widgets.get("n_items"))
LEVELS = [int(x) for x in dbutils.widgets.get("concurrency_list").split(",")]
REPS = int(dbutils.widgets.get("reps"))
BASE = "https://hacker-news.firebaseio.com/v0"

import requests
MAXITEM = requests.get(f"{BASE}/maxitem.json", timeout=10).json()
IDS = list(range(START, START + N))
assert MAXITEM - START >= 50_000, f"start_id {START} is too close to maxitem {MAXITEM}"
assert len(IDS) == N
print(f"workload: ids {IDS[0]} .. {IDS[-1]} ({len(IDS)} items); concurrency={LEVELS}; reps={REPS}")

# COMMAND ----------

import asyncio, threading, time, resource, uuid
from datetime import datetime
from statistics import median
import httpx
from pyspark.sql.types import (StructType, StructField, StringType, IntegerType,
                               LongType, DoubleType, TimestampType)

def pct(values, p):
    s = sorted(values)
    return s[max(0, int(p * len(s)) - 1)]

def run_async(coro):
    """Run a coroutine on its own thread with its own event loop.
    Notebooks may already have a running loop, so asyncio.run() directly in a cell can fail."""
    box = {}
    def target():
        try:
            box["result"] = asyncio.run(coro)
        except BaseException as e:
            box["error"] = e
    t = threading.Thread(target=target)
    t.start(); t.join()
    if "error" in box:
        raise box["error"]
    return box["result"]

async def fetch_one(client, sem, i):
    async with sem:                       # at most `concurrency` calls in flight
        t = time.perf_counter()
        try:
            r = await client.get(f"{BASE}/item/{i}.json")
            r.raise_for_status()
            kind = "null" if r.json() is None else "ok"
        except Exception:
            kind = "err"
        return kind, (time.perf_counter() - t) * 1000

async def _run(concurrency, ids):
    sem = asyncio.Semaphore(concurrency)
    limits = httpx.Limits(max_connections=concurrency, max_keepalive_connections=concurrency)
    async with httpx.AsyncClient(limits=limits, timeout=10.0) as client:
        # NOTE: creates one task per ID. Fine for 2,000; Stage 4 replaces this with a bounded queue.
        return await asyncio.gather(*[fetch_one(client, sem, i) for i in ids])

def run_level(concurrency, ids):
    t0, c0 = time.perf_counter(), time.process_time()
    results = run_async(_run(concurrency, ids))
    wall = time.perf_counter() - t0
    lat = [l for _, l in results]
    kinds = [k for k, _ in results]
    return dict(calls=len(ids), ok=kinds.count("ok"), nulls=kinds.count("null"), errors=kinds.count("err"),
                wall_s=wall, items_per_s=len(ids) / wall, p50_ms=pct(lat, 0.50), p95_ms=pct(lat, 0.95),
                cpu_s=time.process_time() - c0,
                peak_mem_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024)

METRICS_SCHEMA = StructType([
    StructField("run_id", StringType()), StructField("lab", StringType()), StructField("stage", StringType()),
    StructField("workers", IntegerType()), StructField("limiter", StringType()),
    StructField("calls", LongType()), StructField("ok", LongType()), StructField("errors", LongType()),
    StructField("retries", LongType()), StructField("wall_s", DoubleType()), StructField("items_per_s", DoubleType()),
    StructField("p50_ms", DoubleType()), StructField("p95_ms", DoubleType()),
    StructField("peak_mem_mb", DoubleType()), StructField("cpu_s", DoubleType()),
    StructField("notes", StringType()), StructField("ts", TimestampType())])

def log_metrics(stage, workers, res, notes=""):
    row = (str(uuid.uuid4())[:8], "hn", stage, workers, "none",
           res["calls"], res["ok"], res["errors"], 0, res["wall_s"], res["items_per_s"],
           res["p50_ms"], res["p95_ms"], res["peak_mem_mb"], res["cpu_s"],
           f"nulls={res['nulls']} start_id={START} n={res['calls']} {notes}".strip(), datetime.utcnow())
    (spark.createDataFrame([row], METRICS_SCHEMA).write.mode("append")
          .saveAsTable(f"`{CATALOG}`.{SCHEMA}.run_metrics"))

# COMMAND ----------

# Warm-up (not recorded)
run_level(5, IDS[:100])

# COMMAND ----------

# The sweep: `workers` in run_metrics = max concurrent calls, so it lines up with Stage 2.
prev_p95 = None
for c in LEVELS:
    runs = []
    for rep in range(1, REPS + 1):
        res = run_level(c, IDS)
        log_metrics("S3_asyncio", c, res, notes=f"rep={rep}")
        runs.append(res)
        print(f"concurrency={c:>3} rep={rep}  {res['items_per_s']:7.1f} items/s  "
              f"p50={res['p50_ms']:6.1f}ms  p95={res['p95_ms']:6.1f}ms  cpu/wall={res['cpu_s']/res['wall_s']:.2f}  "
              f"ok={res['ok']} nulls={res['nulls']} err={res['errors']}")
    err_rate = sum(r["errors"] for r in runs) / sum(r["calls"] for r in runs)
    p95_med = median(r["p95_ms"] for r in runs)
    if err_rate > 0.01:
        print(f"STOP: error rate {err_rate:.1%} at concurrency {c}"); break
    if prev_p95 and p95_med > 2 * prev_p95:
        print(f"STOP: p95 latency more than doubled at {c} ({prev_p95:.0f} -> {p95_med:.0f} ms)"); break
    prev_p95 = p95_med

# COMMAND ----------

# Side by side: threads (Stage 2) vs asyncio (Stage 3), medians over the reps
import matplotlib.pyplot as plt

def sweep_df(stage):
    return spark.sql(f"""
      SELECT workers,
             percentile_approx(items_per_s, 0.5) AS items_per_s, percentile_approx(p50_ms, 0.5) AS p50_ms,
             percentile_approx(p95_ms, 0.5) AS p95_ms, percentile_approx(cpu_s, 0.5) AS cpu_s,
             percentile_approx(wall_s, 0.5) AS wall_s, percentile_approx(peak_mem_mb, 0.5) AS peak_mem_mb,
             SUM(errors) AS errors
      FROM `{CATALOG}`.{SCHEMA}.run_metrics
      WHERE lab = 'hn' AND stage = '{stage}' AND notes LIKE '%start_id={START} n={N}%'
      GROUP BY workers""").toPandas()

thr, asy = sweep_df("S2_threads"), sweep_df("S3_asyncio")
for d in (thr, asy):
    d["cpu_per_wall"] = d["cpu_s"] / d["wall_s"]       # cores' worth of CPU used (can exceed 1.0 with threads)
    d["cpu_ms_per_call"] = 1000 * d["cpu_s"] / N       # client CPU cost of one call
cmp = thr.merge(asy, on="workers", how="outer", suffixes=("_thr", "_async")).sort_values("workers")
display(cmp[["workers", "items_per_s_thr", "items_per_s_async", "p50_ms_thr", "p50_ms_async",
             "p95_ms_thr", "p95_ms_async", "cpu_per_wall_thr", "cpu_per_wall_async",
             "cpu_ms_per_call_thr", "cpu_ms_per_call_async"]].round(2))

fig, ax = plt.subplots(figsize=(7, 4))
ax.plot(cmp["workers"], cmp["items_per_s_thr"], marker="o", label="threads")
ax.plot(cmp["workers"], cmp["items_per_s_async"], marker="s", label="asyncio")
ax.set_xlabel("concurrent calls"); ax.set_ylabel("items per second"); ax.set_title("Threads vs asyncio")
ax.legend(); display(fig)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Questions to answer before Stage 4
# MAGIC 1. Do both curves flatten at about the same throughput? If yes, the limit is not the threads. If asyncio goes
# MAGIC    clearly higher, how much of the Stage 2 knee was thread overhead?
# MAGIC 2. Look at `cpu_per_wall` and `cpu_ms_per_call`. CPU time is summed over ALL threads, so `cpu_per_wall` can
# MAGIC    exceed 1.0 (Stage 2 showed 1.43 at 50 workers); compare it with your driver's core count. Also watch
# MAGIC    whether CPU per call rises as concurrency grows: that is overhead from juggling work, not useful work.
# MAGIC    asyncio runs on one thread, so it can use roughly one core at most.
# MAGIC 3. Compare p50 and p95 at the highest level. Is asyncio's latency better, worse, or the same?
# MAGIC 4. Memory: `peak_mem_mb` is a process-wide high-water mark, so only compare it across stages that ran in
# MAGIC    freshly started Python processes. Is the difference meaningful at 2,000 items?
# MAGIC 5. Write a two-line verdict: for this workload, when would you pick threads and when asyncio?