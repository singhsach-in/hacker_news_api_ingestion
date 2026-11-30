# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "6"
# ///
# MAGIC %md
# MAGIC # Lab 1 - Stage 2: Thread pool sweep (Hacker News)
# MAGIC
# MAGIC **Goal:** run the SAME 2,000 IDs as Stage 1 with 2, 5, 10, 20 and 50 workers and find where throughput stops growing.
# MAGIC
# MAGIC **Before you run anything, write your prediction here (in this cell or on paper):**
# MAGIC *At how many workers will the curve bend, and what will limit it?*
# MAGIC
# MAGIC Little's Law says calls in flight = throughput x latency. From Stage 1B (about 19 items/s, ~52 ms per call),
# MAGIC 10 workers should give roughly 190 items/s IF nothing else limits us. The sweep tests that.
# MAGIC
# MAGIC Politeness: the API states no rate limit, so the sweep stops automatically if errors exceed 1% or p95 latency doubles.

# COMMAND ----------

dbutils.widgets.text("catalog", spark.sql("SELECT current_catalog()").first()[0])
dbutils.widgets.text("start_id", "50552646")       # the FROZEN value from Stage 1
dbutils.widgets.text("n_items", "2000")
dbutils.widgets.text("workers_list", "2,5,10,20,50")
dbutils.widgets.text("reps", "3")                  # runs per worker count; the analysis uses the median

CATALOG = dbutils.widgets.get("catalog")
SCHEMA = "ingest_lab"
START = int(dbutils.widgets.get("start_id"))
N = int(dbutils.widgets.get("n_items"))
WORKERS = [int(x) for x in dbutils.widgets.get("workers_list").split(",")]
REPS = int(dbutils.widgets.get("reps"))
BASE = "https://hacker-news.firebaseio.com/v0"

import requests
MAXITEM = requests.get(f"{BASE}/maxitem.json", timeout=10).json()
IDS = list(range(START, START + N))
assert MAXITEM - START >= 50_000, f"start_id {START} is too close to maxitem {MAXITEM}"
assert len(IDS) == N
print(f"workload: ids {IDS[0]} .. {IDS[-1]} ({len(IDS)} items); workers={WORKERS}; reps={REPS}")

# COMMAND ----------

# Helpers (in a real project these move into the shared module)
import threading, time, resource, uuid
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor
from statistics import median
from pyspark.sql.types import (StructType, StructField, StringType, IntegerType,
                               LongType, DoubleType, TimestampType)

def pct(values, p):
    s = sorted(values)
    return s[max(0, int(p * len(s)) - 1)]

# One requests.Session PER THREAD: each worker keeps its own reused connection,
# and no two threads share a session or its headers.
_local = threading.local()

def _session():
    s = getattr(_local, "s", None)
    if s is None:
        s = _local.s = requests.Session()
    return s

def fetch_one(i):
    t = time.perf_counter()
    try:
        r = _session().get(f"{BASE}/item/{i}.json", timeout=10)
        r.raise_for_status()
        kind = "null" if r.json() is None else "ok"
    except Exception:
        kind = "err"
    return kind, (time.perf_counter() - t) * 1000

def run_pool(workers, ids):
    t0, c0 = time.perf_counter(), time.process_time()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(fetch_one, ids))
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
run_pool(5, IDS[:100])

# COMMAND ----------

# The sweep. Ramps up gradually and stops itself if the service starts to struggle.
prev_p95 = None
for w in WORKERS:
    runs = []
    for rep in range(1, REPS + 1):
        res = run_pool(w, IDS)
        log_metrics("S2_threads", w, res, notes=f"rep={rep}")
        runs.append(res)
        print(f"workers={w:>3} rep={rep}  {res['items_per_s']:7.1f} items/s  "
              f"p50={res['p50_ms']:6.1f}ms  p95={res['p95_ms']:6.1f}ms  ok={res['ok']} nulls={res['nulls']} err={res['errors']}")
    err_rate = sum(r["errors"] for r in runs) / sum(r["calls"] for r in runs)
    p95_med = median(r["p95_ms"] for r in runs)
    if err_rate > 0.01:
        print(f"STOP: error rate {err_rate:.1%} at {w} workers"); break
    if prev_p95 and p95_med > 2 * prev_p95:
        print(f"STOP: p95 latency more than doubled at {w} workers ({prev_p95:.0f} -> {p95_med:.0f} ms)"); break
    prev_p95 = p95_med

# COMMAND ----------

# Predicted vs measured. 'ideal' = workers x the single-connection baseline from Stage 1B.
import pandas as pd
import matplotlib.pyplot as plt

df = spark.sql(f"""
  SELECT workers, COUNT(*) AS runs,
         percentile_approx(items_per_s, 0.5) AS items_per_s,
         percentile_approx(p50_ms, 0.5) AS p50_ms,
         percentile_approx(p95_ms, 0.5) AS p95_ms,
         SUM(errors) AS errors
  FROM `{CATALOG}`.{SCHEMA}.run_metrics
  WHERE lab = 'hn' AND stage = 'S2_threads' AND notes LIKE '%start_id={START} n={N}%'
  GROUP BY workers ORDER BY workers""").toPandas()

base = spark.sql(f"""
  SELECT percentile_approx(items_per_s, 0.5) FROM `{CATALOG}`.{SCHEMA}.run_metrics
  WHERE lab = 'hn' AND stage = 'S1B_seq_reused_conn' AND notes LIKE '%start_id={START} n={N}%'""").first()[0]

df["ideal_items_per_s"] = df["workers"] * base
df["efficiency_pct"] = (100 * df["items_per_s"] / df["ideal_items_per_s"]).round(0)
display(df.round(1))

fig, ax = plt.subplots(figsize=(7, 4))
ax.plot(df["workers"], df["items_per_s"], marker="o", label="measured (median)")
ax.plot(df["workers"], df["ideal_items_per_s"], linestyle="--", label="ideal: workers x baseline")
ax.set_xlabel("workers"); ax.set_ylabel("items per second"); ax.set_title("HN fetch: thread pool sweep")
ax.legend(); display(fig)

# COMMAND ----------

# MAGIC %sql
# MAGIC SELECT workers, ROUND(percentile_approx(cpu_s,0.5),1) AS cpu_s, ROUND(percentile_approx(wall_s,0.5),1) AS wall_s,
# MAGIC        ROUND(percentile_approx(cpu_s,0.5)/percentile_approx(wall_s,0.5),2) AS cpu_per_wall
# MAGIC FROM workspace.ingest_lab.run_metrics
# MAGIC WHERE lab='hn' AND stage='S2_threads' AND notes LIKE '%start_id=50552646 n=2000%'
# MAGIC GROUP BY workers ORDER BY workers

# COMMAND ----------

# MAGIC %md
# MAGIC ## Questions to answer before Stage 3
# MAGIC 1. At how many workers does measured throughput fall clearly below ideal? That is the knee.
# MAGIC 2. What changed at the knee: p50, p95, errors, or nothing visible? What is the likely bottleneck
# MAGIC    (server, network, driver CPU, Python GIL)? Check `cpu_s` against `wall_s`.
# MAGIC 3. Was your prediction right? Write one sentence on why or why not.
# MAGIC 4. Which worker count would you choose for a one-million-ID run, and why not the highest?