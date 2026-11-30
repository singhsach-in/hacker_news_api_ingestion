# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "6"
# ///
# MAGIC %md
# MAGIC # Lab 1 - Stage 0 + 1: Setup and sequential baseline (Hacker News)
# MAGIC
# MAGIC **No credentials needed.** The HN API is public and unauthenticated. The only requirement is that this
# MAGIC compute can reach `hacker-news.firebaseio.com` over the internet.
# MAGIC
# MAGIC **Goal of Stage 1:** measure items/second for the simplest possible fetch loop, with and without
# MAGIC connection reuse. Every later stage (threads, asyncio, chunking) is compared against these numbers.
# MAGIC
# MAGIC Run this on a small single-node cluster. Re-run the benchmark cell 3 times; every run is saved to `run_metrics`.

# COMMAND ----------

# Parameters (widgets let a Databricks Job pass these in later)
dbutils.widgets.text("catalog", spark.sql("SELECT current_catalog()").first()[0])
dbutils.widgets.text("start_id", "")       # empty on first run; then paste the printed value to FREEZE the workload
dbutils.widgets.text("n_items", "2000")

CATALOG = dbutils.widgets.get("catalog")
SCHEMA = "ingest_lab"
N = int(dbutils.widgets.get("n_items"))
BASE = "https://hacker-news.firebaseio.com/v0"
print(f"catalog={CATALOG} schema={SCHEMA} n_items={N}")

# COMMAND ----------

# Stage 0: create the schema, volume and control tables (safe to re-run)
spark.sql(f"CREATE SCHEMA IF NOT EXISTS `{CATALOG}`.{SCHEMA}")
spark.sql(f"CREATE VOLUME IF NOT EXISTS `{CATALOG}`.{SCHEMA}.raw")

spark.sql(f"""
CREATE TABLE IF NOT EXISTS `{CATALOG}`.{SCHEMA}.work_items (
  lab STRING, partition_key STRING, status STRING,
  attempts INT, row_count BIGINT, bytes BIGINT, path STRING, error STRING,
  run_id STRING, started_at TIMESTAMP, finished_at TIMESTAMP)""")

spark.sql(f"""
CREATE TABLE IF NOT EXISTS `{CATALOG}`.{SCHEMA}.run_metrics (
  run_id STRING, lab STRING, stage STRING, workers INT, limiter STRING,
  calls BIGINT, ok BIGINT, errors BIGINT, retries BIGINT,
  wall_s DOUBLE, items_per_s DOUBLE, p50_ms DOUBLE, p95_ms DOUBLE,
  peak_mem_mb DOUBLE, cpu_s DOUBLE, notes STRING, ts TIMESTAMP)""")

spark.sql(f"""
CREATE TABLE IF NOT EXISTS `{CATALOG}`.{SCHEMA}.dead_letters (
  lab STRING, partition_key STRING, attempts INT, last_error STRING, ts TIMESTAMP)""")

print("setup ok; landing zone:", f"/Volumes/{CATALOG}/{SCHEMA}/raw")

# COMMAND ----------

# Connectivity check + choose a FIXED workload so every stage is comparable
import requests

r = requests.get(f"{BASE}/maxitem.json", timeout=10)
r.raise_for_status()
MAXITEM = r.json()

raw_start = dbutils.widgets.get("start_id").strip()
print(f'row start: {raw_start}')
START = int(raw_start) if raw_start else MAXITEM - 100_000
IDS = list(range(START, START + N))
print(f"workload: ids {IDS[0]} .. {IDS[-1]}  ({len(IDS)} items)")
if not raw_start:
    print(f">>> FREEZE IT: set the start_id widget to {START} so later stages use the same IDs.")

# Look at one real item so you know what you are ingesting
sample = requests.get(f"{BASE}/item/{START}.json", timeout=10).json()
print("sample item:", sample)

# COMMAND ----------

print("current maxitem:", MAXITEM)


# COMMAND ----------

# Benchmark helpers
import time, resource, uuid
from datetime import datetime
from pyspark.sql.types import (StructType, StructField, StringType, IntegerType,
                               LongType, DoubleType, TimestampType)

def pct(values, p):
    s = sorted(values)
    return s[max(0, int(p * len(s)) - 1)]

def run_sequential(get_fn, ids):
    """One call at a time. Counts: ok (item body), nulls (HN returned null), errors (exceptions/HTTP errors)."""
    lat, ok, nulls, errs = [], 0, 0, 0
    t0, c0 = time.perf_counter(), time.process_time()
    for i in ids:
        s = time.perf_counter()
        try:
            resp = get_fn(f"{BASE}/item/{i}.json", timeout=10)
            resp.raise_for_status()
            if resp.json() is None:
                nulls += 1
            else:
                ok += 1
        except Exception:
            errs += 1
        lat.append((time.perf_counter() - s) * 1000)
    wall = time.perf_counter() - t0
    return dict(calls=len(ids), ok=ok, nulls=nulls, errors=errs, wall_s=wall,
                items_per_s=len(ids) / wall, p50_ms=pct(lat, 0.50), p95_ms=pct(lat, 0.95),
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
           f"nulls={res['nulls']} start_id={IDS[0]} n={res['calls']} {notes}".strip(), datetime.utcnow())
    (spark.createDataFrame([row], METRICS_SCHEMA).write.mode("append")
          .saveAsTable(f"`{CATALOG}`.{SCHEMA}.run_metrics"))

# COMMAND ----------

# Warm-up (not recorded): DNS, TLS, caches
for i in IDS[:50]:
    requests.get(f"{BASE}/item/{i}.json", timeout=10)

# COMMAND ----------

# Stage 1A: sequential, NEW connection for every call (requests.get opens a fresh one each time)
res_a = run_sequential(requests.get, IDS)
log_metrics("S1A_seq_new_conn", 1, res_a)
print({k: round(v, 2) if isinstance(v, float) else v for k, v in res_a.items()})

# COMMAND ----------

# Stage 1B: sequential, ONE reused connection (requests.Session keeps the TCP/TLS connection alive)
session = requests.Session()
res_b = run_sequential(session.get, IDS)
log_metrics("S1B_seq_reused_conn", 1, res_b)
print({k: round(v, 2) if isinstance(v, float) else v for k, v in res_b.items()})
print(f"speedup from connection reuse: {res_b['items_per_s'] / res_a['items_per_s']:.2f}x")

# COMMAND ----------

# All runs so far (re-run the two benchmark cells 3 times and compare the medians)
display(spark.sql(f"""
  SELECT stage, ROUND(items_per_s,1) AS items_per_s, ROUND(p50_ms,1) AS p50_ms, ROUND(p95_ms,1) AS p95_ms,
         ok, errors, ROUND(wall_s,1) AS wall_s, ROUND(peak_mem_mb,0) AS peak_mem_mb, notes, ts
  FROM `{CATALOG}`.{SCHEMA}.run_metrics
  WHERE lab = 'hn' ORDER BY ts DESC"""))

# COMMAND ----------

# MAGIC %md
# MAGIC ## Questions to answer before Stage 2
# MAGIC 1. How much faster is 1B than 1A, and why? (Hint: look at p50 latency, not just items/s.)
# MAGIC 2. What does one call cost in time? At that rate, how long would 1,000,000 IDs take sequentially?
# MAGIC 3. How many items came back `null`? What kinds of IDs are they (deleted, dead, not yet created)?
# MAGIC 4. By Little's Law, how many calls in flight would you need to reach 10x your baseline throughput?
# MAGIC
# MAGIC Write the answers next to the numbers. Stage 2 (thread pool sweep) uses the same frozen `start_id`.