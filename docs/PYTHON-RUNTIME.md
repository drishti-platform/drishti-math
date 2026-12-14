<!-- Copyright (c) 2026 Ashutosh Sinha. Proprietary: see LICENSE. -->
# The Python runtime: design note and the contract for i11 (slice P0)

Status: design and contract only. Nothing in this page is built in this repository, and nothing is built in any Drishti platform
repository for the i10b release: those repositories are frozen and take every change below in i11, after this page is accepted. The page
fixes what i11 builds, in which files, and what the finished system promises to a pack author, an operator and a security reviewer. It
records these decisions: out-of-process CPython
worker pools, Arrow through shared memory, packs declare their functions, package manifests are checked and never auto-installed; no JNI,
no GraalPy, no Jep. The remote-worker transport is in `docs/PYTHON-FLIGHT.md` (slice P6).

Sources read on the origin branches (`git show`, no checkout): drishti-api `i10/develop` (`Workers`, `Worker`, `WorkerSpec`, `TableFiles`,
`engine-host` `process/boot.py`, `channel.py`, `guard.py`, `ArrowTableFiles`), drishti-engines `i10/develop` (`python/engine`,
`python/worker` package `drishti_engine_python`, `engine-analytics` `PythonFunction`/`PythonFunctionClient`), drishti `i10/develop`
(`compute/drishti-compute` package `drishti_compute`, `ComputeService`, `config/engines/flight.yaml`, a pack's `pack.yaml`). Points marked
**VERIFY** were not checked and are checked in the i11 slice named.

## 1. What exists, and what this design keeps

| Piece | Where | Kept as is |
|---|---|---|
| The one worker supervisor: `Workers.start(WorkerSpec)` returns a `Worker` (`call`, `cancel`, `kill`, `status`); modes `fork` (Linux, macOS) and `warm` (Windows), isolation `standard` or `strict`, `memoryBytes`, `cpuSeconds`, `recycleAfter`, `batchShare` | drishti-api `engine-api`, `engine-host` | yes: the only way a process is started |
| The worker's boot, wire channel and sandbox (`boot.py`, `channel.py`, `guard.py`: audit hook, Landlock, `RLIMIT_AS`, `RLIMIT_CPU`, warm-mode working-set watch, exit 86) | drishti-api `engine-host` resources | yes, `guard.py` extended (section 6) |
| `TableFiles.write/read`: Arrow IPC stream files in a per-request scratch folder, utf8 / int64 / float64 / bool, all nullable, 50,000-row default cap | drishti-api `engine-api`, `engine-host-arrow` | yes, extended (section 4) |
| The python engine: named pools, approved code, `PoolSettings`, `Scratch`, `FrameFiles`, the worker package `drishti_engine_python` (`worker.py`, `engine.py`, `items.py`, `frames.py`, `pivot_fn.py`) | drishti-engines `python/` | yes: this is the one SDK (section 2) |
| `PythonFunction` and `PythonFunctionClient`: a Python custom aggregate (start, add, merge, finish) run on the host's worker pool | drishti-engines `engine-analytics` | yes: the first declared-function kind |
| `drishti_compute` (worker, engine contract, own pure-Python Arrow reader), `ComputeService` | drishti `compute/drishti-compute` | **no**: folded into the python engine's package and deleted (P1, built) |

Rejected, as in the design: GraalPy (a second way; weak native-extension support for NumPy, pyarrow, Polars) and Jep (JNI, in-process
crashes, the GIL). A fault in Python never reaches the JVM because Python never runs in it.

## 2. One SDK

There is one Python package for everything that runs in a worker: **`drishti_engine_python`** (its name stays: the host, the engine and
the packs already import it; renaming it costs every consumer and gains nothing). It holds:

- the worker loop and wire (today `worker.py`, with `channel.py` from the host) and the sandbox (`guard.py` from the host);
- the engine contract (`contract.py`, `engine.py`): `Engine`, `Inputs`, `Progress`, `Request`, `Result`, `ComputeError`, `register_cache` and
  `retire_worker`. The names `drishti_compute` had are the same names here, so a move is one import line; there is no alias package;
- table access through pyarrow only (`frames.py`): pyarrow is **required** and a worker without it says so in words and stops. The pure-Python
  Arrow reader of `drishti_compute` (`arrow.py`) is deleted: it is the second Arrow code that the one-way rule forbids, and the cost is that
  an interpreter without pyarrow runs no Drishti Python function (the manifest check of section 5 says so before a call is made);
- the function decorator and the context (section 3), and `ctx.call` for declared Java functions.

Pure Python plus pyarrow; the worker imports no other third-party package itself. NumPy, SciPy, Polars and the rest are the pack's own
dependencies, declared in its manifest and checked, never installed.

The decorator, the one new public surface of the SDK (names are the proposal; the contract is the shape):

```python
from drishti_engine_python import function, Ctx
import pyarrow as pa

@function(name="rates/curve-shift", version=1, mergeable=False, pure=True)
def curve_shift(ctx: Ctx, curve: pa.Table, bump_bp: float = 1.0) -> pa.Table:
    ctx.progress(0.5, "shifting")
    ...
    return result
```

Rules: arguments named in the manifest `inputs` are Arrow tables (or, for a `batches` function, a record-batch reader); the other
arguments are the manifest `params`, already validated and typed by the host; the function returns a table (or yields batches). `ctx`
offers `progress(fraction, words)`, `cancelled()`, `log` (standard error, tagged), `scratch` (the request's writable folder) and
`call(name, frames, **params)` for a declared Java function. A function that touches the network, starts a process or writes outside
`ctx.scratch` is refused by the sandbox with a `PermissionError` whose words name the rule.

## 3. The function manifest

A pack declares its Python functions in `pack.yaml` (the pack manifest that the server already reads for kinds, mnemonics and
connectors) under a `python:` key. The server reads the manifest only; it never imports pack Python. A worker imports the entries at its
start and checks them against the manifest.

```yaml
python:
  version-range: ">=3.10,<3.14"          # the interpreter versions the pack supports
  requires:                              # distributions the functions import, with a version range; checked, never installed
    - { name: pyarrow, range: ">=15" }
    - { name: numpy, range: ">=1.26" }
    - { name: polars, range: ">=1.0", optional: true }   # optional: functions that list it in needs: are off without it, the rest stay on
  functions:
    - name: rates/curve-shift            # pack-unique, lower case, slash-separated; the catalogue name is <pack>/<name>@<version>
      version: 1                         # an integer; a breaking change makes version 2 beside it
      entry: rates_fns.shift:curve_shift # module:callable, imported inside the worker from the pack's python folder
      title: Curve shift
      inputs:                            # named input tables and their schemas
        curve: { columns: { TENOR: float64, RATE: float64 }, rows: 100000 }   # rows: the cap, or "unbounded" for a mapped input
      params:
        bump_bp: { type: float64, default: 1.0, min: -1000, max: 1000 }
      output: { columns: { TENOR: float64, RATE: float64 } }
      kind: table                        # table | batches | aggregate (the mergeable start/add/merge/finish contract)
      pure: true                         # no effect beyond the result: the host may retry it once
      mergeable: false
      pool: standard                     # a named pool; "network" is the separate, approved pool (section 6)
      timeout: 30s
      memory: 512MB                      # resident private memory cap (section 5)
      needs: []                          # optional distributions from requires that this function imports
      permission: pack-user              # the host's RBAC permission to call it; the licence and the audit follow the pack
```

Semantics:

1. **Catalogue.** Each function joins the same catalogue as an `@EngineFunction`, under `<pack>/<name>@<version>`, with RBAC, licence
   gate and audit per call. A caller cannot tell the language. A function with no `permission` is not callable by people, only by the
   pack's own code.
2. **Schemas.** `inputs` and `output` use the types of section 4. The host checks input tables before the call and the output after it; a
   mismatch fails with `PYT-4002`-class words naming the column (i11 adds `PYT-4003` for schema mismatches). Extra columns in the output are dropped, missing ones fail.
3. **Parameters** are validated by the host (type, range, default) before the worker sees them; the worker receives typed values.
4. **Versions.** A function changes in place only without changing its schema or meaning; otherwise the next `version` is added and the
   old one stays until the pack drops it. The catalogue lists both.
5. **Kinds.** `table`: one call, tables in, a table out. `batches`: a record-batch reader in, batches out (streaming, P4).
   `aggregate`: the existing mergeable contract run over shards (P4).
6. **Validation at pack load.** The manifest is validated by the host with the rules above; an invalid function is off with its reason
   (health DEGRADED for that pack, the pack's other parts load). A function name clash across packs is a load error for the later pack.

## 4. Types and nulls

One table, the same for Java views, the wire and Python (it extends `TableFiles` and is the table of design section 6):

| Arrow (hand-off) | Java view | Python (pyarrow, Polars, NumPy) | Null |
|---|---|---|---|
| float64 | `Vec` | `pa.float64()`; Polars Float64; NumPy float64 | validity bitmap; NaN is a value, never a null |
| int64 | `LongVec` | Int64; NumPy int64 (a masked array when nulls exist, never silently float) | bitmap |
| bool | bit view | Boolean | bitmap |
| utf8, dictionary<utf8> | text view (offsets and bytes), codes and dictionary | String, Categorical | bitmap |
| date32, timestamp[us, UTC] | int / long view | Date, Datetime(UTC) | bitmap; no local time zones on the wire |
| decimal128(p, s) | passed through, not computed on | Decimal | bitmap |
| fixed_size_list<float64>[w] (P&L vectors) | `Mat` rows | Array(Float64, w) / a 2-D array | bitmap per row |

Today's files carry the first four kinds only, all nullable; the rest is added with the memory slice (P3). Rules: a function states per
parameter and per input column whether nulls are refused (the host fails the call with the column named) or skipped (the function handles
the bitmap); nothing treats NaN as null; JSON answers keep today's rule (NaN and infinities become null); an Arrow type outside the table
is refused at the manifest, not met at run time.

## 5. Memory: from address space to resident memory, and packages checked

**The problem.** `RLIMIT_AS` limits address space, and a mapped file counts against it. A function that maps a 10 GB P&L store would be
killed by a 6 GB limit though it reads one page at a time. So the cap must count what the worker actually holds.

**The change.** Three layers, each applied where the platform offers it, with the supervisor enforcing the same limit from outside:

1. **cgroup v2** `memory.max` for the worker's group, where the host runs in a delegated cgroup (systemd `Delegate=yes`, a container
   limit): counts resident private memory and page cache charged to the group; mapped file pages that are clean can be dropped by the
   kernel and are not an out-of-memory cause. The limit is `memory` of the function, or the pool's `memoryBytes`, whichever is smaller.
   Detection reads `/sys/fs/cgroup/cgroup.controllers` and the delegated subtree; the result is reported by `health()`. **VERIFY** in
   i11 P3 that an unprivileged user can create the per-worker child group on the supported distributions.
2. **Resident-memory watchdog**, in every mode where cgroup v2 is not available (and also in fork mode, as a second guard): the worker
   samples its private resident set (`/proc/self/smaps_rollup` `Private_*` on Linux, the working-set private bytes on Windows) every 250 ms,
   as warm mode does for its working set today, and exits with `EXIT_MEMORY` (86) above the limit. Shared mapped pages do not count.
3. **`RLIMIT_AS` stays as a coarse backstop only**: at a multiple of the resident cap (default four times, minimum 8 GiB), so runaway
   address-space growth still stops, and a shared 10 GB map under a 6 GB resident cap works.

`RLIMIT_CPU` and the supervisor's wall-time kill are unchanged. A breach answers as a limit (`PYT-2072` for a person's code, `ENG-7001` worker exit for a pack function) with the words "resident
memory above the limit of N MB" (exit 86), as for the memory exit today.

**Package manifest, never auto-install.** At worker start, in the one configured Python (`DRISHTI_PYTHON`, then `drishti.python`, then the
Python that runs the worker), the worker reads the pack manifests it serves and checks, for each `requires` entry, the installed
distribution and version with `importlib.metadata` (no import of the package itself at this point, so no thread starts before the sandbox
is made), and the interpreter against `version-range`. On a miss: the pack's Python functions that need it are off, `health()` of the pool
says which package and range, and the words give the operator the exact command, offline form first:
`<that python> -m pip install --no-index --find-links <wheel folder> "numpy>=1.26"`. Nothing is installed, no environment is
created, nothing is downloaded, and the rest of the pack and the server start normally (a standing rule: no virtual environments are made
or hard-coded, no automatic installs). A checked result is cached per worker start and re-read on restart.

## 6. Security model

1. **Where code runs.** Only in worker processes under the supervisor. Pack functions run in a pool with the **standard** sandbox (audit
   hook: no sockets, no new processes, writes only in the request's scratch); a pool may be set to **strict** (own network namespace with
   no interface, Landlock: read the Python installation, system libraries and declared read paths, write only the scratch). People's
   approved code stays strict-only and is off in words where the host cannot offer strict.
2. **Trust of code.** Pack code is as trusted as pack Java (it ships in the signed pack, the operator installed it). A person's approved
   code is not: it always gets a filtered copy of rows (row rules and masks applied by the host), never a shared map.
3. **Shared maps** (P3): read-only, named per request, passed to Landlock through `guard.restrict_files` extra read paths. The worker
   cannot change the host's file. A map is given only to a pack function that may see the whole table, or together with a row-index file
   when the caller's rows are a subset.
4. **Environment.** The worker's environment is scrubbed: only an allow-list (`PATH`, `LANG`, `TMPDIR` set to the request scratch,
   `PYTHONPATH` for the pack's folder, the thread caps `OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS`, `POLARS_MAX_THREADS` = 1 or the pool's
   setting). No tokens, no lake or database credentials, no server settings. A function gets data, never a connection.
5. **Imports** are held to the pack's declared `requires` plus the standard library minus the process and socket modules, by an import
   hook in the same audit mechanism; an undeclared import fails with the name of the module.
6. **Network.** A function that needs the network is declared `pool: network`, which an administrator approves per pack in the admin
   ledger; it runs in a separate pool with the standard sandbox's network rule lifted and an outbound allow-list (host and port) from the
   manifest; no strict mode. Default: none.
7. **Output.** `print` and `logging` go to standard error, tagged `request-id`, `pack`, `function`, into the host log, never onto the
   wire. Results are Arrow files in the request's `out/`; a partial file of a failed call is never mapped.
8. **Production.** A dedicated low-privilege operating-system user; the pool's folders readable by it only; the worker never runs as the
   server's user where a separate one is available. Documented for operators; not enforced by code.
9. **Official numbers.** Standing rule unchanged unless the owner says otherwise (design open question 2): official risk numbers are
   computed in Java on the server; Python functions are for analytics, transforms, models and domain packs. A function's manifest carries
   no "official" flag; the rule is enforced by what the Risk module calls, not by a mark.

## 7. Call API, failure and health

- **Java.** One host service on the engine API: `PythonFunctions.function("pack/name@1").frames(...).params(...).deadline(...).as(caller).call()`
  returns mapped result tables or a batch stream; failures are `EngineException` with the existing codes (`ENG-7001` worker exit with a
  retry time, `ENG-7005` host starts no workers, `ENG-7006` host writes no table files). Engines use the same service from `EngineContext`.
  Rachana and Sutra call by name through the existing `FunctionProvider` mapping and know nothing of Python.
- **Failure.** A worker exit mid-call answers `ENG-7001` and the supervisor starts a new worker; fork mode means nothing of one request
  reaches the next. The host retries once only a `pure` function. A function that crashes or breaches a limit three times in a row is
  switched off with its reason (pack health DEGRADED, the other functions unaffected) until an administrator or a restart clears it.
- **Health.** Each pool and each pack's function set has `health()` in the common shape (UP, DEGRADED, DOWN, SUSPENDED, reasons, checked-at):
  workers running, exits, last error, missing packages, switched-off functions. Admin lists each function with version, pool, calls,
  failures and p95.

## 8. The contract for i11: exact files and changes

Everything below is **i11**. No platform repository changes in i10b. Paths are on the `i10/develop` branches read for this page; the
line of work (slice) names the design slice that owns it.

**drishti-api** (the seam; P1, P2, P3, P5)

| File | Change |
|---|---|
| `java/engine-api/.../engine/WorkerSpec.java` | add `residentBytes` (the resident cap); `memoryBytes` becomes the address-space backstop, default four times `residentBytes`; validation unchanged otherwise |
| `java/engine-api/.../engine/Worker.java` (`Status`) | add `residentPeak` and `memoryExits` for the Admin list |
| `java/engine-api/.../engine/TableFiles.java` | add `map(Path file, TableSchema schema)` returning a read-only mapped table under a lease, and `writeBatches` for streaming; `NONE` keeps its ENG-7006 words |
| new `java/engine-api/.../engine/PythonFunctions.java` and `PythonFunction` descriptor | the call API of section 7; a `NONE` that throws ENG-7005 like `Workers.NONE` |
| `java/engine-host/.../process/guard.py` | resident-memory watchdog in fork mode; `RLIMIT_AS` as backstop; import hook; extra read paths for maps (P3) |
| `java/engine-host/.../process/boot.py`, `channel.py` | the manifest check at start (section 5); a progress frame for batches (P4); scrubbed environment |
| `java/engine-host/.../process/JavaWorker.java`, `WorkerSet.java` | cgroup v2 detection and per-worker child group; the environment allow-list; exit 86 words |
| `java/engine-host-arrow/.../ArrowTableFiles.java` | the new types of section 4; `map` over `FileChannel`/`MappedByteBuffer` and Arrow's file reader |
| `python/drishti_client.py`, `python/drishti_flight.py` | unchanged by P0 (P6 may add a Flight worker transport, see `PYTHON-FLIGHT.md`) |

**drishti-engines** (the one SDK and the engine; P1, P2, P4, P5)

| File | Change |
|---|---|
| `python/worker/src/drishti_engine_python/` | **P1 built** (drishti-platform-engines 8f98db9, f2374d8, ba1b7bf): the worker takes `--threads`, `--path`, `--host-site`; `pivot_fn` serves the supervisor's channel; `index.txt` lists the files; `engines-python` has a resources-only `worker` classifier jar; version 0.4.0-SNAPSHOT. P2 still to do: add `function.py` (decorator, `Ctx`), `manifest.py` (read and check), `packages.py` (`importlib.metadata` check); merge `contract.py` and `engine.py` with the `drishti_compute` names; `frames.py` gains the new types, memory-mapped results |
| `python/engine/.../PythonEngine.java`, `PythonPool.java`, `PoolSettings.java` | read function lists from pack manifests; pools named in the manifest; resident-memory settings; the `network` pool |
| new `python/engine/.../FunctionCatalogue.java` | registers `<pack>/<name>@<version>` in the catalogue with RBAC, licence and audit |
| `python/engine/src/main/resources/META-INF/drishti-engine/python.engine.yaml`, `python.codes.yaml` | new settings and the codes of section 7 and `PYT-4003` |
| `java/engine-analytics/.../python/PythonFunction.java`, `PythonFunctionClient.java` | keep; `PythonFunctionClient` reads its specs from the manifest instead of its own settings |

**drishti** (the consumers; P1, with the i11a breaking scope)

| File | Change |
|---|---|
| `compute/drishti-compute/src/main/python/drishti_compute/` (all of it) | **built (P1)**: deleted (framework `i11/m6-py-worker` c0f3df739a, 93356c44b4); `ComputeService` and the pivot-function client start `drishti_engine_python.worker` and `.pivot_fn` from the `worker` classifier jar of `engines-python` |
| `config/compute/compute.yaml` | kept in P1 with the entries renamed; its replacement by `PythonFunctions` is P2's (M7) |
| `examples/packs/compute-demo/pack.yaml` | gets a `python:` block (the demo's path-sum becomes a declared function) |
| `kernel/drishti-engine/.../` pack manifest reader, `kernel/drishti-server/...` | the `python:` key parsed and validated (section 3); Admin lists the functions |
| module Python (`energy_analytics_py` in drishti-modules) | **built (P1)**: imports `drishti_engine_python.contract` and returns `pyarrow` tables with explicit types (drishti-modules 9d29027); no alias, an entry that names `drishti_compute.*` switches its pool off in words |

**Build order in i11:** P1 (one package, aliases) then P2 (manifest, decorator, catalogue, call API) and P3 (maps, types, memory), then
P5 (manifest check, health, retry rules) and P4 (streaming). The packages check of section 5 can land with P2.

## 9. Tests the i11 builders write (so this page is checkable)

- Manifest: every example above parses; each invalid form (unknown type, duplicate name, bad range, missing entry) fails with its words.
- Types: a round trip of every row of the table in section 4 for Java, the file and pyarrow, with nulls, NaN and empty tables.
- Memory: a worker maps a file larger than its resident cap and reads it fully (passes); a worker holding private memory over the cap exits
  86 (fork mode with cgroup, with the watchdog only, and warm mode).
- Packages: a missing distribution, a wrong version and a wrong interpreter each switch the right functions off with the exact command in
  the words; nothing is installed (the test environment is checked unchanged).
- Sandbox: a socket, a subprocess, a write outside scratch, an undeclared import and a read outside the granted paths each fail with named words, in
  standard and strict.
- Failure: a function that crashes three times is switched off; a `pure` one is retried once, a non-pure one is not; a partial result is
  never mapped.
- Parity: a function called from Java, from an engine and from a Sutra expression returns the same table.

## 10. Open items for the owner

1. The SDK name stays `drishti_engine_python`. Answer recorded in P1: **no alias package** (the lead's decision of 2026-12-13, as the one-way rule and the breaking i11a scope say); the same names are exported, so a move is one import line, and an old entry switches its pool off in words naming the replacement. To confirm with the owner.
2. pyarrow is required, and the pure-Python Arrow reader goes (an interpreter without pyarrow runs no Drishti Python function). Answer recorded in P1: **yes**; without Python, or without pyarrow, the server starts and the pool says why (the CHANGELOG notes it for Windows QA sites).
3. Resident-memory cap by cgroup v2 where delegated, else the watchdog (both with `RLIMIT_AS` as a backstop at four times): OK?
4. The `network` pool is approved per pack by an administrator: OK, or never?
